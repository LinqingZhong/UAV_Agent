"""Exercise actual PositionTarget output, mode handover and recovery without ROS."""
import copy
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from robot_sdk.owl.ego import EgoControl, Goal
from robot_sdk.owl.hover_compensation import HoverCompensation
from robot_sdk.owl.native import NativeControl
from robot_sdk.owl.telemetry import Telemetry
from test_hold_handover import Message
from test_hover_velocity import frame, state


def sample(index):
    s = frame(index)
    s.update(yaw=0., heading=0.)
    s['velocity'] = s.pop('linear_velocity')
    return s


class CompensationTest(unittest.TestCase):
    def test_measured_bias_and_bounded_drift_handover(self):
        # Flight 610: the EKF reports negative vx as both positions move +X.
        c = HoverCompensation(True)
        ref = dict(x=0., y=1., z=.9, yaw=0.)
        c.begin(state(0., ground=True, z=0.), ref)
        previous = (0., 0.)
        for i in range(62):
            s = sample(i)
            s['velocity'] = [-.123, 0., 0.]
            s['position'][0] = .03 + .0003 * i
            s['vision_height']['position'][0] = 2.065 + .0009 * i
            out = c.update(s, i * .1, ref, allowed=True)
            self.assertLessEqual(math.dist(out, previous), .0040001)
            self.assertLessEqual(math.hypot(*out), .1200001)
            previous = out
        self.assertAlmostEqual(c.status()['window_bias_xy_mps'][0], -.126)
        self.assertAlmostEqual(c.status()['window_velocity_xy_mps'][0], .003)
        self.assertLess(out[0], -.10)
        for i in range(62, 71):
            s = sample(i)
            s['position'][0] = .048
            s['vision_height']['position'][0] = 2.121 if i == 62 else 2.118
            current = c.update(s, .1*i, ref, allowed=True, handing_over=i > 62)
            self.assertAlmostEqual(c.check_drift(.118, .1*i), .121)
            self.assertLessEqual(math.dist(current, previous), .0040001)
            if i <= 64:
                self.assertEqual(current, out)
            else:
                self.assertLess(abs(current[0]), abs(previous[0]))
            previous = current
        self.assertEqual(c.status()['status'], 'drift_limit')
        s['mode'] = 'AUTO.LAND'
        self.assertEqual(c.update(s, 7.1, ref, allowed=True, handing_over=True), (0., 0.))
        c.begin(state(0., ground=True, z=0.), ref)
        self.assertIsNone(c.check_drift(0., 7.2))

    def test_aligned_return_uses_stage_headroom_and_keeps_both_anchors(self):
        c = HoverCompensation(True)
        ref = dict(x=0., y=1., z=.9, yaw=0.)
        c.begin(state(0., ground=True, z=0.), ref)
        previous = (0., 0.)
        for i in range(55):
            s = frame(i, velocity=(-.057, 0.), delay=.06)
            s['velocity'] = s.pop('linear_velocity')
            s['position'][0] = .043
            s['vision_height']['position'][0] = 2.111
            out = c.update(s, i * .1, ref, allowed=True)
            self.assertLessEqual(math.dist(out, previous), .0040001)
            self.assertLessEqual(math.hypot(*out), .0800001)
            previous = out
        status = c.status()
        self.assertAlmostEqual(status['aligned_lio_minus_px4_m'][0], .068)
        self.assertAlmostEqual(status['aligned_stamp_s'], s['vision_height']['stamp_s'])
        self.assertAlmostEqual(status['bias_xy_mps'][0], -.045, delta=.001)
        self.assertLess(status['return_target_xy_mps'][0], -.03)
        self.assertLess(out[0], -.07)
        self.assertEqual(ref['x'], 0.)

    def test_fixed_hold_corrects_shared_position_error_even_without_velocity_bias(self):
        def run(lio, motion=0.):
            c = HoverCompensation(True)
            ref = dict(x=0., y=1., z=.75, yaw=0.)
            c.begin(state(0., ground=True, z=0.), ref)
            previous = (0., 0.)
            for i in range(36):
                s = sample(i)
                s['velocity'] = [motion, 0., 0.]
                s['position'][0] = .087 + motion * i * .1
                s['vision_height']['position'][0] = 2. + lio + motion * i * .1
                out = c.update(s, i * .1, ref, allowed=True)
                self.assertLessEqual(math.dist(previous, out), .0040001)
                self.assertLessEqual(math.hypot(*out), .0400001)
                previous = out
            self.assertEqual(ref['x'], 0.)
            return out

        self.assertAlmostEqual(run(.087)[0], -.04)
        self.assertEqual(run(0.), (0., 0.))
        self.assertEqual(run(-.087), (0., 0.))
        self.assertAlmostEqual(run(.087, motion=-.02)[0], 0.)

    def test_position_and_combined_output_do_not_change_bias_or_qualification(self):
        # Identical motion and velocity residuals. Only the distance to the
        # original anchors differs, so exactly one hold needs position return.
        def run(x, lio):
            c, ref = HoverCompensation(True), object()
            c.begin(state(0., ground=True, z=0.), ref)
            before = (0., 0.)
            history = []
            for i in range(65):
                s = sample(i)
                s['position'][0] = x
                s['vision_height']['position'][0] = 2. + lio
                s['velocity'] = [-.075, 0., 0.]
                out = c.update(s, .1*i, ref, allowed=True)
                self.assertLessEqual(math.dist(before, out), .0040001)
                self.assertLessEqual(math.hypot(*out), .0800001)
                before = out
                history.append(c.status())
            return history

        near, far = run(0., 0.), run(.04, .08)
        for a, b in zip(near, far):
            self.assertEqual(a['bias_xy_mps'], b['bias_xy_mps'])
            self.assertEqual(a['stage_limit_mps'], b['stage_limit_mps'])
        self.assertEqual(near[-1]['return_allocated_xy_mps'], [0., 0.])
        self.assertAlmostEqual(near[-1]['feedforward_xy_mps'][0], -.063, delta=.0001)
        self.assertAlmostEqual(far[-1]['return_allocated_xy_mps'][0], -.017, delta=.0001)
        self.assertAlmostEqual(far[-1]['feedforward_xy_mps'][0], -.08)

    def test_aligned_vertical_response_only_follows_an_outward_hold_error(self):
        def response(z, vz, *, moving=False, landing=False):
            c = NativeControl(Telemetry(), flight_height_reference='vision')
            c._vision_ground = ('world', 0, 0.)
            c._hold = dict(x=0., y=1., z=.75, yaw=0.)
            c._z_lock = .75
            c._settled_hold = (c._hold, 0, 'world')
            c._request = object() if moving else None
            c._landing_hold = 'active' if landing else None
            c._height_velocity_bias, c._height_velocity_at = -.1, .95
            s = sample(10)
            s['vision_height'].update(z=z, vz_mps=vz, window_vz_mps=vz-.15, window_vision_vz_mps=vz)
            with patch('robot_sdk.owl.native.time.monotonic', return_value=1.):
                return c._height_velocity_correction(s)

        baseline = -.1 + .05 * math.expm1(-.05 / .5)
        self.assertAlmostEqual(response(.77, .03), -.1 + .05 * math.expm1(-.05 / .35))
        self.assertAlmostEqual(response(.77, -.03), baseline)
        self.assertAlmostEqual(response(.73, -.03), baseline)
        self.assertAlmostEqual(response(.77, .03, moving=True), baseline)
        self.assertAlmostEqual(response(.77, .03, landing=True), baseline)

    def test_bias_survives_approach_and_yaw_but_releases_when_residual_disappears(self):
        c = HoverCompensation(True)
        ref = dict(x=0., y=1., z=.75, yaw=0.)
        c.begin(state(0., ground=True, z=0.), ref)
        last = (0., 0.)
        for i in range(130):
            s = sample(i)
            # Flight 611: PX4 comes close to its anchor, FAST-LIO is still
            # displaced, and the two window velocities confirm the bias.
            s['position'][0] = .04 - .0025 * min(12, max(0, i - 40))
            s['vision_height']['position'][0] = 2.08
            vx = -.025 if 40 < i <= 52 else 0.
            s['velocity'] = [vx - (.09 if i < 70 else 0.), 0., 0.]
            if i == 65:
                prev, ref = ref, dict(ref)
                c.terminal(s, prev, ref, (0., 1.), translated=False)
            out = c.update(s, i * .1, ref, allowed=True)
            self.assertLessEqual(math.dist(last, out), .00400001)
            if i < 16:
                self.assertLessEqual(math.hypot(*out), .04000001)
            if 45 <= i < 70:
                self.assertLess(out[0], -.075)
            if 52 <= i < 70:
                self.assertAlmostEqual(math.hypot(*c.status()['return_target_xy_mps']), 0.)
            last = out
        self.assertAlmostEqual(out[0], 0., delta=.0001)

    def test_speed_disagreement_cannot_qualify_extra_bias(self):
        c, ref = HoverCompensation(True), object()
        c.begin(state(0., ground=True, z=0.), ref)
        for i in range(48):
            s = sample(i)
            s['position'][0] = -.047 + .002 * i
            s['vision_height']['position'][0] = 2.047 - .002 * i
            s['velocity'] = [-.11, 0., 0.]
            out = c.update(s, i * .1, ref, allowed=True)
            self.assertLessEqual(math.hypot(*out), .04000001)
            self.assertEqual(c.status()['stage_limit_mps'], .04)

    def test_vertical_comparison_clips_both_sources_when_vision_leads(self):
        tele = Telemetry(track_observations=True)
        for t in (0., .1, .2, .3, .35):
            tele._odom_history.append(dict(stamp_s=t, velocity=(0., 0., -.1)))
        recent = [(0., .7), (.1, .7), (.2, .7), (.3, .7), (.4, .77)]
        px4, lio = tele._matched_vz(recent, recent[0])
        self.assertAlmostEqual(px4, -.1)
        self.assertAlmostEqual(lio, .1)
        self.assertIsNone(tele._matched_vz(recent, recent[2]))
        self.assertIsNone(tele._matched_vz(recent[:-2]+[recent[-1]], recent[0]))
        del tele._odom_history[2]
        self.assertIsNone(tele._matched_vz(recent, recent[0]))

    def test_ego_precise_stop_relearns_bias_and_keeps_target_until_landing(self):
        sent = []
        clock = SimpleNamespace(t=0.)
        c = EgoControl(Telemetry(), flight_height_reference='vision',
                       horizontal_velocity_compensation=True)
        c._ros = SimpleNamespace(Time=SimpleNamespace(now=lambda: SimpleNamespace(to_sec=lambda: clock.t)))
        c._PositionTarget = Message
        c._pub = SimpleNamespace(publish=sent.append)
        c._on_tx = lambda: None
        c._planner_ready = lambda *args: True
        c._vision_ground = ('world', 0, 0.)
        c._flight_height_offset = .07
        c._ground_z = 0.
        c._hold = dict(x=0., y=1., z=.75, yaw=0.)
        target = (1., 1., .75)
        request = c._request = Goal('test', target, 0., 0, 0., 1., 25., True, None,
                                    (1., 0., 0.), state='executing')
        c._active = SimpleNamespace(end=.5, sample=lambda t: (target, (.2, 0., 0.), (.1, 0., 0.)),
                                    positions=lambda *args: [target])
        with patch('robot_sdk.owl.native.time.monotonic', side_effect=lambda: clock.t):
            for i in range(1, 51):
                clock.t = i * .1
                s = sample(i)
                # The aircraft is still braking when the polynomial ends.
                x = 1.095 if i in (5, 6) else (1.065 if i < 40 else 1.042)
                s.update(position=[x, 1., .82], velocity=[-.055, 0., -.1])
                s['vision_height'].update(position=[x+.03, 1., .75], z=.75)
                c.tele.snapshot = lambda: s
                c._tick()
                if i < 45:
                    self.assertEqual(request.state, 'executing', request.error)
                if i < 5:
                    self.assertAlmostEqual(sent[-1].velocity.y, .2)
                    self.assertAlmostEqual(sent[-1].acceleration_or_force.y, .1)
                if i in (5, 6):
                    self.assertIsNone(request.terminal_hold)
                    self.assertEqual(sent[-1].velocity.y, 0.)
                if i == 7:
                    self.assertIsNotNone(request.terminal_hold)
                if i in (39, 50):
                    # The 2.3 cm movement back toward the goal reduces the
                    # estimated bias during the following 1.2 second window.
                    self.assertLess(sent[-1].velocity.y, -.035 if i == 39 else -.02)
                    self.assertEqual(sent[-1].position.y, 1.)
            self.assertEqual(request.state, 'arrived')
            def switch(mode, **kwargs):
                self.assertEqual(mode, 'AUTO.LAND')
                clock.t += .05
                c._tick()
                self.assertAlmostEqual(sent[-1].position.z, .82)
                self.assertLess(sent[-1].velocity.y, -.02)
                self.assertLess(sent[-1].velocity.z, -.08)
                s['mode'] = mode
                c._tick()
                self.assertEqual(sent[-1].velocity.y, 0.)
                self.assertEqual(sent[-1].velocity.z, 0.)
                s['armed'] = False
            c._set_mode = switch
            c.land()

    def test_planning_does_not_drop_an_uninterrupted_hold(self):
        ctrl = EgoControl(Telemetry(), flight_height_reference='vision',
                          horizontal_velocity_compensation=True)
        ctrl._horizontal_compensation, ref, last = self.warm()
        ctrl._hold = ref
        ctrl._settled_hold = (ref, 0, 'world')
        ctrl._vision_ground = ('world', 0, 0.)
        ctrl._z_lock = .75
        ctrl._ground_z = 0.
        ctrl._ros = SimpleNamespace(Time=SimpleNamespace(now=lambda: SimpleNamespace(to_sec=lambda: 4.)))
        ctrl._planner_ready = lambda *args: True
        ctrl._PositionTarget = Message
        sent = []
        ctrl._pub = SimpleNamespace(publish=sent.append)
        ctrl._on_tx = lambda: None
        ctrl._request = Goal('next', (1., 1., .75), 0., 0, 4., 6., 25., True, None, (1., 0., 0.))
        s = sample(40)
        s['vision_height']['z'] = .75
        with patch('robot_sdk.owl.native.time.monotonic', return_value=4.):
            ctrl._navigation_tick(s, 4.)
        self.assertIs(ctrl._hold, ref)
        self.assertLess(last[0], 0.)
        self.assertLessEqual(abs(sent[-1].velocity.y - last[0]), .0040001)
        self.assertAlmostEqual(sent[-1].velocity.y, ctrl._horizontal_compensation.status()['bias_xy_mps'][0])

    def test_newer_vision_receipt_and_dual_anchor_latch(self):
        c, ref, _ = self.warm()
        s = dict(sample(40), t=3.94, odom_stamp_s=3.94, odom_age_s=.06)
        self.assertLess(c.update(s, 4., ref, allowed=True)[0], 0.)
        dest = dict(ref, x=1.)
        c.terminal(s, ref, dest, (1., 1.), translated=True)
        for i in range(41, 81):
            s = sample(i)
            s['position'][0] = 1.04
            s['vision_height']['position'] = [1.13 if i == 41 else 1.04, 1., .75]
            self.assertEqual(c.update(s, .1*i, dest, allowed=True), (0., 0.))
        self.assertFalse(c.status()['reference_active'])

    def test_matched_vertical_interval_preserves_acceleration_and_rejects_gaps(self):
        tele = Telemetry(track_observations=True)
        ctrl = NativeControl(tele, flight_height_reference='vision')
        ctrl._vision_ground = ('world', 0, 0.)
        for t in (0., .1, .2, .3, .4):
            tele._odom_history.append(dict(stamp_s=t, velocity=(0., 0., t-.1)))
        mean = tele._window_vz(.04, .34)
        self.assertAlmostEqual(mean, .09)
        self.assertIsNone(tele._window_vz(.1, .41))
        s = sample(4)
        s['velocity'][2] = .3
        s['vision_height'].update(z=.75, vz_mps=.19, window_vz_mps=mean)
        with patch('robot_sdk.owl.native.time.monotonic', side_effect=[0., .05]):
            ctrl._height_velocity_correction(s)
            self.assertLess(ctrl._height_velocity_correction(s), 0.)
        del tele._odom_history[2]
        self.assertIsNone(tele._window_vz(.04, .34))

    def warm(self):
        reference = dict(x=0., y=1., z=.75, yaw=0.)
        c = HoverCompensation(True)
        c.begin(state(0., ground=True, z=0.), reference)
        for i in range(40):
            last = c.update(sample(i), i * .1, reference, allowed=True)
        return c, reference, last

    def test_opt_in_and_support(self):
        c = NativeControl(SimpleNamespace())
        self.assertFalse(c._horizontal_compensation.status()['enabled'])
        with self.assertRaises(ValueError):
            NativeControl(SimpleNamespace(), horizontal_velocity_compensation='yes')
        with self.assertRaises(ValueError):
            NativeControl(SimpleNamespace(), horizontal_velocity_compensation=True)

    def test_reference_mode_and_coordinate_changes_end_the_original_hold(self):
        for change in ['identity', 'mode', 'epoch', 'goal']:
            with self.subTest(change=change):
                c, reference, last = self.warm()
                self.assertLess(last[0], 0.)
                s = sample(40)
                if change == 'mode':
                    s['mode'] = 'AUTO.LAND'
                if change == 'epoch':
                    s['odom_epoch'] += 1
                actual = dict(reference) if change == 'identity' else reference
                out = c.update(s, 4., actual, allowed=change != 'goal')
                self.assertEqual(out, (0., 0.))
                self.assertEqual(c.update(sample(41), 4.1, reference, allowed=True), (0., 0.))

    def test_handover_keeps_last_correction_until_mode_changes(self):
        c, reference, before = self.warm()
        for i in range(40, 44):
            out = c.update(sample(i), i * .1, reference, allowed=True, handing_over=True)
            self.assertEqual(before, out)
        s = sample(44)
        s['mode'] = 'AUTO.LAND'
        self.assertEqual(c.update(s, 4.4, reference, allowed=True, handing_over=True), (0., 0.))

    def test_faults_never_hold_a_stale_correction(self):
        for change in [dict(vision_fresh=False), dict(jump_recent=True),
                       dict(position=[.121, 1., .75]), dict(odom_stamp_s=2.),
                       dict(position=[math.nan, 1., .75])]:
            c, reference, _ = self.warm()
            s = dict(sample(40), **change)
            out = c.update(s, 4., reference, allowed=True, handing_over=True)
            self.assertEqual(out, (0., 0.))

    def test_actual_output_is_bounded_feedforward_with_unchanged_position_and_vertical(self):
        sent = [[], []]
        controls = []
        clock = SimpleNamespace(t=0.)
        for index, enabled in enumerate([False, True]):
            c = NativeControl(SimpleNamespace(), flight_height_reference='vision',
                              horizontal_velocity_compensation=enabled)
            c._ros = SimpleNamespace(Time=SimpleNamespace(now=lambda: clock.t))
            c._PositionTarget = Message
            for key, value in dict(IGNORE_PX=1, IGNORE_PY=2, IGNORE_PZ=4,
                                   IGNORE_AFX=64, IGNORE_AFY=128, IGNORE_AFZ=256).items():
                setattr(c._PositionTarget, key, value)
            c._pub = SimpleNamespace(publish=sent[index].append)
            c._on_tx = lambda: None
            c._hold = dict(x=0., y=1., z=.75, yaw=0.)
            c.height_reference_status = lambda s: s['height_reference']
            c._horizontal_compensation.begin(state(0., ground=True, z=0.), c._hold)
            controls.append(c)
        with patch('robot_sdk.owl.native.time.monotonic', side_effect=lambda: clock.t):
            for i in range(40):
                clock.t = i * .1
                s = sample(i)
                original = copy.deepcopy(s)
                for c in controls:
                    c._publish(c._hold, s=s)
                self.assertEqual(s, original)
        off, on = sent[0][-1], sent[1][-1]
        self.assertEqual(vars(off.position), vars(on.position))
        self.assertEqual(vars(off.acceleration_or_force), vars(on.acceleration_or_force))
        self.assertEqual(off.velocity.z, on.velocity.z)
        self.assertLess(on.velocity.y, 0.)  # world x maps to mavros y
        self.assertGreater(on.velocity.x, 0.)  # world y maps to minus mavros x
        status = controls[1]._horizontal_compensation.status()
        self.assertEqual(status['return_allocated_xy_mps'], [0., 0.])
        self.assertAlmostEqual(on.velocity.y, status['bias_xy_mps'][0])
        self.assertAlmostEqual(on.velocity.x, -status['bias_xy_mps'][1])
        self.assertLessEqual(math.hypot(on.velocity.x, on.velocity.y), .1200001)
        for a, b in zip(sent[1], sent[1][1:]):
            self.assertLessEqual(math.hypot(a.velocity.x - b.velocity.x,
                                           a.velocity.y - b.velocity.y), .0040001)
        for c in controls:
            c._publish(c._hold, velocity=(.2, -.1, 0.), s=sample(40))
        self.assertEqual(vars(sent[0][-1].velocity), vars(sent[1][-1].velocity))
