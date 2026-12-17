"""Offline tests of the causal velocity diagnostic. Never changes the control stream."""

import copy
import math
import unittest

from robot_sdk.hover_velocity import HoverVelocity


def state(t, mode='OFFBOARD', *, ground=False, z=0.75, dz=0.0, px=0.0, lio=0.0):
    return dict(
        t=t,
        mode=mode,
        armed=not ground,
        grounded=ground,
        airborne=not ground,
        landed_state=1 if ground else 2,
        backend='ego_planner',
        battery_fraction=0.5,
        planner=dict(ready=True),
        gimbal=dict(feedback_fresh=True, measured_pitch=0.0),
        position=[px, 1.0, z],
        linear_velocity=[0.0, 0.0, dz],
        odom_stamp_s=t,
        vision_height=dict(position=[2.0, lio, z], stamp_s=t, frame='world', epoch=0, vz_mps=0.0),
        height_reference=dict(
            ready=True, source='vision', ground_z_m=0.0, height_m=z, frame='world', epoch=0
        ),
        localization_session='current',
        odom_frame='world',
        odom_epoch=0,
        odom_fresh=True,
        jump_recent=False,
        localisation_ok=True,
        vision_fresh=True,
    )


def frame(i, velocity=(-0.10, -0.06), motion=(0.0, 0.0), delay=0.0):
    t = i * 0.1
    s = state(t)
    s['linear_velocity'] = [*velocity, -0.18]
    s['position'] = [motion[0] * t, motion[1] * t + 1.0, 0.75]
    s['vision_height'].update(
        stamp_s=t - delay, position=[motion[0] * (t - delay) + 2.0, motion[1] * (t - delay), 0.75]
    )
    return s


class VelocityCheck(unittest.TestCase):
    def test_turn_vertical_bias_requires_both_height_tracks_to_hold(self):
        for drift_source in (None, 'odom', 'vision'):
            observer = HoverVelocity()
            for i in range(20):
                sample = frame(i, velocity=(0.116, 0.0), delay=0.07)
                sample['linear_velocity'][2] = -0.16
                sample['odom_age_s'] = 0.01
                if drift_source:
                    source = sample if drift_source == 'odom' else sample['vision_height']
                    source['position'][2] += 0.009 * i
                result = observer.survey_motion(sample, i * 0.1, for_turn=True)
            self.assertEqual(result['status'], 'drifting' if drift_source else 'stable')
            sample['linear_velocity'][2] = -0.19
            self.assertEqual(
                observer.survey_motion(sample, 2.0, for_turn=True)['status'], 'moving_or_invalid'
            )

    def test_survey_bias_needs_two_fresh_stationary_tracks(self):
        for drift, status in ((0.0, 'stable'), (0.09, 'drifting')):
            observer = HoverVelocity()
            for i in range(20):
                sample = frame(i, velocity=(0.14, 0.0), delay=0.08)
                sample['linear_velocity'][2] = -0.10
                sample['odom_age_s'] = 0.01
                sample['vision_height']['position'][0] += i * 0.1 * drift
                result = observer.survey_motion(sample, i * 0.1)
            self.assertEqual(result['status'], status)
            if not drift:
                self.assertAlmostEqual(result['corrected_xy_mps'][0], 0.02)
                self.assertEqual(sample['linear_velocity'][0], 0.14)
            sample['vision_fresh'] = False
            self.assertNotEqual(observer.survey_motion(sample, 2.0)['status'], 'stable')

    def run_frames(self, **kwargs):
        check = HoverVelocity()
        output = []
        for i in range(45):
            s = frame(i, **kwargs)
            before = copy.deepcopy(s)
            output.append(check.observe(s, i * 0.1, 'climb' if i < 20 else 'hold'))
            self.assertEqual(before, s)
        return check, output

    def test_bias_is_vector_bounded_and_slewed(self):
        _, rows = self.run_frames(delay=0.07)
        for old, new in zip(rows, rows[1:]):
            self.assertLessEqual(math.hypot(*new['bias_xy_mps']), 0.04000001)
            self.assertLessEqual(math.dist(old['bias_xy_mps'], new['bias_xy_mps']), 0.00400001)
        self.assertEqual(rows[-1]['status'], 'observed')
        self.assertAlmostEqual(math.hypot(*rows[-1]['bias_xy_mps']), 0.04)
        self.assertGreater(rows[-1]['estimate_xy_mps'][0], -0.1)
        self.assertGreater(rows[-1]['estimate_xy_mps'][1], -0.06)

    def test_real_motion_and_delay_alone_are_preserved(self):
        _, rows = self.run_frames(velocity=(0.15, -0.18), motion=(0.15, -0.18), delay=0.09)
        self.assertEqual(rows[-1]['estimate_xy_mps'], (0.15, -0.18))
        self.assertTrue(all(x['bias_xy_mps'] == (0.0, 0.0) for x in rows))

    def test_disagreeing_positions_do_not_support_a_bias(self):
        check = HoverVelocity()
        for i in range(36):
            s = frame(i, velocity=(0.0, 0.0), motion=(0.05, 0.0))
            s['vision_height']['position'][0] = 2.0 - i * 0.005
            row = check.observe(s, i * 0.1, 'hold')
        self.assertEqual(row['estimate_xy_mps'], (0.0, 0.0))

    def test_stale_jump_change_and_nonfinite_clear_history(self):
        for change in [
            dict(odom_epoch=7),
            dict(vision_fresh=False),
            dict(jump_recent=True),
            dict(localization_session='other'),
            dict(odom_stamp_s=4.1),
            dict(vision_height=None),
            dict(position=[0.9, 1.0, 0.75]),
            dict(linear_velocity=[math.nan, 0.0, 0.2]),
            dict(mode='AUTO.LAND'),
        ]:
            with self.subTest(change=change):
                check, _ = self.run_frames()
                x = check.observe(dict(frame(45), **change), 4.5, 'hold')
                self.assertEqual(x['bias_xy_mps'], (0.0, 0.0))
                self.assertIsNone(x['estimate_xy_mps'])
                self.assertEqual(check.observe(frame(46), 4.6, 'hold')['status'], 'warming')

    def test_frozen_timestamps_and_gap_reset(self):
        check, rows = self.run_frames()
        for i in [45, 46]:
            self.assertEqual(check.observe(frame(44), 0.1 * i, 'hold'), rows[-1])
        self.assertEqual(check.observe(frame(44), 4.7, 'hold')['status'], 'frozen')
        check, _ = self.run_frames()
        self.assertEqual(check.observe(frame(50), 5.0, 'hold')['status'], 'clock_gap')

    def test_reset_across_land_and_ground(self):
        for phase in ['landing', 'final', 'inactive']:
            check, _ = self.run_frames()
            self.assertEqual(check.observe(frame(45), 4.5, phase)['status'], 'inactive')
        check = HoverVelocity()
        for i in range(38):
            s = state(i * 0.1, ground=True, z=0.0)
            row = check.observe(s, i * 0.1, 'ground')
        self.assertEqual(row['status'], 'observed')
        row = check.observe(frame(38), 3.8, 'climb')
        self.assertIsNone(row['estimate_xy_mps'])
