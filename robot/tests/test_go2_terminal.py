"""Local arrival under recorded geometry, actuator limits and changing observations."""

import json
import math
import unittest
from pathlib import Path

from robot_sdk.go2.entry_arc import EntryArc
from robot_sdk.go2.motion import Controller, motion_limits, target
from robot_sdk.go2.navigation import GroundGrid, NoObservedCorridor
from robot_sdk.go2.recovery import advance
from robot_sdk.go2.terminal import ObservationPose, ObservationShifted, TerminalPose


def state(x=0.0, y=0.0, yaw=0.0):
    return dict(position=[x, y, 0.30], heading=yaw, measured_velocity_world=[0.0, 0.0, 0.0])


def grid():
    result = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
    result.free = {(i, j) for i in range(-40, 41) for j in range(-40, 41)}
    result.generation = 1
    result.stamp = 1.0
    return result


LIMITS = motion_limits(
    dict(max_speed_m_s=0.5, min_speed_m_s=0.22, max_yaw_rate_rad_s=math.pi / 3, min_yaw_rate_rad_s=0.52)
)


class TestEntryArc(unittest.TestCase):
    def test_yaw_follows_underperforming_forward_drive_on_both_flanks(self):
        for side in (1, -1):
            g, s = grid(), state()
            arc = EntryArc(s['position'], 0, 50 * side)
            prev = (0, 0, 0)
            for i in range(150):
                g.generation += 1
                cmd, _ = arc.command(s, g, LIMITS, prev, 0.05, i * 0.05, None)
                actual = (cmd[0] * (0.25 if i < 13 else 0.58), 0, cmd[2] * 0.86)
                p, yaw = advance(s['position'], s['heading'], actual, 0.05)
                s = state(*p, yaw)
                s['measured_velocity_world'] = actual
                prev = cmd
                if arc.done:
                    break
            self.assertTrue(arc.done)
            self.assertLess(math.dist(p, arc.endpoint), 0.09)
            self.assertLess(abs(yaw - arc.end_heading), 0.20)

    def test_both_flanks_stop_and_require_new_scans_before_completion(self):
        for degrees in EntryArc.ANGLES:
            with self.subTest(degrees=degrees):
                g, s = grid(), state(0, 0, 3.02)
                arc = EntryArc(s['position'], s['heading'], degrees)
                self.assertTrue(arc.clear(g, None))
                self.assertFalse(arc.clear(g, (0, 0, 0, -0.2, -1, 1, 1)))
                v = (0, 0, 0)
                dt = 0.05 if degrees > 0 else 0.10
                for i in range(100):
                    v, phase = arc.command(s, g, LIMITS, v, dt, i * dt, None)
                    self.assertGreaterEqual(v[0], 0)
                    self.assertEqual(v[1], 0)
                    pt, yaw = advance(s['position'], s['heading'], v, dt)
                    s = state(*pt, math.remainder(yaw, math.tau))
                    s['measured_velocity_world'] = v
                    if phase == 'entry_arc_braking':
                        break
                self.assertEqual(v, (0, 0, 0))
                self.assertLess(math.dist(pt, arc.endpoint), 0.04)
                for delta in (0.1, 0.8):
                    self.assertEqual(arc.command(s, g, LIMITS, v, dt, i * dt + delta, None)[0], v)
                    self.assertFalse(arc.done)
                    g.generation += 1
                self.assertEqual(arc.command(s, g, LIMITS, v, dt, i * dt + 0.9, None)[0], v)
                self.assertTrue(arc.done)

    def test_stall_and_drift_abort_even_on_an_open_map(self):
        for now, other, reason in (
            (3.6, state(), 'progress'),
            (0.1, state(0, 0.10), 'deviation'),
            (0.1, state(yaw=0.28), 'deviation'),
        ):
            g, s = grid(), state()
            arc = EntryArc(s['position'], s['heading'], 50)
            v, _ = arc.command(s, g, LIMITS, (0, 0, 0), 0.05, 0, None)
            with self.assertRaisesRegex(ValueError, reason):
                arc.command(other, g, LIMITS, v, 0.05, now, None)


class TestTerminalPose(unittest.TestCase):
    def test_navigation_settles_after_heading_rebound_within_fifteen_degrees(self):
        for rebound in (2.73, 14.9, -14.9):
            with self.subTest(rebound=rebound):
                s, g = state(yaw=0.04), grid()
                final = TerminalPose((0, 0, 0), False, s, 0.0)
                zero = (0, 0, 0)
                final.command(s, g, LIMITS, zero, 0.05, 0, None)
                s['heading'] = math.radians(rebound)
                velocity, phase = final.command(s, g, LIMITS, zero, 0.05, 0.6, None)
                self.assertEqual((velocity, phase), (zero, 'terminal_settle_heading'))
                self.assertTrue(final.done)
                self.assertAlmostEqual(final.record(0.6)['heading_tolerance_rad'], math.radians(15))

    def test_heading_rebound_beyond_fifteen_degrees_still_requires_alignment(self):
        s, g = state(yaw=0.04), grid()
        final = TerminalPose((0, 0, 0), False, s, 0.0)
        final.command(s, g, LIMITS, (0, 0, 0), 0.05, 0, None)
        s['heading'] = math.radians(15.1)
        _, phase = final.command(s, g, LIMITS, (0, 0, 0), 0.05, 0.6, None)
        self.assertEqual(phase, 'terminal_heading')
        self.assertFalse(final.done)

    def test_observation_rechecks_occupied_destination_before_restarting(self):
        s, g = state(), grid()
        view = ObservationPose((0.29, 0, 0), False, s, 0)
        g.occupied.add((10, 0))
        zero, phase = view.command(s, g, LIMITS, (0.22, 0, 0), 0.05, 0.1, None)
        self.assertEqual((zero, phase), ((0, 0, 0), 'terminal_blocked'))
        g.generation += 1
        self.assertEqual(view.command(s, g, LIMITS, zero, 0.05, 0.6, None)[0], zero)
        g.generation += 1
        with self.assertRaisesRegex(NoObservedCorridor, 'footprint occupied'):
            view.command(s, g, LIMITS, zero, 0.05, 0.7, None)

    def test_recorded_final_push_is_deferred_only_for_an_aligned_onboard_survey(self):
        for onboard, yaw, offset in [
            (True, 0.054, 0.067),
            (True, 0.054, 0.12),
            (False, 0.054, 0.067),
            (True, 0.77, 0.067),
        ]:
            with self.subTest(onboard=onboard, yaw=yaw, offset=offset):
                s, g = state(), grid()
                view = ObservationPose((0.34, 0, yaw), False, s, 0.0)
                view.onboard_view = onboard
                s['position'][0] = 0.12
                s['measured_velocity_world'][0] = 0.09
                cmd, phase = view.command(s, g, LIMITS, (0.22, 0, 0), 0.05, 0.9, None)
                if not onboard:
                    self.assertGreater(cmd[0], 0.0)
                    continue
                self.assertEqual(cmd, (0.0, 0.0, 0.0))
                self.assertEqual(phase, 'terminal_settle_position')
                s['position'][0] -= offset
                s['measured_velocity_world'][0] = 0.0
                self.assertEqual(view.command(s, g, LIMITS, cmd, 0.05, 1.0, None)[0], cmd)
                with self.assertRaises(ValueError) as error:
                    view.command(s, g, LIMITS, cmd, 0.05, 1.6, None)
                self.assertIs(type(error.exception), ObservationShifted if offset < 0.08 else ValueError)
                self.assertFalse(view.done)
                self.assertFalse(view.corrections)

    def test_slow_approach_outside_24cm_brakes_before_forward_progress_ceases(self):
        # Relative positions from the second approach in the room recording.
        s, g = state(0.044, -0.346, math.radians(94)), grid()
        view = ObservationPose((0.0, 0.0, 1.695), False, s, 0.0)
        view.onboard_view = True
        s['position'][:2] = [0.025, -0.256]
        s['heading'] = math.radians(96.8)
        s['measured_velocity_world'] = [0.0, 0.041, 0.0]
        cmd, phase = view.command(s, g, LIMITS, (0.22, 0, 0), 0.05, 0.9, None)
        self.assertEqual((cmd, phase), ((0.0, 0.0, 0.0), 'terminal_settle_position'))
        s['position'][:2] = [0.030, -0.320]
        s['measured_velocity_world'] = [0.0, 0.0, 0.0]
        view.command(s, g, LIMITS, cmd, 0.05, 1.0, None)
        with self.assertRaisesRegex(ObservationShifted, 'replan from measured stop'):
            view.command(s, g, LIMITS, cmd, 0.05, 1.6, None)
        self.assertFalse(view.done)

    def test_slow_approach_requires_progress_and_positive_closing_speed(self):
        for x, vx in ((0.04, 0.06), (0.09, 0.005), (0.09, -0.05), (0.09, 0.20)):
            with self.subTest(x=x, vx=vx):
                s, g = state(), grid()
                view = ObservationPose((0.35, 0, 0), False, s, 0.0)
                view.onboard_view = True
                s['position'][0] = x
                s['measured_velocity_world'][0] = vx
                cmd, phase = view.command(s, g, LIMITS, (0.22, 0, 0), 0.05, 0.9, None)
                self.assertEqual(phase, 'terminal_position')
                self.assertGreater(cmd[0], 0.0)
                self.assertIsNone(view.early_stop)

    def test_matching_scan_yaw_does_not_imply_an_aligned_approach(self):
        s, g = state(yaw=0.3), grid()
        view = ObservationPose((0.34, 0, 0.3), False, s, 0.0)
        view.onboard_view = True
        s['position'][0] = 0.12
        s['measured_velocity_world'][0] = 0.06
        cmd, phase = view.command(s, g, LIMITS, (0.22, 0, 0), 0.05, 0.9, None)
        self.assertEqual(phase, 'terminal_position')
        self.assertGreater(cmd[0], 0)
        self.assertIsNone(view.early_stop)

    def test_normal_progress_no_progress_and_reverse_slip_do_not_get_the_early_stop_exception(self):
        for vx in (0.22, 0.0, -0.05):
            s, g = state(), grid()
            view = ObservationPose((0.34, 0, 0), False, s, 0.0)
            view.onboard_view = True
            s['position'][0] = 0.12
            s['measured_velocity_world'][0] = vx
            cmd, _ = view.command(s, g, LIMITS, (0.22, 0, 0), 0.05, 0.9, None)
            self.assertGreater(cmd[0], 0.0)
            self.assertIsNone(view.early_stop)

    def test_observation_heading_rebound_does_not_restart_the_turn(self):
        s, g = state(0, 0, 0.409), grid()
        view = ObservationPose((0.127, 0, math.pi / 6), False, s, 0.0)
        v = (0, 0, 0.52)
        for i, yaw in enumerate((0.409, 0.402, 0.400, 0.403, 0.409, 0.401, 0.398)):
            s['heading'] = yaw
            v, phase = view.command(s, g, LIMITS, v, 0.1, 0.1 * i, None)
            self.assertEqual(phase, 'terminal_settle_heading')
            self.assertEqual(v, (0, 0, 0))
        self.assertTrue(view.done)

    def test_observation_leaves_margin_before_pivot_and_preserves_alignment_guard(self):
        s, g = state(), grid()
        view = ObservationPose((0.35, 0, 0.64), False, s, 0.0)
        s['position'][0] = 0.19
        v, phase = view.command(s, g, LIMITS, (0.22, 0, 0), 0.05, 0.1, None)
        self.assertEqual(phase, 'terminal_position')
        s['position'][0] = 0.25
        zero, phase = view.command(s, g, LIMITS, v, 0.05, 0.2, None)
        self.assertEqual(phase, 'terminal_settle_position')
        s['position'][0] = 0.19
        with self.assertRaises(ObservationShifted):
            view.command(s, g, LIMITS, zero, 0.05, 0.8, None)
        view = ObservationPose((0.10, 0, 0.64), False, state(), 0.0)
        with self.assertRaisesRegex(ValueError, 'translated too far'):
            view.command(state(-0.101), g, LIMITS, zero, 0.05, 0.1, None)

    def test_mapping_defers_small_stopped_rebound_but_rejects_large_slip(self):
        for offset, reason in ((0.1965, ObservationShifted), (0.28, ValueError)):
            s, g = state(), grid()
            view = ObservationPose((0.35, 0, 0), False, s, 0.0)
            s['position'][0] = 0.22
            s['measured_velocity_world'][0] = 0.12
            zero, phase = view.command(s, g, LIMITS, (0.22, 0, 0), 0.05, 0.1, None)
            self.assertEqual(phase, 'terminal_settle_position')
            s['position'][0] = 0.35 - offset
            s['measured_velocity_world'][0] = 0.0
            view.command(s, g, LIMITS, zero, 0.05, 0.2, None)
            with self.assertRaises(ValueError) as exc:
                view.command(s, g, LIMITS, zero, 0.05, 0.8, None)
            self.assertIs(type(exc.exception), reason)
            self.assertFalse(view.done)
            self.assertEqual(view.corrections, 0)

    def test_observation_settles_at_measured_pose_without_changing_navigation(self):
        s, g = state(1.917, 2.05, 0.643), grid()
        g.free = {(x, y) for x in range(60) for y in range(60)}
        goal = (2.05, 2.15, math.pi / 6)
        view = ObservationPose(goal, False, s, 0.0)
        exact = TerminalPose(goal, False, s, 0.0)
        previous = (0.22, 0.0, 0.0)
        self.assertNotEqual(exact.command(s, g, LIMITS, previous, 0.05, 0.1, None)[0][0], 0)
        s['measured_velocity_world'][0] = 0.09
        for now in (0.1, 0.7, 0.8, 1.2, 1.4):
            if now >= 0.8:
                s['measured_velocity_world'][0] = 0.0
            v, _ = view.command(s, g, LIMITS, previous, 0.05, now, None)
            self.assertEqual(v, (0.0, 0.0, 0.0))
            self.assertEqual(view.done, now == 1.4)
        self.assertFalse(exact.done)

    def test_observation_requires_explicit_rolling_pose(self):
        for flags in ({}, {'yaw': 0}, {'rolling': True}, {'rolling': True, 'yaw': 0, 'observation': 1}):
            with self.assertRaises(ValueError):
                target(state(), 'goto', dict({'x': 1, 'y': 0, 'observation': True}, **flags))

    def test_close_approach_checks_the_reduced_sweep_and_keeps_real_obstacles(self):
        s, g = state(), grid()
        final = TerminalPose((0.073, 0.0, 0.0), True, s, 0.0)
        g.occupied.add((10, 0))
        previous = (0.22, 0.0, 0.0)
        self.assertFalse(g.arc_clear(s['position'], 0.0, previous, 0.8))
        v, _ = final.command(s, g, LIMITS, previous, 0.05, 0.1, None)
        self.assertAlmostEqual(v[0] * 0.8, 0.073)
        self.assertTrue(g.arc_clear(s['position'], 0.0, v, 0.8))
        g.occupied.add((9, 0))
        v, phase = final.command(s, g, LIMITS, v, 0.05, 0.15, None)
        self.assertEqual((v, phase), ((0.0, 0.0, 0.0), 'terminal_blocked'))

    def test_car_like_local_control_converges_without_a_turn_pocket(self):
        for distance, yaw, position_only in (
            (0.0, 1.64, False),
            (0.18, 1.4, False),
            (0.32, -2.0, False),
            (0.18, 0.0, False),
            (0.32, 2.0, True),
        ):
            with self.subTest(distance=distance, yaw=yaw, position_only=position_only):
                s, g = state(distance, 0, yaw), grid()
                final = TerminalPose((0.0, 0.0, -0.84), position_only, s, 0.0)
                previous = (0.0, 0.0, 0.0)
                for tick in range(1, 402):
                    now = tick * 0.05
                    g.generation += 1
                    v, _ = final.command(s, g, LIMITS, previous, 0.05, now, None)
                    self.assertEqual(v[1], 0.0)
                    # Real Go2's small commands can lie below actuator deadbands.
                    actual = (v[0] if abs(v[0]) >= 0.219 else 0.0, 0.0, v[2] if abs(v[2]) >= 0.519 else 0.0)
                    p, a = advance(s['position'], s['heading'], actual, 0.05)
                    s.update(
                        position=[*p, 0.30],
                        heading=math.remainder(a, math.tau),
                        measured_velocity_world=[actual[0] * math.cos(a), actual[0] * math.sin(a), actual[2]],
                    )
                    previous = v
                    if final.done:
                        break
                self.assertTrue(final.done, final.record(now))
                self.assertLessEqual(math.dist(s['position'][:2], (0, 0)), 0.065)
                if not position_only:
                    self.assertLessEqual(abs(math.remainder(s['heading'] + 0.84, math.tau)), 0.045)
                self.assertLessEqual(final.travelled_m, 1.0)

    def test_heading_alignment_stays_in_place_until_rebound_is_settled(self):
        s, g = state(0.015, 0, 1.64), grid()
        final = TerminalPose((0.0, 0.0, 0.0), False, s, 0.0)
        previous = (0.0, 0.0, 0.0)
        for tick in range(1, 8):
            s['position'] = [0.07, 0.0, 0.30]
            v, name = final.command(s, g, LIMITS, previous, 0.05, tick * 0.05, None)
            self.assertEqual(v[:2], (0.0, 0.0))
            self.assertEqual(name, 'terminal_heading')
            previous = v
        s['heading'] = 0.0
        for now in (0.4, 0.6, 0.8):
            v, _ = final.command(s, g, LIMITS, previous, 0.05, now, None)
            self.assertEqual(v, (0.0, 0.0, 0.0))
        self.assertEqual(final.corrections, 0)
        final.command(s, g, LIMITS, (0.0, 0.0, 0.0), 0.05, 1.0, None)
        self.assertEqual(final.corrections, 1)
        self.assertEqual(final.stage, 'position')
        self.assertFalse(final.done)

    def test_recorded_return_cannot_restart_a_blocked_pivot_with_small_ramp_commands(self):
        s = state(0.00558, 0.03244, -2.15153)
        g = grid()
        g.occupied = {(7, -5), (7, -4), (8, -4)}
        final = TerminalPose((-0.03116, -0.01831, 0.56927), False, s, 0.0)
        zero = (0.0, 0.0, 0.0)
        self.assertTrue(g.arc_clear(s['position'], s['heading'], (0.0, 0.0, 0.3), 0.8))
        for tick in range(8):
            g.generation += 3
            cmd, phase = final.command(s, g, LIMITS, zero, 0.05, tick * 0.5, None)
            self.assertEqual((cmd, phase), (zero, 'terminal_blocked'))
            self.assertEqual(final.rejection['check'], 'heading_sweep')
            self.assertGreater(final.rejection['occupied_cells'], 0)
            self.assertEqual(final.rejection['physical_occupied_cells'], 0)
            self.assertEqual(final.rejection['unknown_cells'], 0)
        with self.assertRaisesRegex(NoObservedCorridor, 'occupied turn space'):
            final.command(s, g, LIMITS, zero, 0.05, 4.1, None)
        self.assertFalse(final.done)

    def test_observation_wait_does_not_use_up_heading_progress_timeout(self):
        s, g = state(yaw=1.0), grid()
        final = TerminalPose((0.0, 0.0, 0.0), False, s, 0.0)
        cmd, _ = final.command(s, g, LIMITS, (0.0, 0.0, 0.0), 0.05, 0.0, None)
        g.occupied.add((0, 0))
        zero, _ = final.command(s, g, LIMITS, cmd, 0.05, 0.1, None)
        self.assertEqual(zero, (0.0, 0.0, 0.0))
        g.occupied.clear()
        g.generation += 2
        cmd, _ = final.command(s, g, LIMITS, zero, 0.05, 3.9, None)
        self.assertLess(cmd[2], 0)
        self.assertIsNone(final.rejection)
        with self.assertRaisesRegex(ValueError, 'not making progress'):
            final.command(s, g, LIMITS, cmd, 0.05, 7.6, None)

    def test_blocked_short_turn_waits_for_fresh_scans_and_never_translates(self):
        for occupied in (True, False):
            s, g = state(yaw=1.0), grid()
            final = TerminalPose((0.0, 0.0, 0.0), False, s, 0.0)
            cells = g.pivot_cells((0, 0), 1.0, 0.2) - g.swept_cells((0, 0), (0, 0), 1.0)
            cell = next(iter(cells))
            if occupied:
                g.occupied.add(cell)
            else:
                g.free.remove(cell)
            v, name = final.command(s, g, LIMITS, (0.0, 0.0, -1.0), 0.05, 0.1, None)
            self.assertEqual((v, name), ((0.0, 0.0, 0.0), 'terminal_blocked'))
            self.assertIsNotNone(final.rejection)
            g.occupied.discard(cell)
            g.free.add(cell)
            v, _ = final.command(s, g, LIMITS, (0.0, 0.0, 0.0), 0.05, 0.8, None)
            self.assertEqual(v, (0.0, 0.0, 0.0))  # No new scans, despite elapsed time.
            g.generation += 2
            v, name = final.command(s, g, LIMITS, (0.0, 0.0, 0.0), 0.05, 0.9, None)
            self.assertEqual(v[:2], (0.0, 0.0))
            self.assertLess(v[2], 0.0)
            self.assertEqual(name, 'terminal_heading')

    def test_persistent_local_obstacle_fails_without_searching_for_a_pocket(self):
        s, g = state(yaw=1.0), grid()
        g.occupied.add(g.cell((0, 0)))
        final = TerminalPose((0, 0, 0), False, s, 0.0)
        self.assertEqual(final.command(s, g, LIMITS, (0, 0, 0), 0.05, 0.1, None)[0], (0, 0, 0))
        g.generation += 10
        with self.assertRaisesRegex(ValueError, 'terminal local sweep'):
            final.command(s, g, LIMITS, (0, 0, 0), 0.05, 4.2, None)

    def test_rebound_cycles_and_local_distance_are_bounded_without_relaxing_tolerance(self):
        s, g = state(), grid()
        final = TerminalPose((0, 0, 0), False, s, 0.0)
        for attempt in range(4):
            now = attempt * 2.0 + 0.1
            s['position'] = [0, 0, 0.30]
            final.command(s, g, LIMITS, (0, 0, 0), 0.05, now, None)
            s['position'] = [0.08, 0, 0.30]
            if attempt == 3:
                with self.assertRaisesRegex(ValueError, 'three corrections'):
                    final.command(s, g, LIMITS, (0, 0, 0), 0.05, now + 0.6, None)
            else:
                final.command(s, g, LIMITS, (0, 0, 0), 0.05, now + 0.6, None)
                self.assertFalse(final.done)
                self.assertEqual(final.corrections, attempt + 1)
        s = state()
        final = TerminalPose((0, 0, 0), False, s, 0.0)
        with self.assertRaisesRegex(ValueError, 'distance bound'):
            final.command(state(0.46), g, LIMITS, (0, 0, 0), 0.05, 0.1, None)

    def test_recorded_home_geometry_never_enters_global_recovery_or_turn_search(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/go2_terminal_home.json').read_text())
        g = grid()
        g.free = set(map(tuple, fixture['free']))
        g.occupied = set(map(tuple, fixture['occupied']))
        s = fixture['state']
        c = Controller.__new__(Controller)
        c.grid, c.drive_model = g, 'differential'
        task = dict(goal=fixture['goal'], op='goto', rolling=True, position_only=False, region=None)

        def forbidden(*args, **kwargs):
            raise AssertionError('global turn search reached during local arrival')

        g.turn_entry = g.turn_toward_corridor = g.rolling_route = forbidden
        self.assertIsNone(c._buffer_recovery(s, task))
        self.assertEqual(c._initial_route(s, task), ([task['goal'][:2]], None, None, False, None))
        final = task['terminal']
        now = final.started_at
        for tick in range(1, 20):
            v, _ = final.command(s, g, LIMITS, (0, 0, 0), 0.05, now + tick * 0.05, None)
            self.assertEqual(v[:2], (0.0, 0.0))
            self.assertFalse(final.done)
        self.assertIs(c._terminal(state(0.36), task), final)
        self.assertEqual(task['goal'], fixture['goal'])
