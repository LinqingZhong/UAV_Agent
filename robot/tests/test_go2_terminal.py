"""Local arrival under recorded geometry, actuator limits and changing observations."""

import json
import math
import unittest
from pathlib import Path

from robot_sdk.go2.motion import Controller, motion_limits
from robot_sdk.go2.navigation import GroundGrid
from robot_sdk.go2.recovery import advance
from robot_sdk.go2.terminal import TerminalPose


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


class TestTerminalPose(unittest.TestCase):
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
