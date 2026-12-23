"""A real tail-margin stop must permit only an observed escape away from it."""

import math
import unittest

import numpy as np
from robot_sdk.go2.motion import motion_limits, resample_turn_approach
from robot_sdk.go2.navigation import GroundGrid
from robot_sdk.go2.recovery import Recovery, find_recovery, recovery_safe, scan_turn, scan_turn_safe
from robot_sdk.go2.terminal import ObservationPose

POSITION = (7.9759135246276855, 3.1426000595092773)
HEADING = 1.743836444339756
GOAL = (8.046378211269193, 3.9442592921538355)


class MarginRecovery(unittest.TestCase):
    def test_short_reverse_approach_can_defer_only_a_stopped_observation(self):
        state = dict(measured_velocity_world=[0.0, 0.0, 0.0], roll_pitch_deg=[-0.65, 3.22])
        args = dict(
            state=state,
            observation=True,
            phase=('turn_approach', 0),
            remaining=0.074,
            velocity=(-0.092, 0.0, 0.0),
            moved=0.226,
            idle_s=1.2,
        )
        self.assertTrue(resample_turn_approach(**args))
        for changes in (
            dict(observation=False),
            dict(phase=('terminal_position', 0)),
            dict(remaining=0.2),
            dict(moved=0.03),
            dict(idle_s=0.5),
            dict(velocity=(0.22, 0.0, 0.0)),
            dict(state=dict(state, roll_pitch_deg=[0, 12.0])),
            dict(state=dict(state, measured_velocity_world=[-0.04, 0.0, 0.0])),
        ):
            self.assertFalse(resample_turn_approach(**dict(args, **changes)))

    def test_pivot_does_not_brake_in_a_four_degree_gap_between_blind_cells(self):
        g = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        g.free = {(x, y) for x in range(155, 206) for y in range(-20, 31)} - {(185, -2), (183, -3)}
        pos, heading = (8.9906788, 0.2856672), math.radians(100)
        plan = Recovery(
            (0.0, 0.0, -0.52),
            1.0,
            pos,
            heading - 0.52,
            (),
            np.empty(0),
            frozenset(),
            frozenset({(185, -2)}),
            pos,
            heading,
        )
        self.assertTrue(g.swept_clear(pos, pos, math.radians(99)))
        self.assertFalse(plan.clear_for_braking(g, pos, math.radians(99)))
        self.assertTrue(plan.clear_for_braking(g, pos, math.radians(80)))
        g.occupied.add((183, -3))
        self.assertTrue(plan.clear_for_braking(g, pos, math.radians(99)))
        self.assertFalse(recovery_safe(g, plan, pos, math.radians(99), plan.velocity, 0.25))

    def test_only_observed_rotation_can_reveal_an_exit_with_unknown_tail_margin(self):
        g = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        p, h = [9.78257, 5.71694, 0.30744], -1.53975
        g.free = {(x, y) for x in range(155, 236) for y in range(74, 155)}
        g.free.remove((192, 122))
        g.occupied = {(193, 103), (193, 104), (194, 103)}
        before = g.free.copy(), g.occupied.copy()
        self.assertFalse(g.swept_clear(p, [9.79, 5.42], h))
        yaw = scan_turn(g, p, h)
        self.assertIsNotNone(yaw)
        turn = math.remainder(yaw - h, math.tau)
        self.assertTrue(scan_turn_safe(g, p, h, h + turn))
        self.assertEqual(before, (g.free, g.occupied))
        s = dict(position=p, heading=h)
        pose = ObservationPose([*p[:2], yaw], False, s, 0.0)
        pose.scan_turn = True
        v, _ = pose.command(s, g, motion_limits({}), (0, 0, 0), 0.1, 0.1, None)
        self.assertEqual(v[:2], (0.0, 0.0))
        self.assertGreater(turn * v[2], 0)
        g.occupied.add((192, 122))
        self.assertFalse(scan_turn_safe(g, p, h, h + turn))
        v, _ = pose.command(s, g, motion_limits({}), v, 0.1, 0.2, None)
        self.assertEqual(v, (0.0, 0.0, 0.0))
        g.occupied.remove((192, 122))
        g.free.remove(g.cell(p))
        self.assertIsNone(scan_turn(g, p, h))

    def grid(self):
        g = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        g.free = {(x, y) for x in range(140, 181) for y in range(40, 96)}
        g.occupied = {(163, 55)}
        return g

    def test_recorded_tail_margin_allows_a_monotone_forward_escape_without_deleting_evidence(self):
        g = self.grid()
        self.assertEqual(g.footprint_diagnostics(POSITION, HEADING)['occupied_cells'], 1)
        self.assertEqual(g.footprint_diagnostics(POSITION, HEADING, physical=True)['occupied_cells'], 0)
        plan = find_recovery(g, POSITION, HEADING, GOAL, motion_limits({}), budget_s=1)
        self.assertIsNotNone(plan)
        self.assertGreater(plan.velocity[0], 0)
        self.assertTrue(recovery_safe(g, plan, POSITION, HEADING, plan.velocity, plan.duration + 0.25))
        self.assertFalse(recovery_safe(g, plan, POSITION, HEADING, (-0.22, 0, 0), 0.5))
        self.assertEqual(g.occupied, {(163, 55)})

    def test_new_intrusion_cannot_use_the_old_margin_exception(self):
        g = self.grid()
        plan = find_recovery(g, POSITION, HEADING, GOAL, motion_limits({}), budget_s=1)
        g.occupied.add(
            g.cell((POSITION[0] + 0.70 * math.cos(HEADING), POSITION[1] + 0.70 * math.sin(HEADING)))
        )
        self.assertFalse(recovery_safe(g, plan, POSITION, HEADING, plan.velocity, plan.duration + 0.25))

    def test_actual_body_collision_inner_reserve_and_unobserved_body_stay_blocked(self):
        for case in ('body', 'inner_reserve', 'unknown'):
            with self.subTest(case=case):
                g = self.grid()
                position = POSITION
                if case == 'body':
                    g.occupied.add(g.cell(position))
                elif case == 'inner_reserve':
                    position = (
                        POSITION[0] - 0.012 * math.cos(HEADING),
                        POSITION[1] - 0.012 * math.sin(HEADING),
                    )
                else:
                    g.free.remove(g.cell(position))
                self.assertIsNone(find_recovery(g, position, HEADING, GOAL, motion_limits({}), budget_s=1))


if __name__ == '__main__':
    unittest.main()
