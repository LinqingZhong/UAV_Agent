"""Pose-aware stop diagnostics must match the actual navigation footprint."""

import math
import unittest

from robot_sdk.go2.motion import motion_limits
from robot_sdk.go2.navigation import GroundGrid, NoObservedCorridor
from robot_sdk.go2.terminal import ObservationPose


def grid():
    result = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
    result.free = {(i, j) for i in range(-50, 61) for j in range(-50, 51)}
    result.generation = 4
    result.stamp = 1.0
    return result


class SupportFootprint(unittest.TestCase):
    def test_recorded_right_flank_is_outside_current_body_without_deleting_any_hit(self):
        g = grid()
        g.occupied = {(30, -6), (28, -7), (29, -7), (24, -7), (26, -7), (27, -7)}
        position = (1.3359370231628418, 0.08221662044525146)
        heading = 0.24191699035082756
        before = g.occupied.copy()
        self.assertEqual(g.footprint_diagnostics(position)['occupied_cells'], 6)
        self.assertEqual(g.footprint_diagnostics(position, heading), dict(unknown_cells=0, occupied_cells=0))
        self.assertTrue(g.swept_clear(position, position, heading))
        self.assertEqual(g.occupied, before)

    def test_both_flanks_and_rotated_poses_preserve_collision_and_unknown_checks(self):
        for yaw in (0, math.pi / 2, math.pi, -math.pi / 2):
            for side in (-1, 1):
                with self.subTest(yaw=yaw, side=side):
                    g = grid()
                    p = (0.015, 0.015)
                    offset = (-math.sin(yaw) * side * 0.35, math.cos(yaw) * side * 0.35)
                    outside = g.cell((p[0] + offset[0], p[1] + offset[1]))
                    g.occupied.add(outside)
                    self.assertGreater(g.footprint_diagnostics(p)['occupied_cells'], 0)
                    self.assertEqual(g.footprint_diagnostics(p, yaw)['occupied_cells'], 0)
                    self.assertIn(outside, g.occupied)
                    centre = g.cell(p)
                    g.occupied.add(centre)
                    self.assertGreater(g.footprint_diagnostics(p, yaw)['occupied_cells'], 0)
                    self.assertFalse(g.swept_clear(p, p, yaw))
                    g.occupied.remove(centre)
                    g.free.remove(centre)
                    self.assertGreater(g.footprint_diagnostics(p, yaw)['unknown_cells'], 0)
                    self.assertFalse(g.swept_clear(p, p, yaw))

    def test_observation_recheck_uses_target_heading_and_preserves_real_obstacles(self):
        limits = motion_limits(dict(max_speed_m_s=1.0, min_speed_m_s=0.4))
        state = dict(position=[0, 0, 0.30], heading=0.0, measured_velocity_world=[0, 0, 0])
        for lateral in (0.35, 0.10):
            with self.subTest(lateral=lateral):
                g = grid()
                g.occupied.add(g.cell((0.3, lateral)))
                final = ObservationPose((0.3, 0, 0), False, state, 0)
                final.blocked_at = 0
                final.blocked_generation = 1
                if lateral == 0.10:
                    with self.assertRaises(NoObservedCorridor):
                        final.command(state, g, limits, (0, 0, 0), 0.05, 0.8, None)
                else:
                    velocity, phase = final.command(state, g, limits, (0, 0, 0), 0.05, 0.8, None)
                    self.assertGreater(velocity[0], 0)
                    self.assertEqual(phase, 'terminal_position')
                    self.assertTrue(g.occupied)


if __name__ == '__main__':
    unittest.main()
