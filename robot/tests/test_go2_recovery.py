"""Go2 recovery properties; no hardware or networking."""

import json
import math
import unittest
from pathlib import Path

import numpy as np
from robot_sdk.go2.motion import motion_limits
from robot_sdk.go2.navigation import GroundGrid
from robot_sdk.go2.recovery import BRAKE_RESERVE_S, body_gaps, find_recovery, recovery_safe


class TestRecovery(unittest.TestCase):
    def grid(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        grid.free = {(i, j) for i in range(-50, 51) for j in range(-50, 51)}
        return grid

    def limits(self):
        return motion_limits(
            dict(
                max_speed_m_s=0.5, max_yaw_rate_rad_s=math.pi / 3, min_speed_m_s=0.22, min_yaw_rate_rad_s=0.52
            )
        )

    def test_body_distances_are_exact_and_rotate_with_scene(self):
        grid = self.grid()
        distance = body_gaps(grid, (0.02, 0.005), 0, [(8, 4), (8, 0), (0, 0)])
        np.testing.assert_allclose(distance, [0.05, 0.03, 0], atol=1e-12)
        rotated = body_gaps(grid, (-0.005, 0.02), math.pi / 2, [(-5, 8), (-1, 8), (-1, 0)])
        np.testing.assert_allclose(rotated, distance, atol=1e-12)

    def test_subcell_support_covers_body_at_actual_pose_without_erasing_hits(self):
        for p in ((0.049, 0.001), (0.001, 0.049), (0.049, 0.049)):
            grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
            grid.mark_support(p)
            for yaw in (0.0, 0.5, 1.8, 2.7):
                self.assertFalse(grid.swept_cells(p, p, yaw, 0.01, physical=True) - grid.free)
            grid.occupied.add(grid.cell(p))
            grid.mark_support(p)
            self.assertEqual(grid.footprint_diagnostics(p)['occupied_cells'], 1)

    def test_front_margin_overlap_allows_only_retreat_without_deleting_obstacle(self):
        grid = self.grid()
        grid.occupied = {(8, 0)}
        before = grid.occupied.copy()
        p = (0.02, 0)
        self.assertFalse(grid.swept_clear(p, p, 0))
        plan = find_recovery(grid, p, 0, (3, 0), self.limits())
        self.assertIsNotNone(plan)
        self.assertLess(plan.velocity[0], 0)
        self.assertEqual(plan.velocity[2], 0)
        self.assertEqual(grid.occupied, before)
        self.assertTrue(grid.swept_clear(plan.endpoint, plan.endpoint, plan.end_heading))
        self.assertTrue(recovery_safe(grid, plan, p, 0, plan.velocity, plan.duration + BRAKE_RESERVE_S))
        self.assertFalse(recovery_safe(grid, plan, p, 0, (0.22, 0, 0), 0.4))

    def test_open_left_and_right_are_selected_symmetrically(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                grid = self.grid()
                p = (0, -side * 0.03)
                grid.occupied = {(4, -4 if side < 0 else 3)}
                plan = find_recovery(grid, p, 0, (3, 0), self.limits())
                self.assertIsNotNone(plan)
                self.assertGreaterEqual(plan.velocity[0], 0)
                self.assertLess(side * plan.velocity[2], 0)
                self.assertEqual(grid.occupied, {(4, -4 if side < 0 else 3)})

    def test_new_obstacle_and_unknown_exit_block_recovery(self):
        grid = self.grid()
        grid.occupied = {(8, 0)}
        p = (0.02, 0)
        plan = find_recovery(grid, p, 0, (3, 0), self.limits())
        self.assertIsNotNone(plan)
        grid.occupied.add((-8, 0))
        self.assertFalse(recovery_safe(grid, plan, p, 0, plan.velocity, 0.8))
        grid.occupied = {(8, 0)}
        grid.free = {cell for cell in grid.free if cell[0] >= -10}
        self.assertIsNone(find_recovery(grid, p, 0, (3, 0), self.limits()))

    def test_recovery_rejection_identifies_source_and_clearance_loss(self):
        grid = self.grid()
        grid.occupied = {(8, 0)}
        p = (0.02, 0)
        plan = find_recovery(grid, p, 0, (3, 0), self.limits())
        diagnostic = {}
        grid.occupied.add((-8, 0))
        source = dict(point=[-0.37, 0.0, 0.30], stamp_s=12)
        grid.hit_sources[(-8, 0, 6)] = source
        self.assertFalse(recovery_safe(grid, plan, p, 0, plan.velocity, 0.8, diagnostics=diagnostic))
        self.assertEqual(diagnostic['reason'], 'physical_sweep_occupied')
        self.assertIn(source, diagnostic['cells'][0]['sources'])
        grid.occupied = {(8, 0)}
        diagnostic.clear()
        self.assertFalse(recovery_safe(grid, plan, (0.04, 0), 0, plan.velocity, 0.8, diagnostics=diagnostic))
        self.assertEqual(diagnostic['reason'], 'measured_clearance_decreased')
        self.assertLess(diagnostic['gaps_m'][0], diagnostic['initial_gaps_m'][0])
        json.dumps(diagnostic)

    def test_actual_body_collision_or_region_violation_cannot_be_escaped(self):
        grid = self.grid()
        grid.occupied = {(0, 0)}
        self.assertIsNone(find_recovery(grid, (0, 0), 0, (3, 0), self.limits()))
        grid.occupied = {(8, 0)}
        # Region allows no retreat or turn exit; search cannot leave it.
        region = [0, 0, 0, 0.01, -0.01, 3, 0.01]
        self.assertIsNone(find_recovery(grid, (0.02, 0), 0, (3, 0), self.limits(), region))

    def test_existing_unknown_margin_can_be_left_without_entering_it(self):
        grid = self.grid()
        grid.free.remove((-8, -5))
        plan = find_recovery(grid, (0, 0), 0, (3, 0), self.limits())
        self.assertIsNotNone(plan)
        self.assertGreater(plan.velocity[0], 0)
        self.assertFalse(plan.occupied)
        self.assertEqual(plan.unknown, frozenset({(-8, -5)}))
        grid.occupied.add((-8, -5))
        self.assertFalse(recovery_safe(grid, plan, (0, 0), 0, plan.velocity, 0.5))

    def test_exact_pivot_hull_contains_all_rotated_physical_corners_and_margin(self):
        grid = self.grid()
        p = (0.017, -0.023)
        a, b = 0.73, 1.17
        cells = grid.pivot_cells(p, a, b, 0.02, physical=True)
        for yaw in np.linspace(a, b, 41):
            c, s = math.cos(yaw), math.sin(yaw)
            for x in (-0.35, 0.35):
                for y in (-0.155, 0.155):
                    for theta in np.linspace(0.001, math.tau + 0.001, 33):
                        q = (
                            p[0] + c * x - s * y + 0.02 * math.cos(theta),
                            p[1] + s * x + c * y + 0.02 * math.sin(theta),
                        )
                        self.assertIn(grid.cell(q), cells)

    def test_runtime_noise_allowance_is_bounded_and_cannot_accumulate_in_one_action(self):
        grid = self.grid()
        grid.occupied = {(8, 0)}
        p = (0.02, 0)
        plan = find_recovery(grid, p, 0, (3, 0), self.limits())
        self.assertIsNotNone(plan)
        self.assertTrue(
            recovery_safe(grid, plan, (0.023, 0), 0, plan.velocity, 0.5, clearance_tolerance_m=0.005)
        )
        self.assertFalse(
            recovery_safe(grid, plan, (0.028, 0), 0, plan.velocity, 0.5, clearance_tolerance_m=0.005)
        )

    def test_recorded_corner_selects_left_observation_and_reduces_margin_debt(self):
        record = json.loads((Path(__file__).parent / 'fixtures' / 'go2_margin_corner.json').read_text())
        grid = self.grid()
        lo, hi = record['bounds']
        grid.free = {(i, j) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)}
        grid.free.difference_update(map(tuple, record['unknown']))
        grid.occupied = set(map(tuple, record['occupied']))
        occupied = grid.occupied.copy()
        plan = find_recovery(grid, record['position'], record['heading'], record['goal'], self.limits())
        self.assertIsNotNone(plan)
        self.assertEqual(plan.velocity[0], 0.0)
        self.assertGreater(plan.velocity[2], 0.0)
        self.assertTrue(
            recovery_safe(
                grid,
                plan,
                record['position'],
                record['heading'],
                plan.velocity,
                plan.duration + BRAKE_RESERVE_S,
            )
        )
        end = grid.swept_cells(plan.endpoint, plan.endpoint, plan.end_heading)
        self.assertLess(len((end & grid.occupied) | (end - grid.free)), len(plan.occupied | plan.unknown))
        self.assertEqual(grid.occupied, occupied)

    def test_recovery_is_local_and_follows_rotated_coordinates(self):
        grid = self.grid()
        grid.occupied = {(4, -4)}
        first = find_recovery(grid, (0, 0.03), 0, (3, 0), self.limits())
        grid.occupied = {(3, 4)}
        second = find_recovery(grid, (-0.03, 0), math.pi / 2, (0, 3), self.limits())
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertEqual(first.velocity, second.velocity)
        self.assertLessEqual(abs(first.velocity[0]), 0.22)
        self.assertLessEqual(abs(first.velocity[2]), 0.52)
        self.assertLessEqual(math.dist(first.position, first.endpoint), 0.45)


if __name__ == '__main__':
    unittest.main()
