"""Offline checks for the open Go2 search mission."""

import math
import unittest

from uav_agent.mission import MissionFrame
from uav_agent.unitree.open_search import (
    OpenSearchMap,
    endpoint_clearance,
    envelope,
    return_segments,
    search_mission,
    track_bounds,
)


class ArrivalBudgetTest(unittest.IsolatedAsyncioTestCase):
    async def test_failed_turn_does_not_refund_successful_translation(self):
        from types import SimpleNamespace as NS
        from unittest.mock import AsyncMock

        from uav_agent.exploration import CandidateView
        from uav_agent.mission import Waypoint
        from uav_agent.robot import SkillError
        from uav_agent.unitree.static_tree import StaticTreeAgent

        agent = object.__new__(StaticTreeAgent)
        search = agent.exploration = OpenSearchMap(search_mission('find tree'))
        search.coverage.moves = search.coverage.move_limit - 1
        agent.skills = NS(
            waypoints_dispatched=1,
            frame=MissionFrame((0.0, 0.0, 0.3), 0.0, 0),
            get_state=AsyncMock(
                return_value=dict(position=(0.5, -0.5, 0.3), heading=0.0, observation_turn=True)
            ),
        )

        async def current(task, plan):
            return await task

        agent._current = current
        agent._navigate_waypoint = AsyncMock()
        agent._preview_photo = AsyncMock(return_value=None)
        agent._scan_turn = AsyncMock(side_effect=SkillError('turn position drift'))
        agent.record = lambda *args, **kwargs: None
        view = CandidateView(Waypoint('side_1_-1', (0.5, -0.5, 0.0), 117.0), 0.67, None, (1, -1))
        with self.assertRaisesRegex(SkillError, 'turn position drift'):
            await agent._navigate_view(NS(revision=1), view, NS(skill='find'), object())
        self.assertEqual(search.coverage.moves, search.coverage.move_limit)
        self.assertFalse(search.retry_after)
        search.mark_observed((0.5, -0.5, 0.0), 0.0)
        views = search.candidates(
            agent.skills.frame,
            dict(position=(0.5, -0.5, 0.3), heading=0.0, backend='unitree', observation_turn=True),
            dict(status='ready', frame_id='odom', voxel_m=0.15, occupied=[]),
        )
        self.assertFalse(any(v.orientation is None for v in views))


class OpenSearchTest(unittest.TestCase):
    def _options(self, search, xy, heading=0.0, obstacles=()):
        trace = {}
        frame = MissionFrame((0.0, 0.0, 0.3), 0.0, 0)
        state = dict(position=(*xy, 0.3), heading=heading, backend='unitree', observation_turn=True)
        scan = dict(status='ready', frame_id='odom', voxel_m=0.15, occupied=list(obstacles))
        views = search.candidates(frame, state, scan, trace=trace)
        return views, trace['branch']

    def test_forward_start_and_gap_after_one_move(self):
        search = OpenSearchMap(search_mission('find the tree'))
        search.mark_observed((0.0, 0.0, 0.0), 0.0)
        views, branch = self._options(search, (0.0, 0.0))
        self.assertEqual(branch, 'go2_coverage')
        self.assertTrue(views)
        for v in views:
            x, y, _ = v.waypoint.offset
            self.assertLessEqual(abs(math.degrees(math.atan2(y, x))), 60)
            self.assertLessEqual(abs(v.waypoint.yaw_deg), 60)
            self.assertTrue(0 < v.distance_m <= 1.97)
        search.reached(views[0])
        pos = views[0].waypoint.offset
        search.mark_observed(pos, 0.0)
        looks, branch = self._options(search, pos[:2])
        self.assertEqual(branch, 'go2_gap_scan')
        self.assertEqual(abs(looks[0].waypoint.yaw_deg), 60.0)
        self.assertEqual(looks[0].distance_m, 0.0)

    def test_at_move_limit_only_a_gap_scan_remains(self):
        search = OpenSearchMap(search_mission('find the tree'))
        for x in (0.0, 1.5, 3.0):
            search.mark_observed((x, 0.0, 0.0), 0.0)
        search.coverage.moves = search.coverage.move_limit
        views, branch = self._options(search, (3.0, 0.0))
        self.assertEqual(branch, 'go2_gap_scan')
        search.scanned_sectors.add(search.sector((6, 0)))
        views, branch = self._options(search, (3.0, 0.0))
        self.assertEqual((views, branch), ([], 'go2_move_limit'))
        self.assertEqual(search.coverage.reason, 'translation_budget_reached')

    def test_rejected_endpoint_keeps_unseen_bearing_once(self):
        search = OpenSearchMap(search_mission('find a chair'))
        search.mark_observed((0.0, 0.0, 0.0), 0.0)
        search.defer_neighborhood((2, 0), missed_yaw=-60.0)
        views, branch = self._options(search, (0.074, 0.033), math.radians(-0.67))
        self.assertEqual(branch, 'go2_recover_view')
        self.assertEqual(views[0].waypoint.yaw_deg, -60.0)
        self.assertEqual(views[0].distance_m, 0.0)
        self.assertEqual(search.coverage.moves, 0)
        self.assertNotEqual(self._options(search, (0.074, 0.033))[1], branch)

    def test_no_recovery_pivot_inside_obstacle_envelope(self):
        search = OpenSearchMap(search_mission('find a chair'))
        search.mark_observed((0.0, 0.0, 0.0), 0.0)
        search.defer_neighborhood((2, 0), missed_yaw=-60.0)
        views, branch = self._options(search, (0.0, 0.0), obstacles=[(0.4, 0.0, 0.3)])
        self.assertNotEqual(branch, 'go2_recover_view')
        self.assertFalse(any(v.orientation is not None for v in views))

    def test_extra_translation_and_look_budget(self):
        search = OpenSearchMap(search_mission('find a chair'))
        self.assertEqual((search.coverage.move_limit, search.coverage.look_limit), (3, 8))
        self.assertEqual(search.mission.max_actions, 15)
        search.coverage.moves = 2
        search.mark_observed((1.0, 0.0, 0.0), 0.0)
        search.scanned_sectors.add(search.sector((2, 0)))
        views, branch = self._options(search, (1.0, 0.0))
        self.assertEqual(branch, 'go2_coverage')
        self.assertTrue(all(0.65 <= v.distance_m <= 1.97 for v in views))

    def test_blind_sector_weight_is_rotation_symmetric(self):
        search = OpenSearchMap(search_mission('find a chair'))
        weights = search.coverage.sector_weights({(x, 0) for x in range(1, 13)}, 0.25)
        self.assertGreater(weights[-1, 0], weights[1, 0])
        self.assertEqual(weights[0, 1], weights[0, -1])

    def test_zero_heading_estimates_visibility_and_occlusion(self):
        s = OpenSearchMap(search_mission('find the tree'))
        frame = MissionFrame((0.0, 0.0, 0.3), 0.0, 0)
        m = dict(status='ready', voxel_m=0.15, occupied=[[1.0, 0.0, 0.3]])
        s.mark_observed((0.0, 0.0, 0.0), 0.0, frame, m)
        self.assertIn((3, 0), s.seen)
        self.assertNotIn((12, 0), s.seen)
        self.assertIn((12, 0), s.coverage.hidden)
        self.assertNotIn((0, 8), s.seen)
        self.assertNotIn((19, 0), s.coverage.hidden)
        s.mark_observed((0.0, 1.0, 0.0), -18.0, frame, m)
        self.assertIn((12, 0), s.seen)
        self.assertNotIn((12, 0), s.coverage.hidden)
        self.assertIn((18, 4), s.seen)
        self.assertNotIn((19, 4), s.seen)

    def test_same_view_cannot_use_an_extra_move(self):
        s = OpenSearchMap(search_mission('find the tree'))
        s.coverage.looks = s.coverage.look_limit
        self.assertEqual(s.candidates(None, {}, {}), [])
        self.assertEqual(s.coverage.moves, 0)

    def test_dead_end_retreat_requires_eligible_breadcrumb(self):
        search = OpenSearchMap(search_mission('find the tree'))
        for x in (0.0, 1.5, 3.0):
            search.mark_observed((x, 0.0, 0.0), 0.0)
        search.defer_neighborhood((9, 0))
        search.defer_neighborhood((8, 2))
        views, branch = self._options(search, (3.0, 0.0))
        self.assertEqual(branch, 'go2_backtrack')
        self.assertTrue(views[0].transit)
        self.assertEqual(views[0].cell, (3, 0))
        _, branch = self._options(search, (3.0, 0.0), obstacles=[(1.5, 0.0, 0.3)])
        self.assertNotEqual(branch, 'go2_backtrack')
        search.reached(views[0])
        self.assertEqual(search.rejected, 0)
        self.assertEqual(search.trail[-1], (3, 0))
        self.assertIn((6, 0), search.retry_after)

    def test_search_moves_with_robot_and_keeps_per_leg_limit(self):
        mission = search_mission('find a green tree and return home')
        self.assertTrue(mission.contains((20.0, -15.0, 0.0)))
        self.assertTrue(mission.map_limited)
        frame = MissionFrame((0.0, 0.0, 0.3), 0.0, 0)
        state = dict(position=(5.0, 0.0, 0.3), heading=0.0, backend='unitree', observation_turn=True)
        scan = dict(status='ready', frame_id='odom', voxel_m=0.15, occupied=[[3.0, 4.0, 0.3]])
        trace = {}
        choices = OpenSearchMap(mission).candidates(frame, state, scan, trace=trace)
        self.assertTrue(choices)
        self.assertEqual(mission.max_leg_m, 2.0)
        self.assertTrue(all(v.distance_m <= 2.0 for v in choices))
        self.assertTrue(any(v.distance_m > 1.15 for v in choices))
        self.assertTrue(all(v.waypoint.offset[0] > 1.55 for v in choices))

    def test_defer_rejected_cluster_only_temporarily(self):
        from unittest.mock import patch

        search = OpenSearchMap(search_mission('find the tree'))
        with patch('uav_agent.unitree.open_search.time.monotonic', return_value=100.0):
            search.defer_neighborhood((10, 4))
        for cell in [(11, 5), (11, 4), (9, 4), (11, 3)]:
            self.assertEqual(search.retry_after[cell], 115.0)
        self.assertNotIn((8, 4), search.retry_after)
        self.assertFalse(search.unreachable)

    def test_gap_is_measured_from_body_and_voxel_in_xy(self):
        end = (1.0, 0.0, 0.3)
        for gap in (0.49, 0.51):
            scan = dict(voxel_m=0.15, occupied=[(1.0, envelope(0.15) + gap, 0.7)])
            self.assertAlmostEqual(endpoint_clearance(scan, end), gap)
        self.assertIsNone(endpoint_clearance(dict(voxel_m=0.15, occupied=[]), end))

    def test_return_gap_is_diagnostic_not_a_view_veto(self):
        mission = search_mission('find the tree')
        frame = MissionFrame((0.0, 0.0, 0.3), 0.0, 0)
        state = dict(position=(6.047, 0.567, 0.3), heading=0.0, backend='unitree', observation_turn=True)
        scan = dict(status='ready', frame_id='odom', voxel_m=0.15, occupied=[[4.655, 1.42, 0.225]])
        trace = {}
        OpenSearchMap(mission).candidates(frame, state, scan, trace=trace)
        self.assertAlmostEqual(endpoint_clearance(scan, (4.5, 0.5, 0.3)), 0.347, places=3)
        self.assertIn([4.5, 0.5, 'eligible'], trace['grid'])

    def test_obstacle_between_endpoints_is_left_to_planner(self):
        mission = search_mission('find the tree')
        frame = MissionFrame((0.0, 0.0, 0.3), 0.0, 0)
        state = dict(position=(0.0, 0.0, 0.3), heading=0.0, backend='unitree', observation_turn=True)
        scan = dict(status='ready', frame_id='odom', voxel_m=0.15, occupied=[[0.75, 0.0, 0.3]])
        trace = {}
        OpenSearchMap(mission).candidates(frame, state, scan, trace=trace)
        self.assertIn([2.0, 0.0, 'eligible'], trace['grid'])
        self.assertIn([2.5, 0.0, 'range'], trace['grid'])
        self.assertIn([1.0, 0.0, 'occupied'], trace['grid'])
        self.assertGreater(endpoint_clearance(scan, (2.0, 0.0, 0.3)), 0.5)

    def test_return_is_split_when_arrival_error_extends_leg(self):
        start, home = (3.12, 0.0, 0.0), (0.0, 0.0, 0.0)
        route = [start] + return_segments(start, home)
        self.assertEqual(route[-1], home)
        self.assertTrue(all(math.dist(a, b) <= 2.0 for a, b in zip(route, route[1:])))

    def test_plot_scales_for_far_goal(self):
        bounds = track_bounds(
            [[0.0, 0.0], [3.0, 0.0]], [dict(event='waypoint_submitted', data=dict(position=[-6.0, 0.0, 0.0]))]
        )
        self.assertLess(bounds[0][0], -6.0)
