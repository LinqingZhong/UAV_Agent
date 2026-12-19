"""Online region planning for unbounded, unguided surveys."""

import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

from robot_sdk.survey_map import Capture

from uav_agent.exploration import ExplorationMap
from uav_agent.free_space import FreeSpace
from uav_agent.frontier import FrontierMap, RegisteredSlice, SurveyCoverage
from uav_agent.map_skills import MapSkills
from uav_agent.mission import InstructionMission, MissionFrame
from uav_agent.survey_regions import SurveyRegions, wall_axis


class RescanCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_rescan_requires_a_new_frame_at_arrival_and_uses_the_skipped_ray(self):
        session = 'a' * 32
        pose = (0.1, 0.1, 0.9)
        robot = AsyncMock()
        robot.state.return_value = dict(
            localisation_ok=True, localization_session=session, odom_frame='world', odom_epoch=1
        )

        def scan(stamp, position=pose):
            return dict(
                status='ready',
                context=dict(session=session, frame='world', epoch=1),
                stamp_s=stamp,
                position=position,
                heading=0,
                origin=pose,
                points=[[1.5, 0.1, 0.9], [0.1, 1.5, 0.9]],
            )

        robot.survey_scan.side_effect = [scan(1), scan(1), scan(2, (1.1, 0.1, 0.9)), scan(3)]
        maps = MapSkills(robot, 'SIM', Path.cwd())
        self.addAsyncCleanup(maps.close)
        await maps.start_mapping()
        self.assertNotIn((0, 4, 4), maps.capture.free)
        self.assertTrue(await maps.wait_for_rescan(pose, timeout_s=2))
        self.assertEqual(maps.capture.stamp, 3)
        self.assertIn((0, 4, 4), maps.capture.free)
        self.assertFalse(await maps.wait_for_rescan(pose, timeout_s=0.01))
        self.assertIsNone(maps._rescan)


class RegionPlannerTests(unittest.TestCase):
    def test_wall_votes_reject_sparse_data_and_detect_rotated_room(self):
        self.assertIsNone(wall_axis({(x, 0) for x in range(8)}))
        for degrees in (-30, 0, 21):
            angle = math.radians(degrees)
            c, s = math.cos(angle), math.sin(angle)
            walls = {
                (round(x * c - y * s), round(y * c + x * s))
                for x in range(-40, 41)
                for y in range(-20, 21)
                if abs(x) == 40 or abs(y) == 20
            }
            self.assertAlmostEqual(wall_axis(walls), angle, delta=math.radians(3.1))

    def test_walls_beyond_closed_door_do_not_steer_survey(self):
        f = FrontierMap(free={(0, 0), (4, 0)}, occupied={(0, 1), (4, 1)})
        walls = set()
        SurveyCoverage().connected_groups(
            f, f.boundaries(lambda _: True), (0.1, 0.1, 0.9), predicted=False, walls=walls
        )
        self.assertEqual(walls, {(0, 1)})

    def test_regions_reopen_only_when_there_is_new_work(self):
        f = FrontierMap()
        near, far, other = (20, 0), (40, 0), (0, 20)

        def plan(old, cells, visible):
            return old.plan(f, set(), cells, visible, (0, 0), (0, 0), 0, 2.6)

        original = plan(SurveyRegions(), {near, (21, 0), far, other}, {near})
        self.assertEqual(len(original.order), 3)
        self.assertEqual(original.focus, {near, (21, 0)})
        changed = plan(original, {far, other, (-40, 0)}, {other})
        self.assertEqual(changed.focus, {other})
        self.assertNotIn(original.order[0], changed.order)
        empty = plan(changed, set(), set())
        self.assertFalse(empty.order)
        self.assertEqual(plan(empty, {near}, {near}).order, original.order[:1])
        self.assertEqual(plan(original, {near}, {near}).bonus((0, 0), (1, 0), frozenset({near}), 1.5), 0)

    def test_route_covers_each_area_once_and_ends_near_home(self):
        f = FrontierMap()
        corners = {(0, 0), (40, 0), (40, 40), (0, 40)}
        plan = SurveyRegions().plan(f, set(), corners, {(40, 0)}, (6, 0), (0, 0), 0, 2.6)
        self.assertEqual(plan.order, ((2, 0), (2, 2), (0, 2), (0, 0)))
        self.assertEqual(
            plan, SurveyRegions().plan(f, set(), corners.copy(), {(40, 0)}, (6, 0), (0, 0), 0, 2.6)
        )

    def test_large_maps_bound_route_size_without_dropping_targets(self):
        f = FrontierMap()
        targets = {(x * 25, 0) for x in range(200)}
        plan = SurveyRegions().plan(f, set(), targets, {(0, 0)}, (0, 0), (0, 0), 0, 2.6)
        self.assertLessEqual(len(plan.order), 48)
        self.assertEqual(set(plan.order), {(round(f.center(t)[0] / plan.pitch), 0) for t in targets})


class RegionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.mission = InstructionMission.parse(
            dict(instruction='全局建图', exploration=dict(strategy='frontier'))
        )
        self.frame = MissionFrame((0, 0, 0), 0, 1)
        self.state = dict(position=(0, 0, 0.9), heading=0)
        f = FrontierMap()
        self.local = dict(
            status='ready',
            frame_id='world',
            free_status='ready',
            free_voxel_m=0.2,
            free=[
                (*f.center((i, j)), 0.9)
                for i in range(-15, 15)
                for j in range(-15, 15)
                if math.hypot(*f.center((i, j))) < 3
            ],
            occupied=[],
        )

    def test_ray_over_low_obstacle_only_unlocks_a_rescan_angle(self):
        maps = MapSkills(None, 'SIM', Path.cwd())
        session = 'a' * 32
        capture = maps.capture = Capture('SIM')
        capture.context = session, 'world', 1
        capture.free = {(i, 0, 4) for i in range(5)}
        capture.points = {1: (0.5, 0.1, 0.7)}
        state = dict(self.state, localization_session=session, odom_frame='world', odom_epoch=1)
        local = dict(self.local, epoch=f'{session}:1', occupied=list(capture.points.values()))
        layer = maps.capture_slice(state, local, 0.9)
        self.assertEqual(layer.sight_only, {(2, 0)})
        self.assertNotIn((2, 0), layer.free)
        self.assertIn((2, 0), layer.occupied)
        survey = SurveyCoverage(edges={(5, 0): {(4, 0)}})
        self.assertNotIn((0, 0), survey.alternate_views(layer))
        choices = survey.alternate_views(layer, sight_only=layer.sight_only)
        self.assertEqual(choices[(0, 0)], {(5, 0)})
        self.assertNotIn((2, 0), choices)
        self.assertFalse(FreeSpace(local).supports_leg((0.1, 0.1, 0.9), (0.9, 0.1, 0.9), clearance_m=0.32))
        self.assertEqual(len(survey.edges), 1)
        survey.record_rescan(frozenset({(5, 0)}), origin=(0, 0))
        self.assertNotIn((0, 0), survey.alternate_views(layer, sight_only=layer.sight_only))
        capture.points[2] = (0.5, 0.1, 0.9)
        self.assertFalse(maps.capture_slice(state, local, 0.9).sight_only)

    def test_only_verified_views_are_ranked_and_prediction_does_not_advance_plan(self):
        exp = ExplorationMap(self.mission)
        exp.mark_observed((0, 0, 0.9), 0)
        trace = {}
        views = exp.candidates(self.frame, self.state, self.local, 0.9, continuous=True, trace=trace)
        self.assertTrue(views)
        before = exp.regions
        self.assertGreaterEqual(len(before.order), 3)
        self.assertEqual(trace['survey_regions']['order'], before.order)
        for v in views:
            self.assertEqual(v.context()['survey_region'], before.order[0])
            self.assertGreater(v.lidar_gain, 0)
            self.assertTrue(
                FreeSpace(self.local).supports_leg(
                    self.state['position'], v.waypoint.offset, clearance_m=self.mission.clearance_m
                )
            )
        exp.candidates(
            self.frame,
            dict(self.state, position=views[0].waypoint.offset),
            self.local,
            0.9,
            continuous=True,
            predicted=True,
        )
        self.assertIs(exp.regions, before)

    def test_guided_cleanup_looks_over_a_low_barrier_from_the_reachable_side(self):
        # The only close angles are inside a one-cell passage. The measured
        # beam across the barrier permits a longer look from the wide room.
        target = (12, 0)
        room = {(x, y) for x in range(-10, 4) for y in range(-7, 8)}
        passage = {(x, 5) for x in range(4, 11)} | {(10, y) for y in range(6)} | {(11, 0)}
        free = room | passage
        walls = {(x, y) for x in range(-11, 14) for y in range(-8, 9)} - free - {target}
        rays = {(x, 0) for x in range(4, 10)}
        layer = RegisteredSlice(free=free, occupied=walls, sight_only=rays)
        exp = ExplorationMap(
            replace(self.mission, survey_guide_name='4091全局建图', survey_guide_m=((5, 0),)),
            capture_slice=layer,
        )
        state = dict(self.state, position=(0.1, 0.1, 0.9))
        local = dict(
            self.local,
            free=[(*layer.center(p), 0.9) for p in room],
            occupied=[(*layer.center(p), 0.7 if p in rays else 0.9) for p in walls],
        )

        def views(**kwargs):
            return exp.candidates(self.frame, state, local, 0.9, continuous=True, **kwargs)

        self.assertFalse(views(predicted=True))
        (view,) = views()
        self.assertEqual(view.rescan_targets, {target})
        self.assertGreater(view.frontier_distance_m, exp.survey.CLOSE_RANGE_M)
        self.assertLessEqual(view.frontier_distance_m, exp.survey.range_m)
        self.assertLessEqual(view.distance_m, exp.mission.max_leg_m)
        self.assertTrue(
            FreeSpace(local).supports_leg(
                state['position'], view.waypoint.offset, clearance_m=exp.mission.clearance_m
            )
        )
        self.assertFalse(layer.free & rays)
        self.assertEqual(exp.survey.guide_index, 0)
        self.assertEqual(exp.regions, SurveyRegions())
        self.assertEqual(exp.frontier_unknown_cells, 1)
        # A conflicting live hit at flight height must veto the sightline.
        local['occupied'].append((*layer.center((6, 0)), 0.9))
        self.assertFalse(views())
        self.assertEqual(exp.frontier_unknown_cells, 1)

    def test_bounded_and_preset_missions_keep_their_existing_policy(self):
        for m in (
            replace(self.mission, lower=(-5, -5, 0), upper=(5, 5, 2)),
            replace(self.mission, survey_guide_m=((3.0, 0.0),)),
        ):
            exp = ExplorationMap(m)
            trace = {}
            views = exp.candidates(self.frame, self.state, self.local, 0.9, continuous=True, trace=trace)
            self.assertTrue(views)
            self.assertNotIn('survey_regions', trace)
            self.assertEqual(exp.regions, SurveyRegions())
            self.assertTrue(all('survey_region' not in v.context() for v in views))
