"""Go2-only area coverage, admission and obstacle-detour regressions."""

import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
from robot_sdk.go2.motion import target
from robot_sdk.go2.navigation import GroundGrid, inside_region
from robot_sdk.ground_route import plan_route

from uav_agent.go2 import Go2Agent, compile_ground
from uav_agent.go2_exploration import GroundExplorer
from uav_agent.go2_home import compare_home, rotation
from uav_agent.instructions import Step
from uav_agent.memory import MissionMemory
from uav_agent.mission import InstructionMission
from uav_agent.robot import SkillError
from uav_agent.simulation import ROOM, Go2RoomRobot, Obstacle, RoomScene


class GroundPlanning(unittest.TestCase):
    def test_curved_entry_selects_the_observed_flank_or_refuses_both(self):
        start = (0.05, 0.0)
        for sign in (1, -1):
            planner = GroundExplorer((start, 0), None, 3, rolling=True)
            g = planner.grid = GroundGrid(side_clearance_m=0.05, footprint_mode='rounded')
            g.free = {(i, j) for i in range(0, 28) for j in range(-20, 21)}
            g.mark_support(start)
            g.generation = 1
            g.occupied.add((4, -4 if sign > 0 else 3))
            original_free = g.free.copy()
            self.assertNotIn(g.cell(start), g.allowed())
            point, yaw = planner.next_view(start, 0)
            self.assertGreater(yaw * sign, 0)
            self.assertGreater(point[1] * sign, 0)
            self.assertGreater(planner.entry_arc_deg * sign, 0)
            self.assertTrue(g.turn_clear(point))
            self.assertEqual(g.free, original_free)
            g.occupied.update({(4, 3), (4, -4)})
            g._cache = None
            g.generation += 1
            with self.assertRaisesRegex(ValueError, 'start blocked'):
                planner.next_view(start, 0)
            self.assertIsNone(planner.entry_arc_deg)

    def test_go2_profile_caps_legs_at_three_metres_without_always_picking_the_farthest_view(self):
        path = Path(__file__).resolve().parents[1] / 'examples' / 'harness_go2.json'
        mission = InstructionMission.parse(json.loads(path.read_text(encoding='utf-8'))['mission'])
        self.assertEqual((mission.max_leg_m, mission.spacing_m), (3, 0.4))
        start = (0.05, 0.05)
        planner = GroundExplorer(
            (start, 0), None, mission.max_leg_m, spacing_m=mission.spacing_m, rolling=True
        )
        planner.grid.free = {(x, y) for x in range(-6, 55) for y in range(-9, 10)}
        planner.grid.generation = 1
        point, _ = planner.next_view(start, 0)
        # The corridor has useful side frontiers before the three-metre limit.
        self.assertGreater(point[0] - start[0], 1.5)
        self.assertLess(math.dist(start, point), mission.max_leg_m)
        self.assertTrue(planner.grid.segment_clear(start, point))

        # A specified distant goal exercises the hard cap independently of frontier ranking.
        directed = GroundExplorer((start, 0), None, mission.max_leg_m, goal=(4.05, 0.05, 0))
        directed.grid = planner.grid
        leg, _ = directed.next_view(start, 0)
        self.assertAlmostEqual(math.dist(start, leg), mission.max_leg_m)
        self.assertTrue(directed.grid.segment_clear(start, leg))

    def test_reuse_requires_a_fresh_new_scan_at_the_measured_pose(self):
        grid = GroundGrid()
        grid.accepted_at, grid.stamp, grid.generation = time.monotonic(), 10.1, 12
        capture = SimpleNamespace(ground=grid, last_scan_pose=((0.0, 0.0), math.pi - 0.05), stop_reason=None)
        state = dict(position=(0.02, 0.01), heading=-math.pi, odom_stamp_s=10.15)
        self.assertTrue(Go2Agent._recent_view(capture, state, 11))
        grid.accepted_at -= 0.617
        self.assertTrue(Go2Agent._recent_view(capture, dict(state, odom_stamp_s=10.9), 11))
        self.assertFalse(Go2Agent._recent_view(capture, state, 12))
        grid.accepted_at -= 1.01
        self.assertTrue(Go2Agent._recent_view(capture, dict(state, odom_stamp_s=11.2), 11))
        for change in (dict(heading=0.0), dict(position=(0.2, 0)), dict(odom_stamp_s=13.2)):
            self.assertFalse(Go2Agent._recent_view(capture, dict(state, **change), 11))
        grid.accepted_at -= 1.5
        self.assertFalse(Go2Agent._recent_view(capture, state, 11))

    def test_rolling_observation_prefers_forward_progress_in_an_open_corridor(self):
        start = (0.05, 0.05)
        planner = GroundExplorer((start, 0), None, 1.5, rolling=True)
        grid = planner.grid
        grid.free = {(i, j) for i in range(-5, 24) for j in range(-8, 9)}
        grid.generation = 1
        point, yaw = planner.next_view(start, 0)
        self.assertGreater(point[0] - start[0], 1.0)
        self.assertLessEqual(math.dist(start, point), 1.500001)
        self.assertTrue(grid.segment_clear(start, point))
        self.assertLess(abs(yaw), 0.4)

    def test_blocked_approach_detours_without_altering_observations(self):
        start = (0.05, 0.05)
        planner = GroundExplorer((start, 0), None, 1.5)
        grid = planner.grid
        grid.free = {(i, j) for i in range(-14, 38) for j in range(-16, 17)}
        before = grid.free.copy()
        obstacle = (1.25, 0.05)
        planner.defer(obstacle, start, 0.0)
        routes = planner._approach_grid(start)
        self.assertTrue(grid.segment_clear(start, (2.55, 0.05)))
        self.assertFalse(routes.segment_clear(start, (2.55, 0.05)))
        leg, _ = planner._leg(start, (2.55, 0.05), 0.0, routes)
        self.assertGreater(abs(leg[1] - start[1]), 0.35)
        self.assertTrue(grid.segment_clear(start, leg))
        self.assertEqual(grid.free, before)
        self.assertFalse(grid.occupied)
        self.assertIs(planner._approach_grid((0.2, 0.85)), grid)
        self.assertFalse(planner.deferred)

    def test_observed_obstacle_clearing_reopens_a_deferred_view(self):
        planner = GroundExplorer(((0, 0), 0), None, 1.5)
        grid = planner.grid
        grid.occupied.add((10, 0))
        planner.defer((1.05, 0.05), (0, 0), 0)
        self.assertIsNot(planner._approach_grid((0, 0)), grid)
        grid.occupied.clear()
        self.assertIs(planner._approach_grid((0, 0)), grid)

    def test_stream_view_advances_beyond_the_active_goal_with_a_tangent_heading(self):
        p = (0.05, 0.05)
        planner = GroundExplorer((p, 0), None, 3, rolling=True)
        grid = planner.grid = GroundGrid(side_clearance_m=0.05)
        grid.free = {(i, j) for i in range(-12, 32) for j in range(-16, 17)}
        grid.generation = 1
        active = [1.25, 0.05, 0]
        view = planner.next_stream_view(p, 0, active, 45)
        self.assertIsNotNone(view)
        xy, yaw = view
        self.assertGreaterEqual(math.dist(xy, active[:2]), 0.60)
        self.assertGreaterEqual(xy[0] - active[0], 0.35)
        self.assertLessEqual(abs(math.atan2(xy[1] - p[1], xy[0] - p[0])), math.radians(45))
        self.assertAlmostEqual(yaw, math.atan2(xy[1] - p[1], xy[0] - p[0]))
        self.assertTrue(grid.swept_clear(p, xy, 0))

    def test_home_cloud_recovers_drift_and_rejects_empty_floor(self):
        rng = np.random.default_rng(25)
        xy = rng.uniform((-2, -1), (3, 4), size=(420, 2))
        height = rng.uniform(0, 1, size=420)
        ref = np.column_stack((xy, height))
        now = np.column_stack(((xy - (0.125, 0.25)) @ rotation(42), height))
        result = compare_home(ref, now)
        self.assertEqual(result['status'], 'estimated')
        self.assertAlmostEqual(result['heading_error_deg'], -42, delta=0.8)
        self.assertAlmostEqual(result['position_error_m'], math.hypot(0.125, 0.25), delta=0.07)
        now[:, 2] = -0.3
        self.assertEqual(compare_home(ref, now)['status'], 'insufficient_structure')

    def test_ground_scope_and_pose(self):
        plan = compile_ground('区域建图并搜索绿色树(-1,-2,4,3)，保存地图 Demo，返回起点', 'Dog')
        self.assertEqual([s.skill for s in plan], ['start_mapping', 'search', 'save_map', 'return_home'])
        self.assertTrue(plan[1].transit)
        self.assertEqual(plan[1].bounds, {'min_m': [-1, -2], 'max_m': [4, 3]})
        self.assertEqual(plan[1].text, '绿色树')
        self.assertEqual(compile_ground('全局搜索绿色树', 'Dog')[0].bounds, 0)
        automatic = compile_ground('全局建图', 'Dog')
        self.assertEqual([s.skill for s in automatic], ['start_mapping', 'explore', 'save_map'])
        self.assertRegex(automatic[-1].map_name, r'^\d{8}-\d{6}$')
        self.assertEqual(compile_ground('全局建图，保存为 Room', 'Dog')[-1].map_name, 'Room')
        self.assertEqual(compile_ground('导航到(2,3,朝向-90度)', 'Dog')[0].yaw_deg, -90)
        self.assertEqual(compile_ground('相对航点(0.4,-0.2)', 'Dog')[0].offset, (0.4, -0.2, 0))
        for bad in (
            '区域搜索树',
            '全局搜索树(-1,-1,1,1)',
            '区域建图(1,1,3,4)，保存为 X',
            '开始建图',
            '区域搜索(-1,-1,2,2)',
            '导航到前方6米',
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compile_ground(bad, 'Dog')

    def test_rotated_region_constrains_detours_and_goals(self):
        region = [0, 0, math.pi / 2, -0.2, -0.3, 3, 0.3]
        grid = GroundGrid()
        grid.free = {(x, y) for x in range(-20, 21) for y in range(-8, 40)}
        grid.occupied = {(x, 15) for x in range(-2, 3)}
        self.assertTrue(inside_region((0, 2), region))
        self.assertFalse(inside_region((1, 0), region))
        self.assertGreater(len(grid.plan((0, 0), (0, 2.8))), 1)
        with self.assertRaises(ValueError):
            grid.plan((0, 0), (0, 2.8), region=region)
        with self.assertRaises(ValueError):
            target(dict(position=(0, 0, 0.31), heading=0), 'goto', dict(x=1, y=0, region=region))

    def test_unknown_goal_occupied_goal_and_stale_scan_are_distinct(self):
        plan = GroundExplorer(((0, 0, 0.31), 0), None, 1.25, goal=(5, 0, 0))
        grid = plan.grid
        grid.free = {(x, y) for x in range(-12, 23) for y in range(-13, 14)}
        grid.generation = 1
        xy, _ = plan.next_view((0, 0, 0.31), 0)
        self.assertLessEqual(math.hypot(*xy), 1.25001)
        self.assertTrue(grid.segment_clear((0, 0), xy))
        with self.assertRaisesRegex(ValueError, 'new validated'):
            plan.next_view((0, 0, 0.31), 0)
        grid.generation += 1
        grid.occupied.add((50, 0))
        grid._cache = None
        with self.assertRaisesRegex(ValueError, 'occupied'):
            plan.next_view((0, 0, 0.31), 0)

    def test_forward_blind_strip_is_not_reused_for_reverse(self):
        grid = GroundGrid(side_clearance_m=0.05)
        grid.free = {(x, y) for x in range(-3, 28) for y in range(-8, 9)}
        start = (0.07, 0)
        self.assertTrue(grid.swept_clear(start, (1, 0), 0))
        self.assertFalse(grid.turn_clear(start))
        self.assertFalse(grid.swept_clear(start, (-0.1, 0), 0))
        self.assertNotIn((-4, 0), grid.free)
        grid.occupied.add((-4, 0))
        self.assertFalse(grid.swept_clear(start, (1, 0), 0))

    def test_rounding_gap_requires_observed_support_and_clear_straight_entry(self):
        position, yaw = (-0.005, -0.017, 0.315), -0.077
        planner = GroundExplorer((position, yaw), None, 1.5)
        grid = planner.grid = GroundGrid(side_clearance_m=0.05, footprint_mode='rounded')
        grid.free = {(x, y) for x in range(-4, 20) for y in range(-12, 13)}
        grid.mark_support(position)
        grid.generation = 1
        self.assertNotIn(grid.cell(position), grid.allowed())
        original = set(grid.free)
        xy, heading = planner.next_view(position, yaw)
        self.assertAlmostEqual(math.dist(xy, position[:2]), 0.30)
        self.assertEqual(heading, yaw)
        self.assertEqual(grid.free, original)
        self.assertTrue(grid.turn_clear(xy))
        self.assertEqual(plan_route(grid, position[:2], xy, heading=yaw), [xy])
        grid.generation += 1
        grid.occupied.add((5, 0))
        grid._cache = None
        with self.assertRaisesRegex(ValueError, 'start blocked'):
            planner.next_view(position, yaw)
        with self.assertRaises(ValueError):
            plan_route(grid, position[:2], xy, heading=yaw)


class GroundMissions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.memory = MissionMemory(Path(temp.name))
        self.addCleanup(self.memory.close)

    def room(self, instruction, actions=48, scene=ROOM):
        mission = InstructionMission.parse(
            dict(
                instruction=instruction,
                bounds=dict(min_m=scene.lower, max_m=scene.upper),
                exploration=dict(max_actions=actions),
            )
        )
        return Go2RoomRobot(mission, scene=scene, step_s=0.001)

    async def test_return_trail_points_do_not_require_heading_acceptance(self):
        room = self.room('返回起点')
        agent = room.agent(self.memory)
        s = await agent.prepare()
        start = dict(s, position=(9, 0, 0.32), rolling_navigation=True)
        agent.trail = [(0, 0), (2, 0), (4, 0), (7, 0), (8.5, 0)]
        room.state = AsyncMock(side_effect=[dict(start, position=(x, 0, 0.32)) for x in (7, 4, 2)])
        agent._move = AsyncMock(return_value={})
        await agent._return(start)
        via, *rest, final = agent._move.call_args_list
        self.assertEqual(via.args[0].skill, 'goto')
        self.assertEqual(via.args[0].offset, (7, 0, 0))
        self.assertTrue(via.kwargs['rolling'])
        self.assertTrue(via.kwargs['returning'])
        self.assertEqual([call.args[0].skill for call in rest], ['goto', 'goto'])
        self.assertEqual(final.args[0].skill, 'return_home')

    async def test_agent_rechecks_navigation_heading_at_fifteen_degrees(self):
        for rebound, accepted in ((2.73, True), (14.9, True), (-14.9, True), (15.1, False)):
            with self.subTest(rebound=rebound):
                room = self.room('返回起点')
                agent = room.agent(self.memory)
                s = await agent.prepare()
                room.command = AsyncMock(return_value=dict(status='done', id='fixture'))
                room.state = AsyncMock(return_value=dict(s, heading=math.radians(rebound)))
                step = Step('return_home')
                if accepted:
                    result = await agent._move(step, s, rolling=True, returning=True)
                    self.assertLessEqual(abs(result['heading_error_deg']), 15)
                else:
                    with self.assertRaisesRegex(SkillError, '停车复核超过航点容差'):
                        await agent._move(step, s, rolling=True, returning=True)

    async def test_unseen_five_metre_goal_behind_box(self):
        scene = RoomScene((-1.6, -2.4, 0), (6.5, 2.4, 1.4), (Obstacle(1.8, -0.5, 2.5, 0.5, 1.2),), None)
        room = self.room('导航到前方5米', scene=scene)
        report = await room.agent(self.memory).run()
        self.assertEqual(report['status'], 'completed', report)
        self.assertGreater(report['exploration']['waypoints'], 3)
        self.assertAlmostEqual(room.position[0], 5)
        self.assertAlmostEqual(room.position[1], 0)
        self.assertGreater(max(abs(p[1]) for p in room.history), 0.8)
        self.assertEqual(room.metrics()['clearance_violations'], 0)

    async def test_global_returns_and_stops_only_after_stable_scans(self):
        room = self.room('全局建图，返回起点，保存地图 All')
        report = await room.agent(self.memory).run()
        self.assertEqual(report['status'], 'completed', report)
        result = report['exploration']
        self.assertTrue(result['complete'])
        self.assertEqual(result['stable_scans'], 3)
        self.assertGreater(result['waypoints'], 1)
        self.assertEqual(result['unvisited_views'], 0)
        self.assertAlmostEqual(math.hypot(*room.position[:2]), 0)
        self.assertEqual(room.metrics()['clearance_violations'], 0)
        self.assertTrue((self.memory.directory / 'maps/All.uavmap').is_file())

    async def test_autonomous_mapping_changes_view_after_confirmed_route_block(self):
        room = self.room('全局建图，保存地图 Detour')
        state, command = room.state, room.command
        attempts = []

        async def rolling_state():
            return dict(await state(), rolling_navigation=True)

        async def obstruction(op, **params):
            if op == 'goto':
                self.assertTrue(params.get('rolling'))
                attempts.append((params['x'], params['y']))
                if len(attempts) == 1:
                    return dict(status='error', error=dict(message='corridor occupied', route_blocked=True))
            return await command(op, **params)

        room.state, room.command = rolling_state, obstruction
        report = await room.agent(self.memory).run()
        self.assertEqual(report['status'], 'completed', report)
        self.assertGreater(math.dist(*attempts[:2]), 0.3)
        self.assertTrue(report['exploration']['complete'])
        self.assertEqual(room.metrics()['clearance_violations'], 0)

    async def test_drive_stall_saves_map_without_attempting_automatic_return(self):
        room = self.room('全局建图，返回起点，保存地图 Stalled')
        command = room.command
        attempts = []

        async def stalled(op, **params):
            if op == 'goto':
                attempts.append(params)
                return dict(status='error', error=dict(message='drive stalled', inspection_required=True))
            return await command(op, **params)

        room.command = stalled
        result = await room.agent(self.memory).run()
        self.assertEqual(result['status'], 'blocked')
        self.assertEqual(result['error'], 'drive stalled')
        self.assertEqual(len(attempts), 1)
        self.assertFalse(any(p.get('skill') == 'return_home' for p in result['results']))
        self.assertTrue((self.memory.directory / 'maps/Stalled.uavmap').is_file())

    async def test_budget_saves_partial_without_claiming_completion(self):
        room = self.room('全局建图，返回起点，保存地图 Budget', actions=5)
        report = await room.agent(self.memory).run()
        self.assertEqual(report['status'], 'blocked', report)
        self.assertFalse(report['exploration']['complete'])
        self.assertEqual(report['exploration']['reason'], 'action_budget')
        self.assertTrue(report['results'][-1]['recovery'])
        self.assertTrue((self.memory.directory / 'maps/Budget.uavmap').is_file())

    async def test_lidar_pause_requires_new_scans_and_never_continues_after_reset(self):
        room = self.room('全局建图')
        agent = room.agent(self.memory)
        await agent.prepare()
        capture = SimpleNamespace(ground=GroundGrid(), context=agent.context, stop_reason=None)
        state = room.state
        samples = 0

        async def resumed():
            nonlocal samples
            samples += 1
            s = await state()
            if samples <= 2:
                s.update(motion_ready=False, lidar_ok=False, lidar_gap_only=True, motion_blocked='stale')
            elif samples == 3:
                s.update(motion_active=True)
            else:
                capture.ground.generation += 1
            return s

        room.state = resumed
        await agent._wait_for_scans(capture)
        self.assertGreaterEqual(capture.ground.generation, 4)
        self.assertEqual(agent.lidar_pauses, 1)
        capture.context = ('other', 'world', 2)
        with self.assertRaisesRegex(SkillError, 'localization changed'):
            await agent._wait_for_scans(capture)
        self.assertEqual(len(room.history), 1)

    async def test_region_mapping_continues_after_search(self):
        room = self.room('区域建图并搜索绿色树(-0.5,-1.1,0.3,1.1)，保存为 Trees，返回起点')
        agent = room.agent(self.memory)

        class Detector:
            async def spec(self, target):
                return None

            async def survey(self, target, jpeg):
                return [dict(match=True, box_1000=(200, 100, 700, 900))]

            async def verify_closeup(self, target, jpeg, box):
                return dict(match=True)

        count = 0
        original = room.camera

        async def camera():
            nonlocal count
            image, meta = await original()
            count += 1
            return image + bytes([count]), meta

        room.camera = camera
        agent.detector = Detector()
        report = await agent.run()
        self.assertEqual(report['status'], 'completed', report)
        self.assertTrue(report['results'][1]['found'])
        self.assertEqual(report['exploration']['reason'], 'reachable_views_exhausted')
        self.assertEqual(count, 2)
