"""Go2-only area coverage, admission and obstacle-detour regressions."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from robot_sdk.go2.motion import target
from robot_sdk.go2.navigation import GroundGrid, inside_region

from uav_agent.go2 import compile_ground
from uav_agent.go2_exploration import GroundExplorer
from uav_agent.go2_home import compare_home, rotation
from uav_agent.memory import MissionMemory
from uav_agent.mission import InstructionMission
from uav_agent.simulation import ROOM, Go2RoomRobot, Obstacle, RoomScene


class GroundPlanning(unittest.TestCase):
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
        self.assertEqual(compile_ground('导航到(2,3,朝向-90度)', 'Dog')[0].yaw_deg, -90)
        self.assertEqual(compile_ground('相对航点(0.4,-0.2)', 'Dog')[0].offset, (0.4, -0.2, 0))
        for bad in (
            '区域搜索树',
            '全局搜索树(-1,-1,1,1)',
            '区域建图(1,1,3,4)，保存为 X',
            '全局建图',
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

    async def test_budget_saves_partial_without_claiming_completion(self):
        room = self.room('全局建图，返回起点，保存地图 Budget', actions=5)
        report = await room.agent(self.memory).run()
        self.assertEqual(report['status'], 'blocked', report)
        self.assertFalse(report['exploration']['complete'])
        self.assertEqual(report['exploration']['reason'], 'action_budget')
        self.assertTrue(report['results'][-1]['recovery'])
        self.assertTrue((self.memory.directory / 'maps/Budget.uavmap').is_file())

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
