import asyncio
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from uav_agent.exploration import CandidateView, ExplorationMap
from uav_agent.free_space import FreeSpace
from uav_agent.instruction_agent import InstructionAgent
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, InstructionMission, MissionFrame, PlanInbox, Waypoint
from uav_agent.robot import RobotProfile, RobotSkills
from uav_agent.simulation import FixtureModel, Obstacle, RoomRobot, RoomScene
from uav_agent.visibility import CameraCoverage


def profile():
    path = Path(__file__).resolve().parents[1] / 'examples' / 'harness_owl01.json'
    return InstructionMission.parse(json.loads(path.read_text(encoding='utf-8'))['mission'])


class VisibilityTests(unittest.TestCase):
    def setUp(self):
        self.mission = profile()
        self.frame = MissionFrame((0, 0, 0), 0, 1)
        self.ex = ExplorationMap(self.mission, camera=CameraCoverage())
        self.local = dict(
            status='ready',
            frame_id='world',
            free_voxel_m=0.2,
            free_status='ready',
            free=[(x / 10, y / 10, 0.9) for x in range(-5, 24, 2) for y in range(-9, 34, 2)],
            occupied=[(1.1, y / 10, 0.9) for y in range(-1, 3)],
        )
        self.start = (0, 0, 0.9)
        self.side = (0.65, 1.3, 0.9)
        for yaw in range(0, 360, 45):
            self.ex.mark_observed(self.start, yaw, self.frame, self.local)

    def choices(self, point, yaw, trace):
        state = dict(position=point, heading=math.radians(yaw))
        return self.ex.candidates(self.frame, state, self.local, 0.9, trace=trace)

    def test_side_look_uses_measured_pose_and_only_a_frame_retires_the_shadow(self):
        self.assertEqual(len(self.ex.looked), 8)
        self.assertIn((7, 0), self.ex.camera.pending)
        self.ex.mark_observed(self.side, 0, self.frame, self.local)
        trace = {}
        before = self.ex.camera.pending.copy()
        (view,) = self.choices(self.side, 0, trace)
        self.assertEqual(trace['branch'], 'occlusion_turn')
        self.assertEqual(view.waypoint.offset, self.side)
        self.assertTrue(-65 < view.waypoint.yaw_deg < -25)
        self.assertNotEqual(view.orientation, self.ex.direction(0))
        self.assertEqual(self.ex.camera.pending, before)
        self.ex.mark_observed(self.side, view.waypoint.yaw_deg, self.frame, self.local)
        self.assertIn((7, 0), self.ex.camera.checked)
        self.assertNotIn((7, 0), self.ex.camera.pending)
        self.assertNotIn(
            view.waypoint.id, [v.waypoint.id for v in self.choices(self.side, view.waypoint.yaw_deg, {})]
        )

    def test_edge_rows_and_new_sight_lines_keep_live_corridor_checks(self):
        trace = {}
        views = self.choices(self.start, 0, trace)
        self.assertEqual(trace['branch'], 'occlusion_view')
        self.assertIn([0.0, -0.5, 'eligible'], trace['grid'])
        self.assertTrue(views)
        for view in views:
            self.assertTrue(self.ex.contains_view(view.waypoint.offset))
            self.assertTrue(FreeSpace(self.local).supports_leg(self.start, view.waypoint.offset))
            self.assertLessEqual(view.distance_m, self.mission.max_leg_m)
            self.assertGreater(view.revealed_cells, 0)
        self.local['free'] = [(0, 0, 0.9)]
        self.assertFalse(self.choices(self.start, 0, {}))

    def test_rejected_turn_does_not_repeat_or_clear_evidence(self):
        self.ex.mark_observed(self.side, 90, self.frame, self.local)
        (view,) = self.choices(self.side, 90, {})
        self.ex.failed_looks.add((view.cell, view.orientation))
        self.assertNotIn(view.waypoint.id, [v.waypoint.id for v in self.choices(self.side, 90, {})])
        self.assertIn((7, 0), self.ex.camera.pending)

    def test_lost_lidar_return_at_same_pose_does_not_clear_shadow(self):
        self.ex.mark_observed(self.start, 0, self.frame, {**self.local, 'occupied': []})
        self.assertIn((7, 0), self.ex.camera.pending)

    def test_occlusion_search_requires_frontier_and_a_boolean(self):
        for strategy, flag in [('heuristic', True), ('frontier', 'true')]:
            with self.assertRaisesRegex(ValueError, 'occlusion_aware'):
                InstructionMission.parse(
                    {
                        'instruction': 'find a sign',
                        'exploration': {'strategy': strategy, 'occlusion_aware': flag},
                    }
                )

    def test_wrong_height_and_empty_space_do_not_create_occlusions(self):
        self.local['occupied'] = [(1.1, 0, 0.05)]
        ex = ExplorationMap(self.mission, camera=CameraCoverage())
        ex.mark_observed(self.start, 0, self.frame, self.local)
        self.assertFalse(ex.camera.pending)


class SearchFlightTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        mission = profile()
        scene = RoomScene(
            mission.lower,
            mission.upper,
            (Obstacle(1.1, -0.1, 1.4, 0.2, 1.1),),
            (1.85, 0.1, 0.9),
            visibility_m=2.35,
        )
        self.robot = RoomRobot(mission, scene=scene, step_s=0.001)
        model = FixtureModel()
        model.compile_instruction = AsyncMock(
            return_value={
                'steps': [
                    {'skill': 'find', 'object': 'blue bottle'},
                    {'skill': 'return_home'},
                    {'skill': 'land'},
                ]
            }
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        memory = MissionMemory(Path(directory.name))
        self.addCleanup(memory.close)
        robot_profile = RobotProfile(
            'SIM', frozenset({'flight', 'waypoint', 'camera', 'map3d'}), frozenset({'room_sim'})
        )
        self.agent = InstructionAgent(
            RobotSkills(self.robot, robot_profile, mission),
            model,
            PlanInbox(Assignment(1, 'execute')),
            memory,
        )

    async def test_detects_occluded_object_and_returns(self):
        result = await asyncio.wait_for(self.agent.run(), 20)
        self.assertEqual(result['status'], 'found', result)
        self.assertEqual(result['results'][0]['status'], 'found')
        self.assertEqual(self.robot.position, self.robot.home)
        self.assertEqual(self.robot.metrics()['clearance_violations'], 0)
        self.assertEqual(result['cleanup'], 'grounded')
        events = self.agent.memory.context('SIM', 200)['recent']
        selected = [ev['data'] for ev in events if ev['event'] == 'view_selected']
        self.assertGreater(selected[0]['expected_occluded_cells'], 0)
        self.assertLess(selected[0]['yaw_deg'], 0)

    async def test_photo_uses_a_new_camera_frame_after_sidestep(self):
        model = self.agent.model
        model.compile_instruction.return_value['steps'][0] = {
            'skill': 'photograph_object',
            'object': 'blue bottle',
            'approach': False,
        }

        async def inspect(target, observation, **kwargs):
            return await model.detect(target, observation)

        model.frame_object = inspect
        result = await asyncio.wait_for(self.agent.run(), 20)
        self.assertEqual(result['status'], 'completed', result.get('error'))
        (photo,) = result['captures']
        self.assertGreater(photo['observer_pose_m'][1], 0.5)
        self.assertLess(photo['heading_rad'], 0)
        self.assertTrue((self.agent.memory.directory / photo['file']).is_file())
        self.assertEqual(self.robot.position, self.robot.home)
        self.assertEqual(result['cleanup'], 'grounded')

    async def test_edge_reserves_time_before_committing_to_next_leg(self):
        agent = self.agent
        await agent.compile()
        self.assertEqual(agent.mission.return_time_reserve_s, 30)
        await agent.skills.initialize()
        await agent.skills.takeoff()
        try:
            state = await self.robot.state()
            agent.deadline = asyncio.get_running_loop().time() + 40
            self.assertFalse(agent._search_reserve_reached(agent.inbox.current, state))
            view = CandidateView(Waypoint('far', (0, 1.3, 0.9)), 1.3, None, (0, 2))
            self.assertTrue(agent._search_reserve_reached(agent.inbox.current, state, view))
            self.assertEqual(agent._return_reason, 'return_time_reserve_reached')
            self.assertFalse(self.robot.routes)
        finally:
            await self.robot.command('land')
