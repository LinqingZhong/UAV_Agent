"""Behavior regressions for Q1 coverage and continuous waypoint selection."""

import asyncio
import gzip
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from robot_sdk.survey_map import Capture, SavedMap
from test_map_skills import ScanRobot

from uav_agent.exploration import CandidateView, ExplorationMap
from uav_agent.instruction_agent import InstructionAgent
from uav_agent.map_skills import MapSkills
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, InstructionMission, MissionFrame, PlanInbox, Waypoint
from uav_agent.models import InternVL
from uav_agent.robot import (
    RobotProfile,
    RobotSkills,
    SdkRobot,
    SkillError,
    SurveyNotSettled,
    UnconfirmedCorridor,
)
from uav_agent.simulation import FixtureModel, RoomRobot, RoomScene
from uav_agent.web_mission import prepare


class FrontierSuccessorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.memory = MissionMemory(Path(temporary.name))
        self.addCleanup(self.memory.close)
        mission = InstructionMission.parse(
            {'instruction': 'Follow the frontiers', 'exploration': {'strategy': 'frontier'}}
        )
        robot = RoomRobot(mission)
        profile = RobotProfile(
            'SIM', frozenset({'camera', 'waypoint', 'flight', 'map3d'}), frozenset({'room_sim'})
        )
        maps = MapSkills(robot, profile.id, Path(temporary.name))
        maps.capture = Capture(profile.id)
        self.addAsyncCleanup(maps.close)
        self.agent = InstructionAgent(
            RobotSkills(robot, profile, mission, maps=maps),
            FixtureModel(),
            PlanInbox(Assignment(1, 'execute')),
            self.memory,
        )
        self.agent.skills.frame = MissionFrame((0, 0, 0), 0, 1)
        self.agent._continuous_map_key = ('session:1', 0.2)
        self.local_map = {
            'status': 'ready',
            'free_status': 'ready',
            'frame_id': 'world',
            'epoch': 'session:1',
            'free_voxel_m': 0.2,
        }
        self.state = {
            'position': [0.10, 0, 0.75],
            'heading': 0,
            'odom_frame': 'world',
            'battery_fraction': 1,
            'linear_velocity': [0.3, 0, 0],
        }

    async def successor(self, views, *, state=None):
        with (
            patch.object(ExplorationMap, 'candidates', return_value=views),
            patch.object(self.agent.skills, 'read_map', AsyncMock(return_value=self.local_map)),
        ):
            return await self.agent._frontier_successor(
                Waypoint('active', (1.0, 0, 0.75)), state or self.state, 0.75, 0.0
            )

    async def test_rejects_high_score_reverse_candidate_and_uses_forward_alternative(self):
        reverse = CandidateView(Waypoint('reverse', (0.35, 0, 0.75)), 0.65, 1.0, (1, 0))
        forward = CandidateView(Waypoint('forward', (1.65, 0, 0.75)), 0.65, 1.0, (3, 0))
        result = await self.successor([reverse, forward])
        self.assertEqual(result[0].id, 'forward')
        # The selection happens up to 0.95 m before the active goal; a valid future leg may
        # still be outside the current 1.5 m range. Dispatch retains its live range check.
        self.assertGreater(math.dist(self.state['position'], result[0].offset), 1.5)

    async def test_no_aligned_successor_keeps_stop_at_active_goal(self):
        sideways = CandidateView(Waypoint('sideways', (1.0, 0.65, 0.75)), 0.65, 1.0, (2, 1))
        self.assertIsNone(await self.successor([sideways]))
        self.assertEqual(self.agent.exploration.visited, set())
        self.assertEqual(self.agent.exploration.failed_frontier_legs, {})

    async def test_velocity_is_compared_in_world_frame(self):
        self.agent.skills.frame = MissionFrame((4, -2, 0), math.pi / 2, 1)
        forward = CandidateView(Waypoint('forward', (1.65, 0, 0.75)), 0.65, 1.0, (3, 0))
        sideways = CandidateView(Waypoint('sideways', (1.0, -0.65, 0.75)), 0.65, 1.0, (2, -1))
        state = {**self.state, 'linear_velocity': [0, 0.3, 0]}
        self.assertEqual((await self.successor([sideways, forward], state=state))[0].id, 'forward')

    async def test_low_speed_does_not_queue_a_successor(self):
        forward = CandidateView(Waypoint('forward', (1.65, 0, 0.75)), 0.65, 1.0, (3, 0))
        self.assertIsNone(
            await self.successor([forward], state={**self.state, 'linear_velocity': [0.03, 0, 0]})
        )

    def test_blocked_snapshot_is_local_and_preserves_replay_evidence(self):
        self.agent.last_state = self.state
        self.agent.exploration.frontier.free = {(0, 0), (1, 0)}
        self.agent.exploration.visited = {(0, 0)}
        self.agent.exploration.observed_neighbors = {(0, 0): ((1, 0),)}
        result = self.agent._save_frontier_diagnostic(self.local_map, 0.75, 0.0, {'attempts': []})
        self.assertTrue(result['complete'])
        self.assertEqual(result['status'], 'saved')
        self.assertLess(len(json.dumps(result)), 512)
        raw = gzip.decompress((self.memory.directory / result['path']).read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), result['json_sha256'])
        data = json.loads(raw)
        self.assertEqual(data['frontier']['free'], [[0, 0], [1, 0]])
        self.assertEqual(data['exploration']['observed_neighbors'], [[[0, 0], [[1, 0]]]])
        self.assertEqual(data['local_map'], self.local_map)

    def test_snapshot_write_failure_does_not_raise_into_flight_flow(self):
        self.agent.last_state = self.state
        with patch.object(Path, 'write_bytes', side_effect=OSError('disk full')):
            result = self.agent._save_frontier_diagnostic(self.local_map, 0.75, 0.0, {})
        self.assertEqual(result['status'], 'unavailable')
        self.assertFalse(result['complete'])


class FrontierFreshEvidenceRetryTests(unittest.IsolatedAsyncioTestCase):
    async def retry_scenario(
        self, *, failures=1, fresh=True, failure_type=UnconfirmedCorridor, clear_attempts=False, settle=None
    ):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        memory = MissionMemory(Path(temporary.name))
        self.addCleanup(memory.close)
        mission = InstructionMission.parse(
            {'instruction': 'Map this region', 'exploration': {'strategy': 'frontier'}}
        )
        robot = RoomRobot(mission)
        profile = RobotProfile(
            'SIM', frozenset({'camera', 'waypoint', 'flight', 'map3d'}), frozenset({'room_sim'})
        )
        maps = MapSkills(robot, profile.id, Path(temporary.name))
        maps.capture = Capture(profile.id)
        self.addAsyncCleanup(maps.close)
        agent = InstructionAgent(
            RobotSkills(robot, profile, mission, maps=maps),
            FixtureModel(),
            PlanInbox(Assignment(1, 'execute')),
            memory,
        )
        agent.skills.frame = MissionFrame((0, 0, 0), 0, 1)
        agent.skills.flight_owned = True
        agent.map_area_call = {'bounds': 0}
        if settle is not None:
            agent.skills.robot = Mock(spec=SdkRobot)
            agent.skills.robot.supports_transit.return_value = True
            agent.skills.wait_until_settled = settle
        agent.deadline = asyncio.get_running_loop().time() + 10
        state = {
            'position': [0, 0, 0.75],
            'heading': 0,
            'odom_frame': 'world',
            'odom_epoch': 1,
            'battery_fraction': 1,
            'localisation_ok': True,
        }
        # Identical free/occupied geometry on every scan: the accumulated slice cannot grow.
        local_map = {
            'status': 'ready',
            'free_status': 'ready',
            'frame_id': 'world',
            'epoch': 'session:1',
            'free_voxel_m': 0.2,
            'occupied': [],
            'free': [(0.1, 0.1, 0.7)],
        }
        scans = 0
        attempts = 0
        succeeded = False
        attempt_stamps = []
        view = CandidateView(Waypoint('retry_frontier', (0.65, 0, 0.75)), 0.65, 1.0, (1, 0))

        async def read_map():
            nonlocal scans
            scans += 1
            return {**local_map, 'free_stamp_s': scans if fresh else 1}

        def candidates(*args, **kwargs):
            agent.exploration.frontier.free.add((0, 0))
            agent.exploration.frontier_groups = 0 if succeeded else 1
            if clear_attempts:
                agent.exploration.attempted_frontier_legs.clear()
            if succeeded or ((0, 0), view.cell) in agent.exploration.attempted_frontier_legs:
                return []
            return [view]

        async def navigate(*args, **kwargs):
            nonlocal attempts, succeeded
            attempts += 1
            attempt_stamps.append(scans if fresh else 1)
            if attempts <= failures:
                raise failure_type('incomplete LiDAR free-space coverage 0.20 m along the corridor')
            succeeded = True

        with (
            patch.object(agent.skills, 'get_state', AsyncMock(return_value=state)),
            patch.object(agent.skills, 'read_exploration_map', side_effect=read_map),
            patch.object(agent.exploration, 'candidates', side_effect=candidates),
            patch.object(agent, '_navigate_waypoint', side_effect=navigate),
        ):
            result = await agent._explore_continuously(agent.inbox.current)
        return result, attempts, attempt_stamps

    async def test_survey_hold_retries_once_and_does_not_repeat_motion(self):
        for second, reason in (({}, 'frontiers_exhausted'), (SurveyNotSettled({}), 'survey_settle_timeout')):
            settle = AsyncMock(side_effect=[SurveyNotSettled({}), second])
            result, attempts, _ = await self.retry_scenario(failures=0, settle=settle)
            self.assertEqual((result['reason'], attempts, settle.await_count), (reason, 1, 2))

    async def test_transient_corridor_failure_is_rechecked_on_new_scan_without_slice_growth(self):
        result, attempts, stamps = await self.retry_scenario()
        self.assertEqual(attempts, 2)
        self.assertGreater(stamps[1], stamps[0])
        self.assertEqual(result['reason'], 'frontiers_exhausted')

    async def test_same_sensor_scan_does_not_authorize_another_attempt(self):
        result, attempts, _ = await self.retry_scenario(fresh=False, clear_attempts=True)
        self.assertEqual(attempts, 1)
        self.assertEqual(result['reason'], 'exploration_map_unavailable')

    async def test_repeated_corridor_failure_stops_after_three_new_scan_attempts(self):
        result, attempts, stamps = await self.retry_scenario(failures=100, clear_attempts=True)
        self.assertEqual(attempts, 3)
        self.assertEqual(len(set(stamps)), 3)
        self.assertEqual(result['reason'], 'frontiers_blocked')
        self.assertFalse(result['coverage_complete'])

    async def test_permanent_navigation_failure_is_not_retried(self):
        result, attempts, _ = await self.retry_scenario(failures=100, failure_type=SkillError)
        self.assertEqual(attempts, 1)
        self.assertEqual(result['reason'], 'frontiers_blocked')


class ContinuousSurveyBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_return_reserve_stops_coverage_and_saves_after_return_and_landing(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        memory = MissionMemory(directory / 'run')
        self.addCleanup(memory.close)
        scene = RoomScene((-0.4, -0.4, 0), (11.7, 0.4, 1.4), (), None, map_radius_m=1.25)
        mission = InstructionMission.parse(
            {
                'instruction': '开始建图，然后持续探索当前区域，然后保存地图为 budget。',
                'timeout_s': 30,
                'return_time_reserve_s': 10,
                'bounds': {'min_m': scene.lower, 'max_m': scene.upper},
                'takeoff_height_m': 0.95,
                'exploration': {'strategy': 'frontier', 'max_leg_m': 0.85},
            }
        )
        robot = ScanRobot(mission, scene=scene)
        profile = RobotProfile(
            'SIM', frozenset({'camera', 'flight', 'waypoint', 'map3d'}), frozenset({'room_sim'})
        )
        maps = MapSkills(robot, profile.id, directory)
        self.addAsyncCleanup(maps.close)
        model = FixtureModel()
        model.compile_instruction = InternVL('unused').compile_instruction
        model.warm_up = AsyncMock()
        agent = InstructionAgent(
            RobotSkills(robot, profile, mission, maps=maps),
            model,
            PlanInbox(Assignment(1, 'execute')),
            memory,
        )
        await prepare(agent)
        loop = asyncio.get_running_loop()
        clock = loop.time
        # Advance only the exploration budget after one real simulated waypoint.
        # Ten seconds remain on the unchanged hard mission deadline for the return.
        with (
            patch.object(loop, 'time', side_effect=lambda: clock() + (20.2 if robot.routes else 0)),
            patch.object(loop, 'slow_callback_duration', 100),
        ):
            result = await asyncio.wait_for(agent.run(initialized=True), 45)
        self.assertEqual(result['status'], 'inconclusive', result)
        explored = result['results'][1]
        self.assertEqual(explored['reason'], 'return_time_reserve_reached', result)
        self.assertFalse(explored['coverage_complete'])
        self.assertTrue(math.isfinite(agent.deadline))
        self.assertEqual(robot.position, robot.home)
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(
            next(step for step in result['results'] if step['skill'] == 'return_home')['status'], 'completed'
        )
        self.assertEqual(SavedMap.decode((directory / 'budget.uavmap').read_bytes()).source, 'SIM')
        steps = [
            event['data']
            for event in memory.context('SIM', 1000)['recent']
            if event['event'] == 'instruction_step'
        ]
        self.assertEqual([step['skill'] for step in steps[-2:]], ['land', 'save_map'])
        self.assertTrue(steps[-1]['partial_map'])


if __name__ == '__main__':
    unittest.main()
