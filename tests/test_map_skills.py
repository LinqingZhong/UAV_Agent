import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from robot_sdk.survey_map import SavedMap
from robot_sdk.survey_registration import Registrar, apply

from uav_agent.exploration import ExplorationMap
from uav_agent.instruction_agent import InstructionAgent
from uav_agent.map_skills import MapSkillError, MapSkills
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, InstructionMission, MissionFrame, PlanInbox
from uav_agent.models import InternVL, object_name
from uav_agent.robot import RobotProfile, RobotSkills, RobotUnavailable
from uav_agent.simulation import FixtureModel, RoomRobot


def reference():
    # Geometric prior with a pillar matching the room simulator; no target labels.
    floor = [(x / 10, y / 10, 0) for x in range(-10, 31) for y in range(-16, 17)]
    pillar = [(x / 10, y / 10, z / 10) for x in range(6, 13) for y in range(-4, 5) for z in range(13)]
    free = frozenset(
        (x, y, z)
        for x in range(-5, 15)
        for y in range(-8, 8)
        for z in range(2, 7)
        if not (2 <= x <= 6 and -3 <= y <= 2)
    )
    return SavedMap('f' * 32, 'fixture', 'world', np.asarray(floor + pillar), free)


class ScanRobot(RoomRobot):
    def __init__(self, mission):
        super().__init__(mission, step_s=0.001)
        self.session = 'a' * 32
        self.epoch = 1
        self.stamp = 1.0
        self.map_goals = []
        self.scan_points = reference().points

    async def state(self):
        return {**await super().state(), 'localization_session': self.session, 'odom_epoch': self.epoch}

    async def survey_scan(self):
        self.stamp += 1
        return dict(
            status='ready',
            context=dict(session=self.session, frame='world', epoch=self.epoch),
            stamp_s=self.stamp,
            position=list(self.position),
            origin=[*self.position[:2], self.position[2] + 0.1],
            heading=self.heading,
            points=self.scan_points.tolist(),
        )

    async def goal(self, position, yaw, *, turn_only=False, map_context=None):
        if map_context is not None:
            self.map_goals.append(map_context)
        return await super().goal(position, yaw, turn_only=turn_only)


class InstructionFixture(FixtureModel):
    async def compile_instruction(self, instruction):
        return {
            'steps': [
                {'skill': 'load_map', 'map_name': 'room'},
                {'skill': 'find', 'object': 'water bottle'},
                {'skill': 'return_home'},
                {'skill': 'land'},
            ]
        }


class MapSkillsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.mission = InstructionMission.parse(
            dict(
                instruction='Find a water bottle',
                timeout_s=60,
                bounds=dict(min_m=[-1, -1.6, 0], max_m=[3, 1.6, 1.4]),
                exploration=dict(max_actions=40),
            )
        )
        self.robot = ScanRobot(self.mission)
        reference().save(self.directory, 'room')
        self.registrar = Mock()
        self.registrar.locate.return_value = (np.eye(4), '')
        self.registrar.verify.return_value = True
        self.maps = MapSkills(
            self.robot, 'SIM', self.directory, registrar_factory=Mock(return_value=self.registrar)
        )
        self.addAsyncCleanup(self.maps.close)

    async def test_load_export_and_epoch_change_fail_before_motion(self):
        await self.maps.load_map('room')
        self.assertTrue(self.maps.ready)
        self.assertTrue(self.registrar.verify.called)
        result = await self.maps.save_map('copy')
        self.assertEqual(SavedMap.decode(Path(result['path']).read_bytes()).id, 'f' * 32)
        duplicate = await self.maps.save_map('copy')
        self.assertEqual(Path(duplicate['path']).stem, 'copy-2')
        self.assertEqual(self.maps.validate_name('copy', exists=True), Path(duplicate['path']))
        profile = RobotProfile(
            'SIM', frozenset({'camera', 'flight', 'waypoint', 'map3d'}), frozenset({'room_sim'})
        )
        skills = RobotSkills(self.robot, profile, self.mission, maps=self.maps)
        await skills.initialize()
        self.robot.epoch += 1
        with self.assertRaises(RobotUnavailable):
            await skills.takeoff()
        self.assertFalse(self.robot.armed)
        self.assertFalse(self.robot.map_goals)

    async def test_capture_save_import_round_trip_and_stopped_epoch(self):
        await self.maps.start_mapping()
        await asyncio.sleep(0.1)
        self.assertGreater(self.maps.capture.count, 0)
        self.robot.epoch += 1
        self.robot.stamp = 0
        await asyncio.sleep(0.3)
        self.assertIsNotNone(self.maps.capture.stop_reason)
        result = await self.maps.save_map('captured')
        self.assertTrue(Path(result['path']).is_file())
        await self.maps.load_map('captured')
        self.assertEqual(self.maps.context[-1], self.robot.epoch)

    async def test_unconfirmed_alignment_and_unsafe_names_are_rejected(self):
        for name in ('../escape', 'folder/map', 'CON'):
            with self.assertRaises(ValueError):
                self.maps.validate_name(name)
        self.registrar.verify.return_value = False
        self.maps.timeout_s = 0.08
        with self.assertRaisesRegex(MapSkillError, 'timed out'):
            await self.maps.load_map('room')
        self.assertIsNone(self.maps.reference)
        self.assertIsNone(self.maps.transform)

    async def test_two_independent_sessions_convert_to_one_map(self):
        await self.maps.load_map('room')
        peer = ScanRobot(self.mission)
        peer.session = 'b' * 32
        other = MapSkills(peer, 'B', self.directory, registrar_factory=Mock(return_value=self.registrar))
        self.addAsyncCleanup(other.close)
        transform = np.array([[0, -1, 0, 2], [1, 0, 0, -1], [0, 0, 1, 0.3], [0, 0, 0, 1.0]])
        self.registrar.locate.return_value = (transform, '')
        await other.load_map('room')
        np.testing.assert_allclose(apply(other.transform, [0, 0, 1]), [2, -1, 1.3])
        np.testing.assert_allclose(apply(self.maps.transform, [0, 0, 1]), [0, 0, 1])
        other.verified = time.monotonic() - 10
        with self.assertRaises(MapSkillError):
            other.check_context(await peer.state())
        self.maps.check_context(await self.robot.state())

    async def test_saved_topology_scores_only_live_eligible_views(self):
        await self.maps.load_map('room')
        exploration = ExplorationMap(self.mission)
        frame = MissionFrame((0, 0, 0), 0, 1)
        await self.robot.command('takeoff', height_m=0.95)
        state = await self.robot.state()
        exploration.visited.add((0, 0))
        guide = self.maps.guidance(frame, state, exploration, 0.95)
        self.assertIsNotNone(guide)
        live = await self.robot.local_map()
        candidates = exploration.candidates(frame, state, live, 0.95, map_guidance=guide)
        self.assertTrue(candidates)
        self.assertTrue(any(item.saved_map_distance_m is not None for item in candidates))
        # A new live obstacle overrides the historical prior even if its direction scores well.
        live['occupied'] = [frame.to_world(item.waypoint.offset) for item in candidates]
        blocked = exploration.candidates(frame, state, live, 0.95, map_guidance=guide)
        self.assertFalse(
            {item.waypoint.offset for item in candidates} & {item.waypoint.offset for item in blocked}
        )

    async def test_instruction_search_reuses_saved_map_and_finishes_grounded(self):
        memory = MissionMemory(self.directory / 'run')
        self.addCleanup(memory.close)
        profile = RobotProfile(
            'SIM', frozenset({'camera', 'flight', 'waypoint', 'map3d'}), frozenset({'room_sim'})
        )
        agent = InstructionAgent(
            RobotSkills(self.robot, profile, self.mission, maps=self.maps),
            InstructionFixture(),
            PlanInbox(Assignment(1, 'execute')),
            memory,
        )
        result = await asyncio.wait_for(agent.run(), 40)
        self.assertEqual(result['status'], 'found', result)
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertTrue(self.robot.map_goals)
        self.assertTrue(all(goal['session'] == self.robot.session for goal in self.robot.map_goals))
        selected = [
            item['data']['candidate'] if 'candidate' in item['data'] else item['data']
            for item in memory.context('SIM', 500)['recent']
            if item['event'] == 'view_selected'
        ]
        self.assertTrue(any('saved_map_distance_m' in item for item in selected))
        self.assertEqual(self.robot.metrics()['clearance_violations'], 0)
        self.assertIsNone(self.maps._task)

    async def test_instruction_can_load_a_map_saved_earlier_in_the_same_run(self):
        memory = MissionMemory(self.directory / 'capture-run')
        self.addCleanup(memory.close)
        model = InstructionFixture()

        async def compile_instruction(instruction):
            return {
                'steps': [
                    {'skill': 'start_mapping'},
                    {'skill': 'takeoff'},
                    {'skill': 'wait', 'seconds': 0.1},
                    {'skill': 'save_map', 'map_name': 'new-room'},
                    {'skill': 'load_map', 'map_name': 'new-room'},
                    {'skill': 'land'},
                ]
            }

        model.compile_instruction = compile_instruction
        profile = RobotProfile(
            'SIM', frozenset({'camera', 'flight', 'waypoint', 'map3d'}), frozenset({'room_sim'})
        )
        agent = InstructionAgent(
            RobotSkills(self.robot, profile, self.mission, maps=self.maps),
            model,
            PlanInbox(Assignment(1, 'execute')),
            memory,
        )
        result = await agent.run()
        self.assertEqual(result['status'], 'completed', result)
        self.assertTrue((self.directory / 'new-room.uavmap').is_file())
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertIsNone(self.maps._task)


class MapInstructionTests(unittest.TestCase):
    def test_registration_deadline_is_checked_before_loading_the_native_library(self):
        registrar = Registrar(np.zeros((200, 3)))
        with self.assertRaisesRegex(ValueError, 'time budget'):
            registrar.locate(np.zeros((200, 3)), deadline=time.monotonic() - 1)
        self.assertIsNone(registrar.o3d)

    def test_model_explanation_does_not_become_the_visual_target(self):
        for text in (
            '<object>blue water bottle</object>',
            'The requested object is a "blue water bottle".',
            'The requested object is a blue water bottle.',
        ):
            self.assertEqual(object_name(text), 'blue water bottle')

    def test_local_model_compiles_map_skills_without_generating_paths(self):
        model = InternVL('unused')
        result = model._compile_instruction('load map room, then find a water bottle, finally return home')
        self.assertEqual(result['steps'][0], {'skill': 'load_map', 'map_name': 'room'})
        result = model._compile_instruction('开始建图，然后悬停2秒，然后保存地图为 corridor')
        self.assertEqual([step['skill'] for step in result['steps']], ['start_mapping', 'wait', 'save_map'])
        self.assertEqual(result['steps'][-1]['map_name'], 'corridor')
