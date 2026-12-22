import asyncio
import io
import json
import tempfile
import time
import unittest
from contextlib import closing, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from robot_sdk.fleet import agent_profile_paths
from robot_sdk.survey_map import SavedMap
from robot_sdk.survey_registration import Registrar, apply

from uav_agent.cli import main, read_json
from uav_agent.cloud_vision import CloudVisionDetector
from uav_agent.edge import PlanChanged
from uav_agent.exploration import CandidateView, CorridorRecovery, ExplorationMap
from uav_agent.instruction_agent import InstructionAgent
from uav_agent.map_skills import MapSkillError, MapSkills
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, InstructionMission, MissionFrame, PlanInbox, Waypoint
from uav_agent.models import InternVL, object_name
from uav_agent.robot import (
    RobotProfile,
    RobotSkills,
    RobotUnavailable,
    SdkRobot,
    SkillError,
    SurveyPlanRejected,
    UnconfirmedCorridor,
)
from uav_agent.saved_search import SavedSearchPlane
from uav_agent.simulation import DOORWAY, FixtureModel, Obstacle, RoomRobot, RoomScene
from uav_agent.web_mission import WebProfile, prepare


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
    def __init__(self, mission, *, scene=None):
        super().__init__(mission, step_s=0.001, scene=scene)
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

    def test_saved_search_routes_to_remote_view_through_live_short_legs(self):
        mission = replace(self.mission, spacing_m=0.6, max_leg_m=0.7)
        exploration = ExplorationMap(mission)
        cells = {(x, 0) for x in range(13)}
        plane = SavedSearchPlane(
            0.2, cells, cells, lambda p: (round(p[0] / 0.2), round(p[1] / 0.2)), {(i, 0) for i in range(5)}
        )
        for x in range(4):
            for yaw in range(0, 360, 90):
                exploration.mark_observed((0.6 * x, 0, 0.9), yaw)
        frame = MissionFrame((0, 0, 0), 0, 1)
        state = {'position': [0, 0, 0.9], 'heading': 0}
        local = {'status': 'ready', 'frame_id': 'world', 'occupied': []}

        def candidates():
            return exploration.candidates(frame, state, local, 0.9, map_guidance=plane)

        (view,) = candidates()
        self.assertTrue(view.transit)
        self.assertEqual(view.waypoint.offset, (0.6, 0, 0.9))
        self.assertEqual(view.saved_map_goal_m, (2.4, 0, 0.9))
        self.assertAlmostEqual(view.saved_map_distance_m, 1.8)
        exploration.transit_since_view.add(((0, 0), (1, 0)))
        self.assertFalse(candidates())
        exploration.transit_since_view.clear()
        local['occupied'] = [(0.4, 0, 0.9)]
        self.assertFalse(candidates())

    def cloud_agent(self, prefix):
        config = read_json(Path(__file__).resolve().parents[1] / 'examples' / 'harness_owl01.json')
        mission = InstructionMission.parse(config['mission'])
        mission = replace(
            mission, instruction=prefix + '寻找红色水瓶并拍照，最后返回起点并降落。', max_actions=4
        )
        self.robot.mission = mission
        memory = MissionMemory(self.directory / 'cloud')
        self.addCleanup(memory.close)
        profile = RobotProfile(
            'SIM', frozenset({'camera', 'flight', 'waypoint', 'map3d'}), frozenset({'room_sim'})
        )
        model = InstructionFixture()
        model.compile_instruction = InternVL('unused').compile_instruction
        model.frame_object = AsyncMock(side_effect=AssertionError('no candidate for framing'))
        cloud = AsyncMock()
        cloud.complete.return_value = {'objects': []}
        return InstructionAgent(
            RobotSkills(self.robot, profile, mission, maps=self.maps),
            model,
            PlanInbox(Assignment(1, 'execute')),
            memory,
            open_detector=CloudVisionDetector(cloud),
            overview=config['cloud_vision']['overview'],
        )

    async def run_cloud_miss(self, prefix=''):
        agent = self.cloud_agent(prefix)
        # The simulated ring itself takes longer than this frontier allowance.
        agent.overview['frontier_max_s'] = 1.5
        result = await asyncio.wait_for(agent.run(), 30)
        self.assertEqual(result['cleanup'], 'grounded', result)
        self.assertEqual(result['status'], 'inconclusive', result)
        self.assertEqual(result['initial_scan_actions'], 16)
        self.assertEqual(agent.mission.return_time_reserve_s, 30)
        self.assertLessEqual(result['exploration_actions'], 4)
        events = agent.memory.context('SIM', 500)['recent']
        names = [item['event'] for item in events]
        self.assertLess(names.index('initial_search_scan_completed'), names.index('search_mode_selected'))
        self.assertLess(names.index('search_mode_selected'), names.index('view_selected'))
        self.assertEqual(events[names.index('search_mode_selected')]['data']['remaining_actions'], 4)
        self.assertEqual(self.robot.metrics()['clearance_violations'], 0)
        return result, events

    async def test_cloud_miss_uses_given_map_without_running_second_survey(self):
        result, events = await self.run_cloud_miss('起飞，使用地图 room，')
        self.assertEqual(result['search_mode'], 'saved_map')
        names = [item['event'] for item in events]
        self.assertLess(names.index('area_mapped'), names.index('view_selected'))
        self.assertEqual(
            [s['data']['skill'] for s in events if s['event'] == 'instruction_step'][:2],
            ['load_map', 'takeoff'],
        )
        self.assertTrue(
            any(e['event'] == 'view_selected' and e['data'].get('saved_map_goal_m') for e in events)
        )
        self.assertFalse(
            {'search_mapping_started', 'search_map_saved', 'object_overview_done'}
            & {e['event'] for e in events}
        )
        self.assertTrue(self.robot.map_goals)

    async def test_cloud_miss_maps_while_searching_and_saves_after_landing(self):
        result, events = await self.run_cloud_miss()
        self.assertEqual(result['search_mode'], 'live_mapping')
        names = [item['event'] for item in events]
        self.assertLess(names.index('search_mapping_started'), names.index('view_selected'))
        self.assertLess(names.index('view_selected'), names.index('area_mapped'))
        self.assertEqual(events[names.index('area_mapped')]['data']['keyframes'], 9)
        saved = events[names.index('search_map_saved')]['data']
        self.assertGreater(
            names.index('search_map_saved'),
            max(
                i
                for i, e in enumerate(events)
                if e['event'] == 'instruction_step' and e['data']['skill'] == 'land'
            ),
        )
        self.assertTrue(saved['partial'])
        self.assertGreater(len(SavedMap.decode(Path(saved['path']).read_bytes()).free), 0)
        self.assertIsNone(self.maps._task)

    async def test_first_corridor_recovers_after_cooldown_across_cloud_steps(self):
        agent = self.cloud_agent('')
        agent.overview['object_pass'] = False
        local_map = self.robot.local_map
        preview = agent.skills._verify_free_leg
        rejected = []
        accepted = []

        async def lidar():
            local = await local_map()
            if rejected and time.monotonic() - rejected[0] < 3.05:
                # Fresh scans are arriving, but the first 10 cm are not yet covered.
                return {**local, 'free': [[10, 10, 0.9]]}
            return local

        async def reject_first(local, state, start, end, clearance):
            if not rejected:
                rejected.append(time.monotonic())
                agent._map_deadline = asyncio.get_running_loop().time() + 0.5
                return await preview(await lidar(), state, start, end, clearance)
            result = await preview(local, state, start, end, clearance)
            accepted.append(time.monotonic())
            return result

        self.robot.local_map = lidar
        agent.skills._verify_free_leg = reject_first
        result = await asyncio.wait_for(agent.run(), 25)
        self.assertEqual(result['cleanup'], 'grounded', result)
        self.assertTrue(accepted)
        self.assertGreaterEqual(accepted[0] - rejected[0], 3.0)
        events = agent.memory.context('SIM', 500)['recent']
        names = [e['event'] for e in events]
        self.assertEqual(names.count('view_corridor_unconfirmed'), 1)
        self.assertEqual(events[names.index('view_corridor_unconfirmed')]['data']['remaining_actions'], 4)
        self.assertLess(names.index('view_corridor_unconfirmed'), names.index('area_mapped'))
        self.assertLess(names.index('area_mapped'), names.index('search_corridor_replan'))
        self.assertGreater(events[names.index('search_corridor_replan')]['data']['fresh_scans'], 0)
        self.assertTrue(
            any(
                e['event'] == 'waypoint_submitted'
                and not e['data']['turn_only']
                and e['data']['waypoint'] != 'home'
                for e in events
            )
        )
        self.assertEqual(self.robot.metrics()['clearance_violations'], 0)

    async def test_repeated_scan_does_not_reopen_failed_corridor_or_report_exhaustion(self):
        agent = self.cloud_agent('')
        agent.overview['object_pass'] = False
        local_map = self.robot.local_map

        async def frozen():
            return {**await local_map(), 'free_stamp_s': 1.0}

        self.robot.local_map = frozen
        rejection = UnconfirmedCorridor('missing scan coverage', free_stamp_s=1.0)
        agent.skills._verify_free_leg = AsyncMock(side_effect=rejection)
        with patch.object(CorridorRecovery, 'WINDOW_S', 0.8), patch.object(CorridorRecovery, 'RETRY_S', 0.1):
            result = await asyncio.wait_for(agent.run(), 20)
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(result['status'], 'inconclusive')
        self.assertEqual(result['exploration_actions'], 0)
        self.assertEqual(result['results'][1]['reason'], 'search_corridor_unconfirmed')
        agent.skills._verify_free_leg.assert_awaited_once()
        events = agent.memory.context('SIM', 500)['recent']
        self.assertTrue(any(e['event'] == 'search_corridor_wait' for e in events))
        self.assertFalse(any(e['event'] == 'search_corridor_replan' for e in events))

    def test_short_recovery_leg_checks_live_corridor_bounds_and_saved_topology(self):
        mission = replace(
            self.mission,
            spacing_m=0.65,
            max_leg_m=1.5,
            require_observed_free=True,
            lower=(-0.4, -0.4, 0),
            upper=(1.6, 0.4, 1.4),
            exploration_strategy='frontier',
        )
        exploration = ExplorationMap(mission)
        start = (0, 0, 0.9)
        for heading in range(0, 360, 90):
            exploration.mark_observed(start, heading)
        frame = MissionFrame((0, 0, 0), 0, 1)
        state = {'position': start, 'heading': 0}
        local = dict(
            status='ready',
            frame_id='world',
            free_status='ready',
            free_voxel_m=0.2,
            occupied=[],
            free=[(x / 5, y / 5, 0.9) for x in range(3) for y in range(-2, 3)],
        )
        rejected = CandidateView(
            Waypoint('frontier_2_0', (1.3, 0, 0.9), 0),
            1.3,
            1.0,
            (2, 0),
            saved_map_goal_m=(1.3, 0, 0.9),
            saved_map_distance_m=0.0,
        )
        exploration.recovery = CorridorRecovery()
        exploration.recovery.reject(rejected, 1.0)

        def candidates(guide=None):
            return exploration.candidates(frame, state, local, 0.9, map_guidance=guide)

        (view,) = candidates()
        self.assertLess(view.distance_m, 0.65)
        self.assertTrue(exploration.contains_view(view.waypoint.offset))
        self.assertNotEqual(view.cell, (0, 0))
        cells = {(x, 0) for x in range(7)}
        plane = SavedSearchPlane(0.2, cells, cells, lambda p: (int(p[0] * 5), round(p[1] * 5)), {(2, 0)})
        (saved,) = candidates(plane)
        self.assertEqual(saved.saved_map_goal_m, rejected.saved_map_goal_m)
        plane.traversable.remove((1, 0))
        self.assertFalse(candidates(plane))
        local['occupied'] = [(0.25, 0, 0.9)]
        self.assertFalse(candidates())
        local.update(occupied=[], free=[(5, 5, 0.9)])
        self.assertFalse(candidates())

    def test_corridor_replan_prefers_a_reachable_side_view_and_distinguishes_exhaustion(self):
        mission = replace(self.mission, spacing_m=0.65, max_leg_m=1.5, require_observed_free=True)
        exploration = ExplorationMap(mission)
        state = {'position': (0, 0, 0.9), 'heading': 0}
        frame = MissionFrame((0, 0, 0), 0, 1)
        for yaw in range(0, 360, 90):
            exploration.mark_observed(state['position'], yaw)
        local = dict(
            status='ready',
            frame_id='world',
            free_status='ready',
            free_voxel_m=0.2,
            free=[(x / 5, y / 5, 0.9) for x in range(-1, 1) for y in range(0, 8)],
            occupied=[],
        )
        rejected = CandidateView(Waypoint('frontier_1_2', (0.65, 1.3, 0.9), 90), 1.45, 1.2, (1, 2))
        exploration.recovery = CorridorRecovery()
        exploration.recovery.reject(rejected, 1)
        views = exploration.candidates(frame, state, local, 0.9)
        self.assertTrue(views)
        self.assertTrue(all(v.cell[0] == 0 and v.cell[1] > 0 for v in views))
        self.assertFalse(any(v.waypoint.id.startswith('rescan_') for v in views))
        exploration.recovery = None
        exploration.mission = replace(mission, lower=(-0.2, -0.2, 0), upper=(0.2, 0.2, 1.4))
        self.assertFalse(exploration.candidates(frame, state, local, 0.9))
        self.assertFalse(exploration.departure_gap)

    async def test_operator_can_cancel_while_waiting_for_search_scans(self):
        agent = self.cloud_agent('')
        agent.deadline = asyncio.get_running_loop().time() + 60
        agent.exploration.recovery = CorridorRecovery()
        task = asyncio.create_task(agent._wait_for_search_scan(agent.inbox.current, False))
        await asyncio.sleep(0)
        self.assertTrue(agent.exploration.recovery.waiting)
        agent.inbox.publish(Assignment(2, 'cancel'))
        with self.assertRaises(PlanChanged):
            await task
        self.assertEqual(agent.actions, 0)
        self.assertFalse(self.robot.armed)

    async def test_scan_stops_at_return_reserve_and_finishes_instead_of_blocking(self):
        agent = self.cloud_agent('起飞，')
        state = self.robot.state

        async def low_charge():
            # The OWL telemetry can represent 30% just above 0.30.
            return {**await state(), 'battery_fraction': 0.300000012 if self.robot.airborne else 0.32}

        self.robot.state = low_charge
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'inconclusive', result)
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(result['initial_scan_actions'], 0)
        self.assertIsNone(result['search_mode'])
        self.assertEqual(result['results'][1]['reason'], 'return_battery_reserve_reached')
        self.assertEqual([s['status'] for s in result['results'][-2:]], ['completed', 'completed'])
        events = [e['event'] for e in agent.memory.context('SIM', 500)['recent']]
        self.assertLess(events.index('initial_scan_battery_warning'), events.index('takeoff_started'))
        self.assertNotIn('waypoint_submitted', events)

    async def test_failed_map_alignment_never_falls_back_to_unmapped_flight(self):
        agent = self.cloud_agent('起飞，加载地图 room，然后')
        self.registrar.verify.return_value = False
        self.maps.timeout_s = 0.08
        result = await asyncio.wait_for(agent.run(), 5)
        self.assertNotIn(result['status'], ('completed', 'found'))
        self.assertIsNone(result['search_mode'])
        self.assertFalse(self.robot.armed)
        self.assertFalse(self.robot.map_goals)
        self.assertFalse(agent.skills.flight_owned)
        self.assertEqual(agent.scan_actions, 0)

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


class FrontierSurveyTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_console_profiles_survey_and_save_with_frontier(self):
        root = Path(__file__).resolve().parents[1]
        inventory = root / 'robot' / 'fleet.json'
        instruction = '开始建图，然后巡视三个视点，然后保存地图为 corridor，最后返回起点并降落。'
        model = FixtureModel()
        model.compile_instruction = InternVL('unused').compile_instruction
        model.warm_up = AsyncMock()
        model.describe = AsyncMock(return_value='The room and doorway are visible.')
        models = {}
        paths = agent_profile_paths(inventory, read_json(inventory), [])
        profiles = [WebProfile(path, models) for path in paths]
        model.detector = None
        self.assertEqual({profile.device for profile in profiles}, {'OWL-01', 'OWL-02'})

        for profile in profiles:
            with self.subTest(device=profile.device), tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                with closing(MissionMemory(directory / 'run')) as memory:
                    with patch.object(profile, 'new_model', return_value=(model, None)):
                        agent = profile.agent(('127.0.0.1', 1, 'fixture'), 'run', instruction, memory)
                    self.assertEqual(agent.mission.exploration_strategy, 'frontier')
                    self.assertTrue(agent.skills.robot.include_free)
                    self.assertEqual(agent.skills.maps.directory, root / 'maps' / 'survey')

                    robot = ScanRobot(agent.mission, scene=DOORWAY)
                    agent.skills.robot = robot
                    agent.skills.maps.robot = robot
                    agent.skills.maps.directory = directory
                    agent.skills.profile = replace(
                        agent.skills.profile, allowed_backends=frozenset({'room_sim'})
                    )

                    occupied_map = {'status': 'ready', 'frame_id': 'world', 'occupied': []}
                    with patch.object(robot, 'local_map', return_value=occupied_map):
                        with self.assertRaisesRegex(SkillError, 'needs current observed free space'):
                            await prepare(agent)
                    self.assertFalse(agent.skills.motion_attempted)

                    await prepare(agent)
                    self.assertEqual(agent.steps[1].count, 3)
                    result = await asyncio.wait_for(agent.run(initialized=True), 15)
                    self.assertEqual(result['status'], 'completed', result)
                    self.assertEqual(
                        [step['skill'] for step in result['results']],
                        ['start_mapping', 'survey', 'save_map', 'return_home', 'land'],
                    )
                    self.assertEqual(len(result['results'][1]['views']), 3)
                    events = memory.context(profile.device, 1000)['recent']
                    self.assertTrue(
                        any(
                            item['event'] == 'view_selected'
                            and item['data'].get('frontier_unknown_cells', 0) > 0
                            for item in events
                        )
                    )
                    saved = SavedMap.decode((directory / 'corridor.uavmap').read_bytes())
                    self.assertEqual(saved.source, profile.device)
                    self.assertEqual(robot.position, robot.home)
                    self.assertEqual(result['cleanup'], 'grounded')


class ContinuousSurveyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.memory = MissionMemory(self.directory / 'run')
        self.addCleanup(self.memory.close)

    def agent(self, *, length=11.7, half_width=0.4, strategy='frontier', bounded=True):
        scene = RoomScene((-0.4, -half_width, 0), (length, half_width, 1.4), (), None, map_radius_m=1.25)
        raw = {
            'instruction': '开始建图，然后持续探索当前区域，然后保存地图为 corridor。',
            'timeout_s': 150,
            'takeoff_height_m': 0.95,
            'exploration': {'strategy': strategy, 'max_leg_m': 0.85, 'max_actions': 24},
        }
        if bounded:
            raw['bounds'] = {'min_m': scene.lower, 'max_m': scene.upper}
        mission = InstructionMission.parse(raw)
        robot = ScanRobot(mission, scene=scene)
        profile = RobotProfile(
            'SIM', frozenset({'camera', 'flight', 'waypoint', 'map3d'}), frozenset({'room_sim'})
        )
        model = FixtureModel()
        model.compile_instruction = InternVL('unused').compile_instruction
        model.warm_up = AsyncMock()
        maps = MapSkills(robot, profile.id, self.directory)
        self.addAsyncCleanup(maps.close)
        agent = InstructionAgent(
            RobotSkills(robot, profile, mission, maps=maps),
            model,
            PlanInbox(Assignment(1, 'execute')),
            self.memory,
        )
        return agent, robot

    def assert_saved_after_landing(self, result, reason):
        self.assertEqual(result['status'], 'inconclusive', result)
        self.assertEqual(result['results'][1]['reason'], reason)
        self.assertFalse(result['results'][1]['coverage_complete'])
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(SavedMap.decode((self.directory / 'corridor.uavmap').read_bytes()).source, 'SIM')
        steps = [
            item['data']['skill']
            for item in self.memory.context('SIM', 1000)['recent']
            if item['event'] == 'instruction_step'
        ]
        self.assertLess(steps.index('land'), steps.index('save_map'))

    async def test_control_boundary_failure_ends_exploration_and_saves_after_landing(self):
        agent, robot = self.agent()
        await prepare(agent)
        wait = agent.skills.wait_waypoint
        calls = 0

        async def fail_first_leg(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RobotUnavailable('height boundary exceeded', reason='trajectory_bounds_violation')
            return await wait(*args, **kwargs)

        with patch.object(agent.skills, 'wait_waypoint', side_effect=fail_first_leg):
            result = await asyncio.wait_for(agent.run(initialized=True), 15)
        self.assert_saved_after_landing(result, 'trajectory_bounds_violation')
        self.assertEqual(robot.position, robot.home)
        submissions = [
            e['data']['waypoint']
            for e in self.memory.context('SIM', 1000)['recent']
            if e['event'] == 'waypoint_submitted'
        ]
        self.assertEqual(sum(name.startswith('frontier_') for name in submissions), 1)

    async def test_continuous_survey_exceeds_all_fixed_survey_limits(self):
        agent, robot = self.agent()
        await prepare(agent)
        self.assertEqual([step.skill for step in agent.steps[-2:]], ['return_home', 'land'])
        loop = asyncio.get_running_loop()
        clock = loop.time
        started = clock()
        elapsed_before_goal = []
        goal = robot.goal

        async def goal_with_clock_jump(*args, **kwargs):
            elapsed_before_goal.append(loop.time() - started)
            return await goal(*args, **kwargs)

        with (
            patch.object(loop, 'time', side_effect=lambda: clock() + (151 if robot.routes else 0)),
            patch.object(loop, 'slow_callback_duration', 200),
            patch.object(robot, 'goal', side_effect=goal_with_clock_jump),
        ):
            result = await asyncio.wait_for(agent.run(initialized=True), 200)

        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(result['results'][1]['reason'], 'frontiers_exhausted')
        self.assertEqual(result['results'][1]['remaining_unknown_cells'], 0)
        self.assertGreater(result['results'][1]['view_count'], 3)
        self.assertGreater(result['exploration_actions'], 24)
        self.assertGreater(elapsed_before_goal[1], agent.mission.timeout_s)
        self.assertEqual(robot.position, robot.home)
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(SavedMap.decode((self.directory / 'corridor.uavmap').read_bytes()).source, 'SIM')

    async def test_blocked_frontier_tries_alternatives_without_repeating_the_same_leg(self):
        agent, robot = self.agent(length=3.0, half_width=1.0)
        await prepare(agent)
        goals = AsyncMock(side_effect=SkillError('simulated blocked route'))
        with patch.object(robot, 'goal', goals):
            result = await asyncio.wait_for(agent.run(initialized=True), 10)
        destinations = [tuple(call.args[0]) for call in goals.await_args_list]
        self.assertGreaterEqual(len(destinations), 2)
        self.assertEqual(len(destinations), len(set(destinations)))
        self.assertGreater(result['results'][1]['remaining_unknown_cells'], 0)
        self.assert_saved_after_landing(result, 'frontiers_blocked')
        events = self.memory.context('SIM', 1000)['recent']
        (diagnostics,) = [item['data'] for item in events if item['event'] == 'frontier_waypoints_blocked']
        self.assertEqual(len(diagnostics['frontiers']), result['results'][1]['remaining_frontier_groups'])
        failed = [item for item in diagnostics['candidates'] if item['reason'] == 'previous_leg_failed']
        self.assertEqual(len(failed), len(destinations))
        self.assertTrue(all(item['detail'] == 'simulated blocked route' for item in failed))

    async def test_blocked_frontier_logs_endpoint_clearance_and_lidar_corridor_gap(self):
        agent, robot = self.agent(length=3.0, half_width=1.0)
        await prepare(agent)
        local_map = robot.local_map

        async def sparse_free_space():
            if not robot.airborne:
                return await local_map()
            return {
                'status': 'ready',
                'frame_id': 'world',
                'free_status': 'ready',
                'free_voxel_m': 0.2,
                'free': [[0.1, 0.1, 0.95]],
                'occupied': [[0.65, 0.0, 0.95]],
            }

        with patch.object(robot, 'local_map', side_effect=sparse_free_space):
            result = await asyncio.wait_for(agent.run(initialized=True), 10)
        self.assert_saved_after_landing(result, 'frontiers_blocked')
        self.assertEqual(robot.routes, [])
        events = self.memory.context('SIM', 1000)['recent']
        (diagnostics,) = [item['data'] for item in events if item['event'] == 'frontier_waypoints_blocked']
        candidates = {tuple(item['cell']): item for item in diagnostics['candidates']}
        self.assertEqual(candidates[1, 0]['reason'], 'occupied')
        self.assertEqual(candidates[1, 0]['endpoint_clearance_m'], 0.0)
        self.assertEqual(candidates[0, 1]['reason'], 'unconfirmed')
        self.assertIn('incomplete LiDAR free-space coverage', candidates[0, 1]['detail'])

    async def test_battery_reserve_returns_then_saves(self):
        agent, robot = self.agent(length=3.0)
        await prepare(agent)
        state = robot.state

        async def low_after_departure():
            return {**await state(), 'battery_fraction': 0.20 if robot.position[0] > 0.25 else 1.0}

        with patch.object(robot, 'state', side_effect=low_after_departure):
            result = await asyncio.wait_for(agent.run(initialized=True), 10)
        self.assertEqual(result['results'][3]['status'], 'completed', result)
        self.assertEqual(robot.position, robot.home)
        self.assert_saved_after_landing(result, 'return_battery_reserve_reached')

    async def test_insufficient_capture_reports_save_failure_after_landing(self):
        agent, robot = self.agent(length=3.0)
        robot.scan_points = np.array([(0.1, 0.1, 0.0)])
        await prepare(agent)
        state = robot.state

        async def low_in_flight():
            return {**await state(), 'battery_fraction': 0.20 if robot.airborne else 1.0}

        with patch.object(robot, 'state', side_effect=low_in_flight):
            result = await asyncio.wait_for(agent.run(initialized=True), 10)
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(result['results'][2]['reason'], 'map_save_failed')
        self.assertIn('采集数据不足', result['results'][2]['error'])
        self.assertFalse((self.directory / 'corridor.uavmap').exists())

    async def test_partial_map_saved_when_cleanup_retries_landing(self):
        agent, robot = self.agent(length=3.0)
        await prepare(agent)
        state = robot.state
        land = agent.skills.land

        async def low_in_flight():
            return {**await state(), 'battery_fraction': 0.20 if robot.airborne else 1.0}

        attempts = 0

        async def land_on_retry():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise SkillError('simulated landing request failure')
            return await land()

        with (
            patch.object(robot, 'state', side_effect=low_in_flight),
            patch.object(agent.skills, 'land', side_effect=land_on_retry),
        ):
            result = await asyncio.wait_for(agent.run(initialized=True), 10)
        self.assertEqual(attempts, 2)
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(result['results'][2]['status'], 'completed')
        self.assertEqual(SavedMap.decode((self.directory / 'corridor.uavmap').read_bytes()).source, 'SIM')

    async def test_map_loss_stops_exploration_and_saves_after_landing(self):
        agent, robot = self.agent(length=3.0)
        await prepare(agent)
        local_map = robot.local_map

        async def stale_after_departure():
            if robot.position[0] > 0.25:
                return {'status': 'stale', 'frame_id': 'world'}
            return await local_map()

        with patch.object(robot, 'local_map', side_effect=stale_after_departure):
            result = await asyncio.wait_for(agent.run(initialized=True), 10)
        self.assertEqual(len(robot.routes), 1)
        self.assert_saved_after_landing(result, 'exploration_map_unavailable')

    async def test_cancel_interrupts_map_read_even_without_a_mission_deadline(self):
        agent, robot = self.agent(length=3.0)
        await prepare(agent)
        reading_in_flight = asyncio.Event()
        local_map = robot.local_map

        async def wait_for_map():
            if robot.airborne:
                reading_in_flight.set()
                await asyncio.Future()
            return await local_map()

        with patch.object(robot, 'local_map', side_effect=wait_for_map):
            task = asyncio.create_task(agent.run(initialized=True))
            try:
                await asyncio.wait_for(reading_in_flight.wait(), 5)
                agent.inbox.publish(Assignment(2, 'cancel'))
                result = await asyncio.wait_for(task, 5)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(result['status'], 'cancelled')
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(robot.routes, [])
        self.assertFalse((self.directory / 'corridor.uavmap').exists())

    async def test_requires_bounds_and_frontier_before_flight(self):
        for settings in ({'strategy': 'heuristic'}, {'bounded': False}):
            with self.subTest(settings=settings):
                agent, robot = self.agent(**settings)
                with self.assertRaisesRegex(SkillError, '持续探索需要配置飞行边界'):
                    await prepare(agent)
                self.assertFalse(robot.armed)

    def mapping_agent(self, call, *, doorway=False, bounded=True):
        agent, robot = self.agent(length=2.0, half_width=0.4, strategy='heuristic', bounded=bounded)
        agent.model.compile_instruction = AsyncMock(return_value={'steps': [{'skill': 'map_area', **call}]})
        # The physical simulation room is independent of the Agent's task box.
        robot.mission = replace(robot.mission, lower=None, upper=None, require_observed_free=True)
        obstacles = ()
        if doorway:
            obstacles = (Obstacle(1.8, -0.8, 2.0, -0.55, 1.4), Obstacle(1.8, 0.55, 2.0, 0.8, 1.4))
        half_width = 0.8 if doorway else 0.4
        robot.scene = RoomScene(
            (-0.4, -half_width, 0), (4.0, half_width, 1.4), obstacles, None, map_radius_m=1.25
        )
        robot.OBSTACLES = obstacles
        local_map = robot.local_map
        side_wall = half_width + 0.1
        walls = [(0.2 * x + 0.1, y, 0.95) for x in range(-3, 21) for y in (-side_wall, side_wall)]
        walls += [(x, 0.2 * y + 0.1, 0.95) for x in (-0.5, 4.1) for y in range(-4, 4)]

        async def closed_room_map():
            data = await local_map()
            data['occupied'].extend(
                point for point in walls if np.linalg.norm(np.asarray(point[:2]) - robot.position[:2]) <= 1.25
            )
            return data

        robot.local_map = closed_room_map
        return agent, robot

    async def test_map_area_uses_named_scope_for_mapping_only(self):
        for name, bounds, furthest in (
            ('profile', None, 2.0),
            ('bounded', {'min_m': [-0.4, -0.4, 0], 'max_m': [1.3, 0.4, 1.4]}, 1.3),
            ('global', 0, None),
        ):
            with self.subTest(mode=name):
                call = {'map_name': name} if bounds is None else {'map_name': name, 'bounds': bounds}
                agent, robot = self.mapping_agent(call)
                await prepare(agent)
                result = await asyncio.wait_for(agent.run(initialized=True), 15)
                self.assertEqual(result['status'], 'completed', result)
                explored = result['results'][1]
                self.assertEqual(explored['reason'], 'frontiers_exhausted')
                self.assertEqual(agent._profile_mission.upper[0], 2.0)
                max_x = max(position[0] for position in robot.history)
                if furthest is None:
                    self.assertGreater(max_x, 2.0)
                    self.assertEqual(explored['remaining_frontier_unknown_cells'], 0)
                    self.assertNotIn('remaining_unknown_cells', explored)
                else:
                    self.assertLessEqual(max_x, furthest + 0.01)
                    self.assertEqual(explored['remaining_unknown_cells'], 0)
                self.assertEqual(robot.position, robot.home)
                self.assertEqual(
                    SavedMap.decode((self.directory / f'{name}.uavmap').read_bytes()).source, 'SIM'
                )

    async def test_global_map_area_crosses_a_safe_doorway_and_returns(self):
        agent, robot = self.mapping_agent({'map_name': 'through-door', 'bounds': 0}, doorway=True)
        await prepare(agent)
        result = await asyncio.wait_for(agent.run(initialized=True), 20)
        self.assertGreater(max(point[0] for point in robot.history), 2.0, result)
        self.assertEqual(robot.metrics()['clearance_violations'], 0)
        self.assertEqual(robot.position, robot.home)
        self.assertEqual(result['results'][2]['status'], 'completed')
        self.assertEqual(result['cleanup'], 'grounded')

    async def test_global_map_area_uses_takeoff_reference_for_mapping_height(self):
        agent, robot = self.mapping_agent({'map_name': 'physical-height', 'bounds': 0})
        state, command = robot.state, robot.command
        reference = {
            'source': 'vision',
            'ready': True,
            'frame': 'world',
            'epoch': robot.epoch,
            'ground_z_m': 0.0,
        }

        async def read_state():
            sample = await state()
            x, y, z = sample['position']
            return {
                **sample,
                'position': [x, y, z + (0.10 if sample['armed'] else 0.16)],
                'height_reference': {**reference, 'height_m': z},
            }

        async def run_command(operation, **params):
            job = await command(operation, **params)
            if operation == 'takeoff':
                job['result']['height_reference'] = {**reference, 'height_m': robot.position[2]}
            return job

        with patch.object(robot, 'state', read_state), patch.object(robot, 'command', run_command):
            await prepare(agent)
            result = await asyncio.wait_for(agent.run(initialized=True), 15)
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(agent.skills.frame.position[2], 0.0)
        self.assertEqual(result['results'][1]['search_height_m'], agent.mission.takeoff_height)
        self.assertLessEqual(max(point[2] for point in robot.history), agent.mission.takeoff_height + 0.01)
        self.assertEqual(result['cleanup'], 'grounded')

    async def test_global_map_area_requires_height_limits_on_the_sdk(self):
        agent, simulated = self.mapping_agent({'map_name': 'height-band', 'bounds': 0})
        sdk = SdkRobot('127.0.0.1', 8801, '')
        state = await simulated.state()
        state['backend'] = 'ego_planner'
        agent.skills.robot = sdk
        agent.skills.profile = replace(agent.skills.profile, allowed_backends=frozenset({'ego_planner'}))

        with (
            patch.object(sdk, 'state', AsyncMock(return_value=state)),
            patch.object(sdk, 'camera', AsyncMock(return_value=(b'jpeg', {}))),
            patch.object(sdk.client, 'health', return_value={'trajectory_bounds_api': 1}),
            self.assertRaisesRegex(RobotUnavailable, '全局建图航高'),
        ):
            await prepare(agent)

        bounds = sdk.trajectory_bounds
        self.assertEqual(bounds['min_m'][:2], (None, None))
        self.assertEqual(bounds['max_m'][:2], (None, None))
        self.assertAlmostEqual(bounds['min_m'][2], agent.mission.takeoff_height - 0.15)
        self.assertAlmostEqual(bounds['max_m'][2], agent.mission.takeoff_height + 0.15)

    async def test_map_area_confirms_blocked_frontiers_then_saves_before_landing(self):
        agent, robot = self.mapping_agent({'map_name': 'blocked', 'bounds': 0})
        await prepare(agent)
        local_map = robot.local_map
        flight_reads = 0

        async def sparse_space():
            nonlocal flight_reads
            if not robot.airborne:
                return await local_map()
            flight_reads += 1
            return {
                'status': 'ready',
                'frame_id': 'world',
                'free_status': 'ready',
                'free_voxel_m': 0.2,
                'free_stamp_s': flight_reads,
                'free': [[0.1, 0.1, 0.95]],
                'occupied': [],
            }

        with patch.object(robot, 'local_map', side_effect=sparse_space):
            result = await asyncio.wait_for(agent.run(initialized=True), 10)
        self.assertEqual(flight_reads, 3)
        self.assertEqual(result['results'][1]['reason'], 'frontiers_blocked', result)
        self.assertGreater(result['results'][1]['remaining_frontier_unknown_cells'], 0)
        self.assertEqual(result['cleanup'], 'grounded')
        events = self.memory.context('SIM', 1000)['recent']
        steps = [item['data']['skill'] for item in events if item['event'] == 'instruction_step']
        self.assertLess(steps.index('save_map'), steps.index('return_home'))
        self.assertTrue(any(item['event'] == 'frontier_waypoints_blocked' for item in events))

    async def test_map_area_rescan_can_find_a_new_safe_leg(self):
        agent, robot = self.mapping_agent({'map_name': 'rescan', 'bounds': 0})
        await prepare(agent)
        local_map = robot.local_map
        first_flight_read = True

        async def short_observation_gap():
            nonlocal first_flight_read
            data = await local_map()
            if robot.airborne and first_flight_read:
                first_flight_read = False
                data['free'] = [[0.1, 0.1, 0.95]]
            return data

        with patch.object(robot, 'local_map', side_effect=short_observation_gap):
            result = await asyncio.wait_for(agent.run(initialized=True), 15)
        self.assertFalse(first_flight_read)
        self.assertEqual(result['results'][1]['reason'], 'frontiers_exhausted', result)
        self.assertGreater(max(point[0] for point in robot.history), 2.0)

    async def test_map_area_lands_before_saving_on_battery_reserve_or_localization_loss(self):
        for failure, reason in (
            ('battery', 'return_battery_reserve_reached'),
            ('localization', 'localization_unavailable'),
        ):
            with self.subTest(failure=failure):
                agent, robot = self.mapping_agent({'map_name': failure, 'bounds': 0})
                await prepare(agent)
                state = robot.state

                async def changed_in_flight():
                    telemetry = await state()
                    if robot.airborne:
                        if failure == 'battery':
                            telemetry['battery_fraction'] = 0.20
                        else:
                            telemetry['localisation_ok'] = False
                    return telemetry

                with patch.object(robot, 'state', side_effect=changed_in_flight):
                    result = await asyncio.wait_for(agent.run(initialized=True), 10)
                self.assertEqual(result['results'][1]['reason'], reason, result)
                self.assertEqual(result['cleanup'], 'grounded')
                self.assertEqual(
                    SavedMap.decode((self.directory / f'{failure}.uavmap').read_bytes()).source, 'SIM'
                )
                events = self.memory.context('SIM', 1000)['recent']
                steps = [item['data'] for item in events if item['event'] == 'instruction_step']
                self.assertEqual(steps[-2]['skill'], 'land')
                self.assertEqual(steps[-1]['skill'], 'save_map')
                self.assertTrue(steps[-1]['partial_map'])

    async def test_map_area_battery_reserve_leaves_room_to_return(self):
        for charge, reason in (
            (0.25, 'return_battery_reserve_reached'),
            (0.19, 'battery_below_motion_minimum'),
        ):
            with self.subTest(charge=charge):
                agent, robot = self.mapping_agent({'map_name': f'battery-{charge:.2f}', 'bounds': 0})
                await prepare(agent)
                state = robot.state
                dropped = False

                async def battery_in_flight():
                    nonlocal dropped
                    telemetry = await state()
                    if robot.position[0] > 0.5 and robot.navigation.get('state') == 'arrived':
                        dropped = True
                    if dropped:
                        telemetry['battery_fraction'] = charge
                    return telemetry

                with patch.object(robot, 'state', side_effect=battery_in_flight):
                    result = await asyncio.wait_for(agent.run(initialized=True), 10)
                self.assertTrue(dropped)
                self.assertEqual(result['results'][1]['reason'], reason, result)
                self.assertEqual(result['cleanup'], 'grounded')
                returned = next(item for item in result['results'] if item['skill'] == 'return_home')
                if charge == 0.25:
                    self.assertEqual(returned['status'], 'completed', returned)
                    self.assertEqual(robot.position, robot.home)
                else:
                    self.assertEqual(returned['cause'], reason, returned)
                    self.assertNotEqual(robot.position, robot.home)

    async def airborne_survey(self):
        agent, robot = self.mapping_agent({'map_name': 'recovery', 'bounds': 0})
        await prepare(agent)
        agent.skills.profile = replace(agent.skills.profile, allowed_backends=frozenset({'ego_planner'}))
        agent.deadline = float('inf')
        robot.position = (1.3, 0.0, 0.95)
        robot.armed = robot.airborne = agent.skills.flight_owned = True
        state = robot.state

        async def ego_state():
            return {**await state(), 'mode': 'OFFBOARD', 'backend': 'ego_planner', 'battery_fraction': 0.35}

        robot.state = ego_state
        agent.last_state = await robot.state()
        agent._return_route = [(x, 0.0, 0.95) for x in (0.0, 0.65, 1.3)]
        return agent, robot

    async def test_survey_gap_only_retreats_on_latest_verified_leg_with_live_clearance(self):
        agent, robot = await self.airborne_survey()
        skills = agent.skills
        previous, current = agent._return_route[-2:]
        cell = agent.exploration.cell(current)
        detail = dict(
            cell=agent.exploration.cell(previous), detail='incomplete LiDAR free-space coverage 0.10 m'
        )
        data = await robot.local_map()
        data.update(epoch=f'{robot.session}:1', free=[(1.3, 0.1, 0.9)], stamp_s=time.time(), position=current)
        frontier = agent.exploration.frontier
        frontier._key = ('world', 1, data['epoch'], 0.2, 4)
        frontier.free = {(x, y) for x in range(3, 7) for y in (-1, 0)}
        robot.local_map = AsyncMock(return_value=data)

        async def retreat():
            return await agent._retreat_for_survey_scan(
                agent.inbox.current, cell, {'candidates': [detail]}, {}
            )

        valid = previous, current, time.monotonic()
        for last in (
            (previous, current, time.monotonic() - 13),
            (previous, (1.0, 0, 0.95), time.monotonic()),
        ):
            skills._flown_corridors = [valid, last]
            self.assertFalse(await retreat())
        skills._flown_corridors = [valid]
        frontier.free.remove((4, -1))
        self.assertFalse(await retreat())
        frontier.free.add((4, -1))
        for change in (
            dict(occupied=[(1.0, 0.36, 0.95)]),
            dict(free_stamp_s=time.time() - 1),
            dict(epoch='wrong:1'),
            dict(stamp_s=time.time() - 2),
        ):
            robot.local_map.return_value = {**data, **change}
            self.assertFalse(await retreat())
        self.assertEqual(robot.routes, [])
        robot.local_map.return_value = dict(data, free_stamp_s=time.time(), stamp_s=time.time())
        self.assertTrue(await retreat())
        self.assertEqual(robot.position, previous)
        self.assertEqual(agent._return_route[-1], previous)
        self.assertGreater(agent.exploration.retry_after[cell], time.monotonic())

    async def test_rejected_initial_survey_plan_splits_only_once_and_rechecks_both_legs(self):
        agent, robot = await self.airborne_survey()
        goal = robot.goal
        target = Waypoint('home_rejoin_38', agent._return_route[-2])

        async def reject(position, yaw):
            robot.navigation = dict(
                id='rejected', state='failed', failure_reason='survey_height_plan_rejected'
            )
            return robot.navigation.copy()

        async def dispatch(position, yaw):
            if not robot.routes and position == target.offset:
                return await reject(position, yaw)
            return await goal(position, yaw)

        robot.goal = dispatch
        with patch.object(agent.skills, 'preview', wraps=agent.skills.preview) as preview:
            await agent._navigate_return_leg(agent.inbox.current, target)
        self.assertEqual(
            [call.args[0].id for call in preview.await_args_list],
            ['home_rejoin_38', 'home_rejoin_38', 'home_midpoint', 'home_rejoin_38'],
        )
        self.assertEqual(robot.position, target.offset)
        self.assertEqual(len(robot.routes), 2)
        self.assertTrue(all(route['direct_m'] < 0.34 for route in robot.routes))
        self.assertEqual(agent._return_route, [(0.0, 0.0, 0.95), target.offset])
        robot.goal = AsyncMock(side_effect=reject)
        with self.assertRaises(SurveyPlanRejected):
            await agent._navigate_return_leg(agent.inbox.current, Waypoint('home', agent._return_route[0]))
        self.assertEqual(robot.goal.await_count, 1)

    async def test_global_return_rechecks_home_visibility_after_backtracking(self):
        agent, robot = await self.airborne_survey()
        agent._return_route = [(x, 0.0, 0.95) for x in (0.0, 0.32, 0.65, 1.3)]
        await agent._follow_return_route(agent.inbox.current)
        self.assertEqual([route['target'][0] for route in robot.routes], [0.65, 0.0])

    async def test_height_retry_does_not_fly_second_half_through_a_new_obstacle(self):
        agent, robot = await self.airborne_survey()
        goal, read = robot.goal, robot.local_map

        async def dispatch(position, yaw):
            if not robot.routes and position == (0.65, 0.0, 0.95):
                robot.navigation = dict(
                    id='rejected', state='failed', failure_reason='survey_height_plan_rejected'
                )
                return robot.navigation.copy()
            return await goal(position, yaw)

        async def live_map():
            data = await read()
            if robot.routes:
                data['occupied'].append((0.65, 0.0, 0.95))
            return data

        robot.goal, robot.local_map = dispatch, live_map
        with self.assertRaisesRegex(SkillError, 'lost its verified corridor'):
            await agent._follow_return_route(agent.inbox.current)
        self.assertEqual(len(robot.routes), 1)
        self.assertAlmostEqual(robot.position[0], 0.975)

    async def test_still_blocked_after_retreat_exits_without_shuttling(self):
        agent, robot = await self.airborne_survey()
        sdk = Mock(spec=SdkRobot)
        sdk.supports_transit.return_value = True
        sdk.state = robot.state
        agent.skills.robot = sdk
        agent.skills.maps.capture = Mock(stop_reason=None)
        agent.skills.wait_until_settled = AsyncMock(return_value={})
        agent.exploration.visited.update(agent.exploration.cell(p) for p in agent._return_route)
        agent.exploration.frontier.free.add((0, 0))
        agent.exploration.frontier_groups = 1
        scans = []

        async def read():
            scans.append(robot.position)
            return dict(await robot.local_map(), free_stamp_s=time.time(), epoch=f'{robot.session}:1')

        async def reverse(plan, waypoint, *, recent_reverse):
            self.assertTrue(recent_reverse)
            robot.position = waypoint.offset
            agent._return_route.pop()
            agent.last_state = await robot.state()

        def blocked(*args, blocked_details, **kwargs):
            blocked_details['candidates'] = [
                dict(
                    cell=agent.exploration.cell(agent._return_route[-2]),
                    detail='incomplete LiDAR free-space coverage 0.10 m',
                )
            ]
            return []

        sdk.local_map = read
        with (
            patch.object(agent.exploration, 'candidates', side_effect=blocked),
            patch.object(agent, '_navigate_waypoint', side_effect=reverse) as navigate,
        ):
            result = await asyncio.wait_for(agent._explore_continuously(agent.inbox.current), 5)
        navigate.assert_awaited_once()
        self.assertEqual(result['reason'], 'frontiers_blocked')
        self.assertFalse(result['coverage_complete'])
        self.assertEqual(scans.count((1.3, 0.0, 0.95)), 4)
        self.assertEqual(scans.count((0.65, 0.0, 0.95)), 4)

    async def test_global_ego_return_checks_the_shorter_corridor_before_backtracking(self):
        for corridor_lost_after in (None, 0, 1):
            with self.subTest(corridor_lost_after=corridor_lost_after):
                agent, robot = self.mapping_agent({'map_name': 'shortcut', 'bounds': 0})
                robot.scene = replace(robot.scene, map_radius_m=2.5)
                await prepare(agent)
                agent.skills.profile = replace(
                    agent.skills.profile, allowed_backends=frozenset({'ego_planner'})
                )
                agent.deadline = float('inf')
                robot.position = (1.6, 0.0, 0.95)
                robot.armed = robot.airborne = True
                agent._return_route = [(x, 0.0, 0.95) for x in (0.0, 0.35, 0.7, 1.15, 1.6)]
                state, local_map = robot.state, robot.local_map

                async def ego_state(read=state):
                    return {**await read(), 'backend': 'ego_planner', 'battery_fraction': 0.29}

                async def live_map(read=local_map, limit=corridor_lost_after, routes=robot.routes):
                    data = await read()
                    if limit is not None and len(routes) >= limit:
                        data['free'] = [point for point in data['free'] if point[0] > 1.1]
                    return data

                async def backtrack(plan):
                    robot.position = (0.0, 0.0, 0.95)
                    agent.last_state = await robot.state()

                with (
                    patch.object(robot, 'state', side_effect=ego_state),
                    patch.object(robot, 'local_map', side_effect=live_map),
                    patch.object(agent, '_follow_return_route', side_effect=backtrack) as follow_return,
                ):
                    agent.last_state = await robot.state()
                    result = await asyncio.wait_for(agent._return_home(agent.inbox.current), 5)
                self.assertEqual(result['status'], 'completed')
                self.assertEqual(robot.position, (0.0, 0.0, 0.95))
                self.assertTrue(all(route['direct_m'] <= agent.mission.max_leg_m for route in robot.routes))
                if corridor_lost_after is None:
                    follow_return.assert_not_awaited()
                    self.assertEqual(len(robot.routes), 3)
                else:
                    follow_return.assert_awaited_once()
                    self.assertEqual(len(robot.routes), corridor_lost_after)

    async def test_map_area_bounds_validation_requires_an_explicit_choice_if_no_profile_bounds(self):
        agent, robot = self.mapping_agent({'map_name': 'corridor'}, bounded=False)
        with self.assertRaisesRegex(SkillError, '请指定建图范围'):
            await prepare(agent)
        self.assertFalse(robot.armed)

        agent, robot = self.mapping_agent({'map_name': 'corridor', 'bounds': False})
        with self.assertRaisesRegex(ValueError, 'bounds must be 0'):
            await prepare(agent)
        self.assertFalse(robot.armed)


class MapInstructionTests(unittest.TestCase):
    def test_public_simulate_builds_and_saves_a_map_without_a_model(self):
        instruction = '在前方 0.5 米、后方 0.4 米、左侧 0.4 米、右侧 0.4 米范围建图，保存为 corridor'
        with tempfile.TemporaryDirectory() as output, redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(['simulate', '--instruction', instruction, '--output', output]), 0)
            run = json.loads(stdout.getvalue())
            report = run['reports'][0]
            self.assertEqual(report['results'][1]['reason'], 'frontiers_exhausted', report)
            self.assertEqual(report['cleanup'], 'grounded')
            saved = Path(run['memory']) / 'maps' / 'corridor.uavmap'
            self.assertEqual(SavedMap.decode(saved.read_bytes()).source, 'SIM-01')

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
        for instruction in (
            '使用地图 demo_01-2，寻找红色水瓶并拍照',
            '基于地图 demo_01-2 寻找红色水瓶并拍照',
        ):
            steps = model._compile_instruction(instruction)['steps']
            self.assertEqual(steps[0], {'skill': 'load_map', 'map_name': 'demo_01-2'})
            self.assertEqual(steps[1]['skill'], 'photograph_object')
            self.assertEqual(steps[1]['object'], '红色水瓶')
        result = model._compile_instruction('开始建图，然后悬停2秒，然后保存地图为 corridor')
        self.assertEqual([step['skill'] for step in result['steps']], ['start_mapping', 'wait', 'save_map'])
        self.assertEqual(result['steps'][-1]['map_name'], 'corridor')

    def test_explicit_continuous_clause_and_default_view_count_compile_separately(self):
        model = InternVL('unused')
        instruction = '开始建图，然后持续探索当前区域，然后保存地图为 corridor，最后返回起点并降落。'
        result = model._compile_instruction(instruction)
        self.assertEqual(
            [step['skill'] for step in result['steps']],
            ['start_mapping', 'continuous_survey', 'save_map', 'return_home', 'land'],
        )
        self.assertEqual(model._compile_instruction('巡视')['steps'][0]['views'], 3)

    def test_compiles_mapping_area_commands_before_model_classification(self):
        model = InternVL('unused')
        self.assertEqual(
            model._compile_instruction('全局建图，保存为 corridor')['steps'],
            [
                {'skill': 'map_area', 'map_name': 'corridor', 'bounds': 0},
            ],
        )
        self.assertEqual(
            model._compile_instruction(
                '在前方 4 米、后方 1 米、左侧 1.5 米、右侧 1.5 米范围建图，保存为 room'
            )['steps'],
            [
                {'skill': 'map_area', 'map_name': 'room', 'bounds': {'min_m': [-1, -1.5], 'max_m': [4, 1.5]}},
            ],
        )
        self.assertEqual(
            model._compile_instruction('建图，保存为 room')['steps'],
            [
                {'skill': 'map_area', 'map_name': 'room'},
            ],
        )
        self.assertEqual(
            model._compile_instruction('全局建图，然后保存为 corridor。')['steps'],
            [{'skill': 'map_area', 'map_name': 'corridor', 'bounds': 0}],
        )
        with self.assertRaisesRegex(ValueError, '需要地图名称'):
            model._compile_instruction('全局建图')
        for phrase in ('当前档案范围建图', '局部建图'):
            self.assertEqual(
                model._compile_instruction(phrase + '，保存为 room')['steps'],
                [{'skill': 'map_area', 'map_name': 'room'}],
            )
            with self.assertRaisesRegex(ValueError, '需要地图名称'):
                model._compile_instruction(phrase)
