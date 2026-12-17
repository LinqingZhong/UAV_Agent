"""Offline boundary checks from mission-space waypoints to the OWL HTTP payload."""

import asyncio
import json
import math
import unittest
from unittest.mock import AsyncMock, Mock

from uav_agent.edge import EdgeAgent
from uav_agent.instructions import Step
from uav_agent.mission import Assignment, InstructionMission, MissionFrame, PlanInbox, Waypoint
from uav_agent.robot import (
    Observation,
    RobotProfile,
    RobotSkills,
    RobotUnavailable,
    SdkRobot,
    SkillError,
    WaypointPreview,
)


class GoalContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sdk = SdkRobot('127.0.0.1', 1, 'unused')
        self.send = self.sdk.client._json = Mock(return_value={'goal': {'id': 'goal1'}})
        self.state = dict(
            position=[10, -2, 1.45],
            heading=math.pi / 2,
            odom_epoch=3,
            odom_frame='map',
            localization_session='session',
            localisation_ok=True,
            odom_stamp_s=42.1,
            battery_fraction=0.8,
            backend='ego_planner',
            planner={'ready': True},
            height_reference=dict(
                source='vision', ready=True, ground_z_m=0.3, height_m=1, frame='map', epoch=3
            ),
        )
        self.capture = dict(
            position=[10.01, -2.02, 1.47], heading=1.52, frame='map', epoch=3, navigation_z_m=1.31
        )
        self.metadata = dict(stamp_s=42.0, t=1800000000, capture_pose=self.capture)
        self.sdk.state = AsyncMock(return_value=self.state)
        self.sdk.camera = AsyncMock(return_value=(b'frame', self.metadata))
        self.sdk.local_map = AsyncMock(
            return_value=dict(status='ready', frame_id='map', epoch='session:3', occupied=[])
        )
        profile = RobotProfile('OWL', frozenset({'camera', 'waypoint', 'map3d'}), frozenset({'ego_planner'}))
        mission = InstructionMission.parse(
            dict(instruction='test', bounds=dict(min_m=[-3, -3, 0], max_m=[3, 3, 2]))
        )
        self.skills = RobotSkills(self.sdk, profile, mission)
        self.sdk._trajectory_bounds_apis = (1, 1)

    def test_mission_waypoints_and_body_moves_are_not_interchangeable(self):
        waypoint = Waypoint('photo', (1, 0.5, 1), 120)
        move = Step('move', offset=(1, 0, 0), yaw_deg=-20)
        self.assertEqual(Waypoint.parse(waypoint.as_mission_goal()), waypoint)
        self.assertEqual(Step.parse(move.as_record()), move)
        with self.assertRaises(ValueError):
            Step.parse(dict(waypoint.as_mission_goal(), skill='move'))
        with self.assertRaises(ValueError):
            Waypoint.parse(dict(move.as_record(), id='bad'))

    def test_start_frame_roundtrip_including_wrap(self):
        frame = MissionFrame((1, 2, 3), math.radians(170), 0)
        self.assertAlmostEqual(frame.world_yaw_rad(30), math.radians(-160))
        self.assertAlmostEqual(frame.local_yaw_deg(math.radians(-160)), 30)
        for a, b in zip(frame.to_local(frame.to_world((2, -3, 1.4))), (2, -3, 1.4)):
            self.assertAlmostEqual(a, b)

    async def test_logged_world_goal_matches_real_client_json(self):
        await self.skills.initialize()
        plan = Assignment(1, 'execute')
        memory = Mock()
        agent = EdgeAgent(self.skills, Mock(), PlanInbox(plan), memory)
        agent.deadline = asyncio.get_running_loop().time() + 5
        self.state['navigation'] = {'state': 'arrived', 'id': 'goal1'}
        await agent._navigate_waypoint(plan, Waypoint('photo', (1, 0.5, 1), 120))
        method, path, raw = self.send.call_args.args
        self.assertEqual((method, path), ('POST', '/goal'))
        payload = json.loads(json.dumps(raw, allow_nan=False))
        self.assertEqual(payload['frame'], 'world')
        self.assertEqual([payload[k] for k in 'xyz'], [9.5, -1.0, 1.3])
        self.assertAlmostEqual(payload['yaw'], math.radians(-150))
        self.assertEqual(payload['trajectory_bounds']['origin'], [10, -2, 0.3])
        event = next(c.kwargs for c in memory.record.call_args_list if c.args[2] == 'waypoint_submitted')
        self.assertEqual(event['sdk_goal'], {k: payload[k] for k in ('frame', 'x', 'y', 'z', 'yaw')})
        self.assertEqual(event['mission_goal']['offset_m'], (1, 0.5, 1))
        self.assertEqual(event['mission_goal']['yaw_deg'], 120)
        self.assertEqual(event['height_source'], 'vision')
        self.assertEqual(event['odom_frame'], 'map')

    async def test_turn_replacement_and_transit_keep_the_same_world_frame(self):
        await self.skills.initialize()
        preview = await self.skills.preview(Waypoint('turn', (0, 0, 1), -90), turn_only=True)
        self.assertEqual(preview.position, (10, -2, 1.3))
        self.assertAlmostEqual(preview.yaw, 0)
        await self.skills.start_waypoint(preview.position, preview.yaw, turn_only=True)
        obs = await self.skills.observe(in_flight=True)
        await self.sdk.replace_goal((10, -1, 1.3), 0.1, obs, 'old')
        await self.sdk.queue_transit_goal(
            WaypointPreview((10, -1, 1.3), 0.1, 'ready', None),
            dict(session='session', frame='map', epoch=3),
            'old',
        )
        turn, replacement, queued = [c.args[2] for c in self.send.call_args_list]
        self.assertTrue(turn['turn_only'])
        self.assertEqual(replacement['observation_stamp_s'], 42)
        self.assertEqual(replacement['odom_epoch'], 3)
        self.assertEqual(queued['arrival_mode'], 'transit')
        self.assertTrue(queued['queue_successor'])
        self.assertTrue(all(x['frame'] == 'world' for x in (turn, replacement, queued)))
        for k in ('x', 'y', 'z', 'yaw', 'expected_goal_id', 'trajectory_bounds'):
            self.assertEqual(replacement[k], queued[k])

    async def test_invalid_units_and_receipt_timestamp_cannot_be_sent(self):
        for point, angle in (
            ((0, 0, 1), 90),
            ((0, 0, 1), math.nan),
            ((0, True, 1), 0),
            ((math.inf, 1, 0), 0),
        ):
            with self.assertRaises(ValueError):
                await self.sdk.goal(point, angle)
        obs = Observation(b'frame', {'t': 42}, (0, 0, 0), 0, 3, 42)
        with self.assertRaises(SkillError):
            await self.sdk.replace_goal((1, 2, 3), 0, obs, 'old')
        self.send.assert_not_called()

    async def test_capture_height_uses_same_datum_as_waypoints_and_preserves_raw(self):
        await self.skills.initialize()
        obs = await self.skills.observe(in_flight=True)
        self.assertEqual(obs.pose, (10.01, -2.02, 1.31))
        self.assertEqual(obs.metadata['capture_pose']['position'][2], 1.47)
        self.assertEqual(obs.metadata['height_source'], 'vision_capture')
        self.capture.pop('navigation_z_m')
        legacy = await self.skills.observe()
        self.assertEqual(legacy.pose, (10.01, -2.02, 1.3))
        self.assertEqual(legacy.metadata['height_source'], 'vision_settled')
        with self.assertRaisesRegex(SkillError, 'navigation height'):
            await self.skills.observe(in_flight=True)
        self.metadata.pop('capture_pose')
        self.assertEqual((await self.skills.observe()).pose, (10, -2, 1.3))

    async def test_mismatched_localization_never_produces_a_goal(self):
        await self.skills.initialize()
        self.capture['epoch'] = 2
        with self.assertRaises(SkillError):
            await self.skills.observe()
        self.sdk.local_map.return_value['epoch'] = 'previous:3'
        with self.assertRaises(RobotUnavailable):
            await self.skills.preview(Waypoint('photo', (1, 0, 1)))
        for key in ('odom_frame', 'localization_session', 'odom_epoch'):
            old = self.state[key]
            self.state[key] = 'other'
            with self.assertRaises(RobotUnavailable):
                await self.skills.preview(Waypoint('photo', (1, 0, 1)), turn_only=True)
            self.state[key] = old
        self.send.assert_not_called()
