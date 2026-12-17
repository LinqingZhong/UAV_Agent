"""Loopback-free Go2 supervision and wide-angle turn regressions."""

import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from robot_sdk.client import RobotClientError

from uav_agent.mission import MissionFrame, Waypoint
from uav_agent.robot import RobotUnavailable, SkillError
from uav_agent.unitree.instruction_agent import Go2InstructionAgent
from uav_agent.unitree.robot import UnitreeRobot


class ReadRecovery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.robot = UnitreeRobot('localhost', 1, '', robot_id='go2', execution='live')
        self.robot.client = self.client = Mock()
        self.raw = dict(
            kind='unitree',
            robot_id='go2',
            action_available=True,
            chassis=dict(ready=True, lease_confirmed=True),
            monitor=dict(
                battery=dict(age_s=0.1, soc_pct=60), motion=dict(age_s=0.05, velocity_mps=[0.0, 0.0, 0.0])
            ),
            odometry=dict(
                frame='odom',
                child_frame='base_link',
                received_age_s=0.1,
                stamp_s=1.0,
                position=[0.0, 0.0, 0.3],
                orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
            ),
        )
        self.client.state.return_value = self.raw
        await self.robot.state()
        self.client.reset_mock()

    async def test_idle_recovery_and_new_pose(self):
        self.client.state.side_effect = [TimeoutError(), TimeoutError(), self.raw]
        self.client.local_map.side_effect = [TimeoutError(), {'epoch': 'fresh'}]
        with patch('asyncio.sleep', new=AsyncMock()):
            self.assertEqual((await self.robot.state())['position'], [0.0, 0.0, 0.3])
            self.assertEqual((await self.robot.local_map())['epoch'], 'fresh')
        self.assertEqual(self.client.state.call_count, 3)
        self.assertEqual(self.client.local_map.call_count, 2)

    async def test_bounded_and_never_retry_authorization(self):
        self.client.state.side_effect = TimeoutError()
        with patch('asyncio.sleep', new=AsyncMock()), self.assertRaisesRegex(RobotUnavailable, 'state.*3'):
            await self.robot.monitor_state()
        self.client.state.side_effect = RobotClientError('forbidden', 403)
        with self.assertRaises(RobotClientError):
            await self.robot.state()
        self.assertEqual(self.client.state.call_count, 4)

    async def test_moving_and_unconfirmed_dispatch_fail_immediately(self):
        self.client.follow_waypoints.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            await self.robot.goal((0.5, 0.0, 0.3), 0.0)
        self.client.local_map.side_effect = TimeoutError()
        with self.assertRaisesRegex(RobotUnavailable, 'map3d.*1'):
            await self.robot.local_map()
        with self.assertRaises(RobotUnavailable):
            await self.robot.goal((0.5, 0.0, 0.3), 0.0)
        self.client.follow_waypoints.assert_called_once()
        self.client.local_map.assert_called_once()

    async def test_cached_receipt_does_not_mask_takeover(self):
        self.robot._job_id = 'owned'
        self.client.wait_job.return_value = dict(
            id='owned', status='done', phase='succeeded', result=dict(missed_waypoints=[])
        )
        for _ in range(2):
            self.assertEqual((await self.robot.state())['navigation']['state'], 'arrived')
        self.client.wait_job.assert_called_once()
        self.raw['active_job'] = dict(id='other')
        with self.assertRaisesRegex(RobotUnavailable, 'another'):
            await self.robot.state()
        self.client.state.side_effect = TimeoutError()
        with self.assertRaisesRegex(RobotUnavailable, 'state.*1'):
            await self.robot.state()

    async def test_stop_during_preflight(self):
        self.robot._check_dispatch = Mock(side_effect=RobotUnavailable('cancelled'))
        with self.assertRaisesRegex(RobotUnavailable, 'cancelled'):
            await self.robot.goal((0.5, 0.0, 0.3), 0.0)
        self.client.follow_waypoints.assert_not_called()

    async def test_original_anchor_is_retained(self):
        self.robot.turn_anchor = (0.0, 0.0, 0.3)
        self.raw['odometry']['position'][0] = 0.121
        with self.assertRaisesRegex(RobotUnavailable, 'cumulative'):
            await self.robot.state()


class WideTurns(unittest.IsolatedAsyncioTestCase):
    async def revisit(self, drift, start=-16.63, desired=-115.06, hint=-45.60, epoch=0):
        agent = object.__new__(Go2InstructionAgent)
        robot = NS(turn_anchor=None)
        original = dict(
            position=(0, 0, 0.3), heading=math.radians(start), odom_epoch=0, observation_turn=True
        )
        end = dict(original, position=(drift, 0, 0.3), heading=math.radians(-87.77), odom_epoch=epoch)
        agent.skills = NS(
            frame=MissionFrame((0, 0, 0.3), 0.0, 0),
            robot=robot,
            get_state=AsyncMock(side_effect=[original, end]),
        )
        agent.record = Mock()
        agent._recheck_heading = Mock()
        plan = NS(revision=1)
        view = NS(orientation=True, transit=False, waypoint=Waypoint('scan', (0.0, 0.0, 0.0), desired))

        async def current(task, plan):
            return await task

        async def scan(*args):
            agent.last_state = dict(end, odom_epoch=0)
            return math.radians(hint)

        async def turn(*args, **kwargs):
            self.assertEqual(robot.turn_anchor, original['position'])
            agent.last_state = dict(end, heading=math.radians(hint))

        agent._current = current
        agent._scan_turn = scan
        agent._navigate_waypoint = AsyncMock(side_effect=turn)
        await agent._navigate_view(plan, view, NS(skill='find'), object())
        self.assertIsNone(robot.turn_anchor)
        agent._recheck_heading.assert_called_once()
        return agent

    async def test_recorded_red_cube_recheck_keeps_actual_heading(self):
        agent = await self.revisit(0.088)
        agent._navigate_waypoint.assert_not_awaited()
        event = agent.record.call_args
        self.assertEqual(event.args[0], 'turn_recheck_skipped')
        self.assertAlmostEqual(event.kwargs['projected_m'], 0.1402, places=3)
        self.assertAlmostEqual(math.degrees(agent.last_state['heading']), -87.77)

    async def test_small_drift_keeps_recheck(self):
        agent = await self.revisit(0.025)
        agent._navigate_waypoint.assert_awaited_once()

    async def test_short_sweep_recheck_has_same_limit(self):
        agent = await self.revisit(0.075, desired=-90)
        agent._navigate_waypoint.assert_not_awaited()

    async def test_recheck_rejects_epoch_change(self):
        with self.assertRaisesRegex(SkillError, 'odometry changed'):
            await self.revisit(0.02, epoch=1)

    async def run_turn(self, drift, detected=None, yaw=99.0):
        agent = object.__new__(Go2InstructionAgent)
        agent.skills = NS(frame=MissionFrame((0.0, 0.0, 0.3), 0.0, 0))
        agent.last_state = dict(position=(0.0, 0.0, 0.3), heading=math.radians(-139.0), odom_epoch=0)
        agent.record = Mock()
        agent._recheck_heading = Mock()
        agent._stationary_search = AsyncMock(return_value=detected)
        self.arcs = []

        async def scan(plan, turn, step, detector, start, desired):
            self.arcs.append(round(math.degrees(math.remainder(desired - start, math.tau))))
            agent.last_state = dict(
                position=(drift, 0.0, 0.3), heading=math.remainder(desired, math.tau), odom_epoch=0
            )

        agent._scan_turn = scan
        return await agent._wide_search_turn(
            NS(revision=1),
            Waypoint('test', (0.0, 0.0, 0.0), yaw),
            None,
            None,
            agent.last_state['heading'],
            math.radians(yaw),
        )

    async def test_shortest_path_across_wrap(self):
        await self.run_turn(0.03)
        self.assertEqual(self.arcs, [-75, -47])

    async def test_recorded_drift_shortens_turn(self):
        await self.run_turn(0.075)
        self.assertEqual(self.arcs, [-75])

    async def test_stationary_detection_stops_sweep(self):
        token = object()
        self.assertIs((await self.run_turn(0.02, token))[2], token)
        self.assertEqual(self.arcs, [-75])

    async def test_do_not_claim_unseen_direction(self):
        with self.assertRaisesRegex(SkillError, 'margin'):
            await self.run_turn(0.08, yaw=45.0)
        self.assertEqual(len(self.arcs), 1)
