"""Offline Go2 intermediate arrival and ownership checks."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from uav_agent.unitree.robot import Go2Skills, ObservationArrival, RobotUnavailable, UnitreeRobot


def pose(t, x=0.16):
    return dict(
        position=(x, 0.0, 0.3),
        heading=math.pi if t == 1 else -math.pi,
        odom_stamp_s=t,
        navigation=dict(id='a', state='executing'),
    )


class ObservationTests(unittest.IsolatedAsyncioTestCase):
    def test_stability(self):
        for times, x, expected in [
            ([1, 1.5, 2], 0.2, True),
            ([1, 1.5, 2], 0.201, False),
            ([1, 1.6, 2], 0.16, True),
            ([1, 2], 0.16, False),
            ([1, 2.1, 2.5], 0.16, False),
            ([1, 1, 1], 0.16, False),
        ]:
            gate = ObservationArrival((0, 0, 0.3))
            self.assertEqual([gate.settled(pose(t, x)) for t in times][-1], expected)
        gate = ObservationArrival((0, 0, 0.3))
        self.assertFalse(any(gate.settled(pose(t, x)) for t, x in [(1, 0.16), (1.5, 0.19), (2, 0.19)]))

    def setUp(self):
        robot = UnitreeRobot('localhost', 1, '', robot_id='go2', execution='live')
        robot.approach_epoch = 'static:e'
        robot._job_id = 'a'
        self.goal = dict(id='a', params=dict(approach_epoch=robot.approach_epoch))
        robot._snapshot = AsyncMock(
            return_value=dict(
                action_available=True,
                chassis=dict(ready=True, lease_confirmed=True),
                monitor=dict(battery=dict(soc_pct=50, age_s=0.1)),
                active_job=dict(**self.goal, phase='tracking'),
            )
        )
        robot.client = Mock()
        robot.client.cancel_job.return_value = dict(id='a', cancel_requested=True)
        robot.client.wait_job.return_value = dict(
            id='a', status='error', phase='canceled', result=dict(ros_status=5)
        )
        self.robot = robot
        self.skills = object.__new__(Go2Skills)
        self.skills.robot = robot
        self.skills.turn_scan = self.skills.bearing_monitor = None
        self.skills.profile = SimpleNamespace(timeout_s=10)
        self.skills._localized = AsyncMock(
            side_effect=[pose(1), pose(1.5), pose(2), dict(pose(2.1), navigation={})]
        )

    async def test_confirm_stop(self):
        with patch('asyncio.sleep', new=AsyncMock()):
            result = await self.skills.wait_waypoint(self.goal, (0, 0, 0.3), 0, view_pose=True)
        self.assertTrue(result['reached_view_pose'])
        self.robot.client.cancel_job.assert_called_once_with('a')

    async def test_other_owner(self):
        self.robot._snapshot.return_value['active_job']['id'] = 'other'
        with self.assertRaises(RobotUnavailable):
            await self.robot.finish_observation('a')
        self.robot.client.cancel_job.assert_not_called()

    async def test_abort_is_not_arrival(self):
        self.robot.client.wait_job.return_value['result']['ros_status'] = 6
        with self.assertRaises(RobotUnavailable):
            await self.robot.finish_observation('a')
        self.assertEqual(self.robot._job_id, 'a')

    def racing_stop(self):
        raw = self.robot._snapshot.return_value
        active = raw['active_job']
        active['params']['task_id'] = 'ours'
        active['goal_id'] = 'ros-goal'
        self.robot._snapshot.side_effect = [
            raw,
            dict(raw, active_job=None, chassis=dict(raw['chassis'], forwarding=False)),
        ]
        self.robot.client.cancel_job.return_value = dict(
            active, cancel_requested=True, already_canceling=False
        )
        receipt = dict(
            active, phase='canceled', status='error', result=dict(ros_status=4, missed_waypoints=[])
        )
        self.robot.client.wait_job.return_value = receipt
        return receipt

    async def test_ros_completed_during_owned_stop(self):
        self.racing_stop()
        with patch('asyncio.sleep', new=AsyncMock()):
            held = await self.skills.wait_waypoint(self.goal, (0, 0, 0.3), 0, view_pose=True)
        self.assertEqual(held['stopped_job'], 'a')
        self.assertIsNone(self.robot._job_id)

    async def test_racing_stop_rejects_changed_goal(self):
        self.racing_stop()['goal_id'] = 'another'
        with self.assertRaises(RobotUnavailable):
            await self.robot.finish_observation('a')

    async def test_racing_stop_rejects_missed_waypoints(self):
        self.racing_stop()['result']['missed_waypoints'] = [0]
        with self.assertRaises(RobotUnavailable):
            await self.robot.finish_observation('a')

    async def test_external_cancel_is_not_arrival(self):
        self.racing_stop()
        self.robot.client.cancel_job.return_value['already_canceling'] = True
        with self.assertRaises(RobotUnavailable):
            await self.robot.finish_observation('a')

    async def test_racing_stop_rejects_displacement(self):
        self.racing_stop()
        self.skills._localized.side_effect = [
            pose(1),
            pose(1.5),
            pose(2),
            dict(pose(2.1, 0.22), navigation={}),
        ]
        from uav_agent.robot import SkillError

        with patch('asyncio.sleep', new=AsyncMock()), self.assertRaises(SkillError):
            await self.skills.wait_waypoint(self.goal, (0, 0, 0.3), 0, view_pose=True)
