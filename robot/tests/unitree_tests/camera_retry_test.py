"""Go2 camera timeout recovery without a connection to a robot."""

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from robot_sdk.client import RobotClientError

from uav_agent.robot import RobotUnavailable, SkillError
from uav_agent.unitree.robot import UnitreeRobot


class CameraRetryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.robot = UnitreeRobot('localhost', 1, '', robot_id='test', execution='live')
        self.robot.client = Mock()
        self.robot._snapshot = AsyncMock(
            return_value=dict(
                action_available=True,
                chassis=dict(ready=True, lease_confirmed=True),
                monitor=dict(battery=dict(soc_pct=50, age_s=0.1)),
            )
        )
        self.robot._camera_event = Mock()
        self.timeout = RobotClientError('front camera timed out', 503)

    async def test_recovery_returns_only_new_camera_result(self):
        self.robot.client.camera_jpeg.side_effect = [self.timeout, (b'new', {})]
        self.assertEqual(await self.robot.camera(), (b'new', {}))
        self.robot._camera_event.assert_called_with('rgb', 2, 'recovered')
        self.assertEqual(self.robot.client.camera_jpeg.call_count, 2)

    async def test_projection_recovers_on_third_attempt(self):
        self.robot.client.projection_frame.side_effect = [TimeoutError(), self.timeout, {'new': True}]
        self.assertEqual(await self.robot.projection_frame(), {'new': True})
        self.assertEqual(self.robot._snapshot.await_count, 2)

    async def test_bounded_outage(self):
        self.robot.client.camera_jpeg.side_effect = self.timeout
        with self.assertRaises(RobotUnavailable):
            await self.robot.camera()
        self.assertEqual(self.robot.client.camera_jpeg.call_count, 3)

    async def test_other_errors_not_retried(self):
        self.robot.client.camera_jpeg.side_effect = RobotClientError('invalid camera JPEG', 503)
        with self.assertRaises(RobotClientError):
            await self.robot.camera()
        self.robot.client.camera_jpeg.assert_called_once()

    async def test_remote_takeover_prevents_retry(self):
        self.robot.client.camera_jpeg.side_effect = self.timeout
        self.robot._snapshot.return_value['chassis']['manual_active'] = True
        with self.assertRaises(RobotUnavailable):
            await self.robot.camera()
        self.robot.client.camera_jpeg.assert_called_once()

    async def test_skip_frame_while_turning(self):
        self.robot.client.camera_jpeg.side_effect = self.timeout
        self.robot._job_id = 'turn'
        self.robot._snapshot.return_value['active_job'] = {'id': 'turn'}
        with self.assertRaisesRegex(SkillError, 'skip this frame'):
            await self.robot.camera()
        self.robot.client.camera_jpeg.assert_called_once()

    async def test_cancel_during_backoff(self):
        self.robot.client.camera_jpeg.side_effect = self.timeout
        with patch('uav_agent.unitree.robot.asyncio.sleep', side_effect=asyncio.CancelledError):
            with self.assertRaises(asyncio.CancelledError):
                await self.robot.camera()
        self.robot.client.camera_jpeg.assert_called_once()
