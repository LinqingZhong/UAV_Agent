"""Stationary projection timing on recorded-style inputs. No hardware required."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from uav_agent.robot import SkillError
from uav_agent.unitree.capture_window import CaptureWindow
from uav_agent.unitree.static_object import StaticObjectAgent
from uav_agent.unitree.tree_alignment import TreeAlignment


class CaptureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.window = CaptureWindow()
        self.state = dict(position=[1, 2, 0.3], heading=0, odom_stamp_s=11)
        self.raw = dict(
            chassis=dict(forwarding=False, manual_active=False, lease_confirmed=True),
            monitor=dict(motion=dict(velocity_mps=[0.01, 0, 0], age_s=0.02, error_code=0)),
            odometry=dict(
                frame='odom',
                child_frame='base_link',
                received_age_s=0.01,
                position=self.state['position'],
                orientation_xyzw=(0, 0, 0, 1),
            ),
        )
        clock = patch('uav_agent.unitree.capture_window.time', Mock())
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        for i in range(11):
            self.sample(10 + i / 10)

    def sample(self, t, generation=0):
        self.clock.monotonic.return_value = t
        self.raw['odometry']['stamp_s'] = t
        self.window.observe(self.raw, generation)

    def test_no_credit_after_interruptions(self):
        self.assertIsNotNone(self.window.since(self.state))
        self.assertIsNone(self.window.since(dict(self.state, heading=0.04)))
        self.assertIsNone(self.window.since(dict(self.state, position=[1.03, 2, 0.3])))
        self.sample(11, generation=1)
        self.assertIsNone(self.window.since(self.state))

    def test_motion_resets_history(self):
        for section, key, value in [
            ('chassis', 'forwarding', True),
            ('chassis', 'manual_active', True),
            ('motion', 'velocity_mps', [0.12, 0, 0]),
            ('motion', 'age_s', 0.3),
            ('odometry', 'received_age_s', 0.3),
        ]:
            with self.subTest(section=section, key=key):
                section = self.raw['monitor']['motion'] if section == 'motion' else self.raw[section]
                for i in range(11):
                    self.sample(10 + i / 10)
                self.assertIsNotNone(self.window.since(self.state))
                with patch.dict(section, {key: value}):
                    self.sample(11)
                self.assertIsNone(self.window.since(self.state))

    async def test_fast_path_needs_fresh_image_and_entire_cloud_window(self):
        a = object.__new__(StaticObjectAgent)
        a.continuous_search, a.record = True, Mock()

        async def current(awaitable, plan):
            return await awaitable

        a._current = current
        packet = dict(epoch='a', cloud_stamp=10.95, cloud_start_stamp=10.68, image_age_s=0.1)
        alignment = TreeAlignment(allow_steps=True)
        for changes in ({}, {'image_age_s': 0.5}, {'cloud_start_stamp': 9.5}, {'cloud_start_stamp': 0}):
            read = AsyncMock(side_effect=[dict(packet, **changes), packet])
            a.skills = NS(robot=NS(capture_window=self.window, projection_frame=read))
            with patch('uav_agent.unitree.static_object.asyncio.sleep', new_callable=AsyncMock) as wait:
                self.assertEqual(await a._first_projection(NS(revision=1), self.state, 0, alignment), packet)
                if changes:
                    wait.assert_awaited_once_with(0.65)
                else:
                    wait.assert_not_awaited()
                self.assertEqual(read.await_count, 2 if changes else 1)
        a.skills.robot.projection_frame = AsyncMock(return_value=dict(packet, epoch='reset'))
        with self.assertRaises(SkillError):
            await a._first_projection(NS(revision=1), self.state, 0, alignment)
