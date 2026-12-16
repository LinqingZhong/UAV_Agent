"""Stationary projection boundary and Go2 final yaw regression tests."""

import base64
import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np
from robot_sdk.unitree.observation_turn import TurnRate

from uav_agent.models import Detection
from uav_agent.robot import SkillError
from uav_agent.unitree.static_tree import StaticTreeAgent, stationary_fix


def packet(xs):
    rgb = np.zeros((1080, 1920, 3), np.uint8)
    rgb[200:810, 850:1090, 1] = 180
    raw = np.array([(x, 0, 40 * i, 180 + 50 * i) for i, x in enumerate(xs)], dtype='<i2')
    return dict(
        source='go2_front',
        time_basis='receipt',
        epoch='a',
        skew_ms=20,
        camera_xyz=[0.32715, 0, 0.043],
        count=len(xs),
        cloud_stamp=1.0,
        pose=dict(
            frame='odom',
            child_frame='base_link',
            position=[0, 0, 0.3],
            orientation_xyzw=[0, 0, 0, 1],
            stamp_s=1.0,
        ),
        xyz_mm=base64.b64encode(raw.tobytes()),
        jpeg=base64.b64encode(cv2.imencode('.jpg', rgb)[1].tobytes()),
    )


class SingleFix(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        agent = self.agent = object.__new__(StaticTreeAgent)
        self.robot = NS(
            projection_frame=AsyncMock(),
            local_map=AsyncMock(return_value=dict(epoch='a', occupied=[(2.13, 0, 0.3)])),
        )
        state = dict(position=(0, 0, 0.3), heading=0.0, odom_epoch=0, odom_stamp_s=2.1)
        agent.skills = NS(robot=self.robot, _localized=AsyncMock(return_value=state))
        agent.memory = NS(store_image=Mock(return_value='image'))
        agent.model = NS(detect=AsyncMock(return_value=Detection(True, (450, 180, 550, 760))))
        agent.record = Mock()

        async def current(awaitable, plan):
            return await awaitable

        agent._current = current
        self.plan = NS(revision=1)
        fake_sleep = patch('uav_agent.unitree.static_object.asyncio.sleep', new_callable=AsyncMock)
        fake_sleep.start()
        self.addCleanup(fake_sleep.stop)

    async def test_first_valid_fix_returns_without_second_capture(self):
        self.robot.projection_frame.side_effect = [packet([1800] * 6)]
        xy, epoch, stamp, _ = await self.agent._locate(self.plan, 'tree')
        self.assertAlmostEqual(xy[0], 2.12715)
        self.assertEqual((epoch, stamp), ('static:a', 1.0))
        self.robot.projection_frame.assert_awaited_once()
        self.robot.local_map.assert_awaited_once()

    async def test_stale_scan_cannot_be_reused_after_move(self):
        fresh = packet([1800] * 6)
        fresh['cloud_stamp'] = fresh['pose']['stamp_s'] = 2.0
        self.robot.projection_frame.side_effect = [packet([1800] * 6), fresh]
        _, _, stamp, _ = await self.agent._locate(self.plan, 'tree', previous_stamp=1.0)
        self.assertEqual(stamp, 2.0)
        self.agent.model.detect.assert_awaited_once()

    async def test_map_disagreement_blocks_single_fix(self):
        self.robot.projection_frame.side_effect = [packet([1800] * 6)]
        self.robot.local_map.return_value = dict(epoch='a', occupied=[(4.0, 0.0, 0.3)])
        with self.assertRaisesRegex(SkillError, 'no matching obstacle'):
            await self.agent._locate(self.plan, 'tree')


class ProjectionBoundary(unittest.TestCase):
    box = (450, 180, 550, 760)

    def test_only_boundary_samples_removed(self):
        stats = {}
        good = [1800] * 6
        xy, n = stationary_fix(packet(good + [80] * 4), self.box, stats=stats)
        self.assertEqual((xy, n), stationary_fix(packet(good), self.box))
        self.assertEqual((stats['filtered_points'], n), (4, 6))

    def test_static_three_returns_and_time_limits(self):
        sample = packet([1800] * 3)
        points = np.frombuffer(base64.b64decode(sample['xyz_mm']), dtype='<i2').reshape(-1, 4).copy()
        points[:, 3] = [180, 310, 440]
        sample['xyz_mm'] = base64.b64encode(points.tobytes())
        sample['skew_ms'] = 100
        sample['pose']['stamp_s'] = 1.26455
        stats = {}
        self.assertEqual(stationary_fix(sample, self.box, stats=stats)[1], 3)
        self.assertEqual(stats['pose_skew_ms'], 264.55)
        sample['pose']['stamp_s'] = 1.350
        self.assertEqual(stationary_fix(sample, self.box)[1], 3)
        with self.assertRaisesRegex(SkillError, 'reception skew'):
            stationary_fix(dict(sample, skew_ms=101), self.box)
        sample['pose']['stamp_s'] = 1.351
        with self.assertRaisesRegex(SkillError, 'invalid scan pose'):
            stationary_fix(sample, self.box)
        with self.assertRaisesRegex(SkillError, 'sparse green returns: 2'):
            stationary_fix(packet([1800] * 2), self.box)
        with self.assertRaisesRegex(SkillError, 'short obstacle'):
            stationary_fix(packet([1800] * 3), self.box)

    def test_empty_sparse_bad_depth_and_count_fail(self):
        for xs in ([80] * 8, [1800] * 4 + [80] * 6, [1800] * 6 + [0], [1800] * 6 + [-1]):
            with self.assertRaises(SkillError):
                stationary_fix(packet(xs), self.box)
        bad = packet([1800] * 6)
        bad['count'] += 1
        with self.assertRaises(SkillError):
            stationary_fix(bad, self.box)

    def test_yaw_stall_both_directions_and_stop(self):
        for direction in (1, -1):
            c = TurnRate()
            e = direction * math.radians(7)
            self.assertAlmostEqual(c.command(e, 1.0), 1.3 * e)
            self.assertAlmostEqual(c.command(e, 1.3), 1.3 * e)
            self.assertEqual(c.command(e, 1.7), direction * 0.24)
            self.assertAlmostEqual(c.command(-e, 1.8), -1.3 * e)
            self.assertEqual(c.command(e * 0.5, 1.9), 0.0)
            self.assertEqual(c.command(direction * 2.0, 2.0), direction * 0.45)

    def test_turn_already_inside_and_reacquisition(self):
        for sign in (-1, 1):
            c = TurnRate()

            def step(deg, stamp, direction=sign, controller=c):
                return direction * controller.command(direction * math.radians(deg), stamp)

            self.assertEqual(step(4.99, 0.0), 0.0)
            self.assertGreater(step(5.2, 0.1), 0.0)
            for i in range(1, 12):
                self.assertGreater(step(4.95 if i % 2 else 5.05, 0.1 + i * 0.05), 0.0)
            self.assertEqual(step(4.95, 0.8), 0.24)
            self.assertEqual(step(3.8, 0.85), 0.24)
            self.assertEqual(step(3.4, 0.9), 0.0)
            self.assertEqual(step(4.9, 1.0), 0.0)
            self.assertGreater(step(6.0, 1.1), 0.0)
            self.assertEqual(step(-4.8, 1.2), 0.0)

    def test_stuck_turn_ends_without_false_success(self):
        c = TurnRate()
        for i in range(60):
            c.command(math.radians(5.1 if i % 2 == 0 else 4.95), i * 0.05)
        with self.assertRaisesRegex(RuntimeError, 'stalled'):
            c.command(math.radians(5.1), 3.0)
        c = TurnRate()
        c.command(math.radians(5.1), 0.0)
        self.assertEqual(c.command(math.radians(4.9), 3.1), 0.0)

    def test_replay_with_synthetic_low_speed_deadband(self):
        c = TurnRate()
        error = math.radians(99.3)
        for i in range(250):
            rate = c.command(error, i * 0.05)
            if abs(rate) >= 0.21:
                error -= rate * 0.05
            if not rate:
                break
        self.assertLessEqual(abs(error), math.radians(5))
