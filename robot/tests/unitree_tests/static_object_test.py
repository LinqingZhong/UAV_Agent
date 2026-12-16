"""Synthetic RGB / lidar fixtures and mocked waypoint dispatch. No robot connection."""

import base64
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np

if __package__:
    from . import approach_modes_test as modes
    from .projection_boundary_test import packet
else:
    import approach_modes_test as modes
    from projection_boundary_test import packet

from uav_agent.models import Detection
from uav_agent.unitree.live_tasks import GREEN_TREE, compile_task
from uav_agent.unitree.live_worker import Search
from uav_agent.unitree.static_object import ObjectVerifier
from uav_agent.unitree.static_tree import TreeVerifier


def color_packet(depths, box, color):
    frame = packet(depths)
    rgb = np.zeros((1080, 1920, 3), np.uint8)
    box_left, box_top, box_right, box_bottom = np.rint(np.array(box) * [1.92, 1.08, 1.92, 1.08]).astype(int)
    rgb[box_top:box_bottom, box_left:box_right] = color
    frame['jpeg'] = base64.b64encode(cv2.imencode('.jpg', rgb)[1].tobytes())
    return frame


class GenericTargetTest(unittest.IsolatedAsyncioTestCase):
    async def test_named_arrival(self):
        for text, expected in [
            ('到达蓝色水瓶', ['find', 'approach_target']),
            ('到达红色假树，然后返回起点', ['find', 'approach_target', 'return_home']),
            ('走到纸箱旁边', ['find', 'approach_target']),
            ('前往黄色箱子后返回起点', ['find', 'approach_target', 'return_home']),
        ]:
            model = Mock(select_action=AsyncMock(side_effect=expected[1:]))
            steps, labels = await compile_task(model, text)
            self.assertEqual([s.skill for s in steps], expected)
            self.assertIn(steps[0].text, labels[0])

    async def test_reject_wrong_or_unknown_subject(self):
        for text in ('到达它', '到达目标', '到达', '到达行人', '到达前方2米', '寻找箱子，靠近椅子'):
            model = Mock(
                select_action=AsyncMock(
                    side_effect=['find', 'approach_target']
                    if text.startswith('寻找')
                    else ['approach_target']
                )
            )
            with self.assertRaises(ValueError):
                await compile_task(model, text)

    def test_object_geometry_without_foliage(self):
        a = object.__new__(Search)
        a.model = Mock()
        self.assertIsInstance(a.verifier_for(GREEN_TREE), TreeVerifier)
        for label, box, color in [
            ('蓝色水瓶', (485, 340, 520, 540), (245, 0, 0)),
            ('红色假树', (430, 0, 580, 860), (0, 0, 215)),
            ('白色箱子', (245, 290, 760, 660), (230, 230, 230)),
        ]:
            with self.subTest(label=label):
                verifier = a.verifier_for(label)
                self.assertIsInstance(verifier, ObjectVerifier)
                frame = color_packet([1800] * 6, box, color)
                xy, n = verifier.locate(frame, box)
                self.assertEqual(n, 6)
                self.assertAlmostEqual(xy[0], 2.12715)

    async def test_generic_reference_from_search(self):
        obs = SimpleNamespace(jpeg=b'original')
        verifier = ObjectVerifier(Mock())
        good = Detection(True, (420, 300, 680, 720))
        self.assertTrue(verifier.first(obs, good).confirmed)
        self.assertEqual(verifier.reference, (obs, good.box))
        self.assertFalse(verifier.first(obs, Detection(True, None)).confirmed)

    async def test_progressive_then_precise_approach(self):
        # Exercise the live agent with the same isolated waypoint/odometry fixture.
        fixture = modes.ApproachModes('test_first_sparse_frame_then_realign_and_fix')
        fixture.agent_type = Search
        fixture.addCleanup = self.addCleanup  # Bind the sleep patch to the running test loop.
        await fixture.asyncSetUp()
        a = fixture.agent
        a.results[0]['target'] = '蓝色水瓶'
        fixture.target += 1.25
        box = (470, 300, 540, 670)
        a.model.detect.return_value = Detection(True, box)
        first, second = [color_packet([1800] * n, box, (255, 0, 0)) for n in (2, 6)]
        second['pose']['position'][0] = 1.25
        second['pose']['stamp_s'] = second['cloud_stamp'] = 3.0
        fixture.robot.projection_frame.side_effect = [first, second]
        result = await fixture.run_step()
        self.assertEqual(result['status'], 'completed', result)
        self.assertAlmostEqual(result['distance_m'], 1.25)
        self.assertAlmostEqual(fixture.calls[0][1], 1.25, places=3)
        self.assertEqual(
            [c.kwargs['matched_points'] for c in a.record.call_args_list if c.args[0] == 'approach_fix'],
            [2, 6],
        )
