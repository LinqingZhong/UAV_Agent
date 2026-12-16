"""Generic visual agreement, ground veto and approach isolation. No live robot."""

import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

if __package__:
    from . import approach_modes_test as modes
    from .projection_boundary_test import packet
else:
    import approach_modes_test as modes
    from projection_boundary_test import packet

from uav_agent.models import Detection
from uav_agent.robot import Observation
from uav_agent.unitree.live_worker import Search
from uav_agent.unitree.object_vision import consistent_answer, visual_description
from uav_agent.unitree.planner_approach import Go2ApproachAgent
from uav_agent.unitree.projection_fusion import GroundContradiction, check_ground
from uav_agent.unitree.static_object import ObjectVerifier


class VisionTests(unittest.IsolatedAsyncioTestCase):
    def test_keep_qualifiers(self):
        for text, label in [
            ('一根蓝色立柱', 'blue vertical pillar'),
            ('黄色的水瓶', 'yellow water bottle'),
            ('红色假树', 'red artificial tree'),
            ('小白椅', 'small white chair'),
            ('带条纹的蓝色箱子', '带条纹的蓝色箱子'),
            ('orange suitcase', 'orange suitcase'),
        ]:
            self.assertEqual(visual_description(text), label)

    def test_crop_explanation(self):
        for label, detail, ok in [
            ('chair', 'Yes. The image shows a floor', False),
            ('bottle', 'Yes, it is not visible', False),
            ('box', 'Yes. A box on the floor', True),
            ('floor lamp', 'Yes. It is a floor lamp', True),
            ('carpet', 'Yes. It shows a carpet', True),
        ]:
            self.assertEqual(consistent_answer(label, Detection(True, detail=detail)).confirmed, ok)

    async def test_requires_fresh_grounding(self):
        model = Mock(detect=AsyncMock())
        verifier = ObjectVerifier(model)
        obs = Observation(b'1', {}, (0.0, 0.0, 0.0), 0.0, 1, 1.0)
        vote = Detection(True, (100, 700, 500, 989))
        verifier.first(obs, vote)
        detector = AsyncMock(side_effect=[Detection(True, (430, 700, 730, 989)), vote])
        self.assertFalse((await verifier.check('box', obs, detector)).confirmed)
        with patch('uav_agent.unitree.static_object.register_box', return_value=vote.box):
            for i, ok in [(2, False), (3, True)]:
                fresh = replace(obs, jpeg=bytes([i]), time_s=float(i))
                self.assertEqual((await verifier.check('box', fresh, detector)).confirmed, ok)
                detector.assert_awaited_with('box', fresh)
        model.detect.assert_not_awaited()

    def test_ground_requires_broad_support(self):
        for size in [30, 100, 450]:
            u, v = np.meshgrid(np.linspace(0.1, 0.9, 4) * size, np.linspace(0.1, 0.9, 4) * size)
            h = np.zeros_like(u)
            ok = np.ones_like(u, dtype=bool)
            box = (0, 0, size, size)
            with self.assertRaises(GroundContradiction):
                check_ground(u, v, h, ok, box)
            check_ground(u, v, h, ok & (v < size * 0.5), box)
            check_ground(u, v * 0.1, h, ok, box)
            h[1, 1] = 0.16
            check_ground(u, v, h, ok, box)

    async def test_rejected_candidate_returns_to_search(self):
        a = object.__new__(Search)
        a.model, a.exploration, a.evidence = Mock(), None, ['old']
        a._ground_conflict = AsyncMock(return_value=True)
        step = NS(skill='find', text='白色椅子')
        with patch.object(Go2ApproachAgent, '_inspect_visual_target', new=AsyncMock(return_value=True)):
            found = await a._inspect_visual_target(
                NS(revision=1),
                'view',
                step,
                None,
                prechecked=(Mock(), Detection(True, (400, 200, 600, 800)), 0.0),
            )
        self.assertFalse(found)
        self.assertEqual(a.evidence, [])
        self.assertIsNone(a._target_reference)
        self.assertIsNone(a._alternate_hint)

    async def test_no_approach_fallback_on_contradiction(self):
        fixture = modes.ApproachModes('test_first_sparse_frame_then_realign_and_fix')
        fixture.agent_type = Search
        fixture.addCleanup = self.addCleanup
        await fixture.asyncSetUp()
        a = fixture.agent
        a.results[0]['target'] = '白色椅子'
        fixture.robot.projection_frame.return_value = packet([1800] * 4)
        with patch.object(ObjectVerifier, 'locate', side_effect=GroundContradiction('ground')):
            result = await fixture.run_step()
        self.assertNotEqual(result['status'], 'completed')
        self.assertEqual(fixture.calls, [])
        self.assertIsNone(a._aim_heading)
