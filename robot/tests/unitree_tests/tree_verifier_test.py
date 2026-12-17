"""Go2 tree confirmation on independent observations, without model weights."""

import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np

from uav_agent.models import Detection
from uav_agent.robot import Observation
from uav_agent.unitree.object_vision import Go2Vision
from uav_agent.unitree.static_tree import StaticTreeAgent, TreeVerifier, foliage_candidate, lower_support


def frame(t, green=150):
    image = np.zeros((200, 320, 3), np.uint8)
    image[20:180, 32:96, 1] = green
    return Observation(cv2.imencode('.jpg', image)[1].tobytes(), {}, (0.0, 0.0, 0.0), 0.0, 1, t)


class TreeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = Mock()
        self.model.detect = AsyncMock(return_value=Detection(True, (100, 100, 300, 900), detail='Yes'))
        self.verifier = TreeVerifier(self.model)
        self.box = (100, 100, 300, 900)
        self.verifier.first(frame(1), Detection(True, self.box))

    async def test_full_frame_requires_new_vote(self):
        obs = frame(2, 160)
        self.model.detect.return_value = Detection(False, detail='No')
        self.assertFalse((await self.verifier.check('tree', obs, None)).confirmed)
        self.model.detect.assert_awaited_once_with('tree', obs)
        self.model.detect.return_value = Detection(True, (100, 100, 300, 900), detail='Yes')
        self.assertTrue((await self.verifier.check('tree', frame(3, 165), None)).confirmed)

    async def test_no_reuse_after_motion_duplicate_epoch_or_loss(self):
        obs = frame(2, 155)
        for bad in (
            frame(2),
            frame(2, 0),
            replace(obs, heading=0.2),
            replace(obs, epoch=9),
            replace(obs, time_s=10.0),
            replace(obs, pose=(0.1, 0.0, 0.0)),
        ):
            self.assertFalse((await self.verifier.check('tree', bad, None)).confirmed)
        self.model.detect.assert_not_awaited()

    async def test_non_green_full_frame_cannot_seed(self):
        verifier = TreeVerifier(self.model)
        self.assertFalse(verifier.first(frame(1, 0), Detection(True, self.box)).confirmed)
        self.assertIsNone(verifier.reference)

    async def test_shift_is_bounded_and_fresh_localization_agrees(self):
        verifier = TreeVerifier(self.model)
        shifted = (175, 100, 375, 900)
        vote = verifier.first(frame(1), Detection(True, shifted))
        self.assertTrue(vote.confirmed)
        self.assertLess(abs(vote.box[0] - 100), 6)
        self.assertEqual(vote.box[2] - vote.box[0], 200)
        fresh = frame(2, 160)
        second = await verifier.check('tree', fresh, None)
        self.model.detect.assert_awaited_once_with('tree', fresh)
        self.assertTrue(second.confirmed)
        far = TreeVerifier(self.model)
        self.assertFalse(far.first(frame(1), Detection(True, (600, 100, 800, 900))).confirmed)
        self.assertIsNone(far.reference)

    async def test_reject_floor_strip_and_no_vote_without_model(self):
        verifier = TreeVerifier(self.model)
        self.assertFalse(verifier.first(frame(1), Detection(False, self.box)).confirmed)
        image = np.zeros((200, 320, 3), np.uint8)
        image[145:180, 75:95, 1] = 180
        obs = replace(frame(1), jpeg=cv2.imencode('.jpg', image)[1].tobytes())
        self.assertFalse(verifier.first(obs, Detection(True, (300, 100, 380, 900))).confirmed)

    def test_relaxed_green_fraction_keeps_pixel_minimum(self):
        image = np.zeros((400, 400, 3), np.uint8)
        image[100:300, 150:160, 1] = 180
        obs = replace(frame(1), jpeg=cv2.imencode('.png', image)[1].tobytes())
        box = (250, 250, 750, 750)
        self.assertEqual(TreeVerifier.foliage(obs, box)[0], box)
        image[100:300, 155:160, 1] = 0
        obs = replace(frame(1), jpeg=cv2.imencode('.png', image)[1].tobytes())
        self.assertIsNone(TreeVerifier.foliage(obs, box)[0])


class ContinuityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = Mock(spec=Go2Vision)
        self.verifier = TreeVerifier(self.model)
        self.model.detect = AsyncMock(
            side_effect=lambda target, obs, suggested_box: Detection(True, suggested_box, 'Yes')
        )

    async def test_registered_frame_requires_its_own_semantic_confirmation(self):
        box = (100, 100, 300, 900)
        prior = frame(1)
        self.verifier.first(prior, Detection(True, box))
        other = AsyncMock(return_value=Detection(True, (600, 100, 700, 900)))
        fresh = frame(2, 165)
        vote = await self.verifier.check('tree', fresh, other)
        self.assertTrue(vote.confirmed)
        self.model.detect.assert_awaited_once_with('tree', fresh, suggested_box=box)
        other.assert_not_awaited()
        self.model.detect.side_effect = None
        self.model.detect.return_value = Detection(False, box, 'No')
        self.assertFalse((await self.verifier.check('tree', frame(3, 120), other)).confirmed)
        self.assertIs(self.verifier.reference[0], fresh)

    def scene(self, centers):
        image = np.zeros((270, 480, 3), np.uint8)
        for x in centers:
            image[15:180, x - 15 : x + 15, 1] = 150
        return replace(frame(2), jpeg=cv2.imencode('.jpg', image)[1].tobytes())

    async def test_reacquisition_requires_unambiguous_bearing_and_new_vote(self):
        obs = self.scene([240])
        for bad, bearing in [(self.scene([209, 271]), 0), (obs, 0.7), (self.scene([]), 0)]:
            self.assertIsNone(foliage_candidate(bad, bearing))
            self.assertFalse((await self.verifier.preview('tree', bad, bearing)).confirmed)
        self.model.detect.assert_not_awaited()
        self.assertTrue((await self.verifier.preview('tree', obs, 0)).confirmed)
        self.model.detect.side_effect = None
        self.model.detect.return_value = Detection(False, detail='No')
        self.assertFalse((await self.verifier.preview('tree', obs, 0)).confirmed)

    async def test_motion_hint_cannot_cross_epoch_or_replace_a_fresh_frame(self):
        agent = object.__new__(StaticTreeAgent)
        agent.model = self.model
        prior = replace(self.scene([230]), time_s=1)
        box = (440, 50, 511, 710)
        obs = self.scene([240])
        for bad in [replace(obs, epoch=2), replace(obs, heading=1), replace(obs, time_s=8), prior]:
            self.assertIsNone(await agent.track_motion('tree', prior, box, bad))
        self.model.detect.assert_not_awaited()
        self.assertTrue((await agent.track_motion('tree', prior, box, obs)).confirmed)
        self.assertIs(self.model.detect.await_args.args[1], obs)

    def test_lower_support_requires_a_compact_vertical_cluster_in_the_same_surface(self):
        heights = np.array([0.14, 0.17, 0.21, 0.38, 0.43, 0.51, 0.56])
        xyz = np.c_[np.ones(7), [0, 0.01, -0.01, 0.2, 0.2, 0.2, 0.2], heights]
        stats = {}
        np.testing.assert_array_equal(lower_support(xyz, heights, stats), xyz[:3])
        self.assertEqual(stats['anchor_points'], 3)
        for subset in (xyz[1:], xyz[[0, 0, 0, 3, 4, 5, 6]]):
            self.assertIs(lower_support(subset, subset[:, 2], stats), subset)
        for lateral in ([0, 0.15, 0], [-0.12, -0.12, -0.12]):
            xyz[:3, 1] = lateral
            self.assertIs(lower_support(xyz, heights, stats), xyz)
            self.assertEqual(stats['anchor_source'], 'surface')
