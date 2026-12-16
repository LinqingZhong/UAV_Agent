"""Go2 tree confirmation on independent observations, without model weights."""

import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np

from uav_agent.models import Detection
from uav_agent.robot import Observation
from uav_agent.unitree.static_tree import TreeVerifier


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
