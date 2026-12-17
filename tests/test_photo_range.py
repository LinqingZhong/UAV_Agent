import importlib.util
import io
import unittest

import numpy as np
from PIL import Image

from uav_agent.photo_range import estimate_photo_range, photo_approach_distance
from uav_agent.robot import Observation


class PhotoRangeTests(unittest.TestCase):
    def test_narrow_stereo_target_requires_a_coherent_two_dimensional_surface(self):
        grid = np.zeros((36, 64))
        meta = dict(
            aligned_depth_mm=grid,
            depth_source='stereo',
            depth_status='ready',
            width=1280,
            height=720,
            depth_rgb_intrinsics=[700, 700, 640, 360],
        )
        obs = Observation(b'', meta, (0, 0, 1), 0, 1, 0)
        box = (420, 455, 580, 545)
        grid[17, 30:34] = 2100
        self.assertIsNone(obs.subject_depth_m(box))
        grid[18, [28, 35]] = 2100
        self.assertAlmostEqual(obs.subject_depth_m(box), 2.1)
        grid[18, 28] = 4000
        self.assertIsNone(obs.subject_depth_m(box))
        grid[18, [28, 35]] = 2100
        grid[17, 30:34] = 0
        self.assertIsNone(obs.subject_depth_m(box))
        meta['depth_status'] = 'stereo_time_mismatch'
        grid[17, 30:34] = 2100
        self.assertIsNone(obs.subject_depth_m(box))

    @unittest.skipUnless(importlib.util.find_spec('cv2'), 'requires OpenCV for feature tracking')
    def test_tracking_reduces_range_error_under_box_jitter_without_waiving_limits(self):
        panel = Image.fromarray(np.random.default_rng(7).integers(0, 256, (40, 80), dtype=np.uint8))

        def image(width):
            scene = Image.new('L', (1000, 600), 128)
            scene.paste(panel.resize((width, width // 2)), (500 - width // 2, 300 - width // 4))
            output = io.BytesIO()
            scene.save(output, 'JPEG', quality=95)
            return output.getvalue()

        images = {'a': image(160), 'b': image(216)}
        first = dict(
            observer_pose_m=(0, 0, 1), heading_rad=0, odom_epoch=1, image='a', box_1000=(420, 435, 580, 565)
        )
        last = dict(first, observer_pose_m=(0.8, 0, 1), image='b', box_1000=(396, 410, 604, 590))
        rough = estimate_photo_range(first, last, 72)
        result = estimate_photo_range(first, last, 72, load_image=images.__getitem__)
        self.assertEqual(result.source, 'visual_features')
        truth = 0.8 / (216 / 160 - 1)
        self.assertAlmostEqual(result.estimate_m, truth, delta=0.1)
        self.assertLess(result.lower_m, truth)
        self.assertGreater(result.upper_m, truth)
        self.assertFalse(rough.within((0, 3)))
        self.assertTrue(result.within((0, 3)))
        self.assertFalse(result.within((0, 2)))
        self.assertLessEqual(photo_approach_distance(result, (0, 2), last['box_1000'], retreat=False), 0.65)
        for change in [dict(odom_epoch=2), dict(observer_pose_m=(0, 0, 1)), dict(gimbal_pitch_rad=1)]:
            self.assertIsNone(estimate_photo_range(first, dict(last, **change), 72, load_image=images.get))
