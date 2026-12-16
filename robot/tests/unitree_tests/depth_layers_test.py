"""Synthetic projected surfaces. No model, device access or recorded data required."""

import base64
import unittest

import cv2
import numpy as np

if __package__:
    from .projection_boundary_test import packet
else:
    from projection_boundary_test import packet

from uav_agent.robot import SkillError
from uav_agent.unitree.depth_layers import LayerError, select_surface
from uav_agent.unitree.projection_fusion import projected_fix
from uav_agent.unitree.static_tree import stationary_fix


def surface(depth, width, height, n=18):
    # Pinhole projection, in metres and normalized image coordinates.
    return np.column_stack(
        (
            np.full(n, depth),
            np.linspace(0.3, 0.3 + height, n),
            np.linspace(-0.4, 0.4, n) * width / depth,
            np.linspace(-0.4, 0.4, n) * height / depth,
        )
    )


def choose(*clouds, width=0.5, height=0.6, mask=None, stats=None):
    x, z, u, v = np.vstack(clouds).T
    box = (-width / 4, -height / 4, width / 4, height / 4)
    matched = (abs(u) <= width / 4) & (abs(v) <= height / 4)
    if mask is not None:
        matched &= mask
    return select_surface(x, z, u, v, box, (1.0, 1.0), z > 0.12, matched, stats=stats)


class DepthLayers(unittest.TestCase):
    def test_non_green_rgb_and_scale(self):
        for w, h, d in [(0.12, 0.09, 1.0), (0.55, 0.50, 2.0), (1.65, 0.32, 3.5), (0.18, 1.6, 3.0)]:
            with self.subTest(width=w, height=h, depth=d):
                cloud = np.array(
                    [
                        (d, y, z, z + h / 2 + 0.2)
                        for y in np.linspace(-0.45 * w, 0.45 * w, 5)
                        for z in np.linspace(-0.45 * h, 0.45 * h, 6)
                    ]
                )
                rgb = np.zeros((1080, 1920, 3), np.uint8)
                dx, dy = 550 * w / d, 550 * h / d
                box = (965 - dx, 525 - dy, 965 + dx, 525 + dy)
                box_left, box_top, box_right, box_bottom = map(round, box)
                rgb[box_top:box_bottom, box_left:box_right] = (195, 50, 20)
                p = packet([1000] * len(cloud))
                p['jpeg'] = base64.b64encode(cv2.imencode('.jpg', rgb)[1])
                p['xyz_mm'] = base64.b64encode(np.rint(cloud * 1000).astype('<i2').tobytes())
                box = np.rint(np.array(box) / [1.92, 1.08, 1.92, 1.08]).astype(int)
                xy, count = projected_fix(p, box)
                self.assertAlmostEqual(xy[0], d + 0.32715, places=3)
                self.assertAlmostEqual(xy[1], 0.0, places=3)
                self.assertEqual(count, 30)
                with self.assertRaisesRegex(SkillError, 'no green'):
                    stationary_fix(p, box)

    def test_one_or_many_far_returns_and_near_noise(self):
        for n in (1, 8):
            stats = {}
            g = choose(surface(2, 0.5, 0.6), surface(4, 0.5, 0.6, n), surface(0.8, 0.03, 0.1, 1), stats=stats)
            self.assertEqual(len(g), 18)
            self.assertEqual(stats['selected_depth_m'], 2.0)
            self.assertEqual(stats['rejected_points'], n + 1)

    def test_trim_tail_inside_layer(self):
        points = surface(2, 0.5, 0.6)
        points[-1, 0] += 0.14
        self.assertEqual(len(choose(points)), 17)

    def test_large_slanted_surface(self):
        points = surface(2, 1.6, 0.6)
        points[:, 0] += np.linspace(-0.4, 0.4, len(points))
        self.assertEqual(len(choose(points, width=1.6)), len(points))

    def test_equal_layers(self):
        with self.assertRaisesRegex(LayerError, 'ambiguous'):
            choose(surface(2, 0.5, 0.6), surface(3, 0.75, 0.9))

    def test_occluder_cannot_be_ignored_by_mask(self):
        near, far = surface(1, 0.05, 0.1, 4), surface(2, 0.5, 0.6)
        for mask in (None, np.arange(22) >= 4):
            with self.assertRaisesRegex(LayerError, 'occlusion'):
                choose(near, far, mask=mask)

    def test_background_continues_beyond_box(self):
        with self.assertRaisesRegex(LayerError, 'background plane'):
            choose(surface(2, 1.1, 0.6, 48))

    def test_flat_patch_and_floor(self):
        for z in (0.03, 0.4):
            points = surface(2, 0.5, 0.6)
            points[:, 1] = z
            with self.assertRaises(LayerError):
                choose(points)
