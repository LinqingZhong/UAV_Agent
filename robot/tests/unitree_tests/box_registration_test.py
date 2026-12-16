import unittest
from dataclasses import replace

import cv2
import numpy as np

from uav_agent.robot import Observation
from uav_agent.unitree.box_registration import register_box


def image(color, shape, dx=0, dy=0):
    frame = np.full((400, 500, 3), 50, np.uint8)
    if shape == 'square':
        cv2.rectangle(frame, (150 + dx, 100 + dy), (248 + dx, 218 + dy), color, -1)
    elif shape == 'circle':
        cv2.circle(frame, (200 + dx, 160 + dy), 48, color, -1)
    else:
        cv2.line(frame, (158 + dx, 203 + dy), (233 + dx, 120 + dy), color, 15)
    return Observation(
        cv2.imencode('.png', frame)[1].tobytes(), {}, (0.0, 0.0, 0.3), 0.0, 1, 1.0 if not dx else 2.0
    )


class RegistrationTests(unittest.TestCase):
    box = (300, 250, 500, 550)

    def test_color_independent_xy_translation(self):
        for color, shape in [((0, 0, 240), 'circle'), ((245, 60, 25), 'square'), ((220, 220, 220), 'slash')]:
            with self.subTest(shape=shape):
                a, b = image(color, shape), image(color, shape, 14, -8)
                self.assertEqual(register_box(a, b, self.box), (328, 230, 528, 530))

    def test_stale_or_changed_pose_is_not_tracked(self):
        a, b = image((230, 230, 230), 'circle'), image((230, 230, 230), 'circle', 14, 5)
        for bad in (
            a,
            replace(b, pose=(0.3, 0, 0.3)),
            replace(b, heading=0.5),
            replace(b, time_s=10.0),
            replace(b, epoch=2),
        ):
            self.assertIsNone(register_box(a, bad, self.box))

    def test_uniform_or_missing_target_is_not_tracked(self):
        a, b = image((230, 230, 230), 'circle'), image((50, 50, 50), 'circle', 14, 5)
        self.assertIsNone(register_box(a, b, self.box))
        self.assertIsNone(register_box(a, b, (0, 0, 150, 150)))
