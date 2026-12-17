"""Demo tolerances retain live pose, speed and source continuity checks."""

import copy
import unittest

from robot_sdk.turn_stability import TurnStability
from test_hover_velocity import state


class DemoTurnTest(unittest.TestCase):
    def test_velocity_bias_and_slow_reads_do_not_mask_real_motion_or_bad_sources(self):
        for fault in (None, 'drift', 'stale', 'frozen', 'excess_speed'):
            observer = TurnStability()
            previous = None
            for i in range(9):
                t = 10 + i * 0.24
                sample = state(t, dz=-0.22)
                sample['odom_age_s'] = 0.01
                sample['linear_velocity'][0] = 0.18
                if fault == 'drift':
                    sample['vision_height']['position'][0] += i * 0.06
                if i >= 5 and fault == 'stale':
                    sample['vision_fresh'] = False
                if i >= 5 and fault == 'frozen':
                    sample = copy.deepcopy(previous)
                if fault == 'excess_speed':
                    sample['linear_velocity'][0] = 0.4
                result = observer.observe(sample, i * 0.36)
                previous = sample
            self.assertEqual(result['status'] == 'holding', fault is None, (fault, result))
