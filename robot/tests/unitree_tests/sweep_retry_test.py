"""Go2 floor discrimination and bounded, separately counted search failures."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
from robot_sdk.unitree.observation_turn import check_sweep

from uav_agent.instruction_agent import InstructionAgent
from uav_agent.unitree.instruction_agent import Go2InstructionAgent


class SweepTests(unittest.TestCase):
    position = (0.0, 0.0, 0.274)

    def setUp(self):
        self.floor = np.array(
            [(x / 20, y / 20, 0.006 if x % 3 == 0 else -0.01) for x in range(-7, 8) for y in range(-7, 8)]
        )
        self.scan = dict(
            status='ready',
            epoch='a',
            frame_id='odom',
            voxel_m=0.15,
            occupied=[(0.225, -0.225, 0.075)],
            turn_points=self.floor,
        )

    def test_flat_floor_quantized_to_seven_centimeters(self):
        check_sweep(self.scan, self.position)

    def test_low_obstacle_in_same_voxel_blocks(self):
        self.scan['turn_points'] = np.vstack((self.floor, [0.22, -0.21, 0.05]))
        with self.assertRaisesRegex(RuntimeError, 'insufficient clearance'):
            check_sweep(self.scan, self.position)

    def test_high_obstacle_or_uncertain_floor_still_blocks(self):
        for change in [
            dict(occupied=[(0.225, -0.225, 0.225)]),
            dict(turn_points=None),
            dict(turn_points=self.floor[:10]),
            dict(turn_points=self.floor + 0.1),
            dict(status='stale'),
        ]:
            with self.assertRaises(RuntimeError):
                check_sweep({**self.scan, **change}, self.position)


class RetryTests(unittest.TestCase):
    def test_failed_search_has_separate_budget(self):
        agent = object.__new__(Go2InstructionAgent)
        agent.actions, agent._view_failures = 2, 0
        agent.active, agent.record = 'look', Mock()
        for i in range(5):
            agent.actions += 1
            stop = agent._failed_search_action(NS(revision=1), NS(skill='find'))
            self.assertEqual(stop, i == 4)
            self.assertEqual(agent.actions, 2)
        self.assertEqual(agent._view_failures, 5)

    def test_shared_agent_still_counts_attempts(self):
        agent = object.__new__(InstructionAgent)
        agent.actions, agent._view_failures = 2, 0
        self.assertFalse(agent._failed_search_action(None, NS(skill='find')))
        self.assertEqual(agent.actions, 2)
        self.assertEqual(agent._view_failures, 1)
