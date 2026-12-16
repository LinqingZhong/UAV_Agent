"""Offline Go2 return selection with synthetic maps and a fake waypoint executor."""

import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

from uav_agent.mission import MissionFrame
from uav_agent.robot import SkillError
from uav_agent.unitree.instruction_agent import Go2InstructionAgent
from uav_agent.unitree.return_route import shortcut_index


class ReturnTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.frame = MissionFrame((4.0, -1.0, 0.30), math.pi / 2, 5)
        self.route = [
            (0.0, 0.0, 0.0),
            (1.0, 1.5, 0.0),
            (0.59, 0.14, 0.0),
            (-0.71, 0.17, 0.0),
            (-2.32, 0.22, 0.0),
        ]
        self.state = dict(position=self.frame.to_world((-0.8, 0.0, 0.0)), odom_stamp_s=20.0, odom_epoch=5)
        self.scan = dict(
            status='ready',
            frame_id='odom',
            epoch='scan',
            stamp_s=20.0,
            position=self.state['position'],
            voxel_m=0.15,
            occupied=[],
            ground=[(4.0, -1.0 - i / 10, 0.075) for i in range(10)],
        )

    def pick(self, **overrides):
        return shortcut_index(self.route, 0, 2, self.frame, self.state, {**self.scan, **overrides}, 2.0)

    def test_home_beats_boundary_detour_in_rotated_frame(self):
        self.assertEqual(self.pick(), 0)
        self.assertEqual(self.pick(ground=None, occupied=self.scan['ground']), 0)

    def test_obstacle_at_midpoint_and_outside_envelope(self):
        self.assertIsNone(self.pick(occupied=[(4.5, -1.4, 0.3)]))
        self.assertEqual(self.pick(occupied=[(4.7, -1.4, 0.3)]), 0)

    def test_no_shortcut_on_unknown_or_stale_data(self):
        for change in [
            dict(ground=[]),
            dict(frame_id='other'),
            dict(status='stale'),
            dict(stamp_s=19.0),
            dict(position=(1.0, 2.0, 0.3)),
            dict(epoch=''),
        ]:
            with self.subTest(change=change):
                self.assertIsNone(self.pick(**change))
        self.state['odom_epoch'] = 6
        with self.assertRaises(SkillError):
            self.pick()

    def test_stop_index_and_distance_limit(self):
        self.assertIsNone(shortcut_index(self.route, 1, 2, self.frame, self.state, self.scan, 2.0))
        self.assertIsNone(shortcut_index(self.route, 0, 2, self.frame, self.state, self.scan, 0.81))

    async def test_reconsider_after_first_return_and_skip_two_legs(self):
        a = object.__new__(Go2InstructionAgent)
        a.skills = NS(
            robot=NS(execution='live'),
            frame=self.frame,
            requires_free_space=False,
            profile=NS(capabilities={'map3d'}),
            read_map=AsyncMock(return_value=self.scan),
        )
        a.last_state = dict(self.state, position=self.frame.to_world(self.route[-1]))
        a.mission = NS(max_leg_m=2.0)
        a._return_route = self.route.copy()
        a.record = Mock()
        visits = []

        async def current(task, plan):
            return await task

        async def navigate(plan, wp):
            visits.append(wp.offset)
            a._remember_return_waypoint(wp.offset)
            a.last_state = (
                self.state if len(visits) == 1 else dict(self.state, position=self.frame.to_world(wp.offset))
            )

        a._current, a._navigate_waypoint = current, navigate
        await a._follow_return_route(NS(revision=1))
        self.assertEqual(visits, [self.route[3], self.route[0]])
        self.assertEqual(a._return_route, [self.route[0]])
        self.assertEqual(a.record.call_args.kwargs['skipped'], 2)
        a.skills.read_map.assert_awaited_once()
