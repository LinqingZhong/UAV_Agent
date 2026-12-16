"""Offline waypoint and heading tests. No connection to a robot."""

import asyncio
import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

if __package__:
    from .projection_boundary_test import packet
else:
    from projection_boundary_test import packet

from uav_agent.instructions import Step
from uav_agent.mission import MissionFrame
from uav_agent.models import Detection
from uav_agent.unitree.open_search import search_mission
from uav_agent.unitree.planner_approach import approach_offset
from uav_agent.unitree.static_tree import StaticTreeAgent, stationary_fix


class ApproachModes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        a = self.agent = object.__new__(getattr(self, 'agent_type', StaticTreeAgent))
        state = self.state = dict(position=(0.0, 0.0, 0.3), heading=0.0, odom_epoch=0, odom_stamp_s=1.1)
        frame = MissionFrame(state['position'], 0.0, 0)
        self.target = 2.12715
        self.calls = []

        async def local_map():
            return dict(
                status='ready',
                frame_id='odom',
                epoch='a',
                stamp_s=state['odom_stamp_s'],
                position=state['position'],
                voxel_m=0.15,
                occupied=[(self.target, 0.0, 0.3)],
                ground=[(0.15 * i, 0.0, 0.075) for i in range(2, 30)],
            )

        robot = self.robot = NS(
            execution='live', approach_epoch=None, local_map=local_map, projection_frame=AsyncMock()
        )
        a.skills = NS(
            robot=robot,
            frame=frame,
            waypoints_dispatched=0,
            _localized=AsyncMock(side_effect=lambda **kw: dict(state)),
        )
        a.deadline = asyncio.get_running_loop().time() + 240
        a._return_route = []
        a._return_reason = None
        a.results = [dict(skill='find', status='found', target='tree')]
        a.record, a._assert_current = Mock(), Mock()
        a.memory = NS(store_image=Mock(return_value='img'))
        a.model = NS(detect=AsyncMock(return_value=Detection(True, (450, 180, 550, 760))))
        a.mission = search_mission('find tree')
        a.standoff_m = 1.25

        async def current(task, plan):
            return await task

        async def navigate(plan, wp, turn_only=False, view_pose=False):
            self.assertEqual(view_pose, wp.id.startswith(a.waypoint_prefix + '_observe_'))
            self.calls.append((turn_only, wp.offset[0]))
            a.skills.waypoints_dispatched += 1
            state.update(
                position=frame.to_world(wp.offset),
                heading=math.radians(wp.yaw_deg) if turn_only else 0.45,
                odom_stamp_s=state['odom_stamp_s'] + 1,
            )
            await a.skills.bearing_monitor(dict(id=wp.id), state)

        a._current, a._navigate_waypoint = current, navigate
        sleep = patch('uav_agent.unitree.static_object.asyncio.sleep', new_callable=AsyncMock)
        sleep.start()
        self.addCleanup(sleep.stop)

    async def run_step(self):
        result = await self.agent._execute_step(NS(revision=1), 1, Step('approach_target'))
        self.assertIsNone(self.agent.skills.bearing_monitor)
        self.assertIsNone(self.robot.approach_epoch)
        return result

    async def test_measured_stop_needs_no_micro_waypoints(self):
        self.target = 2.2967988178045045
        self.agent._locate = AsyncMock(return_value=((self.target, 0.0), 'static:a', 1.0, self.state))

        async def arrive(plan, waypoint):
            self.calls.append(waypoint.offset[0])
            self.state.update(position=(self.target - 1.3864777547340614, 0.0, 0.3))

        self.agent._navigate_waypoint = arrive
        result = await self.run_step()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['legs'], 1)
        self.assertEqual(len(self.calls), 1)
        self.assertAlmostEqual(self.calls[0], self.target - 1.25)

    async def test_standoff_band_and_dispatch_agree(self):
        for distance in (1.07, 1.25, 1.386, 1.43, 1.069, 1.431):
            with self.subTest(distance=distance):
                self.target = distance
                self.agent._locate = AsyncMock(return_value=((distance, 0.0), 'static:a', 1.0, self.state))
                self.agent._navigate_waypoint = AsyncMock()
                dest = approach_offset(self.state['position'], (distance, 0.0), 2.0, 1.25)
                result = await self.run_step()
                self.assertEqual(result['status'] == 'completed', 1.07 <= distance <= 1.43)
                if distance <= 1.43:
                    self.assertIsNone(dest)
                    self.agent._navigate_waypoint.assert_not_awaited()
                else:
                    self.assertAlmostEqual(dest[0], 0.181)
                    self.agent._navigate_waypoint.assert_awaited_once()
                    self.assertIn('no progress', result['reason'])

    def test_short_leg_cap_does_not_create_micro_waypoint(self):
        self.assertIsNone(approach_offset((0.0, 0.0, 0.3), (2.0, 0.0), 0.17, 1.25))

    async def test_registered_search_box_direct_then_correct_arrival_heading(self):
        self.agent._target_reference = NS(jpeg=b'prior', heading=0.0), (450, 180, 550, 760)
        self.robot.projection_frame.side_effect = [packet([1800] * 6)]
        with patch('uav_agent.unitree.static_object.register_box', return_value=(450, 180, 550, 760)):
            result = await self.run_step()
        self.assertEqual(result['status'], 'completed')
        self.agent.model.detect.assert_not_awaited()
        self.assertEqual([turn for turn, _ in self.calls], [False, True])
        self.assertAlmostEqual(self.calls[0][1], 0.87715)
        self.assertAlmostEqual(self.state['heading'], 0.0)
        self.assertIn('target_heading', [c.args[0] for c in self.agent.record.call_args_list])

    async def test_first_sparse_frame_then_realign_and_fix(self):
        self.target += 1.25
        second = packet([1800] * 6)
        second['pose']['position'][0] = 1.25
        second['pose']['stamp_s'] = second['cloud_stamp'] = 3.0
        self.robot.projection_frame.side_effect = [packet([1800] * 2), second]
        result = await self.run_step()
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual([turn for turn, _ in self.calls], [False, True, False, True])
        self.assertAlmostEqual(self.calls[0][1], 1.25, places=3)
        self.assertAlmostEqual(result['distance_m'], 1.25)
        self.assertEqual(self.robot.projection_frame.await_count, 2)

    async def test_missed_frame_uses_bearing_then_single_fix(self):
        self.target += 2.0
        frames = []
        for t, x, count in ((1.0, 0.0, 2), (3.0, 1.25, 6), (5.0, 2.0, 6)):
            image = packet([1800] * count)
            image['pose']['position'][0] = x
            image['pose']['stamp_s'] = image['cloud_stamp'] = t
            frames.append(image)
        self.robot.projection_frame.side_effect = frames
        match = self.agent.model.detect.return_value
        self.agent.model.detect.side_effect = [match, Detection(False), match]
        result = await self.run_step()
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual([turn for turn, _ in self.calls], [False, True, False, True, False, True])
        self.assertAlmostEqual(self.calls[2][1], 2.0, places=3)
        steps = [
            c.kwargs['remembered'] for c in self.agent.record.call_args_list if c.args[0] == 'tree_observe'
        ]
        self.assertEqual(steps, [False, True])

    async def test_unstable_pose_is_retried(self):
        first, second = packet([1800] * 6), packet([1800] * 6)
        first['pose']['position'][0] = 0.06
        second['pose']['stamp_s'] = second['cloud_stamp'] = 2.0
        self.state['odom_stamp_s'] = 2.1
        self.robot.projection_frame.side_effect = [first, second]
        result = await self.run_step()
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(self.robot.projection_frame.await_count, 2)
        self.assertIn('capture_retry', [c.args[0] for c in self.agent.record.call_args_list])

    def test_projection_funnel(self):
        stats = {}
        stationary_fix(packet([1800] * 6), (450, 180, 550, 760), stats=stats)
        self.assertEqual(
            [stats[k] for k in ('in_box', 'above_floor', 'projection_valid', 'matched_points')], [6, 6, 6, 6]
        )

    async def test_missing_map_support_retries_from_current_position(self):
        self.agent._locate = AsyncMock(return_value='refreshed')
        result = await self.agent._after_approach_leg(NS(revision=1), 'tree', 1.0, (4.0, 0.0), 'static:a')
        self.assertEqual(result, 'refreshed')
        self.assertEqual(self.agent._locate.await_args.kwargs, dict(bearing=0.0, epoch='a'))
        self.assertEqual(self.calls, [])
