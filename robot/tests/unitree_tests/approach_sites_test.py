"""Go2-only approach planning with recorded geometry and simulated waypoint receipts."""

import base64
import math
import struct
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import numpy as np

from uav_agent.instructions import Step
from uav_agent.mission import MissionFrame
from uav_agent.robot import SkillError
from uav_agent.unitree.approach_sites import far_obstacles, select_site
from uav_agent.unitree.open_search import search_mission
from uav_agent.unitree.planner_approach import approach_offset
from uav_agent.unitree.static_object import StaticObjectAgent


def scene():
    state = dict(position=(0.0, 0.0, 0.3), heading=0.0, odom_stamp_s=12.0, odom_epoch=1)
    target = (2.5, 0.0)
    scan = dict(
        status='ready',
        frame_id='odom',
        epoch='map',
        position=state['position'],
        voxel_m=0.15,
        stamp_s=12.0,
        occupied=[(*target, 0.3)],
        ground=[(0.15 * i, 0.15 * j, 0.075) for i in range(1, 15) for j in range(-10, 11)],
    )
    return dict(
        scan=scan,
        state=state,
        target=target,
        epoch='static:map',
        direct=(1.25, 0.0, 0.3),
        standoff=1.25,
        max_leg=2.0,
        contains=lambda p: True,
    )


class ApproachSites(unittest.TestCase):
    def test_recorded_turn_prefers_larger_margin(self):
        args = scene()
        args['scan']['occupied'].append(args['direct'])
        # The first reachable side on one side has almost no spare FAR margin.
        far = np.array([[1.5, 1.15]])
        point, _ = select_site(**args, far=far)
        self.assertLess(point[1], 0)
        self.assertGreater(math.dist(point[:2], args['direct'][:2]), 0.736)

    def test_relocation_is_short_and_clear(self):
        args = scene()
        args['scan']['position'] = args['state']['position'] = args['direct']
        goal, _ = select_site(**args, relocate=True)
        self.assertTrue(0.35 <= math.dist(goal, args['direct']) <= 0.85)
        self.assertAlmostEqual(math.dist(goal[:2], args['target']), 1.25)
        args['contains'] = lambda p: False
        with self.assertRaises(SkillError):
            select_site(**args, relocate=True)

    def test_clear_endpoint_across_obstacle_is_a_planner_decision(self):
        args = scene()
        args['scan']['occupied'].append((0.60, 0.0, 0.3))
        self.assertEqual(select_site(**args), (args['direct'], 'direct'))

    def test_side_goal_keeps_range_and_bounds(self):
        args = scene()
        args['scan']['occupied'].append(args['direct'])
        args['contains'] = lambda p: p[1] < 0
        goal, mode = select_site(**args)
        self.assertEqual(mode, 'side')
        self.assertLess(goal[1], 0)
        self.assertAlmostEqual(math.dist(goal[:2], args['target']), 1.25)
        self.assertGreater(math.dist(goal, args['direct']), 0.58)
        self.assertLessEqual(math.dist(goal, args['state']['position']), 1.97)

    def test_forward_fallback_only_with_progress_and_ground(self):
        args = scene()
        args['scan']['ground'] = [(0.6, 0.0, 0.075)]
        goal, mode = select_site(**args)
        self.assertEqual(mode, 'forward')
        self.assertGreater(goal[0], 0.2)
        self.assertLess(goal[0], 1.0)
        for ground in ([], [(1.25, 0.0, 0.075)]):
            args['scan'].update(ground=ground, occupied=[args['direct']])
            with self.assertRaises(SkillError):
                select_site(**args)

    def test_prefer_clear_view_from_stop_to_target(self):
        args = scene()
        # This obstacle is beyond the original endpoint, between the camera and the tree.
        args['scan']['occupied'].append((1.95, 0.0, 0.3))
        point, kind = select_site(**args)
        self.assertEqual(kind, 'side')
        self.assertGreater(abs(point[1]), 0.25)

    def test_reject_invalid_maps(self):
        for change in (
            dict(epoch='reset'),
            dict(status='stale'),
            dict(frame_id='base_link'),
            dict(stamp_s=11.2),
            dict(position=(0.1, 0.0, 0.3)),
            dict(voxel_m=0),
        ):
            args = scene()
            args['scan'].update(change)
            with self.assertRaises(SkillError):
                select_site(**args)

    def test_monitor_is_optional_and_never_approves_an_unsafe_site(self):
        args = scene()
        packet = dict(
            ts=50.0,
            frame='odom',
            age={'pose': 0.01, 'obs': 0.1},
            pose=[0, 0, 0],
            obs={'origin': [1, 0, 0], 'data': base64.b64encode(struct.pack('<hhh', 25, 0, 30)).decode()},
        )
        position = args['state']['position']
        far = far_obstacles(packet, position, 51.0)
        self.assertEqual(select_site(**args, far=far)[1], 'side')
        for change in (
            dict(pose=[0.15, 0, 0]),
            dict(ts=49.0),
            dict(frame='map'),
            dict(obs={}),
            dict(ts=52.0),
        ):
            self.assertIsNone(far_obstacles({**packet, **change}, position, 51.0))

    def test_recorded_terrain_projection_geometry(self):
        args = scene()
        pos = (2.0891, 1.2543, 0.29565)
        target = (3.225435, -0.733019)
        direct = approach_offset(pos, target, 2.0, 1.25)
        args.update(target=target, direct=direct)
        args['state']['position'] = pos
        args['scan'].update(
            position=pos,
            occupied=[(2.325, 0.375, 0.225), (*target, 0.375)],
            ground=[(2.625, 0.375, 0.075), (3.825, 0.375, 0.075)],
        )
        far = np.array([[2.56, 0.22], [3.17, 0.56], [3.24, 0.63]])
        goal, mode = select_site(**args, far=far)
        self.assertEqual(mode, 'side')
        self.assertGreater(goal[0], 3.70)
        self.assertAlmostEqual(math.dist(goal[:2], target), 1.25)
        self.assertLessEqual(math.dist(pos, goal), 1.97)


class ApproachAlignment(unittest.IsolatedAsyncioTestCase):
    async def test_reject_turn_that_did_not_center_target(self):
        agent = object.__new__(StaticObjectAgent)
        state = scene()['state']
        agent.skills = NS(waypoints_dispatched=1, _localized=AsyncMock(return_value=state))
        agent.record = Mock()
        agent._change_view = AsyncMock()

        async def current(task, plan):
            return await task

        agent._current = current
        with self.assertRaisesRegex(SkillError, 'not centered'):
            await agent._face_target(NS(revision=1), state, (0.0, 1.25), 12.0, 'static:map')
        agent._change_view.assert_awaited_once()

    async def test_side_arrival_recomputes_heading_from_measured_position(self):
        args = scene()
        state = args['state']
        scan = args['scan']
        scan['occupied'].append(args['direct'])
        agent = object.__new__(StaticObjectAgent)
        robot = NS(execution='live', approach_epoch=None, local_map=AsyncMock(return_value=scan))
        frame = MissionFrame(state['position'], 0.31, 1)
        agent.skills = NS(
            robot=robot,
            frame=frame,
            waypoints_dispatched=0,
            _localized=AsyncMock(side_effect=lambda **kw: dict(state)),
        )
        agent._return_reason = None
        agent.results = [dict(skill='find', status='found', target='tree')]
        agent._return_route = []
        agent.mission = search_mission('find tree')
        agent.standoff_m = 1.25
        agent._locate = AsyncMock(return_value=(args['target'], args['epoch'], 12.0, dict(state)))
        agent.record = Mock()
        agent._assert_current = Mock()
        agent.deadline = math.inf
        calls = []

        async def current(task, plan):
            return await task

        async def navigate(plan, wp, turn_only=False, **kwargs):
            point = frame.to_world(wp.offset)
            bearing = math.atan2(-point[1], 2.5 - point[0])
            self.assertAlmostEqual(
                math.remainder(math.radians(wp.yaw_deg) + frame.heading - bearing, math.tau), 0
            )
            calls.append(turn_only)
            agent.skills.waypoints_dispatched += 1
            if turn_only:
                self.assertIsNone(robot.approach_epoch)
                state['heading'] = bearing
            else:
                self.assertEqual(robot.approach_epoch, 'static:map')
                self.assertGreater(abs(point[1]), 0.3)
                state.update(position=(point[0] - 0.10, point[1], point[2]), heading=1.8)
                scan['position'] = state['position']

        agent._current = current
        agent._navigate_waypoint = navigate
        result = await agent._execute_step(NS(revision=1), 1, Step('approach_target'))
        self.assertEqual(calls, [False, True])
        self.assertEqual(result['status'], 'completed')
        self.assertIsNone(robot.approach_epoch)
        self.assertTrue(any(c.args[0] == 'approach_alignment' for c in agent.record.call_args_list))
