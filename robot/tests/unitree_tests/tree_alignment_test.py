import asyncio
import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

from uav_agent.robot import SkillError
from uav_agent.unitree.static_tree import StaticTreeAgent
from uav_agent.unitree.tree_alignment import TreeAlignment, ViewChange, camera_error, observation_step

CENTER = (460, 170, 540, 560)
STATE = dict(position=(0.0, 0.0, 0.3), heading=0.0, odom_stamp_s=2.0)


def scan():
    return dict(
        status='ready',
        frame_id='odom',
        epoch='test',
        position=STATE['position'],
        voxel_m=0.15,
        stamp_s=2.0,
        occupied=[(3.0, 0.0, 0.4)],
        ground=[(0.15 * i, 0.0, 0.075) for i in range(2, 19)],
    )


class AlignmentTest(unittest.TestCase):
    def test_historical_boxes(self):
        for box in ((1, 252, 56, 500), (175, 170, 250, 550), (330, 30, 400, 557)):
            self.assertGreater(camera_error(box), math.radians(9))
        self.assertLess(camera_error((920, 100, 980, 400)), 0)
        self.assertLess(abs(camera_error(CENTER)), 0.01)

    def test_initial_bearing_moves_before_turn_and_survives_a_miss(self):
        a = TreeAlignment(True)
        a.check_epoch('test')
        box = (270, 200, 327, 609)
        first = a.consider(box, STATE, 1.0, True)
        self.assertFalse(first.turn)
        self.assertAlmostEqual(first.heading, camera_error(box))
        next_step = a.consider(None, dict(STATE, heading=-1.0), 2.0, True)
        self.assertTrue(next_step.remembered)
        self.assertEqual(next_step.heading, first.heading)
        self.assertIsNone(a.consider(None, STATE, 3.0, True))
        self.assertFalse(a.consider(box, STATE, 4.0, True).turn)
        with self.assertRaises(SkillError):
            a.check_epoch('changed')

    def test_turn_space_and_ground_required_at_destination_only(self):
        step = ViewChange(0.0, 2.0, 'test', STATE, False)
        m = dict(scan(), occupied=[(0.40, 0.0, 0.3)])
        self.assertEqual(observation_step(m, step, 2.0), (1.25, 0.0, 0.3))
        with self.assertRaisesRegex(SkillError, 'turn clearance'):
            observation_step(dict(m, ground=[]), step, 2.0)
        m['occupied'] = [(1.25, 0.0, 0.3)]
        self.assertEqual(observation_step(m, step, 2.0), (0.50, 0.0, 0.3))
        m['occupied'] = [(x, 0.0, 0.3) for x in (0.25, 0.75, 1.25)]
        with self.assertRaisesRegex(SkillError, 'turn clearance'):
            observation_step(m, step, 2.0)

    def test_memory_step_without_final_standoff(self):
        step = ViewChange(0.0, 2.0, 'test', STATE, False, remembered=True)
        m = dict(scan(), occupied=[(1.24, 0.0, 0.3)])
        self.assertEqual(observation_step(m, step, 2.0), (0.5, 0.0, 0.3))
        self.assertEqual(observation_step(m, step, 0.6), (0.5, 0.0, 0.3))

    def test_offset_reserves_a_turn_and_stays_in_bounds(self):
        step = ViewChange(0.0, 2.0, 'test', STATE, False)
        m = dict(scan(), occupied=[(1.25, -0.5, 0.3)])
        dest = observation_step(m, step, 2.0)
        self.assertGreater(dest[1], 0)
        self.assertLessEqual(dest[1], 0.33)
        self.assertGreaterEqual(math.dist(dest[:2], m['occupied'][0][:2]), 0.48 + 0.15 / math.sqrt(2) + 0.15)
        shorter = observation_step(m, step, 2.0, lambda p: p[1] == 0)
        self.assertLess(shorter[0], dest[0])
        with self.assertRaises(SkillError):
            observation_step(m, step, 2.0, lambda p: False)

    def test_sparse_depth_uses_bearing_independent_of_box_extent(self):
        for box in ((205, 3, 275, 737), (380, 10, 620, 970), (300, 300, 700, 440), (460, 700, 540, 965)):
            with self.subTest(box=box):
                a = TreeAlignment(True)
                a.check_epoch('test')
                change = a.consider(box, STATE, 2.0, sparse=True)
                self.assertFalse(change.turn or change.remembered)
                self.assertAlmostEqual(change.heading, camera_error(box))
                m = scan()
                m['ground'].append((1.25 * math.cos(change.heading), 1.25 * math.sin(change.heading), 0.075))
                dest = observation_step(m, change, 2.0)
                self.assertAlmostEqual(math.atan2(dest[1], dest[0]), change.heading)
                self.assertAlmostEqual(math.dist(dest, STATE['position']), 1.25)

    def test_no_translation_after_fix_or_without_visual_bearing(self):
        self.assertIsNone(TreeAlignment(False).consider(CENTER, STATE, 1.0, True))
        a = TreeAlignment(True)
        a.bearing = 0.0
        self.assertIsNone(a.consider(None, STATE, 1.0, True))
        self.assertIsNone(a.consider(CENTER, STATE, 1.0, False))

    def test_map_freshness(self):
        step = ViewChange(0.0, 2.0, 'test', STATE, False)
        self.assertEqual(observation_step(scan(), step, 2.0), (1.25, 0.0, 0.3))
        for override in [
            dict(position=(1.0, 0.0, 0.3)),
            dict(epoch='reset'),
            dict(stamp_s=0.0),
            dict(status='stale'),
        ]:
            with self.assertRaises(SkillError):
                observation_step({**scan(), **override}, step, 2.0)


class ReobserveTest(unittest.IsolatedAsyncioTestCase):
    async def test_turn_then_advance_then_reacquire(self):
        agent = object.__new__(StaticTreeAgent)
        robot = NS(local_map=AsyncMock(return_value=scan()))
        agent.skills = NS(
            robot=robot, frame=NS(heading=0.0, to_local=tuple), _localized=AsyncMock(return_value=STATE)
        )
        agent.mission = NS(contains=lambda p: True, max_leg_m=2.0)
        agent.deadline = asyncio.get_running_loop().time() + 200
        agent._return_route = []
        agent.record = agent._assert_current = Mock()
        agent.standoff_m = 1.25

        async def current(task, plan):
            return await task

        agent._current = current
        fixed = ((4.0, 0.0), 'static:test', 4.0, STATE)
        agent._sample_object = AsyncMock(
            side_effect=[
                ViewChange(0.0, 1.0, 'test', dict(STATE, heading=-0.6), True),
                ViewChange(0.0, 2.0, 'test', STATE, False),
                fixed,
            ]
        )
        calls = []

        async def navigate(plan, waypoint, turn_only, view_pose):
            self.assertEqual(view_pose, not turn_only)
            calls.append((turn_only, robot.approach_epoch, waypoint.offset))

        agent._navigate_waypoint = navigate
        self.assertEqual(await agent._locate(NS(revision=1), 'tree'), fixed)
        self.assertEqual(calls, [(True, None, (0.0, 0.0, 0.3)), (False, 'static:test', (1.25, 0.0, 0.3))])
        self.assertIsNone(robot.approach_epoch)
