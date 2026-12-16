"""Run the production executor callbacks on synthetic odometry, without ROS or a robot."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch


def load_executor():
    src = Path(__file__).resolve().parents[2]/'robot_sdk/unitree/go2_waypoint_executor/scripts/waypoint_sequence.py'
    spec = importlib.util.spec_from_file_location('sequence_under_test', src)
    module = importlib.util.module_from_spec(spec)
    modules = {name: Mock() for name in ('rclpy', 'rclpy.action', 'rclpy.node', 'rclpy.qos', 'rclpy.task',
               'geometry_msgs.msg', 'nav2_msgs.action', 'nav_msgs.msg', 'std_msgs.msg', 'visualization_msgs.msg')}
    modules['rclpy.node'].Node = object
    modules['visualization_msgs.msg'].Marker = NS(LINE_STRIP=4, ADD=0)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class ArrivalTests(unittest.TestCase):
    def setUp(self):
        self.module = load_executor()
        q = self.module.WaypointSequence
        n = self.node = q.__new__(q)
        n.active_goal = NS(is_cancel_requested=False)
        n.targets = [NS(point=NS(x=0., y=0.))]
        n.pose = NS(position=NS(x=.5, y=0.), orientation=NS(x=0., y=0., z=0., w=1.))
        n.final_radius, n.index, n.leg_stamp = self.module.FINAL_RADIUS_M, 0, 100
        n.shift_since = n.settle_anchor = n.progress = n.waiting_stamp = None
        n.retry_until = None
        n.leg_started, n.leg_timeout = 0., 120.
        n.ready = lambda now: True
        n.finish, n.hold, n.issue, n.get_logger = Mock(), Mock(), Mock(), Mock()
        self.module.time = NS(monotonic=lambda: n.odom_at)

    def sample(self, t, distance):
        self.node.odom_at = t
        self.node.pose.position.x = distance
        self.node.tick()

    def test_recorded_124mm_stop_requires_full_dwell(self):
        self.assertEqual(self.node.final_radius, .15)
        self.sample(0., .125)
        self.sample(.95, .124)
        self.node.finish.assert_not_called()
        self.sample(1.01, .124)
        self.node.finish.assert_called_once_with('succeed')

    def test_boundary_noise_and_odometry_dwell(self):
        for i in range(20):
            self.sample(i*.05, .148 if i%2 == 0 else .155)
        self.node.finish.assert_not_called()
        self.sample(1., .155)
        self.node.finish.assert_called_once_with('succeed')
        self.node.hold.assert_called_once()
        self.node.issue.assert_not_called()

    def test_must_enter_inner_radius_and_reacquire_after_exit(self):
        self.sample(0, .151)
        self.sample(1.2, .151)
        self.node.hold.assert_not_called()
        self.sample(1.3, .119)
        self.sample(2., .161)
        self.node.issue.assert_called_once()
        self.assertIsNone(self.node.settle_anchor)
        self.node.finish.assert_not_called()

    def test_rebound_rearms_inside_then_requires_full_dwell(self):
        self.sample(0., .1496)
        self.sample(.45, .1640)
        self.sample(.65, .1495)
        self.sample(.85, .1642)
        self.assertEqual(self.node.hold.call_count, 2)
        self.node.issue.assert_called_once_with(self.node.targets[0])
        self.assertIsNone(self.node.settle_anchor)
        self.sample(1., .134)
        self.sample(1.95, .149)
        self.node.finish.assert_not_called()
        self.sample(2., .149)
        self.node.finish.assert_called_once_with('succeed')

    def test_retry_does_not_make_inner_aim_mandatory(self):
        for t, distance in [(0., .149), (.1, .165), (.5, .145), (1.4, .145), (2.3, .145)]:
            self.sample(t, distance)
        self.node.finish.assert_not_called()
        self.sample(2.5, .145)
        self.node.finish.assert_called_once_with('succeed')

    def test_stationary_near_miss_replans_once_and_still_aborts(self):
        self.sample(0., .162)
        self.sample(1.95, .162)
        self.node.issue.assert_not_called()
        self.sample(2., .162)
        self.sample(4.2, .162)
        self.node.issue.assert_called_once_with(self.node.targets[0])
        self.node.hold.assert_called_once()
        self.node.finish.assert_not_called()
        self.sample(6., .162)
        self.node.finish.assert_called_once_with('abort')

    def test_recovery_does_not_override_cancel_stale_or_shift(self):
        for condition in ('cancel', 'stale', 'shift'):
            with self.subTest(condition=condition):
                self.setUp()
                self.sample(0., .162)
                if condition == 'cancel':
                    self.node.active_goal.is_cancel_requested = True
                elif condition == 'stale':
                    self.node.ready = lambda now: False
                else:
                    self.node.shift_since = 1.
                self.sample(2., .162)
                self.node.issue.assert_not_called()
                if condition == 'shift':
                    self.node.finish.assert_not_called()
                else:
                    self.node.finish.assert_called_once_with('canceled' if condition == 'cancel' else 'abort')

    def test_no_motion_aborts_but_does_not_treat_detour_as_stall(self):
        self.sample(0, .55)
        self.sample(5., .61)
        self.sample(7., .61)
        self.node.finish.assert_not_called()
        self.sample(11., .61)
        self.node.finish.assert_called_once_with('abort')

    def test_reject_shifted_global_end_not_intermediate_or_stale_point(self):
        msg = NS(header=NS(frame_id='odom', stamp=NS(sec=0,nanosec=99)), ns='global_path',
                 type=4,action=0,points=[NS(x=1.,y=1.),NS(x=.59,y=0.)])
        self.node.global_path(msg)
        msg.header.stamp.nanosec = 101
        msg.points[-1].x = .01
        self.node.global_path(msg)
        self.node.finish.assert_not_called()
        self.node.odom_at = 1.
        msg.points[-1].x = .13
        self.node.global_path(msg)
        self.node.hold.assert_called_once()
        self.sample(2., .5)
        self.node.finish.assert_not_called()
        self.sample(2.51, .5)
        self.node.finish.assert_called_once_with('abort')

    def test_hold_until_two_fresh_restored_paths_and_new_waypoint(self):
        n = self.node
        n.odom_at = 0.
        n.get_clock = lambda: NS(now=lambda: NS(nanoseconds=160))
        n.enabled = True
        n.hold = lambda: setattr(n, 'enabled', False)
        msg = NS(header=NS(frame_id='map', stamp=NS(sec=0, nanosec=110)), ns='global_path',
                 type=4, action=0, points=[NS(x=.5,y=1.), NS(x=.9,y=0.)])
        n.global_path(msg)
        self.assertFalse(n.enabled)
        msg.points[-1].x = .02
        for stamp in [120,120,115]:
            msg.header.stamp.nanosec = stamp
            n.global_path(msg)
        self.assertIsNotNone(n.shift_since)
        msg.header.stamp.nanosec = 150
        n.global_path(msg)
        self.assertIsNone(n.shift_since)
        n.waypoint(msg)
        self.assertFalse(n.enabled)
        msg.header.stamp.nanosec = 170
        n.waypoint(msg)
        self.assertTrue(n.enabled)
        n.finish.assert_not_called()
