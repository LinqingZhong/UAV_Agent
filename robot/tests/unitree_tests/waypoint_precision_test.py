"""Run the production executor callbacks on synthetic odometry, without ROS or a robot."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch


def load_executor():
    src = (
        Path(__file__).resolve().parents[2]
        / 'robot_sdk/unitree/go2_waypoint_executor/scripts/waypoint_sequence.py'
    )
    spec = importlib.util.spec_from_file_location('sequence_under_test', src)
    module = importlib.util.module_from_spec(spec)
    modules = {
        name: Mock()
        for name in (
            'rclpy',
            'rclpy.action',
            'rclpy.node',
            'rclpy.qos',
            'rclpy.task',
            'geometry_msgs.msg',
            'nav2_msgs.action',
            'nav_msgs.msg',
            'std_msgs.msg',
            'visualization_msgs.msg',
        )
    }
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
        n.targets = [NS(point=NS(x=0.0, y=0.0))]
        n.pose = NS(position=NS(x=0.5, y=0.0), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))
        n.final_radius, n.index, n.leg_stamp = self.module.FINAL_RADIUS_M, 0, 100
        n.shift_since = n.settle_anchor = n.progress = n.waiting_stamp = None
        n.retry_until = None
        n.static_approach, n.enabled, n.boundary = False, True, None
        n.return_via = False
        n.leg_started, n.leg_timeout = 0.0, 120.0
        n.ready = lambda now: True
        n.finish, n.hold, n.issue, n.get_logger = Mock(), Mock(), Mock(), Mock()
        self.module.time = NS(monotonic=lambda: n.odom_at)

    def sample(self, t, distance):
        self.node.odom_at = t
        self.node.odom_stamp = round(t * 1e9)
        self.node.pose.position.x = distance
        self.node.tick()

    def test_approach_boundary_needs_stability_and_a_separate_full_hold(self):
        n = self.node
        n.static_approach = True
        for i in range(5):
            self.sample(i / 10, 0.154 + i * 0.0004)
        n.hold.assert_not_called()
        self.sample(0.5, 0.156)
        n.hold.assert_called_once()
        self.sample(1.49, 0.159)
        n.finish.assert_not_called()
        self.sample(1.5, 0.158)
        n.finish.assert_called_once_with('succeed')
        n.issue.assert_not_called()

    def test_near_stop_does_not_change_other_legs_or_precision(self):
        for mode in ('normal', 'outside', 'custom', 'not_tracking', 'turn', 'drift', 'stamp_gap'):
            with self.subTest(mode=mode):
                self.setUp()
                n = self.node
                n.static_approach = mode != 'normal'
                n.enabled = mode != 'not_tracking'
                if mode == 'custom':
                    n.final_radius = 0.148
                for i in range(10):
                    if mode == 'turn':
                        n.pose.orientation.z = i * 0.01
                    if mode == 'drift':
                        n.pose.position.y = i * 0.003
                    self.sample(
                        i / 10 + (i // 3) * 0.25 if mode == 'stamp_gap' else i / 10,
                        0.161 if mode == 'outside' else 0.156,
                    )
                n.finish.assert_not_called()
                n.hold.assert_not_called()

    def test_approach_rebound_and_cancel(self):
        n = self.node
        n.static_approach = True
        for i in range(6):
            self.sample(i / 10, 0.156)
        self.sample(0.6, 0.161)
        n.issue.assert_called_once()
        self.assertIsNone(n.settle_anchor)
        n.active_goal.is_cancel_requested = True
        self.sample(0.7, 0.155)
        n.finish.assert_called_once_with('canceled')

    def test_shared_reservation_and_approach_scope(self):
        n = self.node
        n.reserved = False
        request = NS(poses=[NS(header=NS(frame_id='map'), pose=NS(position=NS(x=1, y=0, z=0)))])
        self.assertEqual(n.accept_approach(request), self.module.GoalResponse.ACCEPT)
        self.assertTrue(n.static_approach)
        self.assertEqual(n.accept(request), self.module.GoalResponse.REJECT)
        self.assertTrue(n.static_approach)
        n.reserved = False
        request.poses *= 2
        self.assertEqual(n.accept_approach(request), self.module.GoalResponse.REJECT)
        self.assertEqual(n.accept(request), self.module.GoalResponse.ACCEPT)
        self.assertFalse(n.static_approach)

    def test_gateway_selects_dedicated_server_only_for_static_target(self):
        from robot_sdk.unitree.waypoints import WaypointAction

        action = WaypointAction.__new__(WaypointAction)
        action.client, action.approach_client = Mock(), Mock()
        params = {'approach_epoch': 'static:test'}
        self.assertIs(action.route_client(params), action.client)
        params['approach_target'] = [1, 2]
        action.approach_client.server_is_ready.return_value = False
        self.assertIs(action.route_client(params), action.client)
        action.approach_client.server_is_ready.return_value = True
        self.assertIs(action.route_client(params), action.approach_client)

    def test_recorded_124mm_stop_requires_full_dwell(self):
        self.assertEqual(self.node.final_radius, 0.15)
        self.sample(0.0, 0.125)
        self.sample(0.95, 0.124)
        self.node.finish.assert_not_called()
        self.sample(1.01, 0.124)
        self.node.finish.assert_called_once_with('succeed')

    def test_return_via_holds_across_16cm_rebound_but_home_stays_precise(self):
        for via in (False, True):
            with self.subTest(via=via):
                self.setUp()
                n = self.node
                n.return_via = via
                for i, distance in enumerate([0.151, 0.149, 0.154, 0.161]):
                    self.sample(i / 10, distance)
                    n.finish.assert_not_called()
                self.sample(0.4, 0.161)
                if via:
                    n.finish.assert_called_once_with('succeed')
                    n.issue.assert_not_called()
                else:
                    n.finish.assert_not_called()
                    n.issue.assert_called_once()

    def test_return_via_rejects_stale_dwell_exit_and_cancellation(self):
        n = self.node
        n.return_via = True
        self.sample(0.0, 0.17)
        self.sample(0.45, 0.17)
        n.finish.assert_not_called()
        self.sample(0.5, 0.191)
        n.issue.assert_called_once()
        n.active_goal.is_cancel_requested = True
        self.sample(0.6, 0.16)
        n.finish.assert_called_once_with('canceled')

    def test_via_api_is_scoped_and_falls_back_before_dispatch(self):
        from robot_sdk.unitree.waypoints import WaypointAction, route_params

        params = dict(frame='map', execution='live', task_id='r', points=[[1, 2, 0]], return_via=True)
        self.assertTrue(route_params(params)['return_via'])
        for change in (
            dict(frame='base_link'),
            dict(execution='preview'),
            dict(task_id=None),
            dict(observe_yaw_rad=0),
            dict(approach_epoch='static:1'),
            dict(points=params['points'] * 3),
        ):
            with self.assertRaises(ValueError):
                route_params(dict(params, **change))
        action = WaypointAction.__new__(WaypointAction)
        action.client, action.via_client = Mock(), Mock()
        action.via_client.server_is_ready.return_value = False
        self.assertIs(action.route_client(params), action.client)
        action.via_client.server_is_ready.return_value = True
        self.assertIs(action.route_client(params), action.via_client)

    def test_boundary_noise_and_odometry_dwell(self):
        for i in range(20):
            self.sample(i * 0.05, 0.148 if i % 2 == 0 else 0.155)
        self.node.finish.assert_not_called()
        self.sample(1.0, 0.155)
        self.node.finish.assert_called_once_with('succeed')
        self.node.hold.assert_called_once()
        self.node.issue.assert_not_called()

    def test_must_enter_inner_radius_and_reacquire_after_exit(self):
        self.sample(0, 0.151)
        self.sample(1.2, 0.151)
        self.node.hold.assert_not_called()
        self.sample(1.3, 0.119)
        self.sample(2.0, 0.161)
        self.node.issue.assert_called_once()
        self.assertIsNone(self.node.settle_anchor)
        self.node.finish.assert_not_called()

    def test_rebound_rearms_inside_then_requires_full_dwell(self):
        self.sample(0.0, 0.1496)
        self.sample(0.45, 0.1640)
        self.sample(0.65, 0.1495)
        self.sample(0.85, 0.1642)
        self.assertEqual(self.node.hold.call_count, 2)
        self.node.issue.assert_called_once_with(self.node.targets[0])
        self.assertIsNone(self.node.settle_anchor)
        self.sample(1.0, 0.134)
        self.sample(1.95, 0.149)
        self.node.finish.assert_not_called()
        self.sample(2.0, 0.149)
        self.node.finish.assert_called_once_with('succeed')

    def test_retry_does_not_make_inner_aim_mandatory(self):
        for t, distance in [(0.0, 0.149), (0.1, 0.165), (0.5, 0.145), (1.4, 0.145), (2.3, 0.145)]:
            self.sample(t, distance)
        self.node.finish.assert_not_called()
        self.sample(2.5, 0.145)
        self.node.finish.assert_called_once_with('succeed')

    def test_stationary_near_miss_replans_once_and_still_aborts(self):
        self.sample(0.0, 0.162)
        self.sample(1.95, 0.162)
        self.node.issue.assert_not_called()
        self.sample(2.0, 0.162)
        self.sample(4.2, 0.162)
        self.node.issue.assert_called_once_with(self.node.targets[0])
        self.node.hold.assert_called_once()
        self.node.finish.assert_not_called()
        self.sample(6.0, 0.162)
        self.node.finish.assert_called_once_with('abort')

    def test_recovery_does_not_override_cancel_stale_or_shift(self):
        for condition in ('cancel', 'stale', 'shift'):
            with self.subTest(condition=condition):
                self.setUp()
                self.sample(0.0, 0.162)
                if condition == 'cancel':
                    self.node.active_goal.is_cancel_requested = True
                elif condition == 'stale':
                    self.node.ready = lambda now: False
                else:
                    self.node.shift_since = 1.0
                self.sample(2.0, 0.162)
                self.node.issue.assert_not_called()
                if condition == 'shift':
                    self.node.finish.assert_not_called()
                else:
                    self.node.finish.assert_called_once_with('canceled' if condition == 'cancel' else 'abort')

    def test_no_motion_aborts_but_does_not_treat_detour_as_stall(self):
        self.sample(0, 0.55)
        self.sample(5.0, 0.61)
        self.sample(7.0, 0.61)
        self.node.finish.assert_not_called()
        self.sample(11.0, 0.61)
        self.node.finish.assert_called_once_with('abort')

    def test_reject_shifted_global_end_not_intermediate_or_stale_point(self):
        msg = NS(
            header=NS(frame_id='odom', stamp=NS(sec=0, nanosec=99)),
            ns='global_path',
            type=4,
            action=0,
            points=[NS(x=1.0, y=1.0), NS(x=0.59, y=0.0)],
        )
        self.node.global_path(msg)
        msg.header.stamp.nanosec = 101
        msg.points[-1].x = 0.01
        self.node.global_path(msg)
        self.node.finish.assert_not_called()
        self.node.odom_at = 1.0
        msg.points[-1].x = 0.13
        self.node.global_path(msg)
        self.node.hold.assert_called_once()
        self.sample(2.0, 0.5)
        self.node.finish.assert_not_called()
        self.sample(2.51, 0.5)
        self.node.finish.assert_called_once_with('abort')

    def test_hold_until_two_fresh_restored_paths_and_new_waypoint(self):
        n = self.node
        n.odom_at = 0.0
        n.get_clock = lambda: NS(now=lambda: NS(nanoseconds=160))
        n.enabled = True
        n.hold = lambda: setattr(n, 'enabled', False)
        msg = NS(
            header=NS(frame_id='map', stamp=NS(sec=0, nanosec=110)),
            ns='global_path',
            type=4,
            action=0,
            points=[NS(x=0.5, y=1.0), NS(x=0.9, y=0.0)],
        )
        n.global_path(msg)
        self.assertFalse(n.enabled)
        msg.points[-1].x = 0.02
        for stamp in [120, 120, 115]:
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
