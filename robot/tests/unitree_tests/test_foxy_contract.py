"""Run directly on Go2 with Foxy sourced. The fixture uses a separate loopback ROS domain."""

import os
import sys
import threading
import time
import unittest
from pathlib import Path

if __name__ != '__main__':
    raise unittest.SkipTest('run this ROS integration test as a separate process with Foxy sourced')

os.environ.update(ROS_DOMAIN_ID='84', ROS_LOCALHOST_ONLY='1', RMW_IMPLEMENTATION='rmw_fastrtps_cpp')
os.environ.pop('FASTRTPS_DEFAULT_PROFILES_FILE', None)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import rclpy
from geometry_msgs.msg import PointStamped
from nav2_msgs.action import FollowWaypoints
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from robot_sdk.client import RobotClientError, UnitreeClient
from robot_sdk.unitree.gateway import serve
from robot_sdk.unitree.go2_waypoint_executor.scripts.waypoint_sequence import WaypointSequence
from robot_sdk.unitree.waypoints import Routes, WaypointAction
from std_msgs.msg import Float32


class WaypointContract(unittest.TestCase):
    def test_static_approach_at_boundary(self):
        # Private domain and namespace, synthetic odometry, no chassis or velocity bridge.
        rclpy.init(args=['--ros-args', '-r', '__ns:=/settle_fixture'])
        sequence = WaypointSequence()
        node = rclpy.create_node('settle_fixture_client')
        backend = WaypointAction(node, '/settle_fixture', 'odometry')
        odometry = node.create_publisher(Odometry, 'odometry', 5)
        runtime = node.create_publisher(Float32, 'runtime', 1)
        path = node.create_publisher(PointStamped, 'way_point', 1)
        targets = []
        node.create_subscription(PointStamped, 'planner_goal', targets.append, 1)

        def feed():
            odom = Odometry()
            odom.header.frame_id = 'odom'
            odom.header.stamp = node.get_clock().now().to_msg()
            odom.pose.pose.orientation.w = 1.0
            odometry.publish(odom)
            runtime.publish(Float32())
            if targets:
                targets[-1].header.stamp = odom.header.stamp
                path.publish(targets[-1])

        node.create_timer(0.04, feed)
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        executor.add_node(sequence)
        spin = threading.Thread(target=executor.spin, daemon=True)
        spin.start()
        cancel = threading.Event()
        watchdog = threading.Timer(10, cancel.set)
        try:
            self.assertTrue(backend.approach_client.wait_for_server(timeout_sec=5))
            watchdog.start()
            params = dict(frame='map', points=[[0.156, 0.0, 0.0]], approach_target=[1.406, 0.0])
            result = backend.follow(params, cancel, lambda **kw: None)
            self.assertEqual(result, (4, []))
            self.assertTrue(sequence.static_approach)
            self.assertTrue(targets)
            self.assertTrue(backend.via_client.wait_for_server(timeout_sec=3))
            params = dict(frame='map', points=[[0.161, 0.0, 0.0]], return_via=True)
            result = backend.follow(params, cancel, lambda **kw: None)
            self.assertEqual(result, (4, []))
            self.assertTrue(sequence.return_via)
            self.assertFalse(sequence.static_approach)
        finally:
            watchdog.cancel()
            executor.shutdown()
            spin.join(timeout=2)
            backend.client.destroy()
            backend.approach_client.destroy()
            backend.via_client.destroy()
            sequence.server.destroy()
            sequence.approach_server.destroy()
            sequence.via_server.destroy()
            sequence.destroy_node()
            node.destroy_node()
            rclpy.shutdown()

    def test_routes(self):
        rclpy.init(args=[])
        node = rclpy.create_node('waypoint_sdk_contract')
        received = []
        hold = threading.Event()
        reject = threading.Event()

        def execute(handle):
            poses = handle.request.poses
            received.append(
                [
                    (
                        p.header.frame_id,
                        p.pose.position.x,
                        p.pose.position.y,
                        p.pose.position.z,
                        p.pose.orientation.w,
                    )
                    for p in poses
                ]
            )
            result = FollowWaypoints.Result()
            for i in range(len(poses)):
                feedback = FollowWaypoints.Feedback()
                feedback.current_waypoint = i
                handle.publish_feedback(feedback)
            deadline = time.monotonic() + 5
            while hold.is_set() and time.monotonic() < deadline:
                if handle.is_cancel_requested:
                    handle.canceled()
                    result.missed_waypoints = [0]
                    return result
                time.sleep(0.02)
            handle.succeed()
            return result

        backend = WaypointAction(node, '/sdk_contract', '/sdk_contract/odom')
        action = ActionServer(
            node,
            FollowWaypoints,
            backend.name,
            execute_callback=execute,
            callback_group=ReentrantCallbackGroup(),
            goal_callback=lambda _: GoalResponse.REJECT if reject.is_set() else GoalResponse.ACCEPT,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
        )
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        spin = threading.Thread(target=executor.spin, daemon=True)
        spin.start()
        server = serve(Routes(backend), 'fixture', '127.0.0.1', 0, 'test')
        http = threading.Thread(target=server.serve_forever, daemon=True)
        http.start()
        client = UnitreeClient('127.0.0.1', server.server_port, token='test')
        try:
            self.assertTrue(backend.client.wait_for_server(timeout_sec=8))
            self.assertTrue(client.health()['action_available'])
            with self.assertRaises(RobotClientError) as bad:
                client.follow_waypoints([[1, 2]], frame='map')
            self.assertEqual(bad.exception.status, 400)
            job = client.follow_waypoints([[1, 2], [-3, 4]], frame='base_link', task_id='route-A', wait=5)
            self.assertEqual(
                (job['status'], job['phase'], job['result']['missed_waypoints']), ('done', 'succeeded', [])
            )
            self.assertEqual(len(job['goal_id']), 32)
            same = client.follow_waypoints([[1, 2], [-3, 4]], frame='base_link', task_id='route-A')
            self.assertEqual(same['id'], job['id'])
            self.assertEqual(
                received, [[('base_link', 1.0, 2.0, 0.0, 1.0), ('base_link', -3.0, 4.0, 0.0, 1.0)]]
            )
            hold.set()
            job = client.follow_waypoints([[0.1, 0.2, 0.3]], frame='map')
            deadline = time.monotonic() + 3
            while client.wait_job(job['id'], 0)['current_waypoint'] != 0:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.05)
            with self.assertRaises(RobotClientError) as busy:
                client.follow_waypoints([[0, 0]], frame='base_link')
            self.assertEqual(busy.exception.status, 409)
            self.assertTrue(client.cancel_job(job['id'])['cancel_requested'])
            end = client.wait_job(job['id'], 5)
            self.assertEqual(
                (end['phase'], end['result']['ros_status'], end['result']['missed_waypoints']),
                ('canceled', 5, [0]),
            )
            self.assertEqual(received[-1], [('map', 0.1, 0.2, 0.3, 1.0)])
            hold.clear()
            reject.set()
            job = client.follow_waypoints([[0, 0]], frame='base_link')
            self.assertIn('rejected', client.wait_job(job['id'], 5)['error']['message'])
        finally:
            hold.clear()
            server.shutdown()
            server.server_close()
            executor.shutdown()
            spin.join(timeout=2)
            backend.client.destroy()
            backend.approach_client.destroy()
            backend.via_client.destroy()
            action.destroy()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()
