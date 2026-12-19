"""Foxy integration test using the installed bridge and an isolated mock Sport endpoint."""

import json
import os
import struct
import subprocess
import sys
import time
import unittest
from pathlib import Path
from threading import Condition
from unittest.mock import Mock

if __name__ != '__main__':
    raise unittest.SkipTest('run this ROS integration test as a separate process with Foxy sourced')

os.environ.update(ROS_DOMAIN_ID='85', ROS_LOCALHOST_ONLY='1', RMW_IMPLEMENTATION='rmw_fastrtps_cpp')
os.environ.pop('FASTRTPS_DEFAULT_PROFILES_FILE', None)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rclpy
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import PointStamped, TwistStamped
from rclpy.executors import SingleThreadedExecutor
from robot_sdk.unitree.chassis import ManualFrontRange, WaypointDrive
from robot_sdk.unitree.waypoints import Routes
from unitree_api.msg import Request, Response
from unitree_go.msg import LowState


class ChassisContract(unittest.TestCase):
    def test_heading_hint_rechecks_pose_and_sweep_before_publication(self):
        odom = dict(
            frame='odom',
            child_frame='base_link',
            received_age_s=0.02,
            stamp_s=10.0,
            position=[0.0, 0.0, 0.3],
            orientation_xyzw=[0, 0, 0, 1],
        )
        scan = dict(
            status='ready', frame_id='odom', epoch='e', stamp_s=10.0, voxel_m=0.15, occupied=[[4, 4, 0.3]]
        )
        for second, updates, expected in [
            (odom, {}, 1),
            (dict(odom, position=[1.0, 0.0, 0.3]), {}, 0),
            (dict(odom, received_age_s=0.5), {}, 0),
            (odom, dict(epoch='changed'), 0),
            (odom, dict(stamp_s=9.0), 0),
            (odom, dict(occupied=[[1.0, 0.0, 0.3]]), 0),
            (odom, dict(occupied=[[0.0, 0.0, 0.3]]), 0),
        ]:
            with self.subTest(second=second, updates=updates):
                drive = object.__new__(WaypointDrive)
                routes = drive.routes = Mock(changed=Condition())
                job = routes.active = Mock(
                    params=dict(
                        approach_epoch='static:e',
                        approach_target=[2.0, 1.0],
                        points=[[1.1, 0.0, 0.3]],
                        execution='live',
                    ),
                    current_waypoint=0,
                    phase='tracking',
                    drive_epoch=1,
                    heading_hints=0,
                )
                job.cancel.wait.side_effect = [False, True]
                job.cancel.is_set.return_value = False
                drive.moving, drive.lease_epoch = True, 1
                drive.reason = Mock(return_value='')
                drive.target_pub = Mock()
                routes.backend.odometry.side_effect = [odom, second]
                routes.lidar.read_turn.return_value = dict(scan, **updates)
                routes.approach_source.return_value.sample.return_value = ('static:e',)
                drive.track_target(job)
                self.assertEqual(job.heading_hints, expected)
                self.assertEqual(drive.target_pub.publish.call_count, expected)

    def test_manual_front_range(self):
        sensor = ManualFrontRange()
        scan = PointStamped()
        scan.header.frame_id = 'base_link'
        self.assertFalse(sensor.reason(0.0))
        for index, (distance, blocked) in enumerate(
            (
                (0.50, True),
                (0.53, True),
                (0.54, False),
                (0.55, False),
                (0.19, True),
                (float('inf'), False),
                (float('nan'), False),
                (0.0, False),
                (-1.0, False),
            ),
            1,
        ):
            scan.header.stamp.sec = index
            scan.point.x = distance
            sensor.update(scan, float(index))
            self.assertEqual(bool(sensor.reason(float(index))), blocked)
        scan.header.stamp.sec = 10
        scan.point.x = 0.19
        sensor.update(scan, 8.0)
        self.assertTrue(sensor.reason(8.1))
        sensor.update(scan, 8.25)
        self.assertFalse(sensor.reason(8.31))

    def test_motion_and_takeover(self):
        rclpy.init(args=[])
        node = rclpy.create_node('sdk_fixture')
        planner = rclpy.create_node('waypoint_sequence', namespace='/nav_fixture')
        executor = SingleThreadedExecutor()
        for n in (node, planner):
            executor.add_node(n)

        class Backend:
            odom = None

            def ready(self):
                return True

            def follow(self, params, cancel, update):
                update(phase='tracking', current_waypoint=0)
                cancel.wait(15)
                return 5, [0]

        backend = Backend()
        routes = Routes(backend)
        cfg = {
            'bridge_namespace': '/sdk_fixture_drive',
            'sport_topic': '/mock_sport',
            'low_state_topic': '/mock_low',
            'front_range_topic': '/mock_front_range',
        }
        drive = routes.drive = WaypointDrive(node, routes, '/nav_fixture', cfg)
        nav = planner.create_publisher(TwistStamped, '/nav_fixture/cmd_vel', 1)
        low = planner.create_publisher(LowState, '/mock_low', 1)
        ranges = planner.create_publisher(PointStamped, '/mock_front_range', 1)
        front_distance = 1.0
        events, wire_ids, renew_ids = [], [], []
        lease_id, occupied, renew_ok = 41, True, True
        replies = node.create_publisher(Response, '/mock_lease/response', 10)

        def lease_reply(req):
            response = Response()
            response.header.identity = req.header.identity
            if req.header.identity.api_id == 101:
                response.header.status.code = 3207 if occupied else 0
                response.data = json.dumps({'id': lease_id, 'term': 900000})
            else:
                renew_ids.append(req.header.lease.id)
                if not renew_ok:
                    return
                response.header.status.code = 0 if req.header.lease.id == lease_id else 3206
            replies.publish(response)

        node.create_subscription(Request, '/mock_lease/request', lease_reply, 10)
        node.create_subscription(Request, '/mock_sport', lambda m: wire_ids.append(m.header.lease.id), 10)
        node.create_subscription(
            Request,
            '/mock_sport',
            lambda m: events.append((m.header.identity.api_id, json.loads(m.parameter))),
            10,
        )
        tick = 0
        send_nav, keys, speed = True, 0, 0.7

        def streams():
            nonlocal tick
            tick += 1
            sample = LowState()
            sample.tick = tick
            raw = struct.pack('<2sH5f16x', b'\x55\x51', keys, 0.0, 0.0, 0.0, 0.0, 0.0)
            sample.wireless_remote = list(raw)
            low.publish(sample)
            msg = TwistStamped()
            msg.header.frame_id = 'vehicle'
            msg.header.stamp = planner.get_clock().now().to_msg()
            backend.odom = (
                time.monotonic(),
                {
                    'position': [0.0, 0.0, 0.0],
                    'orientation_xyzw': [0.0, 0.0, 0.0, 1.0],
                    'stamp_s': msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9,
                },
            )
            scan = PointStamped()
            scan.header.stamp = msg.header.stamp
            scan.header.frame_id = 'base_link'
            scan.point.x = front_distance
            ranges.publish(scan)
            if send_nav:
                msg.twist.linear.x = speed
                nav.publish(msg)

        planner.create_timer(0.03, streams)

        def until(predicate, timeout=5):
            end = time.monotonic() + timeout
            while not predicate():
                self.assertLess(
                    time.monotonic(), end, msg='timeout: ' + repr(events[-5:]) + ' ' + drive.reason()
                )
                executor.spin_once(timeout_sec=0.02)

        exe = Path(get_package_prefix('go2_waypoint_executor')) / 'lib/go2_waypoint_executor/velocity_bridge'
        proc = subprocess.Popen(
            [
                sys.executable,
                os.environ.get('UNITREE_TEST_BRIDGE', str(exe)),
                '--ros-args',
                '-r',
                '__ns:=/sdk_fixture_drive',
                '-p',
                'enable_sport:=true',
                '-p',
                'stop_on_obstacle:=false',
                '-p',
                'max_lateral_mps:=0.30',
                '-p',
                'require_sport_lease:=true',
                '-r',
                'api/sport/request:=/mock_sport',
                '-r',
                '/api/sport_lease/request:=/mock_lease/request',
                '-r',
                '/api/sport_lease/response:=/mock_lease/response',
            ],
            stdout=subprocess.DEVNULL,
        )

        def submit(mode):
            return routes.submit({'frame': 'base_link', 'points': [[1, 0]], 'execution': mode})

        try:
            until(lambda: '3207' in drive.reason())
            with self.assertRaises(ConnectionError):
                submit('live')
            self.assertFalse(events)
            occupied = False
            until(lambda: not drive.reason())
            self.assertIn(lease_id, renew_ids)
            self.assertFalse(events)
            preview = submit('preview')
            until(lambda: tick > 30)
            routes.cancel(preview.id)
            until(lambda: routes.active is None)
            self.assertFalse(events, 'preview emitted chassis requests')
            pulse = dict(frame='body', seq=2, gesture=1, vx=0.30, vy=0.0, vz=0.0, yaw_rate=0.1)
            drive.manual(pulse)
            until(lambda: events and events[-1] == (1008, {'x': 0.30, 'y': 0.0, 'z': 0.1}))
            with self.assertRaises(RuntimeError):
                submit('live')
            drive.manual({'seq': 3}, release=True)
            until(lambda: events[-1][0] == 1003)
            drive.manual(dict(pulse, gesture=4, seq=5))
            until(lambda: events[-1][0] == 1008)
            until(lambda: not drive.manual_until and events[-1][0] == 1003)
            with self.assertRaises(RuntimeError):
                drive.manual(dict(pulse, gesture=4, seq=6))
            drive.manual(dict(pulse, gesture=7, seq=8))
            until(lambda: events[-1][0] == 1008)
            keys = 1
            until(lambda: not drive.manual_until and events[-1][0] == 1003)
            keys = 0
            until(lambda: not drive.reason())

            def wait_scans():
                target = tick + 4
                until(lambda: tick >= target)

            front_distance = 0.54
            wait_scans()
            drive.manual(dict(pulse, gesture=10, seq=11))
            until(lambda: events[-1][0] == 1008)
            front_distance = 0.50
            until(lambda: events[-1][0] == 1003)
            guard = drive.state()['front_guard']
            self.assertTrue(guard['blocked'])
            self.assertAlmostEqual(guard['clearance_m'], 0.16)
            events.clear()
            front_distance = 1.0
            with self.assertRaisesRegex(RuntimeError, '手动前进已停止'):
                drive.manual(dict(pulse, gesture=10, seq=12))
            wait_scans()
            self.assertFalse(any(code == 1008 for code, _ in events))
            drive.manual({'seq': 13}, release=True)
            wait_scans()
            front_distance = 0.19
            wait_scans()
            for gesture, lateral in ((14, 0.30), (17, -0.30)):
                drive.manual(dict(pulse, gesture=gesture, seq=gesture + 1, vx=0.0, vy=lateral, yaw_rate=0.0))
                until(lambda: events and events[-1] == (1008, {'x': 0.0, 'y': lateral, 'z': 0.0}))
                drive.manual({'seq': gesture + 2}, release=True)
                until(lambda: events[-1][0] == 1003)
            front_distance = float('inf')
            wait_scans()
            drive.manual(dict(pulse, gesture=21, seq=22))
            self.assertIsNone(drive.state()['front_guard']['clearance_m'])
            until(lambda: events[-1] == (1008, {'x': 0.30, 'y': 0.0, 'z': 0.1}))
            wait_scans()
            self.assertTrue(drive.manual_until)
            drive.manual({'seq': 23}, release=True)
            until(lambda: events[-1][0] == 1003)
            events.clear()
            job = submit('live')
            until(lambda: any(code == 1008 for code, _ in events))
            self.assertEqual(drive.state()['max_speed_mps'], 0.50)
            self.assertEqual(events[-1], (1008, {'x': 0.50, 'y': 0.0, 'z': 0.0}))
            front_distance = 0.19
            wait_scans()
            speed = 0.12
            until(lambda: events[-1] == (1008, {'x': 0.12, 'y': 0.0, 'z': 0.0}))
            speed = 0.0
            until(lambda: events[-1][0] == 1003)
            speed = 0.7
            until(lambda: events[-1][0] == 1008)
            keys = 1
            until(lambda: routes.active is None and events[-1][0] == 1003)
            self.assertEqual(job.drive_stop_reason, '遥控器接管')
            with self.assertRaises(ConnectionError):
                submit('live')
            keys = 0
            until(lambda: not drive.reason())
            new_job = submit('live')
            until(lambda: events[-1][0] == 1008)
            routes.cancel(new_job.id)
            until(lambda: routes.active is None and events[-1][0] == 1003)
            last = submit('live')
            until(lambda: events[-1][0] == 1008)
            send_nav = False
            until(lambda: routes.active is None and events[-1][0] == 1003)
            self.assertIn('过期', last.drive_stop_reason)
            send_nav = True
            until(lambda: not drive.reason())
            lost = submit('live')
            until(lambda: events[-1][0] == 1008)
            renew_ok = False
            until(lambda: routes.active is None and events[-1][0] == 1003)
            self.assertFalse(drive.state()['lease_confirmed'])
            self.assertIn('租约', lost.drive_stop_reason)
            self.assertFalse(lost.odom_motion)
            self.assertTrue(wire_ids and all(i == lease_id for i in wire_ids))
            self.assertEqual(node.count_publishers('/api/sport/request'), 0)
        finally:
            proc.terminate()
            proc.wait(timeout=5)
            executor.shutdown()
            planner.destroy_node()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()
