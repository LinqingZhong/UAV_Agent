import struct
import sys
import unittest
from types import SimpleNamespace as Struct
from unittest.mock import Mock, patch

from robot_sdk.unitree.map_feed import LidarMap


class LidarMapTest(unittest.TestCase):
    def test_go2_registered_scans_use_sensor_time_and_expire(self):
        pose = dict(
            received_age_s=0,
            stamp_s=100.0,
            position=[0.0, 0.0, 0.3],
            orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
            frame='odom',
        )
        modules = {
            'sensor_msgs.msg': Struct(PointCloud2=object),
            'rclpy.qos': Struct(qos_profile_sensor_data=object()),
        }
        with patch.dict(sys.modules, modules):
            feed = LidarMap(Mock(), Struct(odometry=lambda: dict(pose)), {'frame': 'odom', 'topic': '/cloud'})
        header = Struct(stamp=Struct(sec=100, nanosec=0), frame_id='lidar')
        cloud = Struct(
            width=1,
            height=1,
            point_step=12,
            row_step=12,
            header=header,
            is_bigendian=False,
            fields=[Struct(name=c, offset=i * 4, datatype=7, count=1) for i, c in enumerate('xyz')],
            data=struct.pack('<fff', 0.2, 0.2, 0.2),
        )
        with patch('robot_sdk.unitree.map_feed.time.monotonic', return_value=5000.0):
            feed.receive(cloud)
            self.assertEqual(feed.read()['status'], 'waiting')
            header.frame_id = 'odom'
            feed.receive(cloud)
            first = feed.read()
            self.assertEqual(first['occupied'], [[0.225, 0.225, 0.225]])
            self.assertEqual(first['position'], pose['position'])
            pose['stamp_s'] = header.stamp.sec = 3
            feed.receive(cloud)
            self.assertNotEqual(first['epoch'], feed.read()['epoch'])
        with patch('robot_sdk.unitree.map_feed.time.monotonic', return_value=5002.0):
            self.assertEqual(feed.read()['status'], 'stale')
