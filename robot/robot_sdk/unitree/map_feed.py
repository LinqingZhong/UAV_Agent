"""Export registered Go2 lidar returns in the odometry frame."""

import math
import threading
import time
import uuid
from collections import deque

import numpy as np

from .pointcloud import cloud_xyz, occupied_centers


class LidarMap:
    def __init__(self, node, backend, config):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2

        self.backend = backend
        self.frame = config['frame'].lstrip('/')
        self.voxel = float(config.get('voxel_m', 0.15))
        if not self.frame or not 0.025 <= self.voxel <= 1:
            raise ValueError('invalid Go2 lidar frame or voxel size')
        self.lock = threading.Lock()
        self.scans = deque(maxlen=12)
        self.epoch = uuid.uuid4().hex
        self.last_pose = None
        self.subscription = node.create_subscription(
            PointCloud2, config['topic'], self.receive, qos_profile_sensor_data
        )

    def receive(self, cloud):
        stamp = cloud.header.stamp.sec + cloud.header.stamp.nanosec / 1e9
        pose = self.backend.odometry()
        if (
            not pose
            or pose['received_age_s'] > 0.5
            or stamp <= 0
            or cloud.header.frame_id.lstrip('/') != self.frame
            or pose['frame'].lstrip('/') != self.frame
            or abs(stamp - pose['stamp_s']) > 0.5
            or not cloud.width
            or not cloud.height
        ):
            return
        with self.lock:
            position = pose['position']
            if not all(math.isfinite(x) for x in position + pose['orientation_xyzw']):
                return
            if self.last_pose:
                dt = pose['stamp_s'] - self.last_pose['stamp_s']
                jump = math.sqrt(sum((x - y) ** 2 for x, y in zip(position, self.last_pose['position'])))
                if dt < -0.5 or jump > 1.5 + 2 * max(0, dt):
                    self.epoch = uuid.uuid4().hex
                    self.scans.clear()
            if self.scans and stamp <= self.scans[-1][1]:
                return
            self.last_pose = pose
            self.scans.append((time.monotonic(), stamp, cloud))

    def read(self):
        return self._snapshot(for_turn=False)

    def read_turn(self):
        return self._snapshot(for_turn=True)

    def _snapshot(self, *, for_turn):
        now = time.monotonic()
        with self.lock:
            if not self.scans:
                return {'status': 'waiting'}
            if now - self.scans[-1][0] > 1.5:
                return {'status': 'stale'}
            scans = [cloud for received, _, cloud in self.scans if now - received <= 1.25]
            if not scans:
                return {'status': 'stale'}
            epoch, stamp, pose = self.epoch, self.scans[-1][1], self.last_pose
        points = np.concatenate(
            [cloud_xyz(cloud, max_samples=65536 if for_turn else 8192) for cloud in scans]
        )
        occupied = occupied_centers(points, self.voxel, 10000, 1000 - self.voxel)
        x, y, z, w = pose['orientation_xyzw']
        result = dict(
            status='ready',
            format='occupancy3d-v1',
            frame_id=self.frame,
            epoch=epoch,
            stamp_s=stamp,
            timestamp_source='sensor',
            voxel_m=self.voxel,
            occupied=occupied,
            position=pose['position'],
            heading=math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        )
        if for_turn:
            result['turn_points'] = points  # Private snapshot, never part of HTTP map output.
        return result
