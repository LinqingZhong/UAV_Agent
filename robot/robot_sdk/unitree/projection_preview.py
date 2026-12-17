"""Diagnostic VideoHub overlay only. Reception time is not an exposure timestamp."""

import base64
import math
import time

import numpy as np

from .fusion_feed import rotation
from .pointcloud import cloud_xyz

# Unitree go2_description.urdf, front_camera_joint relative to base (FLU), rpy=0.
CAMERA_XYZ = (0.32715, -0.00003, 0.04297)


class StaticTargetGuard:
    """A fixed odom goal from stationary observations. No dynamic image servoing."""

    def __init__(self, lidar):
        self.lidar = lidar

    def sample(self):
        pose = self.lidar.backend.odometry()
        with self.lidar.lock:
            if (
                not self.lidar.scans
                or not pose
                or pose['received_age_s'] > 0.20
                or time.monotonic() - self.lidar.scans[-1][0] > 0.30
                or abs(pose['stamp_s'] - self.lidar.scans[-1][1]) > 0.25
                or pose['frame'].strip('/') != 'odom'
                or pose['child_frame'].strip('/') != 'base_link'
            ):
                raise ConnectionError('static target lidar or odometry unavailable')
            return ('static:' + self.lidar.epoch,)


def preview(monitor, lidar):
    received, jpeg = monitor.capture()
    with lidar.lock:
        scans = list(lidar.scans)
        epoch = lidar.epoch
    pose = lidar.backend.odometry()
    if not scans or not pose or pose['received_age_s'] > 0.25:
        raise ConnectionError('waiting for fresh lidar and odometry')
    if (
        lidar.frame != 'odom'
        or pose['frame'].strip('/') != 'odom'
        or pose['child_frame'].strip('/') != 'base_link'
    ):
        raise ConnectionError('expected odom to base_link')
    now = time.monotonic()
    image_age = time.time() - received
    if not -0.02 <= image_age < 0.6 or now - scans[-1][0] > 0.30:
        raise ConnectionError('stale sensor data')
    rx, stamp, _ = min(scans, key=lambda a: abs(now - a[0] - image_age))
    skew = abs(now - rx - image_age)
    if skew > 0.20 or abs(stamp - pose['stamp_s']) > 0.45:
        raise ConnectionError('no recent scan near JPEG reception')
    # Keep odom-registered geometry, never merge a map epoch or quantize into occupancy voxels.
    window = [sample for sample in scans if abs(sample[0] - rx) <= 0.26]
    nearby = [cloud_xyz(cloud, max_samples=16000) for _, _, cloud in window]
    points = np.concatenate(nearby)
    R = rotation(pose['orientation_xyzw'])
    xyz = (points - pose['position']) @ R - CAMERA_XYZ
    front = (xyz[:, 0] > 0.08) & (xyz[:, 0] < 12.0) & (np.abs(xyz[:, 1]) < 2.5 * xyz[:, 0])
    if lidar.epoch != epoch:
        raise ConnectionError('map reset')
    data = np.column_stack((xyz[front], points[front, 2]))
    # Signed millimetres, fourth column is height in odom for optional floor suppression.
    data = data[np.max(abs(data), axis=1) < 32.0]
    data = data[:: max(1, math.ceil(len(data) / 18000))]
    return dict(
        jpeg=base64.b64encode(jpeg).decode(),
        skew_ms=round(1000 * skew),
        xyz_mm=base64.b64encode(np.rint(data * 1000).astype('<i2').tobytes()).decode(),
        count=len(data),
        epoch=epoch,
        pose=pose,
        cloud_stamp=stamp,
        cloud_start_stamp=min(sample[1] for sample in window),
        image_age_s=image_age,
        received=received,
        source='go2_front',
        time_basis='receipt',
        camera_xyz=CAMERA_XYZ,
    )
