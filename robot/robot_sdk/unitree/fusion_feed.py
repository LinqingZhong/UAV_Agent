"""Time-matched RGB / deskewed odom cloud. Never synthesize exposure stamps."""

import base64
import json
import math
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from .pointcloud import cloud_xyz


def stamp(msg):
    t = msg.header.stamp
    return t.sec + t.nanosec * 1e-9


def rotation(q):
    x, y, z, w = q
    if not math.isfinite(math.hypot(*q)) or abs(math.hypot(*q) - 1) > 0.001:
        raise ValueError('invalid transform quaternion')
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rigid(matrix):
    m = np.asarray(matrix, dtype=float)
    if (
        m.shape != (3, 4)
        or not np.isfinite(m).all()
        or not np.allclose(m[:, :3].T @ m[:, :3], np.eye(3), atol=1e-5)
        or abs(np.linalg.det(m[:, :3]) - 1) > 1e-5
    ):
        raise ValueError('invalid optical_from_base transform')
    return m


def camera_model(info, optical_from_base):
    w, h = info.width, info.height
    k = np.asarray(info.k, dtype=float).reshape(3, 3)
    p = np.asarray(info.p, dtype=float).reshape(3, 4)
    r = np.asarray(info.r, dtype=float).reshape(3, 3)
    if (
        min(w, h) <= 0
        or not np.isfinite([*k.flat, *p.flat, *info.d]).all()
        or min(k[0, 0], k[1, 1], p[0, 0], p[1, 1]) <= 0
        or np.any(p[:, 3])
        or info.binning_x > 1
        or info.binning_y > 1
        or info.roi.x_offset
        or info.roi.y_offset
        or info.roi.width not in (0, w)
        or info.roi.height not in (0, h)
        or not np.allclose(p[2, :3], [0, 0, 1])
        or p[0, 1]
        or p[1, 0]
    ):
        raise ValueError('expected calibrated full-resolution monocular CameraInfo')
    transform = rigid(r @ rigid(optical_from_base))
    return dict(
        fx=p[0, 0] / w,
        fy=p[1, 1] / h,
        cx=p[0, 2] / w,
        cy=p[1, 2] / h,
        optical_from_lidar=transform.tolist(),
        base_from_lidar=np.eye(3, 4).tolist(),
    )


def matched_pose(poses, ts):
    before = max((p for p in poses if p['stamp_s'] <= ts), key=lambda p: p['stamp_s'], default=None)
    after = min((p for p in poses if p['stamp_s'] >= ts), key=lambda p: p['stamp_s'], default=None)
    if not before or not after or after['stamp_s'] - before['stamp_s'] > 0.10:
        raise ConnectionError('waiting for bracketing odometry')
    for pose in (before, after):
        if pose['frame'].strip('/') != 'odom' or pose['child_frame'].strip('/') != 'base_link':
            raise ConnectionError('odometry must be odom -> base_link')
    a, b = np.array(before['position']), np.array(after['position'])
    q, s = np.array(before['orientation_xyzw']), np.array(after['orientation_xyzw'])
    f = (ts - before['stamp_s']) / max(after['stamp_s'] - before['stamp_s'], 1e-9)
    if np.dot(q, s) < 0:
        s = -s
    if not np.isfinite([*a, *b]).all() or np.linalg.norm(b - a) > 0.15 or np.dot(q, s) < 0.98:
        raise ConnectionError('discontinuous odometry')
    rotation(q)
    rotation(s)
    interp = q + f * (s - q)
    return a + f * (b - a), rotation(interp / np.linalg.norm(interp))


def pair(images, scans, poses, now):
    if not poses or not images or not scans:
        raise ConnectionError('waiting for stamped RGB, cloud and odometry')
    latest = poses[-1]['stamp_s']
    for rx, ts, image in reversed(images):
        if not 0 <= now - rx <= 0.15 or not 0 < ts <= latest or latest - ts > 0.15:
            continue
        received, stamp_s, cloud = min(scans, key=lambda s: abs(s[1] - ts))
        if not 0 <= now - received <= 0.15 or not 0 <= latest - stamp_s <= 0.15 or abs(ts - stamp_s) > 0.065:
            continue
        position, matrix = matched_pose(poses, ts)
        return image, ts, cloud, stamp_s, position, matrix, latest
    raise ConnectionError('unsynchronized RGB / lidar / odometry')


class FusionFeed:
    def __init__(self, node, backend, lidar, cfg):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        self.backend, self.lidar = backend, lidar
        self.images = deque(maxlen=6)
        self.info = None
        self.lock = threading.Lock()
        self.frame = cfg['optical_frame'].strip('/')
        self.rectified = cfg.get('rectified', False)
        if not self.frame or type(self.rectified) is not bool or lidar.frame != 'odom':
            raise ValueError('invalid fusion frames or rectification mode')
        self.static = None
        if cfg.get('extrinsics_file'):
            data = json.loads(Path(cfg['extrinsics_file']).read_text())
            if data['parent'] != self.frame or data['child'] != 'base_link' or data['units'] != 'm':
                raise ValueError('extrinsics must map base_link into the specified optical frame in metres')
            self.static = rigid(data['matrix'])
        else:
            from tf2_ros import Buffer, TransformListener

            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, node)
        self.image_sub = node.create_subscription(
            Image, cfg['image_topic'], self.image, qos_profile_sensor_data
        )
        self.info_sub = node.create_subscription(
            CameraInfo, cfg['info_topic'], self.camera_info, qos_profile_sensor_data
        )

    def image(self, msg):
        if msg.header.frame_id.strip('/') == self.frame and stamp(msg) > 0:
            with self.lock:
                if self.images and stamp(msg) <= self.images[-1][1]:
                    self.images.clear()
                self.images.append((time.monotonic(), stamp(msg), msg))

    def camera_info(self, msg):
        if msg.header.frame_id.strip('/') == self.frame:
            with self.lock:
                self.info = msg

    def extrinsics(self, image):
        if self.static is not None:
            return self.static
        from rclpy.time import Time

        try:
            tf = self.buffer.lookup_transform(self.frame, 'base_link', Time.from_msg(image.header.stamp))
        except Exception as exc:
            raise ConnectionError('missing optical transform at exposure') from exc
        q, p = tf.transform.rotation, tf.transform.translation
        return np.column_stack((rotation((q.x, q.y, q.z, q.w)), [p.x, p.y, p.z]))

    def sample(self):
        with self.lock:
            images, info = list(self.images), self.info
        if not info:
            raise ConnectionError('waiting for CameraInfo')
        with self.lidar.lock:
            epoch, scans = self.lidar.epoch, list(self.lidar.scans)
        odom = self.backend.odometry()
        if not odom or odom['received_age_s'] > 0.15:
            raise ConnectionError('stale odometry')
        result = pair(images, scans, self.backend.pose_history.copy(), time.monotonic())
        if (info.width, info.height) != (result[0].width, result[0].height):
            raise ConnectionError('CameraInfo resolution mismatch')
        return epoch, info, result

    def read(self):
        import cv2

        epoch, info, (image, ts, cloud, cloud_ts, position, matrix, latest) = self.sample()
        calibration = camera_model(info, self.extrinsics(image))
        h, w = image.height, image.width
        if image.encoding not in ('bgr8', 'rgb8') or image.step < w * 3 or len(image.data) != h * image.step:
            raise ConnectionError('expected rgb8 or bgr8 image')
        pixels = np.frombuffer(image.data, np.uint8).reshape(h, image.step)[:, : w * 3].reshape(h, w, 3)
        if image.encoding == 'rgb8':
            pixels = pixels[:, :, ::-1]
        if not self.rectified:
            k, d = np.array(info.k).reshape(3, 3), np.asarray(info.d)
            r, p = np.array(info.r).reshape(3, 3), np.array(info.p).reshape(3, 4)[:, :3]
            if info.distortion_model == 'equidistant' and len(d) == 4:
                rectify = cv2.fisheye.initUndistortRectifyMap
            elif info.distortion_model in ('plumb_bob', 'rational_polynomial') and len(d) in (
                4,
                5,
                8,
                12,
                14,
            ):
                rectify = cv2.initUndistortRectifyMap
            else:
                raise ConnectionError('unsupported camera distortion model')
            maps = rectify(k, d, r, p, (w, h), cv2.CV_32FC1)
            pixels = cv2.remap(pixels, *maps, cv2.INTER_LINEAR)
        ok, jpeg = cv2.imencode('.jpg', pixels)
        points = (cloud_xyz(cloud) - position) @ matrix
        if not ok or not len(points) or epoch != self.lidar.epoch:
            raise ConnectionError('empty or reset sensor frame')
        return dict(
            epoch=epoch,
            camera_s=ts,
            lidar_s=cloud_ts,
            now=latest,
            pose=[*position[:2], math.atan2(matrix[1, 0], matrix[0, 0])],
            calibration=calibration,
            frame='base_link',
            points_f32=base64.b64encode(points.astype('<f4').tobytes()).decode(),
            jpeg=base64.b64encode(jpeg).decode(),
        )
