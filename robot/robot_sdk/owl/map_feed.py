"""On-demand export of OWL's occupied voxels in its localization frame."""

from __future__ import annotations

import math
import threading
import time
import uuid

import numpy as np


def cloud_xyz(message, max_samples=65536):
    """Read XYZ from a PointCloud2, including organized rows with padding."""
    if not message.width or not message.height:
        return np.empty((0, 3))
    fields = {field.name: field for field in message.fields}
    xyz = [fields.get(name) for name in 'xyz']
    types = {7: 'f4', 8: 'f8'}
    if any(field is None or field.datatype not in types or field.count != 1 for field in xyz):
        raise ValueError('map cloud requires scalar FLOAT32/FLOAT64 x, y and z')
    endian = '>' if message.is_bigendian else '<'
    dtype = np.dtype(
        dict(
            names=list('xyz'),
            formats=[endian + types[field.datatype] for field in xyz],
            offsets=[field.offset for field in xyz],
            itemsize=message.point_step,
        )
    )
    if (
        message.row_step < message.width * message.point_step
        or len(message.data) < message.row_step * message.height
    ):
        raise ValueError('map cloud payload is incomplete')
    rows = np.ndarray(
        (message.height, message.width),
        dtype=dtype,
        buffer=message.data,
        strides=(message.row_step, message.point_step),
    )
    count = message.height * message.width
    idx = np.arange(0, count, max(1, math.ceil(count / max_samples)))
    sample = rows[idx // message.width, idx % message.width]
    points = np.stack([sample[name] for name in 'xyz'], axis=1)
    return points[np.isfinite(points).all(axis=1)]


FREE_VOXEL_M = 0.20


def observed_free_voxels(origin, returns, *, voxel_m=FREE_VOXEL_M, max_range_m=3.0, max_voxels=16000):
    """Carve only the measured segment before each LiDAR return, with a margin at the hit."""
    origin = np.asarray(origin, dtype=float)
    returns = np.asarray(returns, dtype=float).reshape(-1, 3)
    rays = returns - origin
    distance = np.linalg.norm(rays, axis=1)
    hits = returns[np.isfinite(distance) & (distance <= max_range_m + voxel_m)]
    usable = np.isfinite(distance) & (distance > 2 * voxel_m)
    rays, distance = rays[usable], distance[usable]
    if not len(rays):
        return []
    unit = rays / distance[:, None]
    stop = np.minimum(distance - 1.5 * voxel_m, max_range_m)
    along = np.arange(voxel_m / 2, max_range_m, voxel_m / 2)
    indices, depth_indices = np.where(along[None, :] <= stop[:, None])
    points = origin + unit[indices] * along[depth_indices, None]
    cells = np.floor(points / voxel_m).astype(np.int64)
    occupied = np.floor(hits / voxel_m).astype(np.int64)
    # Scalar cell keys avoid sorting a large structured XYZ array and Python tuple
    # membership for every ray sample. All carving ranges and hit margins stay identical.
    combined = np.vstack((cells, occupied))
    lower = combined.min(axis=0)
    shape = combined.max(axis=0) - lower + 1
    keys = np.ravel_multi_index((cells - lower).T, shape)
    hit_keys = np.ravel_multi_index((occupied - lower).T, shape)
    free_keys = np.setdiff1d(np.unique(keys), hit_keys, assume_unique=False)
    free = np.column_stack(np.unravel_index(free_keys, shape)) + lower
    if len(free) > max_voxels:
        order = np.argsort(np.linalg.norm((free + 0.5) * voxel_m - origin, axis=1), kind='stable')
        free = free[order]
    return np.round((free[:max_voxels] + 0.5) * voxel_m, 4).tolist()


class MapFeed:
    """Capture a map snapshot only while the console requests one."""

    def __init__(self, telemetry, config=None, *, height_reference='odometry'):
        config = config or {}
        self.tele = telemetry
        self.height_reference = height_reference
        self.topic = config.get('topic', '/ego_planner_node/grid_map/occupancy')
        self.free_cloud_topic = config.get('free_cloud_topic', '/ego_planner_node/grid_map/cloud')
        self.survey_cloud_topic = config.get('survey_cloud_topic', self.free_cloud_topic)
        # Resolve the active FAST-LIO calibration on the first scan, after ROS has started.
        # Keep the legacy value only for deployments without that parameter; explicit config wins.
        self._lidar_offset_resolved = 'lidar_offset_m' in config
        self.lidar_offset_m = np.asarray(
            config.get('lidar_offset_m', (0.000814, 0.028230, 0.103396)), dtype=float
        )
        if self.lidar_offset_m.shape != (3,) or not np.isfinite(self.lidar_offset_m).all():
            raise ValueError('mapping.lidar_offset_m must contain three finite coordinates')
        self.voxel_m = float(config.get('voxel_m', 0.10))
        self.max_points = int(config.get('max_points', 12000))
        if not 0.02 <= self.voxel_m <= 1.0 or not 1 <= self.max_points <= 25000:
            raise ValueError('invalid local map resolution or point budget')
        self._session = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._snapshot = None
        self._received = -math.inf

    @property
    def session(self):
        return self._session

    def _scan_pose(self, stamp, epoch):
        recover = self.tele.mapping_pose if self.height_reference == 'vision' else self.tele.observation_pose
        return recover(stamp, epoch)

    def _resolve_lidar_offset(self, rospy, namespace):
        if self._lidar_offset_resolved:
            return
        value = np.asarray(
            rospy.get_param(namespace.rstrip('/') + '/mapping/extrinsic_T', self.lidar_offset_m.tolist()),
            dtype=float,
        )
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError('FAST-LIO mapping/extrinsic_T must contain three finite coordinates')
        self.lidar_offset_m = value
        self._lidar_offset_resolved = True

    def read_scan(self, namespace=''):
        """Export one registered scan and its capture-time pose in the live odometry frame."""
        import rospy
        from sensor_msgs.msg import PointCloud2

        self._resolve_lidar_offset(rospy, namespace)
        frame, epoch = self.tele.localization_frame()
        context = dict(session=self.session, frame=frame, epoch=epoch)
        if not frame or not self.tele.snapshot()['localisation_ok']:
            return dict(status='stale', context=context)
        try:
            cloud = rospy.wait_for_message(namespace + self.survey_cloud_topic, PointCloud2, timeout=0.45)
        except rospy.ROSException:
            return dict(status='waiting', context=context)
        stamp = cloud.header.stamp.to_sec()
        pose = self._scan_pose(stamp, epoch)
        if pose is None and -0.03 <= rospy.Time.now().to_sec() - stamp <= 0.35:
            # The registered scan can arrive just before the odometry needed to interpolate its pose.
            for _ in range(4):
                time.sleep(0.02)
                pose = self._scan_pose(stamp, epoch)
                if pose is not None:
                    break
        if (
            not stamp
            or not -0.03 <= rospy.Time.now().to_sec() - stamp <= 0.45
            or pose is None
            or pose['frame'] != frame
            or cloud.header.frame_id.lstrip('/') != frame
            or self.tele.localization_frame() != (frame, epoch)
            or not self.tele.snapshot()['localisation_ok']
        ):
            return dict(status='stale', context=context)
        points = cloud_xyz(cloud, max_samples=8192).astype(float)
        position = np.asarray(pose['position'])
        rotation = np.asarray(pose['quaternion'])
        norm = np.linalg.norm(rotation)
        if not 0.9 <= norm <= 1.1:
            return dict(status='stale', context=context)
        # The vision heading is used for the horizontal axes, as in the flight controller.
        x, y, z, w = rotation / norm
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        delta = (pose['heading'] - yaw) / 2
        s, c = math.sin(delta), math.cos(delta)
        xyz, w = np.asarray((c * x - s * y, c * y + s * x, c * z + s * w)), c * w - s * z
        offset = self.lidar_offset_m
        origin = position + offset + 2 * np.cross(xyz, np.cross(xyz, offset) + w * offset)
        points = points[np.linalg.norm(points - origin, axis=1) <= 15.0]
        if not len(points):
            return dict(status='waiting', context=context)
        return dict(
            status='ready',
            context=context,
            stamp_s=stamp,
            position=position.tolist(),
            heading=pose['heading'],
            origin=origin.tolist(),
            points=np.round(points, 4).tolist(),
        )

    def read_free(self, namespace=''):
        """Add free-space evidence from a fresh registered scan, never from the occupied map."""
        import rospy
        from sensor_msgs.msg import PointCloud2

        self._resolve_lidar_offset(rospy, namespace)
        base = self.read(namespace)
        if base.get('status') != 'ready':
            return base
        try:
            cloud = rospy.wait_for_message(namespace + self.free_cloud_topic, PointCloud2, timeout=0.45)
        except rospy.ROSException:
            return {**base, 'free_status': 'waiting'}
        pose = self.tele.latest_stamped_pose()
        stamp = cloud.header.stamp.to_sec()
        now = rospy.Time.now().to_sec()
        if (
            pose is None
            or not stamp
            or not -0.03 <= now - stamp <= 0.45
            or not -0.05 <= now - base['stamp_s'] <= 1.0
        ):
            return {**base, 'free_status': 'stale'}
        pose_stamp, position, velocity, rotation, frame, epoch = pose
        recover_pose = self._scan_pose
        matched = recover_pose(stamp, epoch) if recover_pose else None
        if matched is None and self.height_reference == 'vision':
            # A scan may precede the bracketing pose samples by one callback.
            for _ in range(4):
                time.sleep(0.02)
                matched = recover_pose(stamp, epoch)
                if matched is not None:
                    break
            if matched is None:
                return {**base, 'free_status': 'stale'}
        if matched is not None:
            pose_stamp, position, velocity, rotation, frame = (
                matched[key] for key in ('stamp_s', 'position', 'velocity', 'quaternion', 'frame')
            )
        max_mapping_speed = 0.65 if matched is not None else 0.35
        if (
            not math.isfinite(pose_stamp)
            or abs(pose_stamp - stamp) > 0.12
            or not math.hypot(*velocity) <= max_mapping_speed
            or cloud.header.frame_id.lstrip('/') != frame.lstrip('/')
            or base['frame_id'] != frame.lstrip('/')
            or base['epoch'] != f'{self._session}:{epoch}'
            or not self.tele.snapshot()['localisation_ok']
        ):
            return {**base, 'free_status': 'stale'}
        points = cloud_xyz(cloud, max_samples=4096)
        if not len(points):
            return {**base, 'free_status': 'waiting'}
        rotation = np.asarray(rotation)
        norm = np.linalg.norm(rotation)
        if not 0.9 <= norm <= 1.1:
            return {**base, 'free_status': 'stale'}
        xyz, w = rotation[:3] / norm, rotation[3] / norm
        offset = self.lidar_offset_m
        rotated_offset = offset + 2 * np.cross(xyz, np.cross(xyz, offset) + w * offset)
        origin = position + rotated_offset
        free = observed_free_voxels(origin, points)
        if self.tele.localization_frame() != (frame, epoch):
            return {**base, 'free_status': 'stale'}
        return {
            **base,
            'free': free,
            'free_status': 'ready',
            'free_voxel_m': FREE_VOXEL_M,
            'free_stamp_s': stamp,
        }

    def read(self, namespace=''):
        import rospy
        from sensor_msgs.msg import PointCloud2

        with self._lock:
            frame, epoch = self.tele.localization_frame()
            local_id = f'{self._session}:{epoch}'
            s = self.tele.snapshot()
            if not frame or not s['localisation_ok']:
                return {'status': 'stale'}
            if (
                self._snapshot is not None
                and self._snapshot['epoch'] == local_id
                and time.monotonic() - self._received < 0.7
            ):
                return self._snapshot
            try:
                cloud = rospy.wait_for_message(namespace + self.topic, PointCloud2, timeout=0.8)
            except rospy.ROSException:
                return {'status': 'waiting'}
            now = rospy.Time.now().to_sec()
            s = self.tele.snapshot()
            frame_after, epoch_after = self.tele.localization_frame()
            if (
                (frame, epoch) != (frame_after, epoch_after)
                or not s['localisation_ok']
                or cloud.header.frame_id.lstrip('/') != frame.lstrip('/')
            ):
                return {'status': 'stale'}
            header_time = cloud.header.stamp.to_sec()
            if header_time and not -0.05 <= now - header_time <= 1.0:
                return {'status': 'stale'}
            points = cloud_xyz(cloud)
            position = s['position']
            if self.height_reference == 'vision':
                vision = s.get('vision_height')
                if vision is None or (vision['frame'], vision['epoch']) != (frame, epoch):
                    return {'status': 'stale'}
                position = (*position[:2], vision['z'])
            points = points[np.max(np.abs(points), axis=1) <= self.tele.max_position_m]
            voxels = np.unique(np.floor(points / self.voxel_m).astype(np.int32), axis=0)
            voxels = voxels[:: max(1, math.ceil(len(voxels) / self.max_points))]
            self._snapshot = dict(
                status='ready',
                format='occupancy3d-v1',
                frame_id=frame.lstrip('/'),
                epoch=local_id,
                stamp_s=header_time or now,
                timestamp_source='sensor' if header_time else 'receipt',
                voxel_m=self.voxel_m,
                occupied=np.round((voxels + 0.5) * self.voxel_m, 4).tolist(),
                position=position,
                heading=s['heading'],
            )
            self._received = time.monotonic()
            return self._snapshot
