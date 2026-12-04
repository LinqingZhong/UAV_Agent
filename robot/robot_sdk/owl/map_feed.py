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
    dtype = np.dtype(dict(names=list('xyz'), formats=[endian + types[field.datatype] for field in xyz],
                          offsets=[field.offset for field in xyz], itemsize=message.point_step))
    if (message.row_step < message.width * message.point_step
            or len(message.data) < message.row_step * message.height):
        raise ValueError('map cloud payload is incomplete')
    rows = np.ndarray((message.height, message.width), dtype=dtype, buffer=message.data,
                      strides=(message.row_step, message.point_step))
    count = message.height * message.width
    idx = np.arange(0, count, max(1, math.ceil(count / max_samples)))
    sample = rows[idx // message.width, idx % message.width]
    points = np.stack([sample[name] for name in 'xyz'], axis=1)
    return points[np.isfinite(points).all(axis=1)]


class MapFeed:
    """Capture a map snapshot only while the console requests one."""

    def __init__(self, telemetry, config=None):
        config = config or {}
        self.tele = telemetry
        self.topic = config.get('topic', '/ego_planner_node/grid_map/occupancy')
        self.voxel_m = float(config.get('voxel_m', 0.10))
        self.max_points = int(config.get('max_points', 12000))
        if not 0.02 <= self.voxel_m <= 1.0 or not 1 <= self.max_points <= 25000:
            raise ValueError('invalid local map resolution or point budget')
        self._session = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._snapshot = None
        self._received = -math.inf

    def read(self, namespace=''):
        import rospy
        from sensor_msgs.msg import PointCloud2

        with self._lock:
            frame, epoch = self.tele.localization_frame()
            local_id = f'{self._session}:{epoch}'
            s = self.tele.snapshot()
            if not frame or not s['localisation_ok']:
                return {'status': 'stale'}
            if (self._snapshot is not None and self._snapshot['epoch'] == local_id
                    and time.monotonic() - self._received < 0.7):
                return self._snapshot
            try:
                cloud = rospy.wait_for_message(namespace + self.topic, PointCloud2, timeout=0.8)
            except rospy.ROSException:
                return {'status': 'waiting'}
            now = rospy.Time.now().to_sec()
            s = self.tele.snapshot()
            frame_after, epoch_after = self.tele.localization_frame()
            if ((frame, epoch) != (frame_after, epoch_after) or not s['localisation_ok']
                    or cloud.header.frame_id.lstrip('/') != frame.lstrip('/')):
                return {'status': 'stale'}
            header_time = cloud.header.stamp.to_sec()
            if header_time and not -0.05 <= now - header_time <= 1.0:
                return {'status': 'stale'}
            points = cloud_xyz(cloud)
            points = points[np.max(np.abs(points), axis=1) <= self.tele.max_position_m]
            voxels = np.unique(np.floor(points / self.voxel_m).astype(np.int32), axis=0)
            voxels = voxels[::max(1, math.ceil(len(voxels) / self.max_points))]
            self._snapshot = dict(status='ready', format='occupancy3d-v1', frame_id=frame.lstrip('/'),
                                  epoch=local_id, stamp_s=header_time or now,
                                  timestamp_source='sensor' if header_time else 'receipt', voxel_m=self.voxel_m,
                                  occupied=np.round((voxels + 0.5) * self.voxel_m, 4).tolist(),
                                  position=s['position'], heading=s['heading'])
            self._received = time.monotonic()
            return self._snapshot
