"""Metric occupancy snapshots and bounded, time-ordered fleet fusion."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict

FORMAT = 'occupancy3d-v1'


def finite_point(value):
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(type(v) in (int, float) and abs(v) <= 1000 and math.isfinite(v) for v in value)
    )


def transform(point, pose):
    x, y, z = point
    tx, ty, tz, yaw = pose
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return tx + c * x - s * y, ty + s * x + c * y, tz + z


def parse_frame(data):
    if not isinstance(data, dict) or data.get('format') != FORMAT:
        raise ValueError('需要 occupancy3d-v1 地图帧')
    frame, epoch, stamp, voxel = (data.get(k) for k in ('frame_id', 'epoch', 'stamp_s', 'voxel_m'))
    if (
        not isinstance(frame, str)
        or not 1 <= len(frame) <= 128
        or not isinstance(epoch, str)
        or not 1 <= len(epoch) <= 128
        or type(stamp) not in (int, float)
        or not math.isfinite(stamp)
        or stamp <= 0
        or type(voxel) not in (int, float)
        or not 0.01 <= voxel <= 2
    ):
        raise ValueError('地图帧需要坐标系、定位纪元、设备时间戳和体素大小')
    points = {}
    for field in ('occupied', 'free'):
        values = data.get(field, [] if field == 'free' else None)
        if not isinstance(values, list) or len(values) > 25000 or any(not finite_point(p) for p in values):
            raise ValueError(f'地图帧的 {field} 必须为有限的 XYZ 坐标')
        points[field] = values
    pose = data.get('position')
    yaw = data.get('heading')
    return dict(
        frame_id=frame,
        epoch=epoch,
        stamp_s=stamp,
        voxel_m=voxel,
        **points,
        position=pose if finite_point(pose) else None,
        heading=float(yaw) if type(yaw) in (int, float) and math.isfinite(yaw) else 0.0,
        timestamp_source=data.get('timestamp_source')
        if data.get('timestamp_source') in ('sensor', 'receipt')
        else None,
    )


class FusionMap:
    def __init__(self, transforms, config=None):
        config = config or {}
        self.voxel_m = float(config.get('voxel_m', 0.15))
        self.max_voxels = int(config.get('max_voxels', 180000))
        self.max_view = int(config.get('max_view_voxels', 16000))
        if not 0.025 <= self.voxel_m <= 1 or not 1 <= self.max_view <= self.max_voxels <= 500000:
            raise ValueError('融合地图的体素分辨率或容量配置无效')
        self.transforms = dict(transforms)
        self.shared_origin = any(pose is not None for pose in self.transforms.values())
        self.anchor = None
        self.frames = {}
        self.calibrated = {}
        self.retired_epochs = {}
        self.status = {}
        self.voxels = OrderedDict()
        self._lock = threading.Lock()
        self._version = 0
        self._view_version = -1
        self._view = []

    def set_status(self, device, status):
        with self._lock:
            self.status[device] = status

    def _align(self, device, frame):
        pose = self.transforms[device]
        if pose is None and not self.shared_origin and self.anchor in (None, device):
            self.anchor = device
            pose = (0, 0, 0, 0)
        if pose is None:
            return None, 'uncalibrated'
        stamp = (frame['frame_id'], frame['epoch'])
        if self.calibrated.setdefault(device, stamp) != stamp:
            return None, 'reset'
        return pose, 'aligned'

    def ingest(self, device, data):
        frame = parse_frame(data)
        with self._lock:
            old = self.frames.get(device)
            retired = self.retired_epochs.setdefault(device, set())
            stamp = (frame['frame_id'], frame['epoch'])
            if stamp in retired:
                return
            if old:
                old_stamp = (old['frame_id'], old['epoch'])
                if old_stamp == stamp and frame['stamp_s'] <= old['stamp_s']:
                    self.status[device] = 'ready'
                    return
                if old_stamp != stamp:
                    retired.add(old_stamp)
            pose, alignment = self._align(device, frame)
            frame['alignment'] = alignment
            frame['map_pose'] = pose
            self.frames[device] = frame
            self.status[device] = 'ready'
            if pose is None:
                return
            for p in frame['free']:
                key = self._key(transform(p, pose))
                sources = self.voxels.get(key)
                if sources and device in sources:
                    sources.remove(device)
                    if not sources:
                        del self.voxels[key]
            for p in frame['occupied']:
                key = self._key(transform(p, pose))
                self.voxels.setdefault(key, set()).add(device)
                self.voxels.move_to_end(key)
            while len(self.voxels) > self.max_voxels:
                self.voxels.popitem(last=False)
            self._version += 1

    def _key(self, point):
        return tuple(math.floor(x / self.voxel_m) for x in point)

    def view(self):
        with self._lock:
            if self._view_version != self._version:
                stride = max(1, math.ceil(len(self.voxels) / self.max_view))
                self._view = [
                    [*(round((v + 0.5) * self.voxel_m, 4) for v in key), sorted(sources)]
                    for i, (key, sources) in enumerate(self.voxels.items())
                    if i % stride == 0
                ]
                self._view_version = self._version
            local = {}
            positions = {}
            for device, frame in self.frames.items():
                status = self.status.get(device, 'offline')
                local[device] = {
                    k: frame[k]
                    for k in (
                        'frame_id',
                        'epoch',
                        'voxel_m',
                        'occupied',
                        'alignment',
                        'position',
                        'heading',
                        'timestamp_source',
                    )
                }
                local[device]['status'] = status
                if status == 'ready' and frame['map_pose'] is not None and frame['position'] is not None:
                    pose = frame['map_pose']
                    positions[device] = dict(
                        position=transform(frame['position'], pose),
                        heading=frame['heading'] + math.radians(pose[3]),
                    )
            for device, status in self.status.items():
                local.setdefault(device, {'status': status})
            return dict(
                global_map=dict(
                    voxel_m=self.voxel_m,
                    occupied=self._view,
                    count=len(self.voxels),
                    anchor=self.anchor,
                    positions=positions,
                ),
                local_maps=local,
            )
