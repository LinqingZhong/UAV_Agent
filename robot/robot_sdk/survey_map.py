"""Portable metric LiDAR maps and capture-time scan validation."""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from itertools import count
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np

from .mapping import finite_point
from .owl.map_feed import observed_free_voxels

if TYPE_CHECKING:
    from .go2.navigation import GroundGrid

FORMAT = 'owl-survey-v1'
FILE_LIMIT = 24 * 1024 * 1024
POINT_LIMIT = 220_000
CELL_LIMIT = 300_000
POINT_M = 0.08
CELL_M = 0.20
DEFAULT_MAP_DIRECTORY = Path(__file__).resolve().parents[2] / 'maps' / 'survey'


def map_stem(name):
    if name is None or (isinstance(name, str) and not name.strip()):
        return datetime.now().strftime('%Y%m%d-%H%M%S')
    if not isinstance(name, str):
        raise ValueError('地图名称必须是文字')
    stem = name.strip()
    if stem.lower().endswith('.uavmap'):
        stem = stem[:-7]
    if (
        not 1 <= len(stem) <= 60
        or stem.endswith(('.', ' '))
        or PureWindowsPath(stem).is_reserved()
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', stem)
    ):
        raise ValueError('请输入 1 到 60 个字符的有效地图名称，名称中不能包含路径或文件名保留字符')
    return stem


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _identifier(value):
    return isinstance(value, str) and len(value) == 32 and all(c in '0123456789abcdef' for c in value)


def _points(values, limit):
    if not isinstance(values, list) or len(values) > limit or not all(map(finite_point, values)):
        raise ValueError('地图或扫描含无效的 XYZ 数据')
    return np.asarray(values, dtype=float).reshape(-1, 3)


def context_key(context):
    if not isinstance(context, dict):
        return None
    session, frame, epoch = (context.get(key) for key in ('session', 'frame', 'epoch'))
    if (
        not _identifier(session)
        or not isinstance(frame, str)
        or not 0 < len(frame) <= 128
        or type(epoch) is not int
        or epoch < 0
    ):
        return None
    return session, frame, epoch


def state_context(state):
    return context_key(
        dict(
            session=state.get('localization_session'),
            frame=state.get('odom_frame'),
            epoch=state.get('odom_epoch'),
        )
    )


def cell_keys(points, spacing=CELL_M):
    return np.floor(np.asarray(points) / spacing).astype(np.int32)


def _centers(keys, spacing):
    return (np.asarray(list(keys), dtype=float).reshape(-1, 3) + 0.5) * spacing


def _cells(values, limit):
    if (
        not isinstance(values, list)
        or len(values) > limit
        or any(
            not isinstance(cell, list)
            or len(cell) != 3
            or any(type(axis) is not int or abs(axis) > 5001 for axis in cell)
            for cell in values
        )
    ):
        raise ValueError('地图体素索引无效')
    return frozenset(map(tuple, values))


@dataclass
class Scan:
    context: tuple
    stamp: float
    position: tuple
    heading: float
    origin: np.ndarray
    points: np.ndarray

    @classmethod
    def parse(cls, data, context):
        points = _points(data.get('points'), 8192)
        if (
            not len(points)
            or not finite_point(data.get('origin'))
            or not finite_point(data.get('position'))
            or not _number(data.get('stamp_s'))
            or data['stamp_s'] <= 0
            or not _number(data.get('heading'))
        ):
            raise ValueError('雷达扫描缺少采集位姿')
        return cls(
            context,
            data['stamp_s'],
            tuple(data['position']),
            data['heading'],
            np.asarray(data['origin']),
            points,
        )


@dataclass
class SavedMap:
    id: str
    source: str
    frame: str
    points: np.ndarray
    free: frozenset
    ground: GroundGrid | None = None
    occupied: frozenset = field(init=False)

    def __post_init__(self):
        self.occupied = frozenset(map(tuple, cell_keys(self.points)))

    def encode(self):
        data = dict(
            format=FORMAT,
            id=self.id,
            source=self.source,
            source_frame=self.frame,
            cell_m=CELL_M,
            point_m=POINT_M,
            points=self.points.tolist(),
            free=[list(map(int, cell)) for cell in sorted(self.free)],
        )
        if self.ground is not None:
            data['ground'] = dict(
                cell_m=self.ground.cell_m,
                free=sorted(self.ground.free),
                occupied=sorted(self.ground.occupied),
            )
        return json.dumps(data, separators=(',', ':'), allow_nan=False).encode('utf-8')

    def save(self, directory, name=None):
        stem = map_stem(name)
        data = self.encode()
        directory = directory.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=directory, prefix='.map-', suffix='.tmp', delete=False) as file:
                temporary = Path(file.name)
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            for index in count(1):
                suffix = '' if index == 1 else f'-{index}'
                destination = directory / f'{stem}{suffix}.uavmap'
                try:
                    # Publish the completed file atomically without replacing a prior map.
                    if os.name == 'nt':
                        temporary.rename(destination)
                    else:
                        os.link(temporary, destination)
                except FileExistsError:
                    continue
                return destination
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def decode(cls, raw):
        if not 0 < len(raw) <= FILE_LIMIT:
            raise ValueError('地图文件大小超出范围')
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise ValueError('地图文件不是有效的 JSON') from exc
        if (
            not isinstance(data, dict)
            or data.get('format') != FORMAT
            or not _identifier(data.get('id'))
            or data.get('cell_m') != CELL_M
            or data.get('point_m') != POINT_M
            or not all(
                isinstance(data.get(key), str) and 0 < len(data[key]) <= 128
                for key in ('source', 'source_frame')
            )
        ):
            raise ValueError('不支持的地图文件')
        points = _points(data.get('points'), POINT_LIMIT)
        free = _cells(data.get('free'), CELL_LIMIT)
        if less_coverage(points, free):
            raise ValueError('地图有效观测不足')
        ground = None
        if 'ground' in data:
            from .ground_route import decode_grid

            ground = decode_grid(data['ground'])
        return cls(data['id'], data['source'], data['source_frame'], points, free, ground)

    def preview(self, height):
        level = math.floor(height / CELL_M)
        occupied = sorted(key for key in self.occupied if abs(key[2] - level) <= 1)
        free = sorted(key for key in self.free if key[2] == level and key not in self.occupied)
        cloud = sorted(self.occupied)
        bounds = [self.points.min(axis=0).tolist(), self.points.max(axis=0).tolist()]
        return dict(
            id=self.id,
            source=self.source,
            bounds=bounds,
            voxel_m=CELL_M,
            count=len(self.points),
            occupied=_centers(cloud[:: max(1, math.ceil(len(cloud) / 9000))], CELL_M).tolist(),
            slice=dict(height=height, occupied=self._preview_cells(occupied), free=self._preview_cells(free)),
        )

    @staticmethod
    def _preview_cells(cells):
        return _centers(cells[:: max(1, math.ceil(len(cells) / 12000))], CELL_M)[:, :2].tolist()

    def check_ground_target(self, point):
        # Body-height XY goal. Keep the observed floor out of the obstacle slice.
        if tuple(cell_keys(point)) not in self.free:
            raise ValueError('目标位置没有已观测空闲体素')
        offsets = self.points - np.asarray(point)
        near = np.hypot(offsets[:, 0], offsets[:, 1]) <= 0.40
        if np.any(near & (offsets[:, 2] > -0.22) & (offsets[:, 2] < 0.35)):
            raise ValueError('Go2 航点附近有障碍物')

    def check_target(self, point):
        center = tuple(cell_keys(point))
        if any((center[0], center[1], center[2] + offset) not in self.free for offset in (-1, 0, 1)):
            raise ValueError('目标高度附近缺少空闲空间观测')
        for delta in np.ndindex(7, 7, 5):
            cell = tuple(k + d - pad for k, d, pad in zip(center, delta, (3, 3, 2)))
            if cell not in self.occupied:
                continue
            distance = np.maximum(0, np.abs((np.asarray(cell) + 0.5) * CELL_M - point) - CELL_M / 2)
            if math.hypot(*distance[:2]) <= 0.40 and distance[2] <= 0.22:
                raise ValueError('保存地图中目标净空不足')


def less_coverage(points, free):
    return len(points) < 150 or not free


class Capture:
    def __init__(self, device, *, ground=None):
        self.device = device
        self.ground = ground
        self.context = None
        self.stamp = 0.0
        self.count = 0
        self.points = {}
        self.point_spacing = POINT_M
        self.last_scan_pose = None
        self.free = set()
        self.stop_reason = None
        self.message = None

    def ingest(self, scan, *, full_rays=False):
        if self.stop_reason or scan.stamp <= self.stamp:
            return
        if self.ground is not None:
            # Publish immutable generations so a web preview never sees half a scan.
            grid = self.ground.snapshot()
            try:
                grid.update(
                    dict(
                        status='ready',
                        context=dict(zip(('session', 'frame', 'epoch'), scan.context)),
                        stamp_s=scan.stamp,
                        origin=scan.origin,
                        position=scan.position,
                        points=scan.points,
                    )
                )
            except ValueError as exc:
                self.stop_reason = str(exc)
                return
            if grid.warning:
                self.message = grid.warning
                return
        returns = cell_keys(scan.points, self.point_spacing)
        unique, indices = np.unique(returns, axis=0, return_index=True)
        new = {
            tuple(key): tuple(scan.points[i])
            for key, i in zip(unique, indices)
            if tuple(key) not in self.points
        }
        # At a dedicated rescan the skipped half can contain the only ray
        # through a narrow opening. Keep the normal streaming cost unchanged.
        rays = scan.points if full_rays else scan.points[::2]
        free = observed_free_voxels(scan.origin, rays, voxel_m=CELL_M, max_range_m=8.0, max_voxels=20000)
        new_free = set(map(tuple, cell_keys(np.asarray(free).reshape(-1, 3)))) - self.free
        if len(self.free) + len(new_free) > CELL_LIMIT:
            self.stop_reason = '地图达到容量上限，可保存已采集部分'
            return
        if len(self.points) + len(new) > POINT_LIMIT and self.point_spacing != CELL_M:
            # Shed dense samples before giving up coverage. Keep a real return in every occupied map cell.
            points = np.asarray([*self.points.values(), *new.values()])
            cells = cell_keys(points, CELL_M)
            _, representatives = np.unique(cells, axis=0, return_index=True)
            if len(representatives) <= POINT_LIMIT:
                self.points = {tuple(cells[i]): tuple(points[i]) for i in representatives}
                self.point_spacing = CELL_M
                new = {}
        if len(self.points) + len(new) > POINT_LIMIT:
            self.stop_reason = '地图达到容量上限，可保存已采集部分'
            return
        self.context = scan.context
        self.stamp = scan.stamp
        self.count += 1
        self.message = '已合并密集采样，保留全部已观测体素' if self.point_spacing == CELL_M else None
        self.points.update(new)
        self.free.update(new_free)
        if self.ground is not None:
            self.last_scan_pose = (scan.position, scan.heading)
            self.ground = grid

    def finish(self):
        points = np.asarray(list(self.points.values()))
        if less_coverage(points, self.free):
            raise ValueError('采集数据不足，尚未生成地图文件')
        return SavedMap(
            uuid.uuid4().hex, self.device, self.context[1], points, frozenset(self.free), self.ground
        )
