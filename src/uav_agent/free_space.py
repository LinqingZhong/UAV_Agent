from __future__ import annotations

import math

import numpy as np

from .mission import number, point3


class FreeSpace:
    """Fresh positive free-space evidence for checking a short flight corridor."""

    def __init__(self, local_map: dict):
        free = local_map.get('free')
        if (
            local_map.get('status') != 'ready'
            or local_map.get('free_status') != 'ready'
            or not isinstance(free, list)
            or not free
        ):
            raise ValueError('map-limited exploration needs current observed free space from /map3d?free=1')
        self.voxel = number(local_map.get('free_voxel_m', local_map.get('voxel_m')), 'free-space voxel size')
        if not 0.04 <= self.voxel <= 0.25:
            raise ValueError('free-space voxel size must be between 0.04 and 0.25 m')
        self.cells = {self._cell(point3(point, 'free voxel')) for point in free}
        self.occupied = np.asarray(
            [point3(point, 'occupied voxel') for point in local_map.get('occupied', [])], dtype=float
        ).reshape(-1, 3)

    def _cell(self, point) -> tuple[int, int, int]:
        return tuple(math.floor(value / self.voxel + 1e-9) for value in point)

    def contains(self, point) -> bool:
        return self._cell(point) in self.cells

    def include_recent(self, other: FreeSpace) -> None:
        self.cells.update(other.cells)
        self.occupied = np.concatenate((self.occupied, other.occupied))

    @classmethod
    def from_recent_maps(cls, local_map: dict, earlier: list[dict]) -> FreeSpace:
        free = cls(local_map)
        stamp = local_map.get('free_stamp_s')
        if stamp is None or local_map.get('epoch') is None:
            return free
        for previous in earlier:
            before = previous.get('free_stamp_s')
            if (
                before is not None
                and 0 <= stamp - before <= 1.0
                and previous.get('epoch') == local_map['epoch']
                and previous.get('frame_id') == local_map.get('frame_id')
                and previous.get('free_voxel_m') == free.voxel
            ):
                free.include_recent(cls(previous))
        return free

    def detour(self, start: tuple, end: tuple, *, max_leg_m: float, clearance_m: float) -> tuple | None:
        """Find a single intermediate point whose two legs are both currently observed free."""
        height = start[2]
        altitude_cell = self._cell(start)[2]
        candidates = []
        for x, y, z in self.cells:
            if z != altitude_cell:
                continue
            point = ((x + 0.5) * self.voxel, (y + 0.5) * self.voxel, height)
            before, after = math.dist(start, point), math.dist(point, end)
            if 0.15 <= min(before, after) and max(before, after) <= max_leg_m:
                candidates.append((before + after, point))
        for _, point in sorted(candidates):
            if self.supports_leg(start, point, clearance_m=clearance_m) and self.supports_leg(
                point, end, clearance_m=clearance_m
            ):
                return point
        return None

    def supports_leg(self, start: tuple, end: tuple, *, clearance_m: float = 0.32) -> bool:
        return self.corridor_issue(start, end, clearance_m=clearance_m) is None

    def corridor_issue(self, start: tuple, end: tuple, *, clearance_m: float) -> str | None:
        """Explain the first clearance or scan-coverage failure on a straight leg."""
        separation = math.dist(start, end)
        if separation <= 0.05:
            return None
        a = np.asarray(start)
        direction = np.asarray(end) - a
        if len(self.occupied):
            delta = self.occupied - a
            progress = np.clip(np.sum(delta * direction, axis=1) / (separation * separation), 0, 1)
            nearest = float(np.linalg.norm(delta - progress[:, None] * direction, axis=1).min())
            if nearest < clearance_m:
                return f'known obstacle {nearest:.2f} m from corridor is inside the {clearance_m:.2f} m clearance'
        horizontal = math.hypot(direction[0], direction[1])
        if horizontal > 1e-6:
            side = np.array((-direction[1], direction[0], 0)) * (0.18 / horizontal)
            offsets = (np.zeros(3), side, -side)
        else:
            offsets = np.array(((0, 0, 0), (0.18, 0, 0), (-0.18, 0, 0), (0, 0.18, 0), (0, -0.18, 0)))
        samples = max(1, math.ceil(separation / (self.voxel / 2)))
        for index in range(1, samples + 1):
            center = a + direction * (index / samples)
            if not all(self.contains(center + offset) for offset in offsets):
                return f'incomplete LiDAR free-space coverage {separation * index / samples:.2f} m along the corridor'
        return None
