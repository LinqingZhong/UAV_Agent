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
        self._live_cells = self.cells
        self.occupied = np.asarray(
            [point3(point, 'occupied voxel') for point in local_map.get('occupied', [])], dtype=float
        ).reshape(-1, 3)

    def _cell(self, point) -> tuple[int, int, int]:
        return tuple(math.floor(value / self.voxel + 1e-9) for value in point)

    def contains(self, point) -> bool:
        return self._cell(point) in self.cells

    def include_recent(self, other: FreeSpace) -> None:
        self.cells = self.cells | other.cells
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

    def return_step(
        self,
        start: tuple,
        trail: list[tuple],
        *,
        in_bounds,
        max_leg_m: float,
        clearance_m: float,
        arrival_m: float,
    ) -> tuple[tuple, int, str] | None:
        """Pick one live leg. The trail is ordered from home to the last outbound waypoint."""

        def clear(a, b):
            return self.supports_leg(a, b, clearance_m=clearance_m)

        # Prefer the earliest reachable point, including turns that temporarily
        # increase distance to home. A past flight is never clearance evidence.
        stride = max_leg_m - min(arrival_m, max_leg_m / 4)
        for index, target in enumerate(trail):
            distance = math.dist(start, target)
            if distance <= arrival_m or not in_bounds(target) or not self.contains(target):
                continue
            if not clear(start, target):
                continue
            if distance <= max_leg_m:
                return target, index, 'rejoin' if index else 'home'
            # Leave tracking room, and avoid a tiny final leg.
            count = math.ceil(distance / stride)
            step = tuple(a + (b - a) / count for a, b in zip(start, target))
            if in_bounds(step) and clear(start, step):
                return step, index, 'direct' if not index else 'rejoin_prefix'

        # A sparse trail can skip a turn. Look for a visible bend on the flight
        # layer with a verified onward corridor. Only the first leg will be flown.
        layer = self._cell(start)[2]
        candidates = []
        for x, y, z in self.cells:
            if z != layer:
                continue
            point = ((x + 0.5) * self.voxel, (y + 0.5) * self.voxel, start[2])
            length = math.dist(start, point)
            if max(arrival_m, 0.15) < length <= max_leg_m and in_bounds(point):
                candidates.append((length, point))
        reachable = {}
        for index in dict.fromkeys((0, len(trail) - 1)):
            target = trail[index]
            if not self.contains(target) or not in_bounds(target):
                continue
            for _, point in sorted((length + math.dist(p, target), p) for length, p in candidates):
                if point not in reachable:
                    reachable[point] = clear(start, point)
                if reachable[point] and clear(point, target):
                    return point, index, 'detour'

        # The rest of the trail may be beyond scan range. Limit a prefix to
        # observed space and require measurable progress toward the next anchor.
        target = trail[-1]
        distance = math.dist(start, target)
        for fraction in (1.0, 0.75, 0.5, 0.25):
            length = fraction * min(distance, stride)
            if length <= max(arrival_m, 0.15):
                break
            point = tuple(a + (b - a) * length / distance for a, b in zip(start, target))
            if in_bounds(point) and clear(start, point):
                return point, len(trail) - 1, 'prefix'
        return None

    @staticmethod
    def _corridor_offsets(direction):
        horizontal = math.hypot(direction[0], direction[1])
        if horizontal > 1e-6:
            side = np.array((-direction[1], direction[0], 0)) * (0.18 / horizontal)
            return np.zeros(3), side, -side
        return np.array(((0, 0, 0), (0.18, 0, 0), (-0.18, 0, 0), (0, 0.18, 0), (0, -0.18, 0)))

    def recorded_slice_covers_leg(self, start, end, layer, free_xy) -> bool:
        """Additional veto for a recent reversal. Never add old cells to live evidence."""
        a = np.asarray(start)
        direction = np.asarray(end) - a
        offsets = self._corridor_offsets(direction)
        samples = max(1, math.ceil(math.dist(start, end) / (self.voxel / 2)))
        for index in range(samples + 1):
            center = a + direction * (index / samples)
            for offset in offsets:
                x, y, z = self._cell(center + offset)
                if z != layer or (x, y) not in free_xy:
                    return False
        return True

    def corridor_issue(
        self, start: tuple, end: tuple, *, clearance_m: float, departure_cell: tuple | None = None
    ) -> str | None:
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
        offsets = self._corridor_offsets(direction)
        samples = max(1, math.ceil(separation / (self.voxel / 2)))
        evidence = self.cells
        for index in range(1, samples + 1):
            center = a + direction * (index / samples)
            if all(self._cell(center + offset) in evidence for offset in offsets):
                continue
            # The elevated LiDAR can miss the voxel occupied by the airframe.
            # Only the first centre sample can use confirmed departure evidence.
            # Both flanks, the next centre, and the full obstacle check stay live.
            if (
                index == 1
                and departure_cell is not None
                and samples > 1
                and separation / samples <= 0.100001
                and abs(direction[2]) <= 0.05
                and math.hypot(direction[0], direction[1]) >= 0.25
                and clearance_m >= 0.32
                and self._cell(a) == self._cell(center) == departure_cell
                and (*departure_cell[:2], departure_cell[2] + 1) in self._live_cells
                and all(self._cell(center + offset) in self._live_cells for offset in offsets[1:])
            ):
                evidence = self._live_cells
                continue
            return f'incomplete LiDAR free-space coverage {separation * index / samples:.2f} m along the corridor'
        return None
