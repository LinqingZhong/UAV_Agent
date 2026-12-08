from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .free_space import FreeSpace

Cell = tuple[int, int]


def neighbors(cell: Cell):
    x, y = cell
    return ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))


@dataclass(frozen=True)
class FrontierObservation:
    yaw_deg: float
    unknown_cells: int
    distance_m: float


@dataclass
class FrontierMap:
    """Accumulate a flight-height slice for exploration. Motion still uses the current 3D map."""

    voxel: float = 0.20
    _key: tuple | None = None
    free: set[Cell] = field(default_factory=set)
    occupied: set[Cell] = field(default_factory=set)

    def cell(self, position) -> Cell:
        return tuple(math.floor(axis / self.voxel + 1e-9) for axis in position[:2])

    def center(self, cell: Cell) -> tuple[float, float]:
        return tuple((axis + 0.5) * self.voxel for axis in cell)

    def integrate(self, evidence: FreeSpace, z: float, frame_epoch: tuple) -> None:
        self.voxel = evidence.voxel
        layer = math.floor(z / self.voxel + 1e-9)
        key = (*frame_epoch, self.voxel, layer)
        if key != self._key:
            self.free.clear()
            self.occupied.clear()
            self._key = key
        self.free.update((x, y) for x, y, height in evidence.cells if layer == height)
        self.occupied.update(self.cell(point) for point in evidence.occupied if abs(point[2] - z) <= 0.28)
        self.free.difference_update(self.occupied)

    def boundaries(self, in_bounds: Callable[[Cell], bool]) -> list[dict[Cell, tuple[Cell, ...]]]:
        edges = {}
        for cell in self.free:
            unknown = tuple(
                other
                for other in neighbors(cell)
                if other not in self.free and other not in self.occupied and in_bounds(other)
            )
            if unknown:
                edges[cell] = unknown
        pending = set(edges)
        groups = []
        for first in sorted(edges):
            if first not in pending:
                continue
            group = {}
            queue = deque([first])
            pending.remove(first)
            while queue:
                cell = queue.popleft()
                group[cell] = edges[cell]
                for other in neighbors(cell):
                    if other in pending:
                        pending.remove(other)
                        queue.append(other)
            groups.append(group)
        return groups

    def _visible(self, start: Cell, end: Cell) -> bool:
        dx, dy = end[0] - start[0], end[1] - start[1]
        steps = max(abs(dx), abs(dy))
        return all(
            (start[0] + round(dx * i / steps), start[1] + round(dy * i / steps)) in self.free
            for i in range(steps)
        )

    def observations(
        self, position: tuple, heading_deg: float, fov_deg: float, groups: list[dict[Cell, tuple[Cell, ...]]]
    ) -> list[FrontierObservation]:
        origin = self.cell(position)
        if origin not in self.free:
            return []
        x, y = position[:2]
        options = []
        for group in groups:
            visible = []
            for edge, unknown in group.items():
                dx, dy = (coord - reference for coord, reference in zip(self.center(edge), (x, y)))
                distance = math.hypot(dx, dy)
                if distance > 2.2 or not self._visible(origin, edge):
                    continue
                for neighbor in unknown:
                    u, v = self.center(neighbor)
                    yaw = math.degrees(math.atan2(v - y, u - x))
                    visible.append((distance, yaw, neighbor))
            if not visible:
                continue
            distance, yaw, _ = min(
                visible,
                key=lambda item: (item[0] + 0.002 * abs(math.remainder(item[1] - heading_deg, 360)), item[2]),
            )
            gain = len(
                {
                    other
                    for _, bearing, other in visible
                    if abs(math.remainder(bearing - yaw, 360)) <= fov_deg / 2
                }
            )
            options.append(FrontierObservation(yaw, gain, distance))
        return options

    def distances(self, groups: list[dict[Cell, tuple[Cell, ...]]]) -> dict[Cell, int]:
        distances = {cell: 0 for group in groups for cell in group}
        queue = deque(distances)
        while queue:
            cell = queue.popleft()
            for other in neighbors(cell):
                if other in self.free and other not in distances:
                    distances[other] = distances[cell] + 1
                    queue.append(other)
        return distances
