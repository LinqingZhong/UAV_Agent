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

    def confirmed_departure(self, local: dict, state: dict, start: tuple) -> tuple[int, int, int] | None:
        """Identify the aircraft's own previously observed voxel, never an adjacent one."""
        session = state.get('localization_session')
        frame, epoch = state.get('odom_frame'), state.get('odom_epoch')
        stamp, odom = local.get('free_stamp_s'), state.get('odom_stamp_s')
        if (
            state.get('backend') != 'ego_planner'
            or state.get('airborne') is not True
            or state.get('mode') != 'OFFBOARD'
            or state.get('localisation_ok') is not True
            or state.get('planner_ready', (state.get('planner') or {}).get('ready')) is not True
            or not session
            or not frame
            or epoch is None
            or local.get('frame_id') != frame
            or local.get('epoch') != f'{session}:{epoch}'
            or local.get('free_voxel_m') != self.voxel
            or not isinstance(stamp, (int, float))
            or not isinstance(odom, (int, float))
            or not abs(stamp - odom) <= 0.45
        ):
            return None
        cell = self.cell(start)
        layer = math.floor(start[2] / self.voxel + 1e-9)
        if (
            self._key != (frame, epoch, local['epoch'], self.voxel, layer)
            or cell not in self.free
            or cell in self.occupied
        ):
            return None
        pose = local.get('position')
        if not isinstance(pose, (tuple, list)) or len(pose) != 3 or not math.dist(pose, start) <= 0.04:
            return None
        if self.cell(pose) != cell or math.floor(pose[2] / self.voxel + 1e-9) != layer:
            return None
        return (*cell, layer)

    def integrate(
        self,
        evidence: FreeSpace,
        z: float,
        frame_epoch: tuple,
        *,
        in_bounds: Callable[[Cell], bool] | None = None,
    ) -> bool:
        self.voxel = evidence.voxel
        layer = math.floor(z / self.voxel + 1e-9)
        key = (*frame_epoch, self.voxel, layer)
        reset = key != self._key
        if reset:
            self.free.clear()
            self.occupied.clear()
            self._key = key
        previous_counts = len(self.free), len(self.occupied)
        free = ((x, y) for x, y, height in evidence.cells if layer == height)
        occupied = (self.cell(point) for point in evidence.occupied if abs(point[2] - z) <= 0.28)
        self.free.update(free if in_bounds is None else filter(in_bounds, free))
        self.occupied.update(occupied if in_bounds is None else filter(in_bounds, occupied))
        self.free.difference_update(self.occupied)
        return reset or previous_counts != (len(self.free), len(self.occupied))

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
        self,
        position: tuple,
        heading_deg: float,
        fov_deg: float,
        groups: list[dict[Cell, tuple[Cell, ...]]],
        *,
        rejected_groups: dict[str, list[int]] | None = None,
    ) -> list[FrontierObservation]:
        origin = self.cell(position)
        if origin not in self.free:
            if rejected_groups is not None:
                rejected_groups['viewpoint_not_observed_free'] = list(range(1, len(groups) + 1))
            return []
        x, y = position[:2]
        options = []
        for group_id, group in enumerate(groups, start=1):
            visible = []
            within_range = False
            for edge, unknown in group.items():
                dx, dy = (coord - reference for coord, reference in zip(self.center(edge), (x, y)))
                distance = math.hypot(dx, dy)
                if distance > 2.2:
                    continue
                within_range = True
                if not self._visible(origin, edge):
                    continue
                for neighbor in unknown:
                    u, v = self.center(neighbor)
                    yaw = math.degrees(math.atan2(v - y, u - x))
                    visible.append((distance, yaw, neighbor))
            if not visible:
                if rejected_groups is not None:
                    reason = 'line_of_sight_unconfirmed' if within_range else 'outside_observation_range'
                    rejected_groups.setdefault(reason, []).append(group_id)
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
