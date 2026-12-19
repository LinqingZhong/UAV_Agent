from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .free_space import FreeSpace

Cell = tuple[int, int]
Boundary = dict[Cell, tuple[Cell, ...]]
VIEW_RANGE_M = 2.2


def neighbors(cell: Cell):
    x, y = cell
    return ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))


@dataclass(frozen=True)
class FrontierObservation:
    yaw_deg: float
    unknown_cells: int
    distance_m: float
    targets: frozenset[Cell] = frozenset()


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

    def boundaries(self, in_bounds: Callable[[Cell], bool]) -> list[Boundary]:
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
        groups: list[Boundary],
        *,
        rejected_groups: dict[str, list[int]] | None = None,
        lidar_sweep: bool = False,
        range_m: float = VIEW_RANGE_M,
    ) -> list[FrontierObservation]:
        origin = self.cell(position)
        if origin not in self.free:
            if rejected_groups is not None:
                rejected_groups['viewpoint_not_observed_free'] = list(range(1, len(groups) + 1))
            return []
        x, y = position[:2]
        options = []
        all_visible = []
        for group_id, group in enumerate(groups, start=1):
            visible = []
            within_range = False
            for edge, unknown in group.items():
                dx, dy = (coord - reference for coord, reference in zip(self.center(edge), (x, y)))
                distance = math.hypot(dx, dy)
                if distance > range_m:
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
            if lidar_sweep:
                all_visible.extend(visible)
                continue
            distance, yaw, _ = min(
                visible,
                key=lambda item: (item[0] + 0.002 * abs(math.remainder(item[1] - heading_deg, 360)), item[2]),
            )
            targets = frozenset(
                other
                for _, bearing, other in visible
                if abs(math.remainder(bearing - yaw, 360)) <= fov_deg / 2
            )
            options.append(FrontierObservation(yaw, len(targets), distance))
        # A single view can observe several nearby groups, even when the boundary
        # is split into fragments by diagonal walls. Count each unknown only once.
        if all_visible:
            distance, yaw, _ = min(
                all_visible,
                key=lambda item: (item[0] + 0.003 * abs(math.remainder(item[1] - heading_deg, 360)), item[2]),
            )
            if abs(math.remainder(yaw - heading_deg, 360)) <= fov_deg / 2:
                yaw = heading_deg
            targets = frozenset(t for _, _, t in all_visible)
            options.append(FrontierObservation(yaw, len(targets), distance, targets))
        return options

    def distances(self, groups: list[Boundary]) -> dict[Cell, int]:
        distances = {cell: 0 for group in groups for cell in group}
        queue = deque(distances)
        while queue:
            cell = queue.popleft()
            for other in neighbors(cell):
                if other in self.free and other not in distances:
                    distances[other] = distances[cell] + 1
                    queue.append(other)
        return distances


@dataclass
class RegisteredSlice(FrontierMap):
    """A ray can pass above a low obstacle without providing clearance for flight."""

    sight_only: set[Cell] = field(default_factory=set)


@dataclass
class SurveyCoverage:
    """Track unresolved LiDAR targets independently of the grid of flight waypoints."""

    MAX_PROBES = 3
    MAX_RESCANS = 2
    CLOSE_RANGE_M = 1.6

    # Unknown voxel -> adjacent free edges and distinct measured viewpoints that saw
    # an edge at close range but still could not resolve the voxel.
    edges: dict[Cell, set[Cell]] = field(default_factory=dict)
    probes: dict[Cell, set[Cell]] = field(default_factory=dict)
    aspects: dict[Cell, set[Cell]] = field(default_factory=dict)
    rescans: dict[Cell, int] = field(default_factory=dict)
    rescan_count: int = 0
    passed: set[Cell] = field(default_factory=set)
    anchors: set[Cell] = field(default_factory=set)
    connected_free_cells: int = 0
    disconnected_unknown_cells: int = 0
    guide_index: int = 0
    range_m: float = VIEW_RANGE_M
    last_stamp: float | None = None

    @property
    def deferred_count(self) -> int:
        return sum(len(views) >= self.MAX_PROBES for views in self.probes.values())

    def connected_groups(
        self,
        frontier: FrontierMap,
        groups: list[Boundary],
        position: tuple,
        *,
        predicted: bool,
        walls: set[Cell] | None = None,
    ) -> list[Boundary]:
        """Keep every component reached in flight. Re-evaluate islands as doorways open."""
        if not predicted:
            self.anchors.add(frontier.cell(position))
        seeds = self.anchors & frontier.free
        self.disconnected_unknown_cells = 0
        if not seeds:
            # A missing departure voxel cannot prove that the room is closed.
            self.connected_free_cells = 0
            return groups
        reachable = frontier.distances([dict.fromkeys(seeds, ())])
        self.connected_free_cells = len(reachable)
        if walls is not None:
            walls.update(t for t in frontier.occupied if any(n in reachable for n in neighbors(t)))
        if len(reachable) == len(frontier.free):
            return groups
        connected, isolated = [], set()
        for group in groups:
            # Boundary groups themselves are four-connected through free cells.
            if next(iter(group)) in reachable:
                connected.append(group)
            else:
                isolated.update(t for targets in group.values() for t in targets)
        isolated.difference_update(t for group in connected for targets in group.values() for t in targets)
        self.disconnected_unknown_cells = len(isolated)
        return connected

    def pending(
        self,
        frontier: FrontierMap,
        groups: list[Boundary],
        position: tuple,
        viewpoint: Cell,
        live: FreeSpace,
        layer: int,
        *,
        predicted: bool,
        stamp: float | None = None,
    ) -> list[Boundary]:
        edges: dict[Cell, set[Cell]] = {}
        for group in groups:
            for edge, targets in group.items():
                for target in targets:
                    edges.setdefault(target, set()).add(edge)
        # A newly opened side of a doorway deserves a fresh attempt. An unrelated
        # update elsewhere in the room must not unlock the same blind spot.
        self.probes = {
            target: views
            for target, views in self.probes.items()
            if target in edges and edges[target] <= self.edges[target]
        }
        self.aspects = {
            t: views for t, views in self.aspects.items() if t in edges and edges[t] <= self.edges[t]
        }
        self.rescans = {
            t: count for t, count in self.rescans.items() if t in edges and edges[t] <= self.edges[t]
        }
        self.edges = edges
        origin = frontier.cell(position)
        fresh = not predicted and (self.last_stamp is None or stamp is None or stamp > self.last_stamp)
        if fresh:
            self.last_stamp = stamp
            # Use the measured extent of the flight layer, capped by the SDK's
            # 3 m ray carving limit. Leave a voxel for the unknown behind the edge.
            reach = max(
                (math.dist(position[:2], frontier.center((x, y))) for x, y, z in live.cells if z == layer),
                default=0.0,
            )
            self.range_m = max(VIEW_RANGE_M, min(3.0, round(reach, 1)) - frontier.voxel)
        if fresh and origin in frontier.free:
            for group in groups:
                for edge, targets in group.items():
                    if (
                        (*edge, layer) in live.cells
                        and math.dist(position[:2], frontier.center(edge)) <= self.CLOSE_RANGE_M
                        and frontier._visible(origin, edge)
                    ):
                        for target in targets:
                            self.probes.setdefault(target, set()).add(viewpoint)
                            self.aspects.setdefault(target, set()).add(origin)
        # Keep the raw frontier intact for completion checks and diagnostics.
        active = []
        for group in groups:
            pending = {}
            for edge, targets in group.items():
                remaining = tuple(t for t in targets if len(self.probes.get(t, ())) < self.MAX_PROBES)
                if remaining:
                    pending[edge] = remaining
            if pending:
                active.append(pending)
        return active

    def alternate_views(
        self, frontier: FrontierMap, *, sight_only: set[Cell] | None = None, full_range: bool = False
    ) -> dict[Cell, set[Cell]]:
        """Index possible viewpoints by voxel, including those beyond the live scan."""
        sight = FrontierMap(free=frontier.free | sight_only) if sight_only else frontier
        reach = self.range_m if full_range else self.CLOSE_RANGE_M
        radius = math.floor(reach / frontier.voxel + 1e-9)
        options = {}
        for t in self.edges:
            if self.rescans.get(t, 0) >= self.MAX_RESCANS:
                continue
            bearings = [math.atan2(y - t[1], x - t[0]) for x, y in self.aspects.get(t, ())]
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    origin = t[0] + dx, t[1] + dy
                    if origin not in frontier.free or dx * dx + dy * dy > radius * radius:
                        continue
                    bearing = math.atan2(dy, dx)
                    if any(abs(math.remainder(bearing - old, math.tau)) < math.pi / 4 for old in bearings):
                        continue
                    if sight._visible(origin, t):
                        options.setdefault(origin, set()).add(t)
        return options

    @staticmethod
    def approach_distances(frontier: FrontierMap, options: dict[Cell, set[Cell]]) -> dict[Cell, int]:
        # Do not send transit legs toward a recess with no room for the two
        # corridor flanks. This 2D heuristic cannot authorize a flight segment.
        if not options:
            return {}
        cells = {
            (x, y)
            for x, y in frontier.free
            if all((x + i, y + j) in frontier.free for i in (-1, 0, 1) for j in (-1, 0, 1))
        }
        return FrontierMap(free=cells).distances([dict.fromkeys(cells & options.keys(), ())])

    def record_rescan(self, targets: frozenset[Cell], *, origin: Cell | None = None) -> None:
        self.rescan_count += 1
        for t in targets:
            self.rescans[t] = self.rescans.get(t, 0) + 1
            if origin is not None:
                self.aspects.setdefault(t, set()).add(origin)

    def gain(self, frontier: FrontierMap, position: tuple, targets: frozenset[Cell]) -> float:
        # Near targets leave more usable sensor range beyond the boundary.
        return math.fsum(
            max(0.05, 1 - math.dist(position[:2], frontier.center(t)) / (self.range_m + 0.5))
            / (1 + 2 * len(self.probes.get(t, ())))
            for t in targets
        )
