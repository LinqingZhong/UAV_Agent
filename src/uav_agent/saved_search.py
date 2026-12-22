"""Plan camera views on a registered survey, with a fresh, short first leg."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .frontier import Cell, neighbors


@dataclass(frozen=True)
class SearchLeg:
    grid: Cell
    destination: Cell
    remaining_m: float
    yaw: float
    gain: int


@dataclass
class SavedSearchPlane:
    # Topology uses saved-map voxels. Camera coverage and waypoints use the
    # mission grid, which can be rotated and translated relative to the survey.
    voxel: float
    traversable: set[Cell]
    sight: set[Cell]
    to_cell: Callable[[tuple], Cell]
    grids: set[Cell]
    footprints: dict[Cell, list[tuple[Cell, float]]] = field(default_factory=dict)

    def contains_leg(self, start, end) -> bool:
        """The shortened leg must stay inside the same bounded survey plane."""
        steps = max(1, math.ceil(2 * math.dist(start, end) / self.voxel))
        return all(
            self.to_cell(tuple(a + (b - a) * index / steps for a, b in zip(start, end))) in self.traversable
            for index in range(steps + 1)
        )

    def _visible(self, start: Cell, end: Cell) -> bool:
        dx, dy = end[0] - start[0], end[1] - start[1]
        n = max(1, abs(dx), abs(dy))
        return all(
            (start[0] + round(dx * i / n), start[1] + round(dy * i / n)) in self.sight
            for i in range(1, n + 1)
        )

    def _footprint(self, grid, position, exploration):
        """Horizontal line of sight, sampled on the same fine grid as the live camera."""
        if grid not in self.footprints:
            half = exploration.mission.spacing_m / 2
            radius = math.ceil(exploration.camera_range_m / half)
            origin = self.to_cell(position)
            rays = []
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if not 0.25 <= math.hypot(dx, dy) * half <= exploration.camera_range_m:
                        continue
                    cell = 2 * grid[0] + dx, 2 * grid[1] + dy
                    point = cell[0] * half, cell[1] * half, position[2]
                    if exploration.mission.contains(point) and self._visible(origin, self.to_cell(point)):
                        rays.append((cell, math.degrees(math.atan2(dy, dx))))
            self.footprints[grid] = rays
        return self.footprints[grid]

    def plan(self, exploration, current, heading, position, near, obstacles) -> SearchLeg | None:
        """Route to an unseen view via one of the legs already checked on the live map."""
        start = exploration.cell(current)
        height = position(start)[2]
        occupied = {
            self.to_cell(p) for p in obstacles if abs(p[2] - height) <= exploration.mission.clearance_m
        }
        free = self.traversable - occupied
        origin = self.to_cell(current)
        if origin in occupied or origin not in self.sight:
            return None
        if origin not in free:
            # A registration close to a voxel edge can put the origin in the
            # clearance margin. Do not snap through a wall or across unknown space.
            nearby = [p for p in free if math.dist(p, origin) <= 3 and self._visible(origin, p)]
            if not nearby:
                return None
            origin = min(nearby, key=lambda p: (math.dist(p, origin), p))

        # Distances on the *whole* connected component, not just local frontiers.
        distance = {origin: 0}
        queue = deque([origin])
        while queue:
            cell = queue.popleft()
            for other in neighbors(cell):
                if other in free and other not in distance:
                    distance[other] = distance[cell] + 1
                    queue.append(other)

        # Propagate each feasible first hop outward on shortest paths. A remote
        # goal behind a partition may require a previously visited intermediate.
        hops = {}
        for grid in sorted(near):
            cell = self.to_cell(position(grid))
            if cell in distance and cell != origin and self._visible(origin, cell):
                hops[cell] = grid
        for cell, d in distance.items():
            if cell in hops:
                continue
            options = [hops[n] for n in neighbors(cell) if n in hops and distance[n] < d]
            if options:
                hops[cell] = max(options, key=lambda g: distance[self.to_cell(position(g))])

        def best_heading(grid):
            if grid == start and exploration.turns_blocked(grid):
                return None
            unseen = [
                angle
                for c, angle in self._footprint(grid, position(grid), exploration)
                if c not in exploration.seen
            ]
            views = []
            for direction in range(4):
                if (grid, direction) in exploration.looked or (grid, direction) in exploration.failed_looks:
                    continue
                yaw = math.remainder(90 * direction, 360)
                gain = sum(
                    abs(math.remainder(a - yaw, 360)) <= exploration.camera_horizontal_fov_deg / 2
                    for a in unseen
                )
                turn = abs(math.remainder(yaw - heading, 360))
                if grid == start and turn < 20:
                    continue
                views.append((gain, -turn, yaw))
            return max(views, default=None)

        best = None
        for grid in self.grids:
            if grid in exploration.unreachable or not exploration.contains_view(position(grid)):
                continue
            cell = self.to_cell(position(grid))
            if grid == start and cell not in distance:
                continue
            if grid != start and cell not in hops:
                continue
            view = best_heading(grid)
            if view is None:
                continue
            gain, _, yaw = view
            fresh = grid not in exploration.visited
            if not gain and not fresh:
                continue
            d = 0 if grid == start else distance[cell]
            score = (gain + 2 * fresh) / (1 + 0.35 * d * self.voxel)
            candidate = score, -d, grid, yaw, gain
            if best is None or candidate > best:
                best = candidate
        if best is None:
            return None
        _, _, goal, yaw, gain = best
        if goal == start:
            return SearchLeg(start, goal, 0, yaw, gain)
        target = self.to_cell(position(goal))
        hop = hops[target]
        remaining = distance[target] - distance[self.to_cell(position(hop))]
        if hop != goal:
            view = best_heading(hop)
            if view:
                gain, _, yaw = view
            else:
                gain = 0
                yaw = math.degrees(math.atan2(goal[1] - hop[1], goal[0] - hop[0]))
        return SearchLeg(hop, goal, round(remaining * self.voxel, 2), yaw, gain)
