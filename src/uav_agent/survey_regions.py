"""Order live LiDAR frontiers. Region centres are never flight destinations."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .frontier import Cell, FrontierMap

XY = tuple[float, float]


def wall_axis(walls: set[Cell]) -> float | None:
    """Find parallel/perpendicular wall runs by voting in rotated voxel columns."""
    if len(walls) < 24:
        return None
    xy = np.asarray(list(walls), dtype=float)
    scores = []
    for degrees in range(-45, 45, 3):
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        uv = np.rint(xy @ ((c, -s), (s, c))).astype(int)
        # Count pairs on the same projected line. Orthogonal walls vote together.
        score = 0
        for axis in uv.T:
            _, bins = np.unique(axis, return_counts=True)
            score += int(bins @ bins)
        scores.append((score, angle))
    best, angle = max(scores)
    return angle if best > 1.35 * np.median([v for v, _ in scores]) else None


def _tour(centres: dict[Cell, XY], first: Cell, home: XY) -> tuple[Cell, ...]:
    """Nearest neighbour, then remove crossings including the final link home."""
    path = [first]
    remaining = set(centres) - {first}
    while remaining:
        point = centres[path[-1]]
        next_key = min(remaining, key=lambda key: (math.dist(point, centres[key]), key))
        path.append(next_key)
        remaining.remove(next_key)
    for i in range(1, len(path) - 1):
        a, b = centres[path[i - 1]], centres[path[i]]
        for j in range(i + 1, len(path)):
            c = centres[path[j]]
            d = centres[path[j + 1]] if j + 1 < len(path) else home
            if math.dist(a, c) + math.dist(b, d) < math.dist(a, b) + math.dist(c, d) - 0.01:
                path[i : j + 1] = reversed(path[i : j + 1])
                b = c
    return tuple(path)


@dataclass(frozen=True)
class SurveyRegions:
    """A tiling anchored at takeoff so map growth does not renumber existing areas."""

    axis: float | None = None
    pitch: float = 0.0
    order: tuple[Cell, ...] = ()
    focus: frozenset[Cell] = frozenset()
    goal: XY | None = None

    def partition(
        self,
        coverage: FrontierMap,
        targets: set[Cell],
        home: XY,
        angle: float,
        reach: float,
    ) -> tuple[float, dict[Cell, set[Cell]]]:
        """Group remaining work without choosing a direction or advancing a guide."""
        c, s = math.cos(angle), math.sin(angle)
        pitch = self.pitch or 1.5 * reach
        # Coarsen for very large maps to bound the cost of planning the tour.
        while True:
            areas = defaultdict(set)
            for target in targets:
                x, y = coverage.center(target)
                x, y = x - home[0], y - home[1]
                key = round((c * x + s * y) / pitch), round((c * y - s * x) / pitch)
                areas[key].add(target)
            if len(areas) <= 48:
                return pitch, areas
            pitch *= 2

    def plan(
        self,
        coverage: FrontierMap,
        walls: set[Cell],
        targets: set[Cell],
        visible: set[Cell],
        position: XY,
        home: XY,
        heading: float,
        reach: float,
    ) -> SurveyRegions:
        axis = self.axis if self.axis is not None else wall_axis(walls)
        angle = heading if axis is None else axis
        pitch, areas = self.partition(coverage, targets, home, angle, reach)
        if not areas:
            return SurveyRegions(axis, pitch)
        centres = {
            key: tuple((sum(x) / len(cells) + 0.5) * coverage.voxel for x in zip(*cells))
            for key, cells in areas.items()
        }
        # Finish nearby productive work before chasing a newly revealed distant wall.
        # Prefer a region with an actual visible target whenever there is one.
        eligible = [key for key, cells in areas.items() if not cells.isdisjoint(visible)]
        previous = self.order[0] if self.order and self.axis == axis and self.pitch == pitch else None

        # Near launch, break symmetric choices in the direction of the initial
        # heading. Fade that preference once the survey spans two sensor ranges.
        launch = min(1.0, max(0.0, (2 * reach - math.dist(position, home)) / reach))

        def cost(key):
            distance = math.dist(position, centres[key])
            work = min(0.3, len(areas[key]) * coverage.voxel / reach)
            dx, dy = (v - p for v, p in zip(centres[key], position))
            forward = dx * math.cos(heading) + dy * math.sin(heading)
            return distance - launch * forward - reach * (work + 0.5 * (key == previous)), key

        def route_cost(order):
            points = [centres[k] for k in order] + [home]
            return cost(order[0])[0] + sum(math.dist(a, b) for a, b in zip(points, points[1:])), order

        options = sorted(eligible or areas, key=cost)[:4]
        order = min((_tour(centres, k, home) for k in options), key=route_cost)
        first = order[0]
        # With at most two areas left, rely on local gain and close-range rescans.
        goal = None
        if len(order) >= 3:
            goal = centres[first]
            # Look through the current area to the next frontier, avoiding a turn
            # into every recess that can already be measured from a passing view.
            nxt = centres[order[1]]
            # Include the edge furthest from the next area so a small recess
            # at the end of a sweep is not left for a separate crossing.
            edge = max((coverage.center(t) for t in areas[first]), key=lambda pt: (math.dist(pt, nxt), pt))
            goal = tuple((a + b) / 2 for a, b in zip(goal, edge))
            mix = min(1.0, max(0.0, (2 * reach - math.dist(position, goal)) / reach))
            goal = tuple(a + mix * (b - a) for a, b in zip(goal, nxt))
        return SurveyRegions(axis, pitch, order, frozenset(areas[first]), goal)

    def bonus(self, start: XY, end: XY, visible: frozenset[Cell], leg: float) -> float:
        if self.goal is None or not visible:
            return 0
        advance = math.dist(start, self.goal) - math.dist(end, self.goal)
        overlap = len(visible & self.focus) / len(visible)
        # Keep the directional bonus below the best measured gain, even
        # for a full-length leg that observes only the preferred region.
        return 0.75 * max(0.0, advance / leg) + 0.2 * overlap
