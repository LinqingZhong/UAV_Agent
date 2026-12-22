"""Select ground viewpoints and short, fully observed waypoint legs."""

from __future__ import annotations

import math
from collections import deque

from robot_sdk.go2.navigation import GroundGrid, inside_region


class GroundExplorer:
    def __init__(self, home, bounds, leg_m, *, visual=False, goal=None, side_clearance_m=None):
        self.grid = GroundGrid(side_clearance_m=side_clearance_m)
        self.region = [*home[0][:2], home[1], *bounds['min_m'], *bounds['max_m']] if bounds else None
        self.leg = leg_m
        self.visual = visual
        self.goal = goal
        self.views = []
        self.stats = {}
        self.stable = 0
        self.last_known = set()
        self.last_generation = -1
        self.inspected = set()

    def turn_position(self, position, heading):
        """Find a short forward-only approach to a fully observed turning circle."""
        grid = self.grid
        if grid.turn_clear(position):
            return None
        for i in range(min(10, math.floor(self.leg * 10)), 2, -1):
            d = i / 10
            p = position[0] + d * math.cos(heading), position[1] + d * math.sin(heading)
            if (
                inside_region(p, self.region)
                and grid.turn_clear(p)
                and grid.segment_clear(position, p)
                and grid.swept_clear(position, p, heading)
            ):
                return d
        raise ValueError('Go2 cannot reach an observed turning footprint')

    def reachable(self, start):
        grid = self.grid
        origin = grid.cell(start)
        allowed = grid.allowed()
        if origin not in allowed or not inside_region(start, self.region):
            raise ValueError('Go2 exploration start blocked or outside region')
        queue = deque([origin])
        costs = {origin: 0}
        while queue:
            x, y = cell = queue.popleft()
            for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if nxt not in costs and nxt in allowed and inside_region(grid.center(nxt), self.region):
                    queue.append(nxt)
                    costs[nxt] = costs[cell] + 1
        return costs

    def _observed(self, point, yaw):
        return any(
            math.dist(point, p) < 0.52 and abs(math.remainder(yaw - a, math.tau)) < 0.86
            for p, a in self.views
        )

    def _frontiers(self, point):
        # Cast 24 rays and stop at the first wall, area edge or unknown cell.
        grid = self.grid
        result = []
        for i in range(24):
            a = i * math.tau / 24
            c, s = math.cos(a), math.sin(a)
            hit = None
            for j in range(1, 22):
                d = j * grid.cell_m * 0.7
                p = point[0] + d * c, point[1] + d * s
                cell = grid.cell(p)
                if not inside_region(p, self.region) or cell in grid.occupied:
                    break
                if cell not in grid.free:
                    hit = cell
                    break
            result.append(hit)
        return result

    def _leg(self, start, dest, yaw):
        if math.dist(start, dest) < 0.16:
            return start, yaw
        grid = self.grid
        route = grid.plan(start, dest, max_length_m=100.0, region=self.region)
        p = route[0]
        if math.dist(p, start) > self.leg:
            scale = self.leg / math.dist(start, p)
            p = tuple(x + (y - x) * scale for x, y in zip(start, p))
        if not grid.segment_clear(start, p):
            raise ValueError('Go2 exploration segment is no longer observed')
        if math.dist(p, dest) > 0.01:
            yaw = math.atan2(p[1] - start[1], p[0] - start[0])
        return p, yaw

    def next_view(self, position, heading):
        start = tuple(position[:2])
        grid = self.grid
        if not grid.generation or grid.generation == self.last_generation or grid.warning:
            raise ValueError('Go2 exploration requires new validated scans')
        self.last_generation = grid.generation
        self.views.append((start, heading))
        costs = self.reachable(start)
        if len(costs) < 2 and len(grid.free) <= len(grid.margin) + 5:
            raise ValueError('Go2 insufficient observed space')
        known = grid.free | grid.occupied
        if self.region:
            known = {cell for cell in known if inside_region(grid.center(cell), self.region)}
        growth = len(known - self.last_known)
        self.last_known = known
        self.stats = dict(
            known_cells=len(known),
            new_cells=growth,
            reachable_cells=len(costs),
            observed_m2=round(len(known) * grid.cell_m**2, 2),
            scans=grid.generation,
        )
        if self.goal is not None:
            xy = self.goal[:2]
            if grid.footprint_diagnostics(xy)['occupied_cells']:
                raise ValueError('Go2 destination is occupied')
            if grid.cell(xy) in costs:
                if math.dist(start, xy) <= self.leg and grid.segment_clear(start, xy):
                    return xy, self.goal[2]
                return self._leg(start, xy, self.goal[2])
        # Suppress only edges inspected from close range. An edge at
        # sensor range is still worth approaching from another pose.
        for i, hit in enumerate(self._frontiers(start)):
            if (
                hit
                and abs(math.remainder(i * math.tau / 24 - heading, math.tau)) <= math.pi / 3
                and math.dist(grid.center(hit), start) < 1.25
            ):
                self.inspected.update(
                    (hit[0] + dx, hit[1] + dy) for dx in range(-2, 3) for dy in range(-2, 3)
                )
        # Sample the reachable component, including boundary cells. Points
        # are actual free poses, never the unknown cells that earned a score.
        samples = {grid.cell(start): (start, 0)}
        buckets = set()
        for cell, cost in costs.items():
            bucket = (cell[0] // 4, cell[1] // 4)
            if bucket in buckets or cost < 4:
                continue
            p = grid.center(cell)
            if math.dist(start, p) < 0.35:
                continue
            buckets.add(bucket)
            samples[cell] = (p, cost * grid.cell_m)
        candidates = []
        frontier = set()
        for p, distance in samples.values():
            rays = self._frontiers(p)
            for i in range(0, 24, 2):
                yaw = math.remainder(i * math.tau / 24, math.tau)
                hits = {rays[(i + j) % 24] for j in range(-2, 3)} - {None}
                if self.goal is None:
                    hits -= self.inspected
                if len(hits) >= 3:
                    frontier.update(hits)
                elif not self.visual:
                    continue
                if self._observed(p, yaw):
                    continue
                turn = abs(math.remainder(yaw - heading, math.tau))
                score = len(hits) - 0.45 * distance - 0.40 * turn
                if self.goal is not None:
                    dx, dy = self.goal[0] - p[0], self.goal[1] - p[1]
                    score -= 3 * math.hypot(dx, dy) + abs(math.remainder(math.atan2(dy, dx) - yaw, math.tau))
                candidates.append((score, p, yaw))
        self.stats.update(frontier_cells=len(frontier), unvisited_views=len(candidates))
        if candidates:
            self.stable = 0
            _, p, yaw = max(candidates)
            return self._leg(start, p, yaw)
        self.stable = self.stable + 1 if growth <= 2 else 0
        self.stats['stable_scans'] = self.stable
        return None
