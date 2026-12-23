"""Select ground viewpoints and short, fully observed waypoint legs."""

from __future__ import annotations

import math
from collections import deque

from robot_sdk.go2.entry_arc import EntryArc
from robot_sdk.go2.navigation import (
    GroundGrid,
    NoGroundPath,
    NoStartSpace,
    inside_region,
    survey_continuation,
)
from robot_sdk.ground_route import forward_entry


class GroundExplorer:
    def __init__(
        self,
        home,
        bounds,
        leg_m,
        *,
        visual=False,
        goal=None,
        side_clearance_m=None,
        rolling=False,
        spacing_m=0.4,
    ):
        self.grid = GroundGrid(side_clearance_m=side_clearance_m)
        self.region = [*home[0][:2], home[1], *bounds['min_m'], *bounds['max_m']] if bounds else None
        self.leg = leg_m
        self.spacing_m = spacing_m
        self.visual = visual
        self.goal = goal
        self.rolling = rolling and not visual and goal is None
        self.views = []
        self.stats = {}
        self.stable = 0
        self.last_known = set()
        self.last_generation = -1
        self.inspected = set()
        self.entry_distance = None
        self.entry_arc_deg = None
        self.deferred = []
        self.stream_grid = None
        self.entry_grid = None
        self.travel_history = []

    def _travel_preference(self, start, point, recent):
        """Reward useful lookahead, not maximum distance. Never exclude an exit."""
        dx, dy = point[0] - start[0], point[1] - start[1]
        distance = math.hypot(dx, dy)
        if distance < 0.35:
            return 0.0
        advance = min(distance, self.leg)
        bonus = min(advance, 1.6)
        # Penalize overlap with the last few metres of the measured route.
        # Exclude the common departure footprint, which every choice shares.
        probes = [d for d in (0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0) if d <= advance]
        if not probes or not recent:
            return bonus
        overlap = 0
        for d in probes:
            probe = start[0] + dx * d / distance, start[1] + dy * d / distance
            overlap += any(math.dist(probe, old) < 0.4 for old in recent)
        return bonus - 2.0 * overlap / len(probes)

    def defer(self, point, start, yaw):
        """Remember a failed approach without writing synthetic obstacles into the map."""
        point, start = tuple(point[:2]), tuple(start[:2])
        nearby = self.grid.support_cells(point) & self.grid.occupied
        self.deferred.append((point, start, yaw, nearby))
        self.stable = 0

    def _approach_grid(self, start):
        # A viewpoint becomes eligible again from a different side or after
        # independent free rays have cleared the obstacle that blocked it.
        self.deferred = [
            (p, origin, yaw, hits)
            for p, origin, yaw, hits in self.deferred
            if math.dist(start, origin) < 0.65 and (not hits or hits & self.grid.occupied)
        ]
        if not self.deferred:
            return self.grid
        routes = self.grid.snapshot()
        for point, _, _, _ in self.deferred:
            # Exclude this approach from A* as well as the candidate set.
            # Don't obstruct the current footprint when a final turn failed.
            if math.dist(start, point) > self.grid.clearance_m + 2 * self.grid.cell_m:
                routes.occupied.add(routes.cell(point))
        return routes

    def _deferred(self, p, yaw):
        for point, origin, facing, _ in self.deferred:
            if math.dist(point, p) > 0.35:
                continue
            if math.dist(point, origin) > 0.35 or abs(math.remainder(yaw - facing, math.tau)) < 0.86:
                return True
        return False

    def turn_position(self, position, heading):
        """Find a short forward-only approach to a fully observed turning circle."""
        grid = self.grid
        if grid.turn_clear(position):
            return None
        for i in range(3, min(10, math.floor(self.leg * 10)) + 1):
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

    def reachable(self, start, grid=None):
        grid = grid or self.grid
        origin = grid.cell(start)
        allowed = grid.allowed()
        if origin not in allowed or not inside_region(start, self.region):
            raise NoStartSpace('Go2 exploration start blocked or outside region')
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

    def _frontiers(self, point, count=24):
        # Stop at the first wall, area edge or unknown cell.
        grid = self.grid
        result = []
        for i in range(count):
            a = i * math.tau / count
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

    def _leg(self, start, dest, yaw, routes=None):
        if math.dist(start, dest) < 0.16:
            return start, yaw
        grid = routes or self.grid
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

    def _curved_entry(self, start, heading):
        """Try both flanks if the circular start test has no straight bridge."""
        if not self.rolling or self.leg < EntryArc.LENGTH_M:
            return None
        grid = self.grid
        candidates = []
        for degrees in EntryArc.ANGLES:
            arc = EntryArc(start, heading, degrees)
            if self._deferred(arc.endpoint, arc.end_heading) or not arc.clear(grid, self.region):
                continue
            if self.entry_grid is not None and not arc.clear(self.entry_grid, self.region):
                continue
            # Prefer extra measured clearance, then a useful unseen direction.
            margin = sum(grid.turn_clear(arc.endpoint, extra) for extra in (0.03, 0.06, 0.10))
            rays = self._frontiers(arc.endpoint)
            i = round(arc.end_heading * len(rays) / math.tau)
            gain = len({rays[(i + j) % len(rays)] for j in range(-2, 3)} - self.inspected - {None})
            candidates.append(((margin, gain, -abs(abs(degrees) - 50)), arc))
        if not candidates:
            return None
        arc = max(candidates, key=lambda item: item[0])[1]
        self.entry_arc_deg = arc.degrees
        self.stable = 0
        self.stats = dict(scans=grid.generation, entry_arc_deg=arc.degrees)
        return arc.endpoint, math.remainder(arc.end_heading, math.tau)

    def next_stream_view(self, position, heading, active_goal, max_turn_deg=45):
        return self.next_view(position, heading, continuation_goal=active_goal, max_turn_deg=max_turn_deg)

    def next_view(self, position, heading, *, continuation_goal=None, max_turn_deg=45):
        start = tuple(position[:2])
        grid = self.grid
        if not grid.generation or grid.generation == self.last_generation or grid.warning:
            raise ValueError('Go2 exploration requires new validated scans')
        self.last_generation = grid.generation
        self.views.append((start, heading))
        self.entry_distance = None
        self.entry_arc_deg = None
        routes = self._approach_grid(start)
        if continuation_goal is not None and grid.cell(start) not in routes.allowed():
            return None
        if self.goal is None and not self.visual and grid.cell(start) not in grid.allowed():
            entry = forward_entry(grid, start, heading, self.leg, self.region)
            if (
                entry
                and not self._deferred(entry[0], heading)
                and (self.entry_grid is None or self.entry_grid.swept_clear(start, entry[0], heading))
            ):
                point, self.entry_distance = entry
                self.stable = 0
                self.stats = dict(scans=grid.generation, entry_distance_m=self.entry_distance)
                return point, heading
            arc = self._curved_entry(start, heading)
            if arc:
                return arc
        elif self.deferred and not grid.turn_clear(start):
            arc = self._curved_entry(start, heading)
            if arc:
                return arc
        costs = self.reachable(start, routes)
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
            if grid.footprint_diagnostics(xy, self.goal[2])['occupied_cells']:
                raise ValueError('Go2 destination is occupied')
            if grid.cell(xy) in costs:
                if math.dist(start, xy) <= self.leg and grid.segment_clear(start, xy):
                    return xy, self.goal[2]
                return self._leg(start, xy, self.goal[2])
        # Suppress only edges inspected from close range. An edge at
        # sensor range is still worth approaching from another pose.
        # With 24 directions a one-metre edge can fall entirely between two
        # inspected rays. Resolve the actual observation at grid-cell spacing.
        directions = 96 if not self.visual and self.goal is None else 24
        for i, hit in enumerate(self._frontiers(start, directions)):
            if (
                hit
                and abs(math.remainder(i * math.tau / directions - heading, math.tau)) <= math.pi / 3
                and math.dist(grid.center(hit), start) < 1.25
            ):
                self.inspected.update(
                    (hit[0] + dx, hit[1] + dy) for dx in range(-2, 3) for dy in range(-2, 3)
                )
        # Sample the reachable component, including boundary cells. Points
        # are actual free poses, never the unknown cells that earned a score.
        samples = {grid.cell(start): (start, 0)}
        stride = max(1, round(self.spacing_m / grid.cell_m))
        buckets = set()
        for cell, cost in costs.items():
            bucket = (cell[0] // stride, cell[1] // stride)
            if bucket in buckets or cost < stride:
                continue
            p = grid.center(cell)
            if math.dist(start, p) < 0.35:
                continue
            buckets.add(bucket)
            samples[cell] = (p, cost * grid.cell_m)
        candidates = []
        frontier = set()
        recent = [xy[:2] for xy in self.travel_history[-28:] if math.dist(start, xy[:2]) >= 0.5]
        for p, distance in samples.values():
            rays = self._frontiers(p)
            preference = self._travel_preference(start, p, recent) if self.rolling else 0.0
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
                if self.rolling and p != start:
                    bearing = math.atan2(p[1] - start[1], p[0] - start[0])
                    steer = abs(math.remainder(bearing - heading, math.tau))
                    align = abs(math.remainder(yaw - bearing, math.tau))
                    score += preference - 0.65 * steer - 0.60 * align
                if self.goal is not None:
                    dx, dy = self.goal[0] - p[0], self.goal[1] - p[1]
                    score -= 3 * math.hypot(dx, dy) + abs(math.remainder(math.atan2(dy, dx) - yaw, math.tau))
                candidates.append((score, p, yaw))
        self.stats.update(
            frontier_cells=len(frontier),
            unvisited_views=len(candidates),
            deferred_approaches=len(self.deferred),
        )
        if candidates:
            self.stable = 0
            prefer_travel = (
                self.goal is None
                and not self.visual
                and grid.side_clearance_m is not None
                and not grid.turn_clear(start)
            )
            # The local controller can reject an approach even when the
            # coarser map still reports free space. Try distinct reachable
            # views and leave the original observations intact.
            ordered = sorted(candidates, reverse=True)
            if prefer_travel:
                # A blocked pivot should not end exploration in a narrow
                # corridor. Reach another view before asking for an in-place turn.
                ordered.sort(key=lambda candidate: candidate[1] == start)
            bend = None
            tried = set()
            for _, p, yaw in ordered:
                if continuation_goal is not None:
                    bearing = math.atan2(p[1] - start[1], p[0] - start[0])
                    if abs(math.remainder(bearing - heading, math.tau)) > math.radians(max_turn_deg):
                        continue
                    if math.dist(p, start) <= self.leg:
                        kind = survey_continuation(start, heading, continuation_goal, p, max_turn_deg)
                        if not kind or (kind == 'bend' and bend is not None):
                            continue
                if self._deferred(p, yaw) or not routes._clear(routes.cell(p)):
                    continue
                try:
                    leg = self._leg(start, p, yaw, routes)
                except NoGroundPath:
                    continue
                if continuation_goal is not None:
                    xy = tuple(leg[0])
                    bearing = math.atan2(xy[1] - start[1], xy[0] - start[0])
                    kind = survey_continuation(start, heading, continuation_goal, xy, max_turn_deg)
                    if not kind or xy in tried:
                        continue
                    tried.add(xy)
                    if not grid.swept_clear(start, xy, heading):
                        continue
                    # The motion layer has finer cells and more recent scans
                    # than the survey map. Reject a blocked candidate here and
                    # keep looking during the same planning cycle.
                    local = self.stream_grid
                    if local is not None and (
                        not local.segment_clear(start, xy)
                        or not local.swept_clear(start, xy, heading)
                        or bool(local.swept_cells(xy, xy, bearing) & local.occupied)
                    ):
                        continue
                    # Mapping records the actual moving view. Its next target
                    # follows the route tangent, with no required stop-and-look yaw.
                    leg = xy, bearing
                if self.rolling and math.dist(start, leg[0]) >= 0.35:
                    bearing = math.atan2(leg[0][1] - start[1], leg[0][0] - start[0])
                    # A head-on scan covers a nearby look direction. Only the
                    # actual pose is remembered, so missed frontiers stay eligible.
                    if abs(math.remainder(leg[1] - bearing, math.tau)) <= math.pi / 5:
                        leg = leg[0], bearing
                if not self._deferred(*leg):
                    if continuation_goal is not None and kind == 'bend':
                        if bend is None:
                            bend = leg
                        continue
                    return leg
            if continuation_goal is not None:
                return bend
            raise ValueError('Go2 暂无其他可安全到达的探索点')
        if continuation_goal is not None:
            return None
        if self.deferred:
            raise ValueError('Go2 仍有受阻的探索点')
        self.stable = self.stable + 1 if growth <= 2 else 0
        self.stats['stable_scans'] = self.stable
        return None
