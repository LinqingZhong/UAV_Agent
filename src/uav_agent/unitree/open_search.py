"""Go2 occupancy-based search with no horizontal fence around the start."""

import math
import time
from dataclasses import dataclass, field

from ..exploration import CandidateView
from ..mission import InstructionMission, Waypoint
from ..robot import SkillError
from .exploration import Go2ExplorationMap
from .visual_coverage import VisualCoverage

BODY_RADIUS_M = 0.48  # Same swept envelope as the Go2 observation turn.
OCCUPIED_RADIUS_M = 0.28  # Match the shared waypoint occupancy check.
MAX_LEG_M = 2.0
DISPATCH_MARGIN_M = 0.03  # Odometry jitter between planning and dispatch.
TREE_STANDOFF_M = 1.25  # Centre to tree; allow for voxel size and arrival tolerance.


def search_mission(instruction):
    # Go2 publishes occupied cells, not a FreeSpace voxel grid. Use the same
    # map for view selection. FAR and localPlanner resolve the route.
    return InstructionMission.parse(
        dict(
            instruction=instruction,
            timeout_s=150,
            exploration=dict(
                spacing_m=0.5,
                max_leg_m=MAX_LEG_M,
                max_actions=2 * VisualCoverage.look_limit - 1,
                clearance_m=OCCUPIED_RADIUS_M,
                require_observed_free=False,
            ),
        )
    )


def envelope(voxel):
    if not math.isfinite(voxel) or not 0 < voxel <= 0.30:
        raise SkillError('invalid Go2 map resolution')
    return BODY_RADIUS_M + voxel / math.sqrt(2)


def endpoint_clearance(scan, end):
    """Diagnostic only. An empty height slice provides no distance measurement."""
    radius = envelope(scan['voxel_m'])
    points = scan['occupied']
    if not points:
        return None
    return min(math.dist(p[:2], end[:2]) for p in points) - radius


@dataclass
class OpenSearchMap(Go2ExplorationMap):
    motion_ranking = False
    trail: list = field(default_factory=list)
    rejected: int = 0
    _heading: float = 0.0
    _diversify: bool = False
    _can_scan: bool = False
    missed_yaw: float | None = None

    last_map: dict | None = field(default=None, repr=False)
    coverage: VisualCoverage = field(default_factory=VisualCoverage)

    def _camera_footprint(self, origin, yaw, obstacles):
        return self.coverage.footprint(
            origin, yaw, obstacles, self.mission.spacing_m / 2, self.camera_horizontal_fov_deg
        )[0]

    def snapshot(self):
        return self.coverage.snapshot(self.seen, self.mission.spacing_m / 2, self.camera_horizontal_fov_deg)

    def observe_frame(self, frame, obs):
        if obs.epoch == frame.epoch:
            self.coverage.pending.append(
                (frame.to_local(obs.pose), math.degrees(obs.heading - frame.heading))
            )

    def update_coverage(self, frame, local_map):
        self.last_map = local_map
        coverage = self.coverage
        coverage.voxel = local_map.get('voxel_m', 0.15)
        obstacles = self._obstacles(frame, local_map)
        for pos, angle in coverage.pending:
            visible, hidden = coverage.footprint(
                pos, angle, obstacles, self.mission.spacing_m / 2, self.camera_horizontal_fov_deg
            )
            self.seen.update(visible)
            coverage.hidden.update(hidden)
        coverage.pending.clear()
        coverage.hidden.difference_update(self.seen)

    def mark_observed(self, position, heading_deg, frame=None, local_map=None):
        # The shared loop first marks the cell, then supplies its fresh map.
        super().mark_observed(position, heading_deg)
        if frame and local_map and local_map.get('status') == 'ready':
            self.coverage.pending.append((position, heading_deg))
            self.update_coverage(frame, local_map)
        cell = self.cell(position)
        if cell in self.trail:
            del self.trail[self.trail.index(cell) + 1 :]
        else:
            self.trail.append(cell)

    def reached(self, view):
        self.rejected = 0
        if view.orientation is None:
            self.coverage.moves += 1
            if self.trail:
                x, y = self.trail[-1]
                self.coverage.last_course = math.degrees(math.atan2(view.cell[1] - y, view.cell[0] - x))
        if view.transit and view.cell in self.trail:
            # A known view may skip mark_observed. Retire the branch anyway.
            index = self.trail.index(view.cell)
            if index + 1 < len(self.trail):
                self.defer_neighborhood(self.trail[index + 1], rejected=False)
                del self.trail[index + 1 :]

    def _preferred_views(self, current, near, position, obstacles):
        if not self._diversify or self.alternate_bearing_deg is not None:
            return super()._preferred_views(current, near, position, obstacles)
        cell = self.cell(current)
        limit = self.mission.max_leg_m - DISPATCH_MARGIN_M
        eligible = [g for g in near if math.dist(current, position(g)) <= limit]
        if self.rejected >= 2 and self.coverage.moves < self.coverage.move_limit:
            # Only revisit a previously observed, still eligible neighbor.
            for g in reversed(self.trail):
                if g in eligible and g != cell:
                    end = position(g)
                    yaw = math.degrees(math.atan2(end[1] - current[1], end[0] - current[0]))
                    wp = Waypoint(f'backtrack_{g[0]}_{g[1]}', end, yaw)
                    return [
                        CandidateView(wp, math.dist(current, end), None, g, transit=True)
                    ], 'go2_backtrack'
        cov = self.coverage
        step = self.mission.spacing_m / 2
        start = cov.moves == 0 and len(self.trail) <= 1
        weights = cov.sector_weights(self.seen, step)

        # Candidates for one endpoint are consecutive. Reuse only that
        # endpoint's visibility, never a map or score from a prior search.
        last_origin = visibility = None

        def benefit(end, yaw, intermediate=None):
            nonlocal last_origin, visibility
            if last_origin != tuple(end):
                last_origin = tuple(end)
                visibility = cov.visibility(end, obstacles, step)
            fov = self.camera_horizontal_fov_deg
            fresh = cov.sector_cells(visibility, yaw, fov, include_hidden=False)[0]
            if intermediate is not None:
                fresh.update(cov.sector_cells(visibility, intermediate, fov, include_hidden=False)[0])
            fresh.difference_update(self.seen)
            score = sum(weights.get(cell, 0.2) for cell in fresh)
            return len(fresh), (score + 1.5 * len(fresh & cov.hidden)) * step**2

        # A rejected endpoint never delivered its intended view. Offer one
        # short look from the actual pose, without retrying the rejected leg.
        missed, self.missed_yaw = self.missed_yaw, None
        can_look = self._can_scan and self.sector(cell) not in self.scanned_sectors
        if missed is not None and can_look:
            error = math.remainder(missed - self._heading, 360)
            delta = max(-cov.half_sector, min(cov.half_sector, error))
            yaw = math.remainder(self._heading + delta, 360)
            direction = round(yaw / 90) % 4
            if abs(delta) >= 25 and (cell, direction) not in self.failed_looks:
                gain, score = benefit(current, yaw)
                if score >= 1.0:
                    wp = Waypoint(f'go2_recover_{cell[0]}_{cell[1]}_{direction}', current, yaw)
                    return [
                        CandidateView(
                            wp, 0.0, None, cell, orientation=direction, new_visible_cells=gain, priority=score
                        )
                    ], 'go2_recover_view'

        # Compare travel and in-place scanning on the same coverage scale.
        options = []
        if not start and can_look:
            arcs = (-cov.half_sector, cov.half_sector)
            if self._flow:
                arcs += (-110.0, 110.0)
            for delta in arcs:
                yaw = math.remainder(self._heading + delta, 360)
                direction = round(yaw / 90) % 4
                if (cell, direction) in self.failed_looks:
                    continue
                mid = self._heading + delta / 2 if abs(delta) > cov.half_sector else None
                if mid is not None and (cell, round(mid / 90) % 4) in self.failed_looks:
                    continue
                gain, score = benefit(current, yaw, mid)
                if score >= 1.0:
                    prefix = 'go2_sweep' if mid is not None else 'go2_look'
                    if self._flow:
                        score = motion_priority(score, 0, delta, 0)
                    wp = Waypoint(f'{prefix}_{cell[0]}_{cell[1]}_{direction}', current, yaw)
                    options.append(
                        CandidateView(
                            wp, 0.0, None, cell, orientation=direction, new_visible_cells=gain, priority=score
                        )
                    )
        if options and (not self._flow or cov.moves >= cov.move_limit):
            return [max(options, key=lambda v: v.priority)], 'go2_gap_scan'
        if cov.moves >= cov.move_limit:
            cov.reason = 'translation_budget_reached'
            return [], 'go2_move_limit'

        choices = {}
        for g in eligible:
            if g in self.visited:
                continue
            end = position(g)
            travel = math.degrees(math.atan2(end[1] - current[1], end[0] - current[0]))
            turn = math.remainder(travel - self._heading, 360)
            if start and abs(turn) > cov.half_sector:
                continue
            distance = math.dist(current, end)
            if distance < 0.65:
                continue
            # Heading can differ from travel. Inspect the direction of arrival
            # first, then aim at the highest-value view within the forward arc.
            deltas = (0.0, -30.0, 30.0, -cov.half_sector, cov.half_sector)
            if self._flow and not start and self.sector(g) not in self.scanned_sectors:
                # A correction followed by a same-direction look can be one arc.
                deltas += (-110.0, 110.0)
            for delta in deltas:
                yaw = math.remainder(travel + delta, 360)
                if start and abs(math.remainder(yaw - self._heading, 360)) > cov.half_sector:
                    continue
                mid = travel + delta / 2 if abs(delta) > cov.half_sector else None
                if mid is not None and any(
                    (g, round(angle / 90) % 4) in self.failed_looks for angle in (mid, yaw)
                ):
                    continue
                gain, score = benefit(end, yaw, mid)
                if score < 1.0:
                    continue
                forward = (
                    cov.last_course is not None and abs(math.remainder(travel - cov.last_course, 360)) < 55
                )
                if self._flow:
                    score = motion_priority(score, distance, turn, delta, forward)
                else:
                    score -= 0.45 * abs(distance - 1.25) + 0.006 * abs(turn) + 0.005 * abs(delta)
                    if forward:
                        score -= 2.0
                key = round(turn / 60) % 6
                if key not in choices or score > choices[key].priority:
                    wp = Waypoint(f'view_{g[0]}_{g[1]}', end, yaw)
                    choices[key] = CandidateView(
                        wp, distance, None, g, new_visible_cells=gain, priority=score
                    )
        if self._flow and (choices or options):
            # Only break near ties within the fresh, clearance-checked shortlist.
            ranked = sorted([*choices.values(), *options], key=lambda v: -v.priority)
            shortlist = [v for v in ranked if v.priority >= ranked[0].priority - 0.15]
            return [
                min(shortlist, key=lambda v: handoff_cost(v, current, self._heading))
            ], 'go2_motion_priority'
        if choices:
            ranked = sorted(choices.values(), key=lambda v: -v.priority)
            # The VLM may break close ties, but cannot override coverage with a low-value leg.
            return [v for v in ranked if v.priority >= ranked[0].priority - 0.5], 'go2_coverage'
        cov.reason = 'no_useful_view'
        return [], 'go2_coverage_exhausted'

    def defer_neighborhood(self, cell, *, rejected=True, missed_yaw=None):
        # A rejected endpoint often shares an inflated contour with its eight
        # neighbors. Give another viewpoint a chance before sampling them again.
        if rejected:
            self.rejected += 1
            self.missed_yaw = missed_yaw
        until = time.monotonic() + 15.0
        x, y = cell
        for i in range(x - 1, x + 2):
            for j in range(y - 1, y + 2):
                key = i, j
                self.retry_after[key] = max(until, self.retry_after.get(key, 0.0))

    def candidates(self, frame, state, local_map, *args, **kwargs):
        self._flow = self.motion_ranking and state.get('search_sweep', False)
        cov = self.coverage
        if cov.looks >= cov.look_limit or (
            cov.moves >= cov.move_limit and self.alternate_bearing_deg is not None
        ):
            cov.reason = (
                'observation_budget_reached' if cov.looks >= cov.look_limit else 'translation_budget_reached'
            )
            return []
        self._heading = math.degrees(state['heading'] - frame.heading)
        self._diversify = bool(
            self.visited and self._allow_bearings(state) and kwargs.get('subject_bearing_deg') is None
        )
        self._can_scan = False
        if self._diversify and local_map.get('status') == 'ready':
            current = frame.to_local(state['position'])
            accept = self._position_filter(state, local_map, self._obstacles(frame, local_map), current[2])
            self._can_scan = accept(current)
        choices = super().candidates(frame, state, local_map, *args, **kwargs)
        if cov.moves >= cov.move_limit:
            choices = [v for v in choices if v.orientation is not None]
        # Leave 3 cm for localization jitter between selection and dispatch
        # when a comparable candidate exists. Keep the hard leg limit unchanged.
        shorter = [v for v in choices if v.distance_m <= self.mission.max_leg_m - DISPATCH_MARGIN_M]
        return shorter or choices


def handoff_cost(view, current, heading):
    """Prefer a single motion without a second stop to face the camera."""
    wp = view.waypoint
    if view.orientation is not None:
        return abs(math.remainder(wp.yaw_deg - heading, 360)) / 20
    course = math.degrees(math.atan2(wp.offset[1] - current[1], wp.offset[0] - current[0]))
    entry = abs(math.remainder(course - heading, 360))
    correction = abs(math.remainder(wp.yaw_deg - course, 360))
    return (entry + correction) / 20 + (1.5 if correction > 8 else 0)


def motion_priority(coverage, distance, turn, correction, forward=False):
    """Discount coverage for travel, braking and the extra stop to face a view."""
    # Approximate observed travel and turn rates for ranking, never for control.
    seconds = abs(turn) / 20 + distance / 0.32 + 1.0
    if abs(correction) > 8:
        seconds += 1.5 + abs(correction) / 20
    if distance:
        # Prefer a useful baseline to many short stop-and-go moves.
        seconds += 2.0 * max(0, 1.15 - distance)
        if forward:
            seconds -= 0.6
    return coverage / (1.0 + seconds / 8.0)


class FlowSearchMap(OpenSearchMap):
    motion_ranking = True


def track_bounds(path, events):
    extent = max((max(abs(p[0]), abs(p[1])) for p in path), default=0.0)
    for event in events:
        if event['event'] == 'waypoint_submitted':
            x, y = event['data']['position'][:2]
            extent = max(extent, abs(x), abs(y))
    r = max(2.0, math.ceil(2 * extent + 1) / 2)
    return [[-r, -r], [r, r]]


def return_segments(start, end, max_leg_m=MAX_LEG_M):
    """Split a reverse leg if physical arrival error lengthened the way back."""
    count = max(1, math.ceil(math.dist(start[:2], end[:2]) / max_leg_m))
    return [tuple(x + (y - x) * i / count for x, y in zip(start, end)) for i in range(1, count)] + [end]
