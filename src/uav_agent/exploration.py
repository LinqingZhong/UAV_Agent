from __future__ import annotations

import math
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from .free_space import FreeSpace
from .frontier import VIEW_RANGE_M, Cell, FrontierMap, RegisteredSlice, SurveyCoverage
from .mission import InstructionMission, MissionFrame, Waypoint, point3
from .robot import RobotUnavailable, SkillError, segment_distance
from .saved_search import SavedSearchPlane
from .survey_regions import SurveyRegions
from .visibility import CameraCoverage, SightLine


@dataclass(frozen=True)
class CandidateView:
    waypoint: Waypoint
    distance_m: float
    clearance_m: float | None
    cell: tuple[int, int]
    orientation: int | None = None
    transit: bool = False
    new_visible_cells: int = 0
    priority: float = 0.0
    frontier_unknown_cells: int | None = None
    frontier_distance_m: float | None = None
    map_candidate_count: int | None = None
    saved_map_distance_m: float | None = None
    saved_map_goal_m: tuple | None = None
    lidar_gain: float | None = None
    rescan_targets: frozenset[Cell] = frozenset()
    survey_region: Cell | None = None
    revealed_cells: int = 0
    side_review: bool = False

    def context(self) -> dict:
        result = {
            **self.waypoint.as_mission_goal(),
            'distance_m': round(self.distance_m, 2),
            'clearance_m': self.clearance_m,
            'transit': self.transit,
            'new_visible_cells': self.new_visible_cells,
            'priority': round(self.priority, 2),
        }
        if self.frontier_distance_m is not None:
            result.update(
                frontier_unknown_cells=self.frontier_unknown_cells,
                frontier_distance_m=round(self.frontier_distance_m, 2),
                map_candidate_count=self.map_candidate_count,
            )
        if self.saved_map_distance_m is not None:
            result['saved_map_distance_m'] = self.saved_map_distance_m
            result['saved_map_goal_m'] = self.saved_map_goal_m
        if self.lidar_gain is not None:
            result['lidar_gain'] = round(self.lidar_gain, 3)
        if self.rescan_targets:
            result['rescan_targets'] = sorted(self.rescan_targets)
        if self.survey_region is not None:
            result['survey_region'] = self.survey_region
        if self.revealed_cells:
            result['expected_occluded_cells'] = self.revealed_cells
        if self.side_review:
            result['side_review'] = True
        return result


@dataclass
class CorridorRecovery:
    """Bound retries at one search position, including the handoff from survey to verification."""

    RETRY_S = 3.0
    WINDOW_S = 9.0
    MAX_REJECTIONS = 5

    started: float = field(default_factory=time.monotonic)
    last_stamp: float | None = None
    rejected: CandidateView | None = None
    blocked_until: dict[Cell, float] = field(default_factory=dict)
    failures: int = 0
    scans: int = 0
    waiting: bool = False

    def reject(self, view: CandidateView, stamp: float | None) -> None:
        self.rejected = view
        self.blocked_until[view.cell] = time.monotonic() + self.RETRY_S
        self.failures += 1
        self.waiting = False
        if type(stamp) in (int, float) and math.isfinite(stamp):
            self.last_stamp = stamp if self.last_stamp is None else max(stamp, self.last_stamp)

    def updated(self, local: dict) -> bool:
        stamp = local.get('free_stamp_s')
        if (
            local.get('status') != 'ready'
            or local.get('free_status') != 'ready'
            or not local.get('free')
            or type(stamp) not in (float, int)
            or not math.isfinite(stamp)
            or (self.last_stamp is not None and stamp <= self.last_stamp)
        ):
            return False
        self.last_stamp = stamp
        self.scans += 1
        return True

    def remaining(self) -> float:
        if self.failures >= self.MAX_REJECTIONS:
            return 0.0
        return max(0.0, self.started + self.WINDOW_S - time.monotonic())


@dataclass
class ExplorationMap:
    """Generate new viewing poses inside the mission volume from measured pose and occupied voxels."""

    camera_range_m = 1.45
    mission: InstructionMission
    camera_horizontal_fov_deg: float = 72.0
    visited: set[tuple[int, int]] = field(default_factory=set)
    looked: set[tuple[tuple[int, int], int]] = field(default_factory=set)
    failed_looks: set[tuple[tuple[int, int], int]] = field(default_factory=set)
    turn_blocked_until: dict[Cell, float] = field(default_factory=dict)
    unreachable: set[tuple[int, int]] = field(default_factory=set)
    retry_after: dict[tuple[int, int], float] = field(default_factory=dict)
    seen: set[tuple[int, int]] = field(default_factory=set)
    scanned_sectors: set[tuple[int, int]] = field(default_factory=set)
    observed_neighbors: dict[tuple[int, int], tuple[tuple[int, int], ...]] = field(default_factory=dict)
    transit_since_view: set[tuple[Cell, Cell]] = field(default_factory=set)
    recovery: CorridorRecovery | None = None
    departure_gap: bool = False
    frontier: FrontierMap = field(default_factory=FrontierMap)
    capture_slice: FrontierMap | None = None
    survey: SurveyCoverage = field(default_factory=SurveyCoverage)
    regions: SurveyRegions = field(default_factory=SurveyRegions)
    frontier_groups: int = 0
    frontier_unknown_cells: int = 0
    attempted_frontier_legs: set[tuple[Cell, Cell]] = field(default_factory=set)
    failed_frontier_legs: dict[tuple[Cell, Cell], str] = field(default_factory=dict)
    camera: CameraCoverage | None = None

    @property
    def directions(self) -> int:
        # Keep map surveys and saved-map routing on their original compass grid.
        return max(8, 4 * math.ceil(90 / (0.8 * self.camera_horizontal_fov_deg))) if self.camera else 4

    def direction(self, heading_deg: float) -> int:
        return round(heading_deg * self.directions / 360) % self.directions

    def yaw(self, direction: int) -> float:
        return math.remainder(direction * 360 / self.directions, 360)

    def cell(self, position: tuple[float, float, float]) -> tuple[int, int]:
        return tuple(round(pos / self.mission.spacing_m) for pos in position[:2])

    def block_turns(self, cell: Cell) -> None:
        # The SDK checks the swept volume at the hold position for every yaw.
        # Keep the cell available for routing again after the local scan changes.
        until = time.monotonic() + 30.0
        self.turn_blocked_until[cell] = until
        self.retry_after[cell] = max(until, self.retry_after.get(cell, 0))

    def turns_blocked(self, cell: Cell) -> bool:
        return time.monotonic() < self.turn_blocked_until.get(cell, 0)

    @staticmethod
    def sector(cell: tuple[int, int]) -> tuple[int, int]:
        return cell[0] // 2, cell[1] // 2

    def mark_observed(
        self,
        position: tuple[float, float, float],
        heading_deg: float,
        frame: MissionFrame | None = None,
        local_map: dict | None = None,
    ) -> None:
        cell = self.cell(position)
        self.visited.add(cell)
        look = cell, self.direction(heading_deg)
        if look not in self.looked:
            self.transit_since_view.clear()
        self.looked.add(look)
        self.seen.add(tuple(round(value / (self.mission.spacing_m / 2)) for value in position[:2]))
        if frame and local_map and local_map.get('status') == 'ready':
            obstacles = self._obstacles(frame, local_map)
            self.seen.update(self._camera_footprint(position, heading_deg, obstacles))
            if self.camera:
                self.camera.observe(
                    position, heading_deg, self.camera_horizontal_fov_deg, obstacles, self.mission
                )

    def contains_view(self, offset: tuple[float, float, float]) -> bool:
        if not self.mission.contains(offset):
            return False
        if self.mission.map_limited:
            return True
        for value, low, high in zip(offset[:2], self.mission.lower[:2], self.mission.upper[:2]):
            margin = min(0.10, (high - low) / 4)
            if not low + margin <= value <= high - margin:
                return False
        return True

    def subject_view(
        self,
        frame: MissionFrame,
        state: dict,
        local_map: dict,
        bearing_deg: float,
        *,
        retreat: bool,
        waypoint_id: str,
        height_m: float,
        max_distance_m: float = 0.65,
        reframe_height_m: float | None = None,
        prefer_vertical: bool = False,
        diagnostics: dict | None = None,
    ) -> CandidateView | None:
        """Find a short approach to a visible subject at its reference observation height."""
        checks = []
        if diagnostics is not None:
            diagnostics.update(clearance_m=self.mission.clearance_m, candidates=checks)
        if local_map.get('status') != 'ready' or (
            state.get('odom_frame') and local_map.get('frame_id') != state['odom_frame']
        ):
            if diagnostics is not None:
                diagnostics['reason'] = 'map_unavailable_or_frame_mismatch'
            return None
        start = point3(state['position'], 'position')
        local = frame.to_local(start)
        occupied = [point3(value, 'occupied voxel') for value in local_map.get('occupied', [])]
        try:
            free_space = FreeSpace(local_map) if self.mission.require_observed_free else None
        except ValueError as exc:
            if diagnostics is not None:
                diagnostics['reason'] = str(exc)
            return None
        direction = bearing_deg + (180 if retreat else 0)
        horizontal = math.sqrt(max(0.0, self.mission.max_leg_m**2 - (height_m - local[2]) ** 2))
        if horizontal < 0.25:
            if diagnostics is not None:
                diagnostics['reason'] = 'height_change_exceeds_leg_budget'
            return None
        reach = min(max_distance_m, horizontal)
        shorter = min(0.38, reach)
        offsets = dict.fromkeys((reach, min(0.65, reach), shorter))
        candidates = [(distance, direction, height_m) for distance in offsets]
        candidates.extend((shorter, direction + turn, height_m) for turn in (-22, 22))
        if reframe_height_m is not None:
            # A fixed camera can move vertically or step back as it changes height.
            # Keep level retreats as fallbacks. Apply the same corridor checks to every option.
            vertical = (0.0, direction, reframe_height_m)
            combined = [(d, a, reframe_height_m) for d, a, _ in candidates]
            candidates = ([vertical] + combined if prefer_vertical else combined + [vertical]) + candidates
        for distance, angle, altitude in candidates:
            yaw = math.radians(angle)
            offset = local[0] + distance * math.cos(yaw), local[1] + distance * math.sin(yaw), altitude
            check = dict(offset_m=offset, distance_m=distance, angle_deg=angle)
            checks.append(check)
            if math.dist(local, offset) > self.mission.max_leg_m + 1e-6:
                check['reason'] = 'exceeds_leg_budget'
                continue
            if not self.contains_view(offset):
                check['reason'] = 'outside_view_bounds'
                continue
            end = frame.to_world(offset)
            issue = (
                free_space.corridor_issue(start, end, clearance_m=self.mission.clearance_m)
                if free_space
                else None
            )
            if issue:
                check['reason'] = issue
                continue
            clearance = min((segment_distance(voxel, start, end) for voxel in occupied), default=None)
            check['nearest_occupied_m'] = clearance
            if clearance is None or clearance >= self.mission.clearance_m:
                check['reason'] = 'accepted'
                return CandidateView(
                    Waypoint(waypoint_id, offset, bearing_deg),
                    math.dist(local, offset),
                    clearance,
                    self.cell(offset),
                )
            check['reason'] = 'occupied_clearance'
        return None

    @staticmethod
    def _obstacles(frame: MissionFrame, local_map: dict) -> np.ndarray:
        return np.array(
            [frame.to_local(point3(value, 'occupied voxel')) for value in local_map.get('occupied', [])],
            dtype=float,
        ).reshape(-1, 3)

    def _camera_footprint(
        self, origin: tuple[float, float, float], yaw: float, obstacles: np.ndarray
    ) -> set[tuple[int, int]]:
        step = self.mission.spacing_m / 2
        cell = tuple(round(value / step) for value in origin[:2])
        steps = math.ceil(self.camera_range_m / step)
        nearby = obstacles[np.abs(obstacles[:, 2] - origin[2]) < 0.28, :2] - np.array(origin[:2])
        seen = set()
        for x in range(cell[0] - steps, cell[0] + steps + 1):
            for y in range(cell[1] - steps, cell[1] + steps + 1):
                point = x * step, y * step, origin[2]
                if not self.mission.contains(point):
                    continue
                ray = np.array(point[:2]) - origin[:2]
                length = math.hypot(*ray)
                angle = math.degrees(math.atan2(ray[1], ray[0]))
                if (
                    not 0.25 <= length <= self.camera_range_m
                    or abs(math.remainder(angle - yaw, 360)) > self.camera_horizontal_fov_deg / 2
                ):
                    continue
                progress = np.sum(nearby * ray, axis=1) / (length * length)
                gap = np.linalg.norm(nearby - progress[:, None] * ray, axis=1)
                if not np.any((progress >= 0.0) & (progress <= 1.0) & (gap < 0.18)):
                    seen.add((x, y))
        return seen

    def unknown_cells(self, frame: MissionFrame, height: float) -> int:
        low, high = self.mission.lower, self.mission.upper
        corners = [
            self.frontier.cell(frame.to_world((x, y, height)))
            for x in (low[0], high[0])
            for y in (low[1], high[1])
        ]
        world_z = frame.to_world((0, 0, height))[2]
        xs, ys = zip(*corners)
        unknown = 0
        for x in range(min(xs), max(xs) + 1):
            for y in range(min(ys), max(ys) + 1):
                cell = x, y
                if cell not in self.frontier.free and cell not in self.frontier.occupied:
                    unknown += self.mission.contains(frame.to_local((*self.frontier.center(cell), world_z)))
        return unknown

    def _frontier_backtrack(
        self, current: Cell, near: list[Cell], distance: Callable[[Cell], float]
    ) -> Cell | None:
        """Find a first hop toward an unvisited view through previously observed corridors."""
        pending = deque((grid, grid) for grid in near)
        seen = {current, *near}
        while pending:
            grid, first_hop = pending.popleft()
            if grid not in self.visited and math.isfinite(distance(grid)):
                return first_hop
            for neighbor in self.observed_neighbors.get(grid, ()):
                if neighbor in seen or (grid, neighbor) in self.attempted_frontier_legs:
                    continue
                seen.add(neighbor)
                pending.append((neighbor, first_hop))
        return None

    def _guide_survey(self, current: tuple, views: list[CandidateView]) -> list[CandidateView]:
        """Bias useful, already verified views toward successive parts of the room."""
        guides = self.mission.survey_guide_m
        while self.survey.guide_index < len(guides):
            goal = guides[self.survey.guide_index]
            distance = math.dist(current[:2], goal)
            progress = [distance - math.dist(view.waypoint.offset[:2], goal) for view in views]
            # A guide is a direction preference only. Never force a transit to a
            # particular point or insist on reaching a corner behind an obstacle.
            if distance > 0.85 and max(progress) > 0.10:
                scale = max(view.priority for view in views) / self.mission.max_leg_m
                return [
                    replace(view, priority=view.priority + scale * max(0, advance))
                    for view, advance in zip(views, progress)
                ]
            self.survey.guide_index += 1
        return views

    def _rank_survey_regions(
        self,
        frame: MissionFrame,
        start: tuple[float, float],
        views: list[CandidateView],
        targets: dict[Cell, frozenset[Cell]],
        regions: SurveyRegions,
    ) -> list[CandidateView]:
        """Apply a direction preference only to useful views that passed live checks."""
        if not views or regions.goal is None:
            return views
        scale = max(view.priority for view in views)
        ranked = []
        for view in views:
            end = frame.to_world(view.waypoint.offset)[:2]
            bonus = regions.bonus(start, end, targets[view.cell], self.mission.max_leg_m)
            ranked.append(
                replace(view, survey_region=regions.order[0], priority=view.priority + scale * bonus)
            )
        return ranked

    def _rescan_view(
        self,
        frame: MissionFrame,
        current: tuple,
        world_z: float,
        live: FreeSpace,
        departure: tuple | None,
        alternatives: dict[Cell, set[Cell]],
    ) -> CandidateView | None:
        """Try finer, off-grid viewpoints when the normal waypoint grid is exhausted."""
        start, cell = frame.to_world(current), self.cell(current)
        layer = math.floor(world_z / live.voxel + 1e-9)
        now = time.monotonic()
        options = []
        for x, y, z in live.cells:
            origin = x, y
            if z != layer or origin not in self.frontier.free:
                continue
            end = (*self.frontier.center(origin), world_z)
            distance = math.dist(start, end)
            if not 0.35 <= distance <= self.mission.max_leg_m:
                continue
            endpoint = frame.to_local(end)
            grid = self.cell(endpoint)
            if (
                grid in self.unreachable
                or self.retry_after.get(grid, 0) > now
                or (cell, grid) in self.attempted_frontier_legs
                or not self.mission.contains(endpoint)
            ):
                continue
            targets = frozenset(alternatives.get(origin, ()))
            if targets:
                gain = self.survey.gain(self.frontier, end, targets)
                options.append((-gain / (1 + distance), origin, end, targets))
        for score, origin, end, targets in sorted(options):
            if live.corridor_issue(
                start, end, clearance_m=self.mission.clearance_m, departure_cell=departure
            ):
                continue
            endpoint = frame.to_local(end)
            nearest = min(targets, key=lambda t: (math.dist(t, origin), t))
            dx, dy = nearest[0] - origin[0], nearest[1] - origin[1]
            yaw = frame.local_yaw_deg(math.atan2(dy, dx))
            return CandidateView(
                Waypoint(f'rescan_{origin[0]}_{origin[1]}', endpoint, yaw),
                math.dist(start, end),
                None,
                self.cell(endpoint),
                new_visible_cells=len(targets),
                priority=-score,
                frontier_unknown_cells=len(targets),
                frontier_distance_m=math.hypot(dx, dy) * live.voxel,
                map_candidate_count=len(options),
                lidar_gain=self.survey.gain(self.frontier, end, targets),
                rescan_targets=targets,
            )
        return None

    def _frontier_group_summary(
        self,
        groups: list[dict[Cell, tuple[Cell, ...]]],
        frame: MissionFrame,
        current: tuple[float, float, float],
        world_z: float,
    ) -> list[dict]:
        summaries = []
        for group_id, group in enumerate(groups, start=1):
            boundary = [frame.to_local((*self.frontier.center(edge), world_z))[:2] for edge in group]
            xs, ys = zip(*boundary)
            closest = min(boundary, key=lambda point: math.dist(point, current[:2]))
            summaries.append(
                dict(
                    id=group_id,
                    nearest_boundary_xy_m=[round(value, 3) for value in closest],
                    min_xy_m=[round(min(xs), 3), round(min(ys), 3)],
                    max_xy_m=[round(max(xs), 3), round(max(ys), 3)],
                    boundary_cells=len(group),
                    unknown_cells=len({cell for neighbors in group.values() for cell in neighbors}),
                )
            )
        return summaries

    def _short_search_leg(self, frame, current, height, live, obstacles, guidance) -> CandidateView | None:
        """When normal replanning has no view, try a shorter, independently verified leg."""
        rejected = self.recovery.rejected
        if rejected is None or live is None:
            return None
        target = rejected.waypoint.offset
        bearing = math.atan2(target[1] - current[1], target[0] - current[0])
        reach = math.dist(current[:2], target[:2])
        # Stay on the planned route when using a survey. The saved-map planner
        # has already considered alternative first hops on the connected component.
        turns = (0,) if guidance else (0, 30, -30, 60, -60, 90, -90)
        origin = self.cell(current)
        now = time.monotonic()
        best = None
        for fraction in (0.65, 0.5, 0.35):
            distance = reach * fraction
            if distance < 0.25:
                continue
            for turn in turns:
                angle = bearing + math.radians(turn)
                point = (
                    current[0] + distance * math.cos(angle),
                    current[1] + distance * math.sin(angle),
                    height,
                )
                grid = self.cell(point)
                length = math.dist(current, point)
                if (
                    grid == origin
                    or grid in self.visited
                    or grid in self.unreachable
                    or self.recovery.blocked_until.get(grid, 0) > now
                    or self.retry_after.get(grid, 0) > now
                    or not self.contains_view(point)
                    or length > self.mission.max_leg_m
                    or (guidance and not guidance.contains_leg(current, point))
                    or not live.supports_leg(
                        frame.to_world(current), frame.to_world(point), clearance_m=self.mission.clearance_m
                    )
                ):
                    continue
                yaw = math.remainder(rejected.waypoint.yaw_deg + turn, 360)
                gain = len(self._camera_footprint(point, yaw, obstacles) - self.seen)
                score = (gain, -abs(turn), length)
                if best is not None and score <= best[0]:
                    continue
                clearance = float(np.linalg.norm(obstacles - point, axis=1).min()) if len(obstacles) else None
                remaining = None
                if guidance:
                    remaining = round((rejected.saved_map_distance_m or 0) + math.dist(point, target), 2)
                view = CandidateView(
                    Waypoint(f'rescan_{grid[0]}_{grid[1]}', point, yaw),
                    length,
                    clearance,
                    grid,
                    new_visible_cells=gain,
                    saved_map_goal_m=rejected.saved_map_goal_m,
                    saved_map_distance_m=remaining,
                    transit=bool(guidance),
                )
                best = (score, view)
        return best[1] if best else None

    def _side_view(self, ray: SightLine, current, near, position, clear, obstacles) -> CandidateView | None:
        """Aim across the original sight line from a live, corridor-checked neighbour."""
        # Without stereo or parallax this is only a nominal aiming distance.
        # A hypothesis is never an approach waypoint or a free-space observation.
        target = ray.point(ray.depth or CameraCoverage.range_m)
        # A second attempt must change the sight line from the latest pose too.
        previous = math.atan2(target[1] - current[1], target[0] - current[0])
        dx, dy = math.cos(previous), math.sin(previous)
        layer = obstacles[np.abs(obstacles[:, 2] - current[2]) < 0.28, :2]
        best = None
        for grid in near:
            endpoint = position(grid)
            vx, vy = endpoint[0] - current[0], endpoint[1] - current[1]
            lateral = abs(vx * dy - vy * dx)
            if lateral < 0.4 or lateral < abs(vx * dx + vy * dy):
                continue
            delta = target[0] - endpoint[0], target[1] - endpoint[1]
            distance = math.hypot(*delta)
            if distance < max(0.6, self.mission.clearance_m):
                continue
            yaw = math.degrees(math.atan2(delta[1], delta[0]))
            change = min(abs(math.remainder(yaw - math.degrees(a), 360)) for a in (ray.yaw, previous))
            look = grid, self.direction(yaw)
            if change < 12 or look in self.looked or look in self.failed_looks:
                continue
            blocker = CameraCoverage._blocker(delta, distance, layer - endpoint[:2])
            if blocker < distance - 0.25:
                continue
            leg = math.dist(current, endpoint)
            gain = len(self._camera_footprint(endpoint, yaw, obstacles) - self.seen)
            score = min(change, 55) / (1 + 0.3 * leg) + min(gain, 10) * 0.25
            if best is None or score > best.priority:
                waypoint = Waypoint(f'side_review_{grid[0]}_{grid[1]}_{look[1]}', endpoint, yaw)
                best = CandidateView(
                    waypoint,
                    leg,
                    clear(grid)[1],
                    grid,
                    new_visible_cells=gain,
                    priority=score,
                    side_review=True,
                )
        return best

    def candidates(
        self,
        frame: MissionFrame,
        state: dict,
        local_map: dict,
        search_height: float | None = None,
        *,
        trace: dict | None = None,
        subject_bearing_deg: float | None = None,
        review_ray: SightLine | None = None,
        retreat_from_subject: bool = False,
        map_guidance: SavedSearchPlane | None = None,
        continuous: bool = False,
        predicted: bool = False,
        blocked_details: dict | None = None,
        endpoint_margin_m: float = 0.0,
    ) -> list[CandidateView]:
        if local_map.get('status') != 'ready':
            raise RobotUnavailable(
                'a fresh occupancy map is required for autonomous exploration',
                reason='exploration_map_unavailable',
            )
        if state.get('odom_frame') and local_map.get('frame_id') != state['odom_frame']:
            raise RobotUnavailable(
                'the occupancy map and odometry frames differ', reason='exploration_map_unavailable'
            )
        try:
            free_space = FreeSpace(local_map) if self.mission.require_observed_free else None
        except ValueError as exc:
            raise RobotUnavailable(str(exc), reason='exploration_map_unavailable') from exc
        current = frame.to_local(point3(state['position'], 'position'))
        global_survey = continuous and self.mission.map_limited
        departure = None
        if continuous and self.mission.map_limited and free_space:
            departure = self.frontier.confirmed_departure(local_map, state, state['position'])
        now = time.monotonic()
        recovery = None if continuous else self.recovery
        self.departure_gap = False
        if not self.mission.contains(current):
            raise SkillError('robot position is outside the instruction volume')
        step = self.mission.spacing_m
        cell = self.cell(current)
        height = round(current[2] if search_height is None else search_height, 3)
        obstacles = self._obstacles(frame, local_map)
        min_leg_m = 0.25
        search_radius = math.ceil(self.mission.max_leg_m / step) + 1
        grid_trace = [] if trace is not None else None
        checks = {} if blocked_details is not None else None
        score_trace = {}
        contains_endpoint = self.mission.contains if continuous else self.contains_view
        visual = self.camera is not None and not continuous and map_guidance is None
        headings = tuple(self.yaw(i) for i in range(self.directions))

        def position(grid: tuple[int, int]) -> tuple[float, float, float]:
            point = round(grid[0] * step, 4), round(grid[1] * step, 4), height
            if visual and not self.mission.map_limited:
                # Fit the last row into narrow side strips without aliasing another cell.
                xy = []
                for value, low, high in zip(point[:2], self.mission.lower[:2], self.mission.upper[:2]):
                    margin = min(0.10, (high - low) / 4)
                    xy.append(min(high - margin, max(low + margin, value)))
                adjusted = (*xy, height)
                if self.cell(adjusted) == grid:
                    return adjusted
            if endpoint_margin_m and self.mission.lower is not None and self.mission.contains(point):
                xy = []
                for value, low, high in zip(point[:2], self.mission.lower[:2], self.mission.upper[:2]):
                    margin = min(endpoint_margin_m, (high - low) / 4, 0.45 * step)
                    xy.append(min(high - margin, max(low + margin, value)))
                return (*xy, height)
            return point

        @lru_cache(maxsize=None)
        def clear(grid: tuple[int, int]) -> tuple[bool, float | None]:
            endpoint = position(grid)
            if grid in self.unreachable or not contains_endpoint(endpoint):
                return False, None
            if not len(obstacles):
                return True, None
            clearance = float(np.linalg.norm(obstacles - endpoint, axis=1).min())
            return clearance >= self.mission.clearance_m, round(clearance, 2)

        def neighbors(origin: tuple[float, float, float], diagnostics: list | None = None):
            start = self.cell(origin)
            world_origin = frame.to_world(origin)
            for x in range(start[0] - search_radius, start[0] + search_radius + 1):
                for y in range(start[1] - search_radius, start[1] + search_radius + 1):
                    grid = x, y
                    endpoint = position(grid)
                    distance = math.dist(endpoint, origin)
                    detail = None
                    if grid == start:
                        reason = 'current'
                    elif not contains_endpoint(endpoint):
                        reason = 'bounds'
                    elif not min_leg_m <= distance <= self.mission.max_leg_m:
                        reason = 'range'
                    elif grid in self.unreachable:
                        reason = 'unreachable'
                    elif self.retry_after.get(grid, 0) > now or (
                        recovery and recovery.blocked_until.get(grid, 0) > now
                    ):
                        reason = 'awaiting_rescan'
                    elif not clear(grid)[0]:
                        reason = 'occupied'
                    else:
                        reason = 'visited' if grid in self.visited else 'eligible'
                        if free_space:
                            detail = free_space.corridor_issue(
                                world_origin,
                                frame.to_world(endpoint),
                                clearance_m=self.mission.clearance_m,
                                departure_cell=departure if origin == current else None,
                            )
                            if detail is not None:
                                reason = 'unconfirmed'
                                if (
                                    not continuous
                                    and origin == current
                                    and grid not in self.visited
                                    and (
                                        map_guidance is None
                                        or (
                                            grid in map_guidance.grids
                                            and map_guidance.to_cell(endpoint) in map_guidance.traversable
                                        )
                                    )
                                    and detail.startswith('incomplete LiDAR free-space coverage')
                                ):
                                    self.departure_gap = True
                    if diagnostics is not None:
                        diagnostics.append([*endpoint[:2], reason])
                    if checks is not None and origin == current:
                        check = dict(
                            cell=grid, offset_m=endpoint, distance_m=round(distance, 3), reason=reason
                        )
                        if detail:
                            check['detail'] = detail
                        if reason == 'occupied':
                            check['endpoint_clearance_m'] = clear(grid)[1]
                        checks[grid] = check
                    if reason in ('visited', 'eligible'):
                        yield grid

        heading = math.degrees(state['heading'] - frame.heading)

        def view(grid: tuple[int, int], *, transit: bool = False) -> CandidateView:
            endpoint = position(grid)
            direction = (
                round(math.atan2(endpoint[1] - current[1], endpoint[0] - current[0]) / (math.pi / 2)) % 4
            )
            yaw = math.remainder(direction * 90, 360)
            gain = 0
            if not transit:
                gains = {
                    option: len(self._camera_footprint(endpoint, option, obstacles) - self.seen)
                    for option in headings
                }
                yaw = max(gains, key=lambda option: (gains[option], -abs(math.remainder(option - yaw, 360))))
                gain = gains[yaw]
            distance = math.dist(endpoint, current)
            approach = 0.0
            if subject_bearing_deg is not None and not transit:
                travel = math.degrees(math.atan2(endpoint[1] - current[1], endpoint[0] - current[0]))
                travel_bearing = subject_bearing_deg + (180 if retreat_from_subject else 0)
                angle = abs(math.remainder(travel - travel_bearing, 360))
                if angle <= 55:
                    yaw = subject_bearing_deg
                    approach = 4.0 * math.cos(math.radians(angle))
            spread = min((math.dist(grid, checked) for checked in self.visited), default=1.0)
            outward = math.hypot(*endpoint[:2])
            turn = abs(math.remainder(yaw - heading, 360))
            priority = (
                0.32 * gain
                + 1.4 * min(spread, 2.1)
                + 0.4 * outward
                - 0.38 * distance
                - 0.002 * turn
                + approach
            )
            prefix = 'transit' if transit else 'view'
            id_ = f'{prefix}_{grid[0]}_{grid[1]}'
            if trace is not None:
                score_trace[id_] = {
                    'gain': round(0.32 * gain, 2),
                    'separation': round(1.4 * min(spread, 2.1), 2),
                    'outward': round(0.4 * outward, 2),
                    'distance': round(-0.38 * distance, 2),
                    'turn': round(-0.002 * turn, 2),
                    'subject_alignment': round(approach, 2),
                }
            return CandidateView(
                Waypoint(id_, endpoint, yaw),
                distance,
                clear(grid)[1],
                grid,
                transit=transit,
                new_visible_cells=gain,
                priority=priority,
            )

        near = list(neighbors(current, grid_trace))
        if free_space:
            self.observed_neighbors[cell] = tuple(near)
        if not continuous and subject_bearing_deg is None:
            near = [grid for grid in near if (cell, grid) not in self.transit_since_view]
        ranked = None

        def finish(views: list[CandidateView], branch: str) -> list[CandidateView]:
            if not views and recovery and subject_bearing_deg is None:
                short = self._short_search_leg(frame, current, height, free_space, obstacles, map_guidance)
                if short:
                    views, branch = [short], 'short_search_leg'
            if trace is not None:
                coverage_step = step / 2
                shortlist = []
                for view in views:
                    footprint = (
                        set()
                        if global_survey
                        else self._camera_footprint(view.waypoint.offset, view.waypoint.yaw_deg, obstacles)
                    )
                    shortlist.append(
                        {
                            **view.context(),
                            'score_terms': score_trace.get(view.waypoint.id),
                            'new_area': [
                                [round(x * coverage_step, 4), round(y * coverage_step, 4)]
                                for x, y in sorted(footprint - self.seen)
                            ],
                        }
                    )
                slice_points = obstacles[np.abs(obstacles[:, 2] - height) < 0.32, :2]
                trace.update(
                    pose=current,
                    heading_deg=heading,
                    search_height_m=height,
                    spacing_m=step,
                    max_leg_m=self.mission.max_leg_m,
                    grid=grid_trace,
                    occupied_xy=np.unique(np.round(slice_points, 2), axis=0).tolist(),
                    viewed_xy=[
                        [round(x * coverage_step, 4), round(y * coverage_step, 4)]
                        for x, y in sorted(self.seen)
                    ],
                    visited_xy=[list(position(grid)[:2]) for grid in sorted(self.visited)],
                    viewed_headings=[
                        [*position(grid)[:2], self.yaw(direction)] for grid, direction in sorted(self.looked)
                    ],
                    ranked=ranked,
                    shortlist=shortlist,
                    branch=branch,
                )
                if visual:
                    trace['pending_occluded_cells'] = len(self.camera.pending)
            return views

        if map_guidance is not None and subject_bearing_deg is None and not continuous:
            leg = map_guidance.plan(self, current, heading, position, near, obstacles)
            if leg is None:
                return finish([], 'saved_map_no_view')
            x, y = leg.grid
            turn = leg.grid == cell
            endpoint = current if turn else position(leg.grid)
            candidate = CandidateView(
                Waypoint(f'saved_{x}_{y}_{round(leg.yaw)}', endpoint, leg.yaw),
                math.dist(current, endpoint),
                None if turn else clear(leg.grid)[1],
                leg.grid,
                orientation=round(leg.yaw / 90) % 4 if turn else None,
                new_visible_cells=leg.gain,
                transit=leg.grid != leg.destination,
                saved_map_distance_m=leg.remaining_m,
                saved_map_goal_m=position(leg.destination),
            )
            return finish([candidate], 'saved_map_coverage')

        exploring_frontiers = self.mission.exploration_strategy == 'frontier' and subject_bearing_deg is None
        if self.mission.exploration_strategy == 'frontier' and free_space is not None:
            world_z = frame.to_world((0, 0, height))[2]

            def in_bounds(edge):
                return self.mission.contains(frame.to_local((*self.frontier.center(edge), world_z)))

            evidence_changed = self.frontier.integrate(
                free_space,
                world_z,
                (local_map['frame_id'], frame.epoch, local_map.get('epoch')),
                in_bounds=in_bounds if continuous else None,
            )
            if exploring_frontiers:
                # Registered scans also cover time between decisions. Their longer
                # rays never enter live corridor, departure or recent-reverse checks.
                coverage = self.frontier
                if (global_survey or not continuous) and self.capture_slice is not None:
                    occupied = self.frontier.occupied | self.capture_slice.occupied
                    coverage = FrontierMap(
                        voxel=self.frontier.voxel,
                        free=(self.frontier.free | self.capture_slice.free) - occupied,
                        occupied=occupied,
                    )
                groups = coverage.boundaries(in_bounds)
                auto_regions = global_survey and not self.mission.survey_guide_m
                walls = set() if auto_regions and self.regions.axis is None else None
                if global_survey:
                    groups = self.survey.connected_groups(
                        coverage, groups, state['position'], predicted=predicted, walls=walls
                    )
                raw_groups = groups
                if continuous:
                    self.frontier_groups = len(groups)
                    if self.mission.map_limited:
                        previous_edges = self.survey.edges
                        groups = self.survey.pending(
                            coverage,
                            groups,
                            state['position'],
                            cell,
                            free_space,
                            math.floor(world_z / self.frontier.voxel + 1e-9),
                            predicted=predicted,
                            stamp=local_map.get('free_stamp_s'),
                        )
                        self.frontier_unknown_cells = len(self.survey.edges)
                        # Permit reuse through a corridor when the frontier moves,
                        # including changes first integrated by in-flight lookahead.
                        evidence_changed = previous_edges != self.survey.edges
                    if evidence_changed:
                        self.attempted_frontier_legs.clear()
                        self.failed_frontier_legs.clear()
                    if checks is not None:
                        for grid in near:
                            leg = cell, grid
                            if leg in self.failed_frontier_legs:
                                checks[grid].update(
                                    reason='previous_leg_failed', detail=self.failed_frontier_legs[leg]
                                )
                            elif leg in self.attempted_frontier_legs:
                                checks[grid]['reason'] = 'already_attempted'
                    near = [grid for grid in near if (cell, grid) not in self.attempted_frontier_legs]
                frame_heading = math.degrees(frame.heading)
                frontier_views = []
                visible_targets = {}
                checked = self.visited | self.survey.passed if global_survey else self.visited
                unvisited = [grid for grid in near if grid not in checked]
                if visual and not recovery and review_ray is not None:
                    review = self._side_view(review_ray, current, near, position, clear, obstacles)
                    if review is not None:
                        return finish([review], 'side_review')
                if visual and not recovery and self.camera.pending:
                    # Only a checked turn or one of the live corridor-approved neighbours.
                    # The target of the sight line itself need not be flyable.
                    reveals = []
                    for grid in [cell, *unvisited]:
                        turn = grid == cell
                        if turn and self.turns_blocked(cell):
                            continue
                        endpoint = current if turn else position(grid)
                        aim = self.camera.aim(endpoint, heading, self.camera_horizontal_fov_deg, obstacles)
                        if not aim:
                            continue
                        yaw, count = aim
                        direction = self.direction(yaw)
                        change = abs(math.remainder(yaw - heading, 360))
                        if (grid, direction) in self.failed_looks or (grid, direction) in self.looked:
                            continue
                        if turn and change < 20:
                            continue
                        distance = math.dist(current, endpoint)
                        gain = len(self._camera_footprint(endpoint, yaw, obstacles) - self.seen)
                        priority = count / (1 + 0.3 * distance + 0.002 * change)
                        waypoint = Waypoint(f'reveal_{grid[0]}_{grid[1]}_{direction}', endpoint, yaw)
                        candidate = CandidateView(
                            waypoint,
                            distance,
                            None if turn else clear(grid)[1],
                            grid,
                            orientation=direction if turn else None,
                            new_visible_cells=gain,
                            priority=priority,
                            revealed_cells=count,
                        )
                        if turn:
                            return finish([candidate], 'occlusion_turn')
                        reveals.append(candidate)
                    if reveals:
                        reveals.sort(key=lambda item: -item.priority)
                        ranked = [item.context() for item in reveals] if trace is not None else None
                        return finish(
                            [v for v in reveals[:3] if v.priority >= 0.8 * reveals[0].priority],
                            'occlusion_view',
                        )
                for grid in unvisited:
                    endpoint = position(grid)
                    distance = math.dist(endpoint, current)
                    rejected_groups = {} if checks is not None else None
                    options = coverage.observations(
                        frame.to_world(endpoint),
                        heading + frame_heading,
                        self.camera_horizontal_fov_deg,
                        groups,
                        rejected_groups=rejected_groups,
                        lidar_sweep=global_survey,
                        range_m=self.survey.range_m if global_survey else VIEW_RANGE_M,
                    )
                    if not options:
                        if checks is not None:
                            checks[grid].update(
                                reason='frontier_probes_exhausted'
                                if raw_groups and not groups
                                else 'no_frontier_view',
                                rejected_frontier_groups=rejected_groups,
                            )
                        continue

                    if global_survey:
                        # The LiDAR slice already knows the free space inside a camera
                        # footprint. Count unresolved targets across the LiDAR sweep.
                        separation = min((math.dist(grid, old) * step for old in checked), default=1.5)
                        novelty = min(1.0, separation / min(1.3, self.mission.max_leg_m))
                        for observation in options:
                            if auto_regions:
                                visible_targets[grid] = observation.targets
                            yaw = math.remainder(observation.yaw_deg - frame_heading, 360)
                            turn = abs(math.remainder(yaw - heading, 360))
                            gain = self.survey.gain(
                                self.frontier, frame.to_world(endpoint), observation.targets
                            )
                            cost = 1 + 0.25 * distance + 0.002 * turn
                            frontier_views.append(
                                CandidateView(
                                    Waypoint(f'frontier_{grid[0]}_{grid[1]}', endpoint, yaw),
                                    distance,
                                    clear(grid)[1],
                                    grid,
                                    new_visible_cells=observation.unknown_cells,
                                    priority=round(gain * (0.35 + 0.65 * novelty) / cost, 8),
                                    frontier_unknown_cells=observation.unknown_cells,
                                    frontier_distance_m=observation.distance_m,
                                    map_candidate_count=len(unvisited),
                                    lidar_gain=gain,
                                )
                            )
                        continue

                    @lru_cache(maxsize=None)
                    def camera_gain(angle: float) -> int:
                        fine = step / 2
                        footprint = self._camera_footprint(endpoint, angle, obstacles) - self.seen
                        return sum(
                            self.frontier.cell(frame.to_world((x * fine, y * fine, height))) in coverage.free
                            for x, y in footprint
                        )

                    for observation in options:
                        boundary_yaw = math.remainder(observation.yaw_deg - frame_heading, 360)

                        def look_value(angle: float) -> float:
                            alignment = abs(math.remainder(angle - boundary_yaw, 360))
                            new_boundary = (
                                0.25 * observation.unknown_cells
                                if alignment <= self.camera_horizontal_fov_deg / 2
                                else 0
                            )
                            return (
                                camera_gain(angle)
                                + new_boundary
                                - 0.008 * abs(math.remainder(angle - heading, 360))
                            )

                        yaw = max((boundary_yaw, heading, *headings), key=look_value)
                        gain = camera_gain(yaw)
                        turn = abs(math.remainder(yaw - heading, 360))
                        cost = 1 + 0.30 * distance + 0.65 * observation.distance_m + 0.006 * turn
                        frontier_views.append(
                            CandidateView(
                                Waypoint(f'frontier_{grid[0]}_{grid[1]}', endpoint, yaw),
                                distance,
                                clear(grid)[1],
                                grid,
                                new_visible_cells=gain,
                                priority=(gain + 0.65 * observation.unknown_cells) / cost,
                                frontier_unknown_cells=observation.unknown_cells,
                                frontier_distance_m=observation.distance_m,
                                map_candidate_count=len(unvisited),
                            )
                        )
                finishing = False
                if global_survey and frontier_views and self.mission.survey_guide_m:
                    frontier_views = self._guide_survey(current, frontier_views)
                elif global_survey and self.survey.connected_free_cells:
                    targets = {t for group in groups for cells in group.values() for t in cells}
                    if auto_regions:
                        start = tuple(state['position'][:2])
                        regions = self.regions.plan(
                            coverage,
                            walls or set(),
                            targets,
                            set().union(*visible_targets.values()),
                            start,
                            frame.position[:2],
                            frame.heading,
                            self.survey.range_m,
                        )
                        if not predicted:
                            self.regions = regions
                        if trace is not None:
                            trace['survey_regions'] = dict(
                                axis_rad=regions.axis, pitch_m=regions.pitch, order=regions.order
                            )
                        frontier_views = self._rank_survey_regions(
                            frame, start, frontier_views, visible_targets, regions
                        )
                        finishing = len(regions.order) < 3
                    elif not predicted:
                        # Guided flights have no automatic tour. Count active
                        # areas in the guide frame only when local views run out.
                        _, areas = self.regions.partition(
                            coverage, targets, frame.position[:2], frame.heading, self.survey.range_m
                        )
                        finishing = len(areas) < 3
                frontier_views.sort(key=lambda item: (-item.priority, item.distance_m, item.cell))
                unique_cells = {}
                for candidate in frontier_views:
                    unique_cells.setdefault(candidate.cell, candidate)
                if trace is not None:
                    trace['frontier_groups'] = len(raw_groups)
                    trace['frontier_xy'] = [
                        frame.to_local((*self.frontier.center(edge), world_z))[:2]
                        for group in raw_groups
                        for edge in group
                    ]
                    ranked = [candidate.context() for candidate in unique_cells.values()]
                if unique_cells:
                    shortlist = []
                    best_score = frontier_views[0].priority
                    for candidate in unique_cells.values():
                        if candidate.priority < 0.70 * best_score:
                            break
                        if any(
                            math.dist(candidate.waypoint.offset, item.waypoint.offset) < 1.5 * step
                            and abs(math.remainder(candidate.waypoint.yaw_deg - item.waypoint.yaw_deg, 360))
                            < 45
                            for item in shortlist
                        ):
                            continue
                        shortlist.append(candidate)
                        if len(shortlist) == 3:
                            break
                    return finish(shortlist, 'occupancy_frontier')
                if raw_groups:
                    origin = self.frontier.cell(frame.to_world(current))
                    if global_survey:
                        if predicted:
                            # A recheck or transit must start from a measured pose.
                            return finish([], 'frontier_recheck')
                        sight_only = None
                        if finishing and isinstance(self.capture_slice, RegisteredSlice):
                            # A thin ray may pass over an obstacle. Only visibility
                            # may use it. Origins, transit and corridors still use
                            # their original, full-width clearance checks.
                            layer = math.floor(world_z / coverage.voxel + 1e-9)
                            sight_only = self.capture_slice.sight_only - {
                                coverage.cell(p)
                                for p in free_space.occupied
                                if math.floor(p[2] / coverage.voxel + 1e-9) == layer
                            }
                        # A narrow recess may have no reachable close viewpoint.
                        # Try a more distant observation only during final cleanup.
                        for full_range in (False, True):
                            alternatives = self.survey.alternate_views(
                                coverage, sight_only=sight_only, full_range=full_range
                            )
                            rescan = self._rescan_view(
                                frame, current, world_z, free_space, departure, alternatives
                            )
                            if rescan:
                                return finish([rescan], 'frontier_rescan')
                            distances = self.survey.approach_distances(coverage, alternatives)
                            if sight_only is None or origin in distances:
                                break
                    else:
                        distances = coverage.distances(groups)
                    remaining = distances.get(origin, math.inf)

                    def frontier_distance(grid):
                        return distances.get(self.frontier.cell(frame.to_world(position(grid))), math.inf)

                    hops = near
                    if global_survey:
                        # Do not circle back through the same junction until
                        # there is new evidence at a frontier.
                        departed = {start for start, _ in self.attempted_frontier_legs}
                        hops = [grid for grid in near if grid not in departed]
                    if distances and hops:
                        best, grid = min((frontier_distance(grid), grid) for grid in hops)
                        if best < remaining:
                            return finish([view(grid, transit=True)], 'frontier_transit')

                    def branch_distance(grid):
                        if not global_survey:
                            return frontier_distance(grid)
                        if grid in checked or grid in self.unreachable:
                            return math.inf
                        # Detour only toward a viewpoint with a new line of sight.
                        return (
                            0 if coverage.cell(frame.to_world(position(grid))) in alternatives else math.inf
                        )

                    if (
                        continuous
                        and groups
                        and (hop := self._frontier_backtrack(cell, hops, branch_distance)) is not None
                    ):
                        return finish([view(hop, transit=True)], 'frontier_backtrack')
                    if blocked_details is not None:
                        for grid in near:
                            distance = frontier_distance(grid)
                            checks[grid]['transit_rejection'] = (
                                'does_not_reduce_frontier_distance'
                                if math.isfinite(distance)
                                else 'no_known_connection_to_frontier'
                            )
                            if math.isfinite(distance):
                                checks[grid]['frontier_distance_m'] = round(distance * self.frontier.voxel, 3)
                        blocked_details.update(
                            pose_offset_m=[round(value, 3) for value in current],
                            map_frame=local_map['frame_id'],
                            map_epoch=local_map.get('epoch'),
                            free_stamp_s=local_map.get('free_stamp_s'),
                            search_height_m=height,
                            bounds_m=dict(min=self.mission.lower, max=self.mission.upper),
                            spacing_m=step,
                            min_leg_m=min_leg_m,
                            max_leg_m=self.mission.max_leg_m,
                            required_clearance_m=self.mission.clearance_m,
                            frontier_voxel_m=self.frontier.voxel,
                            backtrack_rejection=(
                                'no_route_to_an_unvisited_frontier_view'
                                if groups
                                else 'frontier_probes_exhausted'
                            ),
                            pose_frontier_distance_m=(
                                round(remaining * self.frontier.voxel, 3)
                                if math.isfinite(remaining)
                                else None
                            ),
                            frontiers=self._frontier_group_summary(raw_groups, frame, current, world_z),
                            reason_counts=dict(Counter(check['reason'] for check in checks.values())),
                            candidates=sorted(checks.values(), key=lambda check: check['distance_m']),
                        )
                if continuous:
                    return finish([], 'frontier_blocked' if raw_groups else 'frontier_exhausted')

        candidates = [view(grid) for grid in near if grid not in self.visited]
        if exploring_frontiers:
            candidates = [candidate for candidate in candidates if candidate.new_visible_cells > 0]
        candidates.sort(key=lambda view: -view.priority)
        ranked = [candidate.context() for candidate in candidates] if trace is not None else None

        def unobserved_bearings(grid: tuple[int, int]) -> list[tuple[int, int]]:
            if self.turns_blocked(grid):
                return []
            origin = current if grid == cell else position(grid)
            options = []
            for direction, yaw in enumerate(headings):
                if (grid, direction) not in self.looked and (grid, direction) not in self.failed_looks:
                    gain = len(self._camera_footprint(origin, yaw, obstacles) - self.seen)
                    options.append((gain, direction))
            return sorted(options, reverse=True)

        def look_view(gain: int, direction: int) -> CandidateView:
            yaw = self.yaw(direction)
            return CandidateView(
                Waypoint(f'look_{cell[0]}_{cell[1]}_{direction}', current, yaw),
                0.0,
                None,
                cell,
                direction,
                new_visible_cells=gain,
            )

        # Budget one extra bearing per new spatial sector beyond the takeoff area.
        if (
            subject_bearing_deg is None
            and math.hypot(*current[:2]) >= 2 * step
            and self.sector(cell) not in self.scanned_sectors
        ):
            options = unobserved_bearings(cell)
            if self.mission.lower is not None and self.mission.upper is not None:
                extent = max(abs(value) for value in (*self.mission.lower[:2], *self.mission.upper[:2]))
                if math.hypot(*current[:2]) >= 0.72 * extent:
                    outward = self.direction(math.degrees(math.atan2(current[1], current[0])))
                    boundary = next((option for option in options if option[1] == outward), None)
                    if boundary is not None and (not visual or boundary[0] > 0):
                        return finish([look_view(*boundary)], 'boundary_look')
            if options and options[0][0] >= 3:
                return finish([look_view(*options[0])], 'sector_look')

        if candidates:
            best = candidates[0].priority
            shortlist = [candidate for candidate in candidates if candidate.priority >= best - 0.85]
            if free_space is not None and subject_bearing_deg is None:
                best_coverage = max(candidate.new_visible_cells for candidate in shortlist)
                minimum_coverage = best_coverage - max(2, math.ceil(0.15 * best_coverage))
                longer = [
                    candidate
                    for candidate in shortlist
                    if candidate.distance_m >= max(1.5, 0.65 * self.mission.max_leg_m)
                    and candidate.new_visible_cells >= minimum_coverage
                ]
                if longer:
                    longer.sort(key=lambda candidate: (-candidate.distance_m, -candidate.priority))
                    leading_distance = longer[0].distance_m
                    return finish(
                        [
                            candidate
                            for candidate in longer
                            if candidate.distance_m >= leading_distance - 0.30
                        ][:4],
                        'long_frontier',
                    )
            return finish(shortlist[:4], 'new_view')

        # Follow previously visited cells back to the closest branch with new candidates.
        pending = deque((grid, grid) for grid in near if grid in self.visited)
        seen = {cell, *(grid for grid, _ in pending)}
        visited_with_route = [(cell, None)]
        while pending:
            grid, first_hop = pending.popleft()
            visited_with_route.append((grid, first_hop))
            adjacent = self.observed_neighbors.get(grid, ()) if free_space else neighbors(position(grid))
            for neighbor in adjacent:
                if neighbor in self.unreachable:
                    continue
                if neighbor not in self.visited:
                    return finish([view(first_hop, transit=True)], 'transit_to_frontier')
                if neighbor not in seen:
                    seen.add(neighbor)
                    pending.append((neighbor, first_hop))

        # Once the spatial frontier is exhausted, revisit positions only for new bearings.
        for grid, first_hop in visited_with_route:
            options = unobserved_bearings(grid)
            if not options:
                continue
            if first_hop is not None:
                return finish([view(first_hop, transit=True)], 'transit_to_bearing')
            for gain, direction in options:
                yaw = self.yaw(direction)
                if abs(math.remainder(yaw - heading, 360)) >= 20:
                    candidates.append(look_view(gain, direction))
            if candidates:
                return finish(candidates, 'unseen_bearing')
        return finish([], 'exhausted')
