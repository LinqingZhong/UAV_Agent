from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass


def number(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def point3(value, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f'{name} must have three coordinates')
    return tuple(number(coordinate, name) for coordinate in value)


def label(value, name: str, limit: int = 120) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f'{name} must be text with 1–{limit} characters')
    return value.strip()


@dataclass(frozen=True)
class Waypoint:
    """A named view in mission coordinates relative to the measured start pose."""

    id: str
    offset: tuple[float, float, float]
    yaw_deg: float = 0.0

    def as_mission_goal(self) -> dict:
        return dict(
            id=self.id, frame='mission', offset_m=self.offset, yaw_deg=math.remainder(self.yaw_deg, 360)
        )

    @classmethod
    def parse(cls, raw: dict) -> Waypoint:
        if raw.get('frame', 'mission') != 'mission':
            raise ValueError('waypoint requires a mission-relative offset_m and yaw_deg')
        return cls(
            label(raw['id'], 'waypoint id', 48),
            point3(raw['offset_m'], 'offset_m'),
            number(raw.get('yaw_deg', 0), 'yaw_deg'),
        )


def parse_bounds(bounds: dict, *, inherited_z: tuple[float, float] | None = None) -> tuple:
    if not isinstance(bounds, dict) or not {'min_m', 'max_m'} <= bounds.keys():
        raise ValueError('bounds must contain min_m and max_m')
    low, high = bounds['min_m'], bounds['max_m']
    if all(isinstance(vector, (list, tuple)) and len(vector) == 2 for vector in (low, high)):
        if inherited_z is None:
            raise ValueError('horizontal mapping bounds require altitude bounds in the mission profile')
        low, high = (*low, inherited_z[0]), (*high, inherited_z[1])
    lower, upper = point3(low, 'bounds.min_m'), point3(high, 'bounds.max_m')
    if any(a >= b for a, b in zip(lower, upper)):
        raise ValueError('each bound must have min < max')
    return lower, upper


def mission_limits(raw: dict, *, optional_bounds: bool = False) -> tuple:
    bounds = raw.get('bounds') if optional_bounds else raw['bounds']
    lower = upper = None
    if bounds is not None:
        lower, upper = parse_bounds(bounds)
    elif not optional_bounds:
        raise ValueError('named-waypoint missions require bounds')
    height = number(raw.get('takeoff_height_m', 0.95), 'takeoff_height_m')
    timeout = number(raw.get('timeout_s', 180), 'timeout_s')
    if not 20 <= timeout <= 900 or not 0.4 <= height <= 2.5:
        raise ValueError('timeout_s must be 20–900 and takeoff_height_m 0.4–2.5')
    return lower, upper, height, timeout


@dataclass(frozen=True)
class SearchMission:
    target: str
    waypoints: tuple[Waypoint, ...]
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    takeoff_height: float = 0.95
    timeout_s: float = 180.0

    @classmethod
    def parse(cls, raw: dict) -> SearchMission:
        waypoints = tuple(Waypoint.parse(item) for item in raw['waypoints'])
        if not 1 <= len(waypoints) <= 32 or len({item.id for item in waypoints}) != len(waypoints):
            raise ValueError('configure 1–32 uniquely named viewpoints')
        mission = cls(label(raw['target'], 'target'), waypoints, *mission_limits(raw))
        if any(not mission.contains(item.offset) for item in waypoints):
            raise ValueError('viewpoint outside the configured mission bounds')
        return mission

    def contains(self, offset: tuple[float, float, float]) -> bool:
        return all(low <= value <= high for value, low, high in zip(offset, self.lower, self.upper))

    def waypoint(self, id_: str) -> Waypoint:
        return next(item for item in self.waypoints if item.id == id_)


@dataclass(frozen=True)
class InstructionMission:
    instruction: str
    lower: tuple[float, float, float] | None
    upper: tuple[float, float, float] | None
    takeoff_height: float
    timeout_s: float
    spacing_m: float
    max_leg_m: float
    max_actions: int
    clearance_m: float = 0.32
    photo_distance_m: tuple[float, float] | None = None
    require_observed_free: bool = True
    return_time_reserve_s: float = 0.0
    photo_range_source: str = 'visual_estimate'
    photo_max_distance_m: float = 3.0
    exploration_strategy: str = 'heuristic'
    takeoff_clearance_m: float | None = None
    continuous_transit: bool | None = None
    initial_search_scan: bool = True
    survey_guide_name: str | None = None
    survey_guide_m: tuple[tuple[float, float], ...] = ()
    occlusion_aware: bool = False

    @classmethod
    def parse(cls, raw: dict) -> InstructionMission:
        exploration = raw.get('exploration', {})
        spacing = number(exploration.get('spacing_m', 0.65), 'spacing_m')
        leg = number(exploration.get('max_leg_m', 1.5), 'max_leg_m')
        clearance = number(exploration.get('clearance_m', 0.32), 'clearance_m')
        strategy = exploration.get('strategy', 'heuristic')
        if strategy not in ('heuristic', 'frontier'):
            raise ValueError('exploration.strategy must be heuristic or frontier')
        continuous_transit = exploration.get('continuous_transit')
        if continuous_transit is not None and type(continuous_transit) is not bool:
            raise ValueError('exploration.continuous_transit must be a boolean')
        initial_search_scan = exploration.get('initial_search_scan', True)
        if type(initial_search_scan) is not bool:
            raise ValueError('exploration.initial_search_scan must be a boolean')
        occlusion_aware = exploration.get('occlusion_aware', False)
        if type(occlusion_aware) is not bool or (occlusion_aware and strategy != 'frontier'):
            raise ValueError('exploration.occlusion_aware must be boolean and requires frontier when enabled')
        reserve_time = number(raw.get('return_time_reserve_s', 0), 'return_time_reserve_s')
        takeoff_clearance = raw.get('takeoff_clearance_m')
        if takeoff_clearance is not None:
            takeoff_clearance = number(takeoff_clearance, 'takeoff_clearance_m')
            if takeoff_clearance <= 0:
                raise ValueError('takeoff_clearance_m must be positive')
        photo_maximum = number(raw.get('photo_max_distance_m', 3.0), 'photo_max_distance_m')
        if photo_maximum <= 0:
            raise ValueError('photo_max_distance_m must be positive')
        photo_distance = raw.get('photo_distance_m')
        if photo_distance is not None:
            if not isinstance(photo_distance, (list, tuple)) or len(photo_distance) != 2:
                raise ValueError('photo_distance_m must contain a min and max')
            photo_distance = tuple(number(value, 'photo_distance_m') for value in photo_distance)
            if not 0 < photo_distance[0] < photo_distance[1]:
                raise ValueError('photo_distance_m must be a positive, increasing interval')
        photo_source = raw.get('photo_range_source', 'aligned_depth' if photo_distance else 'visual_estimate')
        if photo_source not in ('auto', 'aligned_depth', 'visual_estimate'):
            raise ValueError('photo_range_source must be auto, aligned_depth or visual_estimate')
        actions = exploration.get('max_actions', 24)
        if not 0.35 <= spacing <= 1.5 or not spacing <= leg <= 3:
            raise ValueError('invalid exploration spacing or maximum leg')
        if type(actions) is not int or not 1 <= actions <= 1000:
            raise ValueError('exploration.max_actions must be an integer from 1 to 1000')
        if not 0.28 <= clearance <= 0.9:
            raise ValueError('exploration clearance must be 0.28–0.9 m')
        limits = mission_limits(raw, optional_bounds=True)
        require_free = exploration.get('require_observed_free', limits[0] is None or strategy == 'frontier')
        if type(require_free) is not bool or not 0 <= reserve_time < limits[3]:
            raise ValueError('invalid corridor evidence policy or return_time_reserve_s')
        if strategy == 'frontier' and not require_free:
            raise ValueError('frontier exploration requires observed free space')
        if limits[0] is not None and any(hi - lo > 25 for lo, hi in zip(limits[0], limits[1])):
            raise ValueError('instruction mission bounds span at most 25 m per axis')
        instruction = label(raw['instruction'], 'instruction', 1600)
        guides = exploration.get('survey_guides_m', {})
        if not isinstance(guides, dict):
            raise ValueError('exploration.survey_guides_m must be a mapping of names to XY points')
        guide_name, guide = None, ()
        for name, points in guides.items():
            if label(name, 'survey guide name') != name or ':' in name or '：' in name:
                raise ValueError('invalid survey guide name')
            if (
                not isinstance(points, list)
                or not points
                or any(not isinstance(p, list) or len(p) != 2 for p in points)
            ):
                raise ValueError('a survey guide requires a list of XY points')
            xy = tuple((number(x, 'guide x'), number(y, 'guide y')) for x, y in points)
            named_survey = name.endswith('全局建图') and (
                instruction.rstrip('。.!！') == name
                or instruction.startswith((name + '，', name + ',', name + '保存', name + ' '))
            )
            if named_survey or instruction.startswith((name + ':', name + '：')):
                guide_name, guide = name, xy
        return cls(
            instruction,
            *limits,
            spacing,
            leg,
            actions,
            clearance,
            photo_distance,
            require_free,
            reserve_time,
            photo_source,
            photo_maximum,
            strategy,
            takeoff_clearance,
            continuous_transit,
            initial_search_scan,
            guide_name,
            guide,
            occlusion_aware,
        )

    @property
    def photo_range_m(self) -> tuple[float, float]:
        return self.photo_distance_m or (0.0, self.photo_max_distance_m)

    def contains(self, offset: tuple[float, float, float]) -> bool:
        return self.map_limited or all(
            low <= value <= high for value, low, high in zip(offset, self.lower, self.upper)
        )

    @property
    def map_limited(self) -> bool:
        return self.lower is None


@dataclass(frozen=True)
class MissionFrame:
    """Fixed start frame (+X forward, +Y left, +Z up) relative to the SDK world frame."""

    position: tuple[float, float, float]
    heading: float
    epoch: int | None

    def world_yaw_rad(self, yaw_deg: float) -> float:
        """Mission-relative degrees to absolute SDK radians, positive counterclockwise."""
        return math.remainder(self.heading + math.radians(yaw_deg), math.tau)

    def local_yaw_deg(self, heading_rad: float) -> float:
        """Absolute SDK heading or bearing in radians to mission-relative degrees."""
        return math.degrees(math.remainder(heading_rad - self.heading, math.tau))

    def to_world(self, point: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = point
        c, s = math.cos(self.heading), math.sin(self.heading)
        return self.position[0] + c * x - s * y, self.position[1] + s * x + c * y, self.position[2] + z

    def to_local(self, point: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = (v - o for v, o in zip(point, self.position))
        c, s = math.cos(self.heading), math.sin(self.heading)
        return c * x + s * y, -s * x + c * y, z


@dataclass(frozen=True)
class Assignment:
    revision: int
    mode: str
    viewpoints: tuple[str, ...] = ()
    rationale: str = ''


class PlanInbox:
    """Latest assignment with a wakeup for superseded work on the edge event loop."""

    def __init__(self, initial: Assignment):
        self.current = initial
        self._changed = asyncio.Event()

    def publish(self, plan: Assignment) -> bool:
        if plan.revision <= self.current.revision:
            return False
        self.current = plan
        self._changed.set()
        self._changed = asyncio.Event()
        return True

    async def after(self, revision: int) -> Assignment:
        while self.current.revision <= revision:
            await self._changed.wait()
        return self.current
