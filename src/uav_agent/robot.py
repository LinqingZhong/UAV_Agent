from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .free_space import FreeSpace
from .mission import InstructionMission, MissionFrame, SearchMission, Waypoint, number, point3

DEFAULT_BATTERY_FRACTION = 0.20


class SkillError(RuntimeError):
    pass


class RobotUnavailable(SkillError):
    """A failure of motion authority or sensing that a different waypoint cannot fix."""


class UnconfirmedCorridor(SkillError):
    """Latest map evidence is insufficient for this translation."""


class TurnNotSettled(SkillError):
    """The robot accepted the flight but rejected a turn while it was moving."""


@dataclass(frozen=True)
class RobotProfile:
    id: str
    capabilities: frozenset[str]
    allowed_backends: frozenset[str]
    require_planner: bool = True
    min_battery: float = DEFAULT_BATTERY_FRACTION
    timeout_s: float = 25.0
    arrival_m: float = 0.08
    return_battery_threshold: float = DEFAULT_BATTERY_FRACTION
    camera_horizontal_fov_deg: float = 72.0


@dataclass(frozen=True)
class Observation:
    jpeg: bytes
    metadata: dict
    pose: tuple[float, float, float]
    heading: float
    epoch: int | None
    time_s: float

    @property
    def camera_stamp(self) -> float | None:
        stamp = self.metadata.get('stamp') or self.metadata.get('stamp_s') or self.metadata.get('t')
        return float(stamp) if type(stamp) in (int, float) and math.isfinite(stamp) and stamp > 0 else None

    def subject_depth_m(self, box: tuple[int, int, int, int] | None) -> float | None:
        grid = self.metadata.get('aligned_depth_mm')
        if not box or not grid:
            return None
        depth = np.asarray(grid, dtype=float)
        if depth.ndim != 2 or not depth.size:
            return None
        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1
        x = (np.arange(depth.shape[1]) + 0.5) * 1000 / depth.shape[1]
        y = (np.arange(depth.shape[0]) + 0.5) * 1000 / depth.shape[0]
        crop = depth[
            np.ix_(
                (y >= y1 + 0.2 * height) & (y <= y2 - 0.2 * height),
                (x >= x1 + 0.2 * width) & (x <= x2 - 0.2 * width),
            )
        ]
        valid = crop[np.isfinite(crop) & (crop > 0)]
        if len(valid) < 4 or len(valid) < 0.6 * crop.size:
            return None
        low, median, high = np.percentile(valid, [25, 50, 75])
        return round(float(median / 1000), 3) if high - low <= 450 else None


@dataclass(frozen=True)
class WaypointPreview:
    position: tuple[float, float, float]
    yaw: float
    map_status: str
    direct_clearance_m: float | None
    verified_origin: tuple[float, float, float] | None = None


def segment_distance(point: tuple, start: tuple, end: tuple) -> float:
    direction = [b - a for a, b in zip(start, end)]
    delta = [p - a for p, a in zip(point, start)]
    length_squared = sum(value * value for value in direction)
    if not length_squared:
        return math.dist(point, start)
    projection = sum(a * b for a, b in zip(delta, direction)) / length_squared
    fraction = min(1.0, max(0.0, projection))
    return math.dist(point, [a + fraction * d for a, d in zip(start, direction)])


class RobotPort(Protocol):
    """System 0 interface shared by SDK-backed robots and a simulator."""

    async def state(self) -> dict: ...
    async def camera(self) -> tuple[bytes, dict]: ...
    async def local_map(self) -> dict: ...
    async def goal(
        self,
        position: tuple[float, float, float],
        yaw: float,
        *,
        turn_only: bool = False,
        map_context: dict | None = None,
    ) -> dict: ...
    async def command(self, op: str, **params: Any) -> dict: ...
    async def job(self, id_: str) -> dict: ...
    async def hold(self) -> None: ...
    async def velocity(self, vx: float, vy: float, vz: float, yaw_rate: float, duration: float) -> None: ...
    async def teleop(self, keys: list[str]) -> None: ...


class SdkRobot:
    def __init__(
        self, host: str, port: int, token: str, *, include_free: bool = False, include_range: bool = False
    ):
        from robot_sdk.client import RobotClient

        self.client = RobotClient(host, port, token=token, timeout_s=2.0)
        self.include_free = include_free
        self.include_range = include_range

    async def state(self) -> dict:
        return await asyncio.to_thread(self.client.state)

    async def camera(self) -> tuple[bytes, dict]:
        return await asyncio.to_thread(self.client.camera_jpeg, include_range=self.include_range)

    async def local_map(self) -> dict:
        return await asyncio.to_thread(self.client.local_map, include_free=self.include_free)

    async def survey_scan(self) -> dict:
        return await asyncio.to_thread(self.client.survey_scan)

    async def goal(
        self,
        position: tuple[float, float, float],
        yaw: float,
        *,
        turn_only: bool = False,
        map_context: dict | None = None,
    ) -> dict:
        from robot_sdk.client import RobotClientError

        try:
            result = await asyncio.to_thread(
                self.client.goal, *position, yaw=yaw, turn_only=turn_only, map_context=map_context
            )
        except RobotClientError as exc:
            if exc.status == 400 or exc.status == 409:
                if turn_only and 'in-place turns require a settled aircraft' in str(exc):
                    raise TurnNotSettled(str(exc)) from exc
                raise SkillError(str(exc)) from exc
            raise
        return result.get('goal') or {}

    async def replace_goal(self, position, yaw, observation: Observation, expected_goal_id: str) -> dict:
        result = await asyncio.to_thread(
            self.client.goal,
            *position,
            yaw=yaw,
            observation_stamp_s=observation.camera_stamp,
            odom_epoch=observation.epoch,
            expected_goal_id=expected_goal_id,
        )
        return result['goal']

    async def stop_navigation(self, expected_goal_id: str) -> bool:
        result = await asyncio.to_thread(self.client.stop_goal, expected_goal_id=expected_goal_id)
        return result.get('stopped', False)

    async def command(self, op: str, **params: Any) -> dict:
        return await asyncio.to_thread(self.client.command, op, **params)

    async def job(self, id_: str) -> dict:
        return await asyncio.to_thread(self.client.wait_job, id_, 0)

    async def hold(self) -> None:
        await asyncio.to_thread(self.client.stop_goal)

    async def velocity(self, vx: float, vy: float, vz: float, yaw_rate: float, duration: float) -> None:
        await asyncio.to_thread(self.client.velocity, vx, vy, vz, yaw_rate=yaw_rate, timeout_s=duration)

    async def teleop(self, keys: list[str]) -> None:
        await asyncio.to_thread(self.client.teleop, keys)


def compact_state(state: dict) -> dict:
    keys = (
        'position',
        'heading',
        'mode',
        'battery_fraction',
        'grounded',
        'armed',
        'airborne',
        'localisation_ok',
        'backend',
        'odom_epoch',
        'odom_frame',
        'odom_stamp_s',
        'gimbal_pitch',
        'localization_session',
    )
    result = {key: state.get(key) for key in keys if key in state}
    if isinstance(state.get('planner'), dict):
        result['planner_ready'] = state['planner'].get('ready')
    if isinstance(state.get('navigation'), dict):
        result['navigation'] = {key: state['navigation'].get(key) for key in ('id', 'state', 'error')}
    return result


class RobotSkills:
    """Bounded skill implementations, usable with any robot exposing the SDK contract."""

    catalog = {
        'get_state': 'Read localization, mode, battery and current navigation status.',
        'observe': 'Capture a fresh forward image with the contemporaneous robot pose.',
        'aim_camera': 'Set the pitch of a camera with a controllable gimbal.',
        'read_map': 'Read the local occupancy snapshot for waypoint preview.',
        'load_map': 'Import a named .uavmap and verify localization before map-guided search.',
        'start_mapping': 'Capture registered LiDAR scans while executing ordinary robot skills.',
        'save_map': 'Finish a capture or export the loaded map under a new name.',
        'waypoint': 'Move to a named viewpoint and wait for settled arrival.',
        'takeoff': 'Rise to the mission hover height if flight is supported.',
        'land': 'Request landing and wait for the flight controller to report disarmed.',
        'hold': 'Cancel current navigation and hold position.',
        'velocity': 'A bounded one-shot body velocity with a device-side timeout.',
        'teleop': 'A bounded keyboard pulse with a device-side deadman.',
    }

    def __init__(
        self,
        robot: RobotPort,
        profile: RobotProfile,
        mission: SearchMission | InstructionMission,
        *,
        maps=None,
    ):
        self.robot, self.profile, self.mission = robot, profile, mission
        self.maps = maps
        self.frame: MissionFrame | None = None
        self.flight_owned = False
        self.motion_attempted = False
        self.waypoints_dispatched = 0
        self._flown_corridors: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []

    def require(self, capability: str) -> None:
        if capability not in self.profile.capabilities:
            raise SkillError(f'{self.profile.id} does not offer {capability}')

    async def get_state(self) -> dict:
        return compact_state(await self.robot.state())

    async def map_skill(self, skill: str, name: str = '') -> dict:
        self.require('map3d')
        if self.maps is None or not callable(getattr(self.robot, 'survey_scan', None)):
            raise SkillError('saved-map skills require a configured map directory and survey scan support')
        try:
            if skill == 'start_mapping':
                return await self.maps.start_mapping()
            if skill == 'load_map':
                return await self.maps.load_map(name)
            if skill == 'save_map':
                return await self.maps.save_map(name)
            raise ValueError(f'unknown map skill {skill}')
        except (ValueError, RuntimeError, OSError) as exc:
            raise SkillError(str(exc)) from exc

    def map_guidance(self, state: dict, exploration, height: float):
        if self.maps is None or self.maps.reference is None:
            return None
        try:
            return self.maps.guidance(self.frame, state, exploration, height)
        except ValueError as exc:
            raise RobotUnavailable(str(exc)) from exc

    async def close_maps(self) -> None:
        if self.maps is not None:
            await self.maps.close()

    async def _localized(self, *, moving: bool = False) -> dict:
        state = await self.robot.state()
        if (
            moving
            and self.profile.require_planner
            and state.get('localisation_ok') is True
            and (state.get('planner') or {}).get('ready') is not True
        ):
            # Verify a brief telemetry gap without sending another motion command.
            await asyncio.sleep(0.15)
            state = await self.robot.state()
        if state.get('localisation_ok') is not True:
            raise RobotUnavailable('robot localization unavailable')
        if self.frame and state.get('odom_epoch') != self.frame.epoch:
            raise RobotUnavailable('robot localization epoch changed')
        if moving:
            if self.maps is not None:
                try:
                    self.maps.check_context(state)
                except ValueError as exc:
                    raise RobotUnavailable(str(exc)) from exc
            battery = state.get('battery_fraction')
            if battery is None or number(battery, 'battery_fraction') < self.profile.min_battery:
                raise RobotUnavailable('robot battery below mission threshold')
            if state.get('backend') not in self.profile.allowed_backends:
                raise RobotUnavailable(f'robot backend {state.get("backend")!r} is incompatible')
            if self.profile.require_planner and (state.get('planner') or {}).get('ready') is not True:
                planner = state.get('planner') or {}
                gaps = ', '.join(
                    f'{key}={planner[key]:.3f}'
                    for key in ('heartbeat_age_s', 'cloud_age_s')
                    if type(planner.get(key)) in (int, float)
                )
                raise RobotUnavailable(
                    'robot obstacle planner is unavailable' + (f' ({gaps})' if gaps else '')
                )
        return state

    async def initialize(self) -> None:
        for name in ('waypoint', 'camera'):
            self.require(name)
        state = await self._localized(moving=True)
        if 'flight' in self.profile.capabilities:
            if state.get('armed') is not False or state.get('grounded') is not True:
                raise SkillError('start the mission with the aircraft disarmed on the ground')
            if not (
                self.mission.contains((0, 0, 0))
                and self.mission.contains((0, 0, self.mission.takeoff_height))
            ):
                raise SkillError('the takeoff column is outside the mission bounds')
        self.frame = MissionFrame(
            point3(state['position'], 'position'),
            number(state['heading'], 'heading'),
            state.get('odom_epoch'),
        )
        self._flown_corridors.clear()
        if self.maps is not None and self.maps.initial and self.maps.reference is None:
            await self.map_skill('load_map', self.maps.initial)
        observation = await self.observe()
        if (
            isinstance(self.mission, InstructionMission)
            and self.mission.photo_range_source == 'aligned_depth'
        ):
            if not observation.metadata.get('aligned_depth_mm'):
                raise SkillError('configured photo distance requires a timestamp-matched aligned depth frame')

    async def observe(self, *, in_flight: bool = False) -> Observation:
        self.require('camera')
        before = None if in_flight else await self._localized()
        camera_started = time.monotonic()
        jpeg, metadata = await self.robot.camera()
        request_s = time.monotonic() - camera_started
        state = await self._localized()
        capture = metadata.get('capture_pose')
        aligned = (
            isinstance(capture, dict)
            and capture.get('epoch') == state.get('odom_epoch')
            and capture.get('frame') == state.get('odom_frame')
            and metadata.get('stamp_s') is not None
        )
        if in_flight and not aligned:
            raise SkillError('moving observation lacks a capture-time pose in the current odometry epoch')
        pose = capture if aligned else state
        position = point3(pose['position'], 'position')
        if not aligned and before is not None:
            if math.dist(position, point3(before['position'], 'position')) > 0.12:
                raise SkillError('robot moved during observation; capture again after settling')
            if abs(math.remainder(state['heading'] - before['heading'], 2 * math.pi)) > math.radians(12):
                raise SkillError('robot turned during observation')
        if not jpeg or len(jpeg) > 5_000_000:
            raise SkillError('invalid camera payload size')
        observation = Observation(
            jpeg,
            {
                **metadata,
                'request_elapsed_s': round(request_s, 3),
                'gimbal_pitch_rad': state.get('gimbal_pitch'),
                'received_monotonic_s': asyncio.get_running_loop().time(),
            },
            position,
            number(pose['heading'], 'heading'),
            state.get('odom_epoch'),
            time.time(),
        )
        if observation.camera_stamp and state.get('odom_stamp_s'):
            if abs(state['odom_stamp_s'] - observation.camera_stamp) > 1.0:
                raise SkillError('camera and odometry timestamps are too far apart')
        return observation

    async def read_map(self) -> dict:
        self.require('map3d')
        return await self.robot.local_map()

    async def read_exploration_map(self) -> dict:
        local = await self.read_map()
        if self.requires_free_space:
            for _ in range(2):
                if (
                    local.get('status') == 'ready'
                    and local.get('free_status') == 'ready'
                    and local.get('free')
                ):
                    break
                await asyncio.sleep(0.1)
                local = await self.read_map()
        if local.get('status') != 'ready' and self.flight_owned and self.profile.require_planner:
            await self._localized(moving=True)
        return local

    @property
    def requires_free_space(self) -> bool:
        return isinstance(self.mission, InstructionMission) and self.mission.require_observed_free

    async def verify_map(self) -> None:
        if self.requires_free_space:
            state = await self._localized()
            local_map = await self.read_exploration_map()
            if (
                local_map.get('status') == 'ready'
                and state.get('odom_frame')
                and local_map.get('frame_id') != state['odom_frame']
            ):
                raise SkillError('local map and odometry frames differ')
            try:
                FreeSpace(local_map)
            except ValueError as exc:
                raise SkillError(str(exc)) from exc

    async def wait_until_settled(self) -> None:
        deadline = time.monotonic() + 2.8
        anchor = None
        since = time.monotonic()
        while time.monotonic() < deadline:
            state = await self._localized(moving=True)
            position = point3(state['position'], 'position')
            velocity = state.get('linear_velocity', state.get('velocity'))
            vx, vy, vz = point3(velocity, 'velocity') if isinstance(velocity, (list, tuple)) else (0, 0, 0)
            navigation = state.get('navigation') or {}
            if (
                anchor is None
                or math.dist(anchor, position) > 0.06
                or math.hypot(vx, vy) > 0.11
                or abs(vz) > 0.15
                or navigation.get('state') in ('planning', 'executing')
            ):
                anchor, since = position, time.monotonic()
            elif time.monotonic() - since >= 0.36:
                return
            await asyncio.sleep(0.12)
        raise SkillError('robot did not settle before the in-place turn')

    async def preview(
        self, waypoint: Waypoint, *, turn_only: bool = False, returning: bool = False
    ) -> WaypointPreview:
        """Read-only sandbox for one waypoint. EGO plans the actual path from live inputs."""
        self.require('waypoint')
        state = await self._localized(moving=True)
        if self.frame is None or not self.mission.contains(waypoint.offset):
            raise SkillError('waypoint outside the initialized mission frame')
        if 'flight' in self.profile.capabilities and not state.get('airborne'):
            raise SkillError('waypoint requires established flight')
        start = point3(state['position'], 'position')
        yaw = math.remainder(self.frame.heading + math.radians(waypoint.yaw_deg), 2 * math.pi)
        if turn_only:
            if not self.mission.contains(self.frame.to_local(start)):
                raise SkillError('in-place turn outside the mission bounds')
            return WaypointPreview(start, yaw, 'in_place', None)
        position = self.frame.to_world(waypoint.offset)
        ego_return = returning and state.get('backend') == 'ego_planner'
        local = {}
        map_status, direct_clearance = 'unsupported', None
        if 'map3d' in self.profile.capabilities:
            local = await self.read_map() if ego_return else await self.read_exploration_map()
            map_status = local.get('status', 'unavailable')
            if map_status == 'ready':
                if state.get('odom_frame') and local.get('frame_id') != state['odom_frame']:
                    raise SkillError('local map and odometry frames differ')
                points = [point3(voxel, 'occupied voxel') for voxel in local.get('occupied', [])]
                if any(math.dist(position, voxel) < 0.28 for voxel in points):
                    error = UnconfirmedCorridor if self.requires_free_space else SkillError
                    raise error(f'waypoint {waypoint.id} is occupied in the local map')
                direct_clearance = min(
                    (segment_distance(voxel, start, position) for voxel in points), default=None
                )
        if ego_return:
            if map_status != 'ready' or (state.get('planner') or {}).get('ready') is not True:
                raise UnconfirmedCorridor(
                    'EGO return requires a live planner and a fresh map in the odometry frame'
                )
            return WaypointPreview(position, yaw, 'ego_live_return', direct_clearance)
        if self.requires_free_space and math.dist(start, position) > 0.05:
            self.require('map3d')
            try:
                origin = await self._verify_free_leg(local, state, start, position, self.mission.clearance_m)
            except UnconfirmedCorridor:
                if not returning:
                    raise
                return await self._preview_flown_corridor(position, yaw)
            return WaypointPreview(position, yaw, map_status, direct_clearance, origin)
        return WaypointPreview(position, yaw, map_status, direct_clearance)

    def remember_flown_corridor(
        self, preview: WaypointPreview, state: dict, *, partial: bool = False
    ) -> bool:
        if preview.verified_origin is None:
            return False
        reached = point3(state['position'], 'measured endpoint')
        if (
            not partial
            and math.dist(reached, preview.position) > 0.15
            or segment_distance(reached, preview.verified_origin, preview.position) > self.profile.arrival_m
            or math.dist(reached, preview.verified_origin) < 0.05
        ):
            return False
        self._flown_corridors.append((preview.verified_origin, reached))
        return True

    async def _preview_flown_corridor(self, position: tuple, yaw: float) -> WaypointPreview:
        local = await self.read_map()
        state = await self._localized(moving=True)
        start = point3(state['position'], 'position')
        if not self.profile.require_planner or (state.get('planner') or {}).get('ready') is not True:
            raise UnconfirmedCorridor('return through a flown corridor requires a live obstacle planner')
        if local.get('status') != 'ready' or (
            state.get('odom_frame') and local.get('frame_id') != state['odom_frame']
        ):
            raise UnconfirmedCorridor(
                'return through a flown corridor requires a fresh map in the odometry frame'
            )
        endpoint_tolerance = self.profile.arrival_m * 2
        if not any(
            segment_distance(start, origin, end) <= endpoint_tolerance
            and math.dist(position, origin) <= endpoint_tolerance
            for origin, end in self._flown_corridors
        ):
            raise UnconfirmedCorridor('no matching previously flown corridor for this return waypoint')
        clearance = min(
            (
                segment_distance(point3(voxel, 'occupied voxel'), start, position)
                for voxel in local.get('occupied', [])
            ),
            default=None,
        )
        if clearance is not None and clearance < self.mission.clearance_m:
            raise UnconfirmedCorridor('a current obstacle blocks the previously flown corridor')
        return WaypointPreview(position, yaw, 'flown_corridor_live_planner', clearance)

    async def _verify_free_leg(
        self, local: dict, state: dict, start: tuple, position: tuple, clearance_m: float
    ) -> tuple:
        recent = []
        for attempt in range(3):
            if state.get('odom_frame') and local.get('frame_id') != state['odom_frame']:
                raise SkillError('local map and odometry frames differ')
            try:
                free = FreeSpace.from_recent_maps(local, recent)
            except ValueError as exc:
                raise UnconfirmedCorridor(str(exc)) from exc
            issue = free.corridor_issue(start, position, clearance_m=clearance_m)
            if issue is None:
                return start
            if attempt < 2:
                recent.append(local)
                state = await self._localized(moving=True)
                start = point3(state['position'], 'position')
                local = await self.read_map()
        raise UnconfirmedCorridor(issue)

    async def preview_return_recovery(
        self, route: list[tuple[float, float, float]], *, allow_progress: bool = True
    ) -> tuple[list[Waypoint], bool]:
        """Try a verified shortcut or a local detour to the next return waypoint."""
        max_leg, clearance = self.mission.max_leg_m, self.mission.clearance_m
        recent = []
        for _ in range(3):
            state = await self._localized(moving=True)
            start = point3(state['position'], 'position')
            local = await self.read_exploration_map()
            if state.get('odom_frame') and local.get('frame_id') != state['odom_frame']:
                raise SkillError('local map and odometry frames differ')
            try:
                free = FreeSpace.from_recent_maps(local, recent)
            except ValueError as exc:
                raise UnconfirmedCorridor(str(exc)) from exc
            recent.append(local)
            for index, offset in enumerate(route):
                target = self.frame.to_world(offset)
                if math.dist(start, target) <= max_leg and free.supports_leg(
                    start, target, clearance_m=clearance
                ):
                    return [Waypoint(f'home_rejoin_{index}', offset)], True
        target = self.frame.to_world(route[-1])
        detour = await asyncio.to_thread(free.detour, start, target, max_leg_m=max_leg, clearance_m=clearance)
        if detour is not None:
            return [
                Waypoint('home_detour', self.frame.to_local(detour)),
                Waypoint('home_rejoin', route[-1]),
            ], True
        if allow_progress:
            for fraction in (0.75, 0.5, 0.25):
                point = tuple(a + fraction * (b - a) for a, b in zip(start, target))
                if 0.20 <= math.dist(start, point) <= max_leg and free.supports_leg(
                    start, point, clearance_m=clearance
                ):
                    return [Waypoint('home_observed_prefix', self.frame.to_local(point))], False
        return [], False

    async def start_waypoint(
        self, position: tuple[float, float, float], yaw: float, *, turn_only: bool = False
    ) -> dict:
        self.motion_attempted = True
        if turn_only:
            return await self.robot.goal(position, yaw, turn_only=True)
        if self.maps is not None and self.maps.reference is not None:
            await self._localized(moving=True)
            context = dict(zip(('session', 'frame', 'epoch'), self.maps.context))
            goal = await self.robot.goal(position, yaw, map_context=context)
        else:
            goal = await self.robot.goal(position, yaw)
        self.waypoints_dispatched += 1
        return goal

    async def wait_waypoint(
        self,
        goal: dict,
        position: tuple[float, float, float],
        yaw: float,
        *,
        on_approach=None,
        view_pose: bool = False,
        reconsider=None,
        timeout_s: float | None = None,
        view_height_tolerance_m: float = 0.15,
    ) -> dict:
        deadline = time.monotonic() + (self.profile.timeout_s if timeout_s is None else timeout_s)
        settled_since = None
        anchor = None
        while time.monotonic() < deadline:
            state = await self._localized(moving=True)
            if 'flight' in self.profile.capabilities and not state.get('airborne'):
                raise RobotUnavailable('flight ended during waypoint execution')
            navigation = state.get('navigation') or {}
            measured = point3(state['position'], 'position')
            distance = math.dist(measured, position)
            yaw_error = abs(math.remainder(state['heading'] - yaw, 2 * math.pi))
            if on_approach and distance < 0.15 and yaw_error < math.radians(8):
                on_approach()
                on_approach = None
            if goal.get('id') and navigation.get('id') == goal['id']:
                if navigation.get('state') in ('failed', 'cancelled', 'superseded'):
                    raise SkillError(navigation.get('error') or navigation['state'])
                if navigation.get('state') == 'arrived':
                    return compact_state(state)
                if reconsider and navigation.get('state') == 'executing':
                    replacement = await reconsider(goal, state)
                    if replacement is not None:
                        goal, position, yaw = replacement
                        anchor = settled_since = None
                        continue
                if view_pose and navigation.get('state') == 'executing':
                    if (
                        distance > 0.15
                        or yaw_error > math.radians(8)
                        or abs(measured[2] - position[2]) > view_height_tolerance_m
                    ):
                        anchor = settled_since = None
                    elif anchor is None or math.dist(anchor, measured) > 0.04:
                        anchor, settled_since = measured, time.monotonic()
                    elif time.monotonic() - settled_since >= 0.6:
                        stop = getattr(self.robot, 'stop_navigation', None)
                        if stop and state.get('backend') == 'ego_planner':
                            if not await stop(goal['id']):
                                continue
                        else:
                            await self.hold()
                        held = await self.check_hold()
                        return {**held, 'reached_view_pose': True}
            if not goal.get('id'):
                settled = distance <= self.profile.arrival_m and yaw_error < math.radians(12)
                if settled:
                    settled_since = settled_since or time.monotonic()
                    if time.monotonic() - settled_since >= 0.4:
                        return compact_state(state)
                else:
                    settled_since = None
            await asyncio.sleep(0.16)
        raise SkillError('waypoint did not settle before its deadline')

    async def _job(self, op: str, timeout: float, **params: Any) -> dict:
        job = await self.robot.command(op, timeout_s=timeout, **params)
        deadline = time.monotonic() + timeout + 3
        while job.get('status') == 'running' and time.monotonic() < deadline:
            await asyncio.sleep(0.2)
            job = await self.robot.job(job['id'])
        if job.get('status') != 'done':
            raise SkillError(str(job.get('error') or f'{op} did not complete'))
        return job.get('result') or {}

    async def verify_takeoff_clearance(self, state: dict) -> dict | None:
        if (
            'flight' not in self.profile.capabilities
            or not isinstance(self.mission, InstructionMission)
            or self.mission.takeoff_clearance_m is None
        ):
            return None
        required = self.mission.takeoff_clearance_m
        local = await self.read_map()
        if (
            local.get('status') != 'ready'
            or not isinstance(local.get('occupied'), list)
            or (state.get('odom_frame') and local.get('frame_id') != state['odom_frame'])
        ):
            raise SkillError('takeoff clearance needs a current occupancy map in the odometry frame')
        x, y, z = point3(state['position'], 'position')
        half_voxel = number(local.get('voxel_m'), 'map voxel size') / 2
        if half_voxel <= 0:
            raise SkillError('takeoff clearance needs a positive map voxel size')
        ceiling = z + self.mission.takeoff_height + half_voxel
        occupied = (point3(point, 'occupied voxel') for point in local['occupied'])
        nearest = min(
            (math.hypot(px - x, py - y) for px, py, pz in occupied if z + half_voxel < pz <= ceiling),
            default=None,
        )
        if nearest is not None and nearest < required:
            raise SkillError(
                f'takeoff obstacle {nearest:.2f} m from the climb axis is inside the {required:.2f} m clearance'
            )
        return {'required_m': required, 'nearest_occupied_m': nearest}

    async def takeoff(self) -> dict:
        self.require('flight')
        state = await self._localized(moving=True)
        if state.get('armed') is not False or state.get('grounded') is not True:
            raise SkillError('takeoff requires a disarmed aircraft on the ground')
        clearance = await self.verify_takeoff_clearance(state)
        self.flight_owned = self.motion_attempted = True
        result = await self._job('takeoff', 30, height_m=self.mission.takeoff_height)
        return {**result, 'takeoff_clearance': clearance} if clearance is not None else result

    async def check_hold(self) -> dict:
        state = await self._localized(moving=self.flight_owned)
        if self.flight_owned and (state.get('armed') is not True or not state.get('airborne')):
            raise RobotUnavailable('flight ended during hold')
        return compact_state(state)

    async def aim_camera(self, pitch_rad: float) -> None:
        self.require('gimbal')
        await self._job('set_gimbal', 3, pitch=pitch_rad)

    async def hold(self) -> None:
        await self.robot.hold()

    async def land(self) -> dict:
        self.require('flight')
        result = await self._job('land', 28)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            state = await self.robot.state()
            if state.get('armed') is False and state.get('grounded') is True:
                self.flight_owned = False
                return result
            await asyncio.sleep(0.2)
        raise SkillError('landing completion has not been confirmed')

    async def velocity(self, vx: float, vy: float, vz: float, yaw_rate: float, duration: float) -> None:
        self.require('velocity')
        await self._localized(moving=True)
        values = [number(v, 'velocity') for v in (vx, vy, vz, yaw_rate, duration)]
        if math.hypot(*values[:3]) > 0.35 or abs(values[3]) > 0.5 or not 0.1 <= values[4] <= 0.5:
            raise SkillError('velocity pulse exceeds skill limits')
        await self.robot.velocity(*values)

    async def teleop(self, keys: list[str], duration: float) -> None:
        self.require('teleop')
        await self._localized(moving=True)
        if not 0.1 <= number(duration, 'duration') <= 0.4 or set(keys) - set('wasdqerf'):
            raise SkillError('invalid teleop pulse')
        try:
            await self.robot.teleop(keys)
            await asyncio.sleep(duration)
        finally:
            await self.robot.teleop([])
