from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .free_space import FreeSpace
from .frontier import FrontierMap
from .mission import InstructionMission, MissionFrame, SearchMission, Waypoint, number, point3

DEFAULT_BATTERY_FRACTION = 0.20
DEFAULT_RETURN_BATTERY_RESERVE = 0.10
GLOBAL_SURVEY_HEIGHT_MARGIN_M = 0.15
MAX_TURN_PAUSE_CREDIT_S = 30.0


class SkillError(RuntimeError):
    pass


class RobotUnavailable(SkillError):
    """A failure of motion authority or sensing that a different waypoint cannot fix."""

    def __init__(self, message: str, *, reason: str = 'robot_unavailable'):
        super().__init__(message)
        self.reason = reason


class UnconfirmedCorridor(SkillError):
    """Latest map evidence is insufficient for this translation."""

    def __init__(self, message: str, *, free_stamp_s: float | None = None):
        super().__init__(message)
        self.free_stamp_s = free_stamp_s


class PlanBoundsRejected(SkillError):
    """The planner rejected an initial trajectory before starting the leg."""

    def __init__(self, navigation: dict):
        self.navigation = navigation
        super().__init__(navigation.get('error') or navigation['failure_reason'])


class SurveyPlanRejected(PlanBoundsRejected):
    """EGO could not plan within the survey altitude band before starting the leg."""


class TurnNotSettled(SkillError):
    """The host or the aircraft could not confirm a stationary turn start."""

    def __init__(self, message: str, *, diagnostics: dict | None = None):
        self.diagnostics = diagnostics or {}
        super().__init__(message)


class SurveyNotSettled(SkillError):
    """No stationary window for a new survey scan within the allotted time."""

    def __init__(self, diagnostics: dict):
        self.diagnostics = diagnostics
        super().__init__('survey rescan could not confirm a stationary hold within 2.8 s')


@dataclass(frozen=True)
class RobotProfile:
    id: str
    capabilities: frozenset[str]
    allowed_backends: frozenset[str]
    require_planner: bool = True
    min_battery: float = DEFAULT_BATTERY_FRACTION
    timeout_s: float = 25.0
    arrival_m: float = 0.08
    return_battery_threshold: float = 0.30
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
        # SDK "t" is host receipt time and can be years away from the ROS odometry clock.
        stamp = self.metadata.get('stamp_s', self.metadata.get('stamp'))
        return float(stamp) if type(stamp) in (int, float) and math.isfinite(stamp) and stamp > 0 else None

    def subject_depth_m(self, box: tuple[int, int, int, int] | None) -> float | None:
        grid = self.metadata.get('aligned_depth_mm')
        if not box or grid is None or self.metadata.get('depth_status', 'ready') != 'ready':
            return None
        try:
            depth = np.asarray(grid, dtype=float)
        except (TypeError, ValueError):
            return None
        if depth.ndim != 2 or not depth.size:
            return None
        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1
        x = (np.arange(depth.shape[1]) + 0.5) * 1000 / depth.shape[1]
        y = (np.arange(depth.shape[0]) + 0.5) * 1000 / depth.shape[0]

        def interior(inset):
            return depth[
                np.ix_(
                    (y >= y1 + inset * height) & (y <= y2 - inset * height),
                    (x >= x1 + inset * width) & (x <= x2 - inset * width),
                )
            ]

        crop = interior(0.2)
        valid = crop[np.isfinite(crop) & (crop > 0) & (crop < 60000)]
        if self.metadata.get('depth_source') == 'stereo':
            # The SDK has already rejected unsupported and mixed cells. Require a coherent
            # surface with spatial support, not an isolated pixel or a background sliver.
            if min(crop.shape) <= 3 and valid.size >= 2:
                # A narrow panel can span only one or two rows of the 36x64 grid.
                # Expand inside the box only when the centre is coherent and sparse.
                anchor = float(np.median(valid))
                tolerance = max(80, 0.05 * anchor)
                rows, cols = np.nonzero((crop > 0) & (crop < 60000))
                if np.ptp(valid) <= tolerance and (valid.size < 4 or min(np.ptp(rows), np.ptp(cols)) == 0):
                    crop = interior(0.1)
                    valid = crop[np.isfinite(crop) & (crop > 0) & (crop < 60000)]
                    if np.any(np.abs(valid - anchor) > tolerance):
                        return None
            if valid.size < max(4, 0.15 * crop.size):
                return None
            median = float(np.median(valid))
            support = np.isfinite(crop) & (crop > 0) & (np.abs(crop - median) <= max(120, 0.1 * median))
            rows, cols = np.nonzero(support)
            if len(rows) < max(4, 0.6 * len(valid)) or np.ptp(rows) < 1 or np.ptp(cols) < 1:
                return None
            # Optical Z is shorter than the range along the ray for off-axis targets.
            intrinsics = self.metadata.get('depth_rgb_intrinsics')
            if not isinstance(intrinsics, (list, tuple)) or len(intrinsics) != 4:
                return None
            fx, fy, cx, cy = intrinsics
            w, h = self.metadata.get('width'), self.metadata.get('height')
            if not all(type(k) in (float, int) and math.isfinite(k) for k in (*intrinsics, w, h)):
                return None
            if min(w, h, fx, fy) <= 0:
                return None
            dx = ((x1 + x2) * w / 2000 - cx) / fx
            dy = ((y1 + y2) * h / 2000 - cy) / fy
            return round(float(np.median(crop[support])) * math.hypot(dx, dy, 1) / 1000, 3)
        if len(valid) < 4 or len(valid) < 0.6 * crop.size:
            return None
        low, median, high = np.percentile(valid, [25, 50, 75])
        if high - low <= 450:
            return round(float(median / 1000), 3)
        # mixed surfaces (a small subject before its background, or a loose box): the nearest depth band that holds at
        # least a fifth of the box; a thin sliver of a nearer object does not qualify, the background lies behind
        whole = depth[np.ix_((y >= y1) & (y <= y2), (x >= x1) & (x <= x2))]
        whole = whole[np.isfinite(whole) & (whole > 0)]
        if len(whole) < 5:
            return None
        edges = np.arange(whole.min(), whole.max() + 150, 150)
        counts, edges = np.histogram(whole, bins=edges)
        for count, start in zip(counts, edges):
            if count >= 0.2 * len(whole):
                band = whole[(whole >= start) & (whole < start + 300)]
                return round(float(np.median(band) / 1000), 3)
        return None


@dataclass(frozen=True)
class BoundedReturn(Waypoint):
    """A return goal requiring current LiDAR evidence, even with EGO planning."""

    segmented: bool = False
    retry: bool = False


@dataclass(frozen=True)
class WaypointPreview:
    position: tuple[float, float, float]
    yaw: float
    map_status: str
    direct_clearance_m: float | None
    verified_origin: tuple[float, float, float] | None = None


def world_goal(position_m: tuple, yaw_rad: float) -> dict:
    """Absolute /goal fields shared by dispatch and the event log. No body or NED conversion."""
    x, y, z = point3(position_m, 'world position (m)')
    yaw = number(yaw_rad, 'world yaw (rad)')
    if abs(yaw) > math.pi:
        raise ValueError('world yaw must be in [-pi, pi] radians')
    return dict(frame='world', x=x, y=y, z=z, yaw=yaw)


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
        self,
        host: str,
        port: int,
        token: str,
        *,
        include_free: bool = False,
        include_range: bool = False,
        optional_range: bool = False,
    ):
        from robot_sdk.client import RobotClient

        self.client = RobotClient(host, port, token=token, timeout_s=2.0)
        self.include_free = include_free
        self.include_range = include_range
        self.optional_range = optional_range
        self.trajectory_bounds: dict | None = None
        self._trajectory_bounds_apis: tuple[int | None, int | None] | None = None
        self._transit_supported: bool | None = None

    async def state(self) -> dict:
        return await asyncio.to_thread(self.client.state)

    async def camera(self) -> tuple[bytes, dict]:
        from robot_sdk.client import RobotClientError

        try:
            jpeg, meta = await asyncio.to_thread(
                self.client.camera_jpeg, include_range=self.include_range, sync_pose=True
            )
        except RobotClientError as exc:
            if (
                not self.optional_range
                or exc.status != 400
                or str(exc)
                not in {
                    'no aligned range frame available',
                    'no current image matched to the aligned depth stamp',
                    'aligned range must be matching 32FC1 metric depth',
                }
            ):
                raise
            jpeg, meta = await asyncio.to_thread(self.client.camera_jpeg, include_range=False, sync_pose=True)
            return jpeg, {**meta, 'depth_status': 'depth_unavailable'}
        if self.optional_range and meta.get('depth_source') != 'stereo':
            # Older OWL SDKs expose a fixed transform unrelated to the current gimbal angle.
            meta.pop('aligned_depth_mm', None)
            meta['depth_status'] = 'no_stereo_projection'
        return jpeg, meta

    async def local_map(self) -> dict:
        return await asyncio.to_thread(self.client.local_map, include_free=self.include_free)

    async def survey_scan(self) -> dict:
        return await asyncio.to_thread(self.client.survey_scan)

    async def verify_trajectory_bounds(self) -> None:
        if self.trajectory_bounds is None:
            return
        if self._trajectory_bounds_apis is None:
            health = await asyncio.to_thread(self.client.health)
            self._trajectory_bounds_apis = (
                health.get('trajectory_bounds_api'),
                health.get('trajectory_height_bounds_api'),
            )
        bounds_api, height_api = self._trajectory_bounds_apis
        if self.trajectory_bounds['min_m'][0] is None and height_api != 1:
            raise RobotUnavailable(
                '更新机上 SDK 后才能校验全局建图航高', reason='trajectory_bounds_unsupported'
            )
        if bounds_api != 1:
            raise RobotUnavailable(
                '更新机上 SDK 后才能执行带轨迹边界的航点', reason='trajectory_bounds_unsupported'
            )

    async def supports_transit(self) -> bool:
        if self._transit_supported is None:
            health = await asyncio.to_thread(self.client.health)
            self._transit_supported = health.get('transit_goal_api') == 1
        return self._transit_supported

    async def goal(
        self,
        position: tuple[float, float, float],
        yaw: float,
        *,
        turn_only: bool = False,
        map_context: dict | None = None,
        arrival_mode: str = 'precise',
    ) -> dict:
        from robot_sdk.client import RobotClientError

        await self.verify_trajectory_bounds()
        try:
            result = await asyncio.to_thread(
                self.client.goal,
                **world_goal(position, yaw),
                turn_only=turn_only,
                map_context=map_context,
                trajectory_bounds=self.trajectory_bounds,
                arrival_mode=arrival_mode,
            )
        except RobotClientError as exc:
            if exc.status == 400 or exc.status == 409:
                if turn_only and 'in-place turns require a settled aircraft' in str(exc):
                    raise TurnNotSettled(str(exc)) from exc
                raise SkillError(str(exc)) from exc
            raise
        return result.get('goal') or {}

    async def replace_goal(self, position, yaw, observation: Observation, expected_goal_id: str) -> dict:
        if observation.camera_stamp is None or type(observation.epoch) is not int:
            raise SkillError('a replacement goal requires a camera source stamp and odometry epoch')
        await self.verify_trajectory_bounds()
        result = await asyncio.to_thread(
            self.client.goal,
            **world_goal(position, yaw),
            observation_stamp_s=observation.camera_stamp,
            odom_epoch=observation.epoch,
            expected_goal_id=expected_goal_id,
            trajectory_bounds=self.trajectory_bounds,
        )
        return result['goal']

    async def queue_transit_goal(
        self, preview: WaypointPreview, context: dict, expected_goal_id: str
    ) -> dict:
        from robot_sdk.client import RobotClientError

        try:
            result = await asyncio.to_thread(
                self.client.goal,
                **world_goal(preview.position, preview.yaw),
                map_context=context,
                expected_goal_id=expected_goal_id,
                trajectory_bounds=self.trajectory_bounds,
                arrival_mode='transit',
                queue_successor=True,
            )
        except RobotClientError as exc:
            if exc.status in (400, 409):
                raise SkillError(str(exc)) from exc
            raise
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
        'gimbal',
        'camera_source',
        'localization_session',
        'height_reference',
    )
    result = {key: state.get(key) for key in keys if key in state}
    if isinstance(state.get('planner'), dict):
        result['planner_ready'] = state['planner'].get('ready')
    if isinstance(state.get('navigation'), dict):
        result['navigation'] = {key: state['navigation'].get(key) for key in ('id', 'state', 'error')}
        for key in ('turn_peak_m', 'turn_paused', 'turn_paused_s'):
            if key in state['navigation']:
                result['navigation'][key] = state['navigation'][key]
        if reason := state['navigation'].get('failure_reason'):
            result['navigation']['failure_reason'] = reason
        if rejection := state['navigation'].get('trajectory_rejection'):
            result['navigation']['trajectory_rejection'] = rejection
        if rejected_height := state['navigation'].get('rejected_height'):
            result['navigation']['rejected_height'] = rejected_height
        if rejected_bounds := state['navigation'].get('rejected_bounds'):
            result['navigation']['rejected_bounds'] = rejected_bounds
    return result


@dataclass
class _TurnPause:
    """Bound the extra wait for one yaw goal, independently of the mission deadline."""

    started: float
    credit_s: float = 0.0
    previous_pause: float | None = None

    def observe(self, goal: dict, navigation: dict, now: float) -> bool:
        previous, self.previous_pause = self.previous_pause, None
        if not (
            goal.get('id')
            and navigation.get('id') == goal['id']
            and navigation.get('state') == 'executing'
            and navigation.get('turn_only') is True
        ):
            return False
        paused = navigation.get('turn_paused') is True
        if 'turn_paused_s' in navigation:
            # Cumulative on the aircraft, including pauses between two polls.
            total = navigation['turn_paused_s']
            if type(total) in (int, float) and math.isfinite(total) and total >= 0:
                self.credit_s = max(self.credit_s, min(total, now - self.started, MAX_TURN_PAUSE_CREDIT_S))
        elif paused:
            # Older SDKs only expose the flag. Never credit a long telemetry gap.
            if previous is not None and 0 < now - previous <= 0.5:
                self.credit_s = min(MAX_TURN_PAUSE_CREDIT_S, self.credit_s + (now - previous))
            self.previous_pause = now
        return paused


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
        self.odom_frame: str | None = None
        self.localization_session: str | None = None
        self.flight_owned = False
        self.height_reference: dict | None = None
        self.limit_global_survey_height = False
        self.survey_frontier: FrontierMap | None = None
        self.motion_attempted = False
        self.waypoints_dispatched = 0
        self._flown_corridors: list[tuple[tuple, tuple, float]] = []

    def require(self, capability: str) -> None:
        if capability not in self.profile.capabilities:
            raise SkillError(f'{self.profile.id} does not offer {capability}')

    async def get_state(self) -> dict:
        return compact_state(await self.robot.state())

    def navigation_position(self, state: dict) -> tuple[float, float, float]:
        """Express a relative goal in the same height datum used by the SDK controller."""
        position = point3(state['position'], 'position')
        if self.height_reference is None:
            return position
        reference = state.get('height_reference')
        if (
            not isinstance(reference, dict)
            or reference.get('ready') is not True
            or reference.get('source') != self.height_reference.get('source')
            or (reference.get('frame'), reference.get('epoch'))
            != (self.height_reference['frame'], self.frame.epoch)
        ):
            raise RobotUnavailable(
                'relative motion lost its flight height reference', reason='localization_unavailable'
            )
        z = number(reference.get('ground_z_m'), 'ground height reference') + number(
            reference.get('height_m'), 'relative flight height'
        )
        return (*position[:2], z)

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

    def motion_battery(self, state: dict) -> float:
        battery = state.get('battery_fraction')
        if battery is None:
            raise RobotUnavailable('robot battery telemetry unavailable', reason='battery_unavailable')
        battery = number(battery, 'battery_fraction')
        if battery < self.profile.min_battery:
            raise RobotUnavailable(
                'robot battery below mission threshold', reason='battery_below_motion_minimum'
            )
        return battery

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
            raise RobotUnavailable('robot localization unavailable', reason='localization_unavailable')
        if self.frame and state.get('odom_epoch') != self.frame.epoch:
            raise RobotUnavailable('robot localization epoch changed', reason='localization_unavailable')
        if self.odom_frame is not None and state.get('odom_frame') != self.odom_frame:
            raise RobotUnavailable('robot odometry frame changed', reason='localization_unavailable')
        if (
            self.localization_session is not None
            and state.get('localization_session') != self.localization_session
        ):
            raise RobotUnavailable('robot localization session changed', reason='localization_unavailable')
        if moving:
            reference = state.get('height_reference')
            if reference is not None and not reference.get('ready'):
                raise RobotUnavailable(
                    'flight height reference is unavailable', reason='localization_unavailable'
                )
            if self.maps is not None:
                try:
                    self.maps.check_context(state)
                except ValueError as exc:
                    raise RobotUnavailable(str(exc), reason='localization_unavailable') from exc
            self.motion_battery(state)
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
                    'robot obstacle planner is unavailable' + (f' ({gaps})' if gaps else ''),
                    reason='planner_unavailable',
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
        x, y, z = point3(state['position'], 'position')
        self.height_reference = state.get('height_reference')
        if self.height_reference is not None:
            z = number(self.height_reference.get('ground_z_m'), 'ground height reference')
        self.frame = MissionFrame((x, y, z), number(state['heading'], 'heading'), state.get('odom_epoch'))
        self.odom_frame = state.get('odom_frame')
        self.localization_session = state.get('localization_session')
        self.navigation_position(state)
        if isinstance(self.robot, SdkRobot):
            self.robot.trajectory_bounds = None
            lower, upper = self.mission.lower, self.mission.upper
            if self.limit_global_survey_height:
                if state.get('backend') != 'ego_planner':
                    raise RobotUnavailable(
                        '全局建图需要支持航高边界的 EGO 后端', reason='trajectory_bounds_unsupported'
                    )
                height = self.mission.takeoff_height
                lower = (None, None, max(0.0, height - GLOBAL_SURVEY_HEIGHT_MARGIN_M))
                upper = (None, None, height + GLOBAL_SURVEY_HEIGHT_MARGIN_M)
            if state.get('backend') == 'ego_planner' and lower is not None:
                self.robot.trajectory_bounds = dict(
                    origin=self.frame.position,
                    heading=self.frame.heading,
                    epoch=self.frame.epoch,
                    min_m=lower,
                    max_m=upper,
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

    @staticmethod
    def _check_camera(state: dict) -> None:
        # Only the gimbal camera depends on this feedback. Raw SDK frames
        # remain available for diagnosis, including while the camera is down.
        gimbal = state.get('gimbal') or {}
        if state.get('camera_source') != 'gimbal' or not gimbal.get('fault'):
            return
        reason = gimbal['fault']
        if reason == 'feedback_stale':
            raise RobotUnavailable('云台没有新鲜角度反馈，无法确认相机朝向', reason='gimbal_unavailable')
        pitch = gimbal.get('measured_pitch')
        angle = f'，实测 {math.degrees(pitch):.1f}°' if type(pitch) in (int, float) else ''
        issue = '角度越界' if reason == 'pitch_out_of_range' else '未到达指令角度'
        raise RobotUnavailable(f'云台{issue}{angle}，请检查云台回位', reason='gimbal_unavailable')

    async def observe(self, *, in_flight: bool = False) -> Observation:
        self.require('camera')
        before = None if in_flight else await self._localized()
        if before is not None:
            self._check_camera(before)
        camera_started = time.monotonic()
        jpeg, metadata = await self.robot.camera()
        request_s = time.monotonic() - camera_started
        state = await self._localized()
        self._check_camera(state)
        capture = metadata.get('capture_pose')
        stamp = metadata.get('stamp_s')
        if isinstance(capture, dict) and (
            capture.get('epoch') != state.get('odom_epoch') or capture.get('frame') != state.get('odom_frame')
        ):
            raise SkillError('camera pose does not match the current odometry frame and epoch')
        aligned = (
            isinstance(capture, dict) and type(stamp) in (int, float) and math.isfinite(stamp) and stamp > 0
        )
        if in_flight and not aligned:
            raise SkillError('moving observation lacks a capture-time pose in the current odometry epoch')
        pose = capture if aligned else state
        position = point3(pose['position'], 'position')
        height_source = 'odometry'
        live = self.navigation_position(state)
        if self.height_reference is not None:
            if aligned and capture.get('navigation_z_m') is not None:
                z = number(capture['navigation_z_m'], 'camera navigation height (m)')
                height_source = 'vision_capture'
            elif in_flight:
                raise SkillError('moving observation lacks a capture-time navigation height')
            else:
                # Legacy OWL images only carry raw PX4 z. Use a settled live
                # height on the flight datum, never substitute it while moving.
                z = live[2]
                height_source = 'vision_settled'
            position = (*position[:2], z)
        if before is not None and (not aligned or height_source == 'vision_settled'):
            if math.dist(live, self.navigation_position(before)) > 0.12:
                raise SkillError('robot moved during observation; capture again after settling')
            if abs(math.remainder(state['heading'] - before['heading'], 2 * math.pi)) > math.radians(12):
                raise SkillError('robot turned during observation')
        if not jpeg or len(jpeg) > 5_000_000:
            raise SkillError('invalid camera payload size')
        observation = Observation(
            jpeg,
            {
                **metadata,
                'height_source': height_source,
                'request_elapsed_s': round(request_s, 3),
                'gimbal_pitch_rad': metadata.get('depth_pitch_rad', state.get('gimbal_pitch')),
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
        local = await self.robot.local_map()
        if local.get('status') == 'ready' and self.frame is not None:
            if self.odom_frame is not None and local.get('frame_id') != self.odom_frame:
                raise RobotUnavailable(
                    'local map and odometry frames differ', reason='exploration_map_unavailable'
                )
            # OWL composes its map epoch from the SDK session and integer odometry epoch.
            if self.localization_session and isinstance(self.robot, SdkRobot) and 'epoch' in local:
                if local['epoch'] != f'{self.localization_session}:{self.frame.epoch}':
                    raise RobotUnavailable(
                        'local map session or epoch changed', reason='exploration_map_unavailable'
                    )
        return local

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

    async def validate_transit_successor(
        self, waypoint: Waypoint, earlier: dict
    ) -> tuple[WaypointPreview, dict]:
        local_map = await self.read_map()
        state = await self._localized(moving=True)
        start = self.navigation_position(state)
        target = self.frame.to_world(waypoint.offset)
        distance = math.dist(start, target)
        velocity = point3(state['linear_velocity'], 'velocity')
        horizontal_speed = math.hypot(*velocity[:2])
        forward = sum(v * (b - a) for v, a, b in zip(velocity[:2], start[:2], target[:2]))
        stamp = local_map.get('free_stamp_s')
        context = dict(
            session=state.get('localization_session'), frame=state['odom_frame'], epoch=state['odom_epoch']
        )
        age = state['odom_stamp_s'] - stamp if isinstance(stamp, (int, float)) else math.inf
        if (
            not context['session']
            or local_map.get('frame_id') != context['frame']
            or local_map.get('epoch') != f'{context["session"]}:{context["epoch"]}'
        ):
            raise UnconfirmedCorridor('successor map and live localization sessions differ')
        if not -0.05 <= age <= 0.45:
            raise UnconfirmedCorridor(f'successor free-space scan is stale ({age:.2f} s)')
        if (
            not self.mission.contains(waypoint.offset)
            or not self.mission.contains(self.frame.to_local(start))
            or not 0.25 <= distance <= self.mission.max_leg_m
        ):
            raise UnconfirmedCorridor(f'successor leg outside task bounds or range ({distance:.2f} m)')
        if self.motion_battery(state) <= self.profile.return_battery_threshold + 1e-7:
            raise UnconfirmedCorridor('return battery reserve reached before successor')
        if horizontal_speed < 0.10 or forward < 0.6 * horizontal_speed * distance:
            raise UnconfirmedCorridor(
                f'successor requires aligned forward motion (speed {horizontal_speed:.2f} m/s)'
            )
        try:
            free = FreeSpace.from_recent_maps(local_map, [earlier])
        except ValueError as exc:
            raise UnconfirmedCorridor(str(exc)) from exc
        if issue := free.corridor_issue(start, target, clearance_m=self.mission.clearance_m):
            raise UnconfirmedCorridor(issue)
        yaw = self.frame.world_yaw_rad(waypoint.yaw_deg)
        return WaypointPreview(target, yaw, 'ready', None, start), context

    async def verify_map(self) -> None:
        if self.requires_free_space:
            state = await self._localized()
            local_map = await self.read_exploration_map()
            if (
                local_map.get('status') == 'ready'
                and state.get('odom_frame')
                and local_map.get('frame_id') != state['odom_frame']
            ):
                raise RobotUnavailable(
                    'local map and odometry frames differ', reason='exploration_map_unavailable'
                )
            try:
                FreeSpace(local_map)
            except ValueError as exc:
                raise RobotUnavailable(str(exc), reason='exploration_map_unavailable') from exc

    async def wait_until_settled(self, *, survey: bool = False) -> dict | None:
        observer = None
        demo_observer = None
        if (self.height_reference or {}).get('source') == 'vision':
            from robot_sdk.hover_velocity import HoverVelocity
            from robot_sdk.turn_stability import TurnStability

            observer = HoverVelocity()
            demo_observer = TurnStability()
        started = time.monotonic()
        deadline = started + 2.8
        anchor = None
        since = started
        diagnostics = {}
        state = {}
        dual_turn = False
        demo_motion = {}
        global_hold = survey and self.limit_global_survey_height
        previous_sample = None
        max_gap = 0.0
        sample_count = 0
        last_reset = None
        while time.monotonic() < deadline:
            request_started = time.monotonic()
            state = await self._localized(moving=True)
            position = self.navigation_position(state)
            velocity = state.get('linear_velocity', state.get('velocity'))
            vx, vy, vz = point3(velocity, 'velocity') if isinstance(velocity, (list, tuple)) else (0, 0, 0)
            navigation = state.get('navigation') or {}
            stamp = time.monotonic()
            if demo_observer is not None:
                demo_motion = demo_observer.observe(state, stamp)
            if stamp >= deadline:
                break
            speed = math.hypot(vx, vy)
            moving = speed > 0.11 or abs(vz) > 0.15
            dual_turn = False
            if observer is not None and state.get('backend') == 'ego_planner':
                dual_turn = not survey
                diagnostics = observer.survey_motion(state, stamp - started, for_turn=dual_turn)
                moving = diagnostics['status'] != 'stable'
                # Repeated reads of a frozen pose must never count as a stable interval.
                stamp = diagnostics.get('stamp_s')
            diagnostics.update(raw_speed_mps=speed, vz_mps=vz)
            if survey:
                odom_stamp = state.get('odom_stamp_s')
                if isinstance(odom_stamp, (int, float)) and math.isfinite(odom_stamp):
                    diagnostics['odom_stamp_s'] = odom_stamp
                if global_hold:
                    received = time.monotonic()
                    if previous_sample is not None:
                        max_gap = max(max_gap, received - previous_sample)
                    previous_sample = received
                    sample_count += 1
                    if diagnostics.get('status') not in (None, 'stable', 'warming', 'drifting', 'moving'):
                        last_reset = diagnostics['status']
                    diagnostics.update(
                        sample_count=sample_count, max_gap_s=round(max_gap, 3), last_reset=last_reset
                    )
            if moving or navigation.get('state') in ('planning', 'executing'):
                anchor = None
            elif anchor is None or math.dist(anchor, position) > 0.06:
                anchor, since = position, stamp
            # EGO checks instantaneous horizontal speed again at dispatch. A biased
            # sample can delay submission without invalidating a stationary track.
            elif stamp - since >= 0.36 and (not dual_turn or speed <= 0.12):
                return diagnostics if survey else None
            # Include SDK round-trip time in the polling period. Adding another
            # full sleep can reset the dual-source observer on a healthy hold.
            delay = max(0.04, 0.12 - (time.monotonic() - request_started)) if global_hold else 0.12
            await asyncio.sleep(delay)
        diagnostics['demo_motion'] = demo_motion
        if (
            observer is not None
            and state.get('backend') == 'ego_planner'
            and state.get('turn_settle_action') == 'warn'
            and demo_motion.get('status') == 'holding'
        ):
            return dict(diagnostics, action='warn', reason='precision_settle_timeout')
        if survey:
            raise SurveyNotSettled(diagnostics)
        if dual_turn:
            raise TurnNotSettled('robot did not settle before the in-place turn', diagnostics=diagnostics)
        raise SkillError('robot did not settle before the in-place turn')

    async def preview(
        self,
        waypoint: Waypoint,
        *,
        turn_only: bool = False,
        returning: bool = False,
        recent_reverse: bool = False,
    ) -> WaypointPreview:
        """Read-only sandbox for one waypoint. EGO plans the actual path from live inputs."""
        self.require('waypoint')
        state = await self._localized(moving=True)
        if self.frame is None or not self.mission.contains(waypoint.offset):
            raise SkillError('waypoint outside the initialized mission frame')
        if 'flight' in self.profile.capabilities and not state.get('airborne'):
            raise SkillError('waypoint requires established flight')
        start = self.navigation_position(state)
        yaw = self.frame.world_yaw_rad(waypoint.yaw_deg)
        if turn_only:
            start = self.navigation_position(state)
            if not self.mission.contains(self.frame.to_local(start)):
                raise SkillError('in-place turn outside the mission bounds')
            return WaypointPreview(start, yaw, 'in_place', None)
        position = self.frame.to_world(waypoint.offset)
        if recent_reverse and self.limit_global_survey_height:
            # A blocked exploration may only retrace its latest verified leg.
            return await self._preview_flown_corridor(position, yaw, recent_reverse=True)
        bounded = isinstance(waypoint, BoundedReturn)
        ego_return = returning and state.get('backend') == 'ego_planner' and not bounded
        local = {}
        map_status, direct_clearance = 'unsupported', None
        if 'map3d' in self.profile.capabilities:
            local = await self.read_map() if ego_return else await self.read_exploration_map()
            map_status = local.get('status', 'unavailable')
            if map_status == 'ready':
                if state.get('odom_frame') and local.get('frame_id') != state['odom_frame']:
                    raise SkillError('local map and odometry frames differ')
                points = [point3(voxel, 'occupied voxel') for voxel in local.get('occupied', [])]
                endpoint_clearance = self.mission.clearance_m if bounded else 0.28
                if any(math.dist(position, voxel) < endpoint_clearance for voxel in points):
                    error = UnconfirmedCorridor if self.requires_free_space and not bounded else SkillError
                    raise error(f'waypoint {waypoint.id} is occupied in the local map')
                direct_clearance = min(
                    (segment_distance(voxel, start, position) for voxel in points), default=None
                )
        if bounded:
            self.require('map3d')
            if direct_clearance is not None and direct_clearance < self.mission.clearance_m:
                raise UnconfirmedCorridor(
                    f'return clearance {direct_clearance:.3f} m below {self.mission.clearance_m:.3f} m'
                )
            origin = await self._verify_free_leg(
                local, state, start, position, self.mission.clearance_m, bounded_return=waypoint
            )
            status = 'ego_return_segment' if waypoint.segmented else 'ego_live_return'
            return WaypointPreview(position, yaw, status, direct_clearance, origin)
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
            except UnconfirmedCorridor as issue:
                if returning:
                    return await self._preview_flown_corridor(position, yaw)
                if not recent_reverse:
                    raise
                try:
                    return await self._preview_flown_corridor(position, yaw, recent_reverse=True)
                except UnconfirmedCorridor as rejected:
                    raise issue from rejected
            return WaypointPreview(position, yaw, map_status, direct_clearance, origin)
        return WaypointPreview(position, yaw, map_status, direct_clearance)

    def remember_flown_corridor(
        self, preview: WaypointPreview, state: dict, *, partial: bool = False
    ) -> bool:
        if preview.verified_origin is None:
            return False
        reached = self.navigation_position(state)
        if (
            not partial
            and math.dist(reached, preview.position) > 0.15
            or segment_distance(reached, preview.verified_origin, preview.position) > self.profile.arrival_m
            or math.dist(reached, preview.verified_origin) < 0.05
        ):
            return False
        self._flown_corridors.append((preview.verified_origin, reached, time.monotonic()))
        return True

    async def _preview_flown_corridor(
        self, position: tuple, yaw: float, *, recent_reverse: bool = False
    ) -> WaypointPreview:
        local = await self.read_map()
        state = await self._localized(moving=True)
        start = self.navigation_position(state)
        if not self.profile.require_planner or (state.get('planner') or {}).get('ready') is not True:
            raise UnconfirmedCorridor('return through a flown corridor requires a live obstacle planner')
        if local.get('status') != 'ready' or (
            state.get('odom_frame') and local.get('frame_id') != state['odom_frame']
        ):
            raise UnconfirmedCorridor(
                'return through a flown corridor requires a fresh map in the odometry frame'
            )
        tolerance = self.profile.arrival_m
        if recent_reverse:
            # Reversals must nearly match both endpoints of a just-verified leg.
            # Fresh occupied and free-space streams remain required, even when some rays are missing.
            try:
                free = FreeSpace(local)
            except ValueError as exc:
                raise UnconfirmedCorridor(str(exc)) from exc
            now = time.monotonic()
            corridors = self._flown_corridors
            if self.limit_global_survey_height:
                corridors = corridors[-1:]
                stamp = local.get('free_stamp_s')
                occupied_stamp = local.get('stamp_s')
                odom = state.get('odom_stamp_s')
                if (
                    not self.localization_session
                    or not self.flight_owned
                    or local.get('epoch') != f'{self.localization_session}:{self.frame.epoch}'
                    or not isinstance(local.get('occupied'), list)
                    or state.get('mode') != 'OFFBOARD'
                    or state.get('armed') is not True
                    or state.get('airborne') is not True
                    or state.get('backend') != 'ego_planner'
                    or self.motion_battery(state) <= self.profile.return_battery_threshold + 1e-7
                    or not 0.25 <= math.dist(start, position) <= self.mission.max_leg_m
                    or not isinstance(stamp, (int, float))
                    or not isinstance(occupied_stamp, (int, float))
                    or not isinstance(odom, (int, float))
                    or not -0.05 <= odom - stamp <= 0.45
                    or not -0.05 <= odom - occupied_stamp <= 1.0
                ):
                    raise UnconfirmedCorridor(
                        'survey retreat requires a fresh scan and available flight reserve'
                    )
                frontier = self.survey_frontier
                departure = frontier.confirmed_departure(local, state, start) if frontier else None
                if departure is None or not free.recorded_slice_covers_leg(
                    start, position, departure[2], frontier.free
                ):
                    raise UnconfirmedCorridor('survey retreat left the observed flight-height slice')
            matches = any(
                0 <= now - stamp <= 12.0
                and math.dist(start, end) <= tolerance
                and math.dist(position, origin) <= tolerance
                for origin, end, stamp in corridors
            )
        else:
            matches = any(
                segment_distance(start, origin, end) <= 2 * tolerance
                and math.dist(position, origin) <= 2 * tolerance
                for origin, end, _ in self._flown_corridors
            )
        if not matches:
            raise UnconfirmedCorridor('no matching previously flown corridor for this return waypoint')
        clearance = min(
            (
                segment_distance(point3(voxel, 'occupied voxel'), start, position)
                for voxel in local.get('occupied', [])
            ),
            default=None,
        )
        minimum = self.mission.clearance_m + (tolerance if recent_reverse else 0.0)
        if clearance is not None and clearance < minimum:
            raise UnconfirmedCorridor('a current obstacle blocks the previously flown corridor')
        status = 'recent_reverse_live_planner' if recent_reverse else 'flown_corridor_live_planner'
        return WaypointPreview(position, yaw, status, clearance)

    def _check_return_departure(
        self, waypoint: BoundedReturn, state: dict, local: dict, start: tuple, position: tuple
    ) -> None:
        if (
            state.get('backend') != 'ego_planner'
            or state.get('mode') != 'OFFBOARD'
            or state.get('armed') is not True
            or state.get('airborne') is not True
            or (state.get('planner') or {}).get('ready') is not True
            or not self.mission.contains(self.frame.to_local(start))
        ):
            raise RobotUnavailable('bounded return requires controlled flight inside the mission bounds')
        if waypoint.segmented and math.dist(start, position) > self.mission.max_leg_m + 1e-7:
            raise SkillError('return segment exceeds the maximum leg from the measured position')
        if waypoint.retry and self.motion_battery(state) <= self.profile.return_battery_threshold + 1e-7:
            raise SkillError('insufficient reserve for a return replan')
        if isinstance(self.robot, SdkRobot):
            odom = state.get('odom_stamp_s')
            if (
                local.get('epoch') != f'{self.localization_session}:{self.frame.epoch}'
                or not isinstance(local.get('occupied'), list)
                or not isinstance(odom, (int, float))
                or not isinstance(local.get('free_stamp_s'), (int, float))
                or not isinstance(local.get('stamp_s'), (int, float))
                or not -0.05 <= odom - local['free_stamp_s'] <= 0.45
                or not -0.05 <= odom - local['stamp_s'] <= 1.0
            ):
                raise UnconfirmedCorridor('bounded return requires a fresh LiDAR scan')

    async def _verify_free_leg(
        self,
        local: dict,
        state: dict,
        start: tuple,
        position: tuple,
        clearance_m: float,
        *,
        bounded_return: BoundedReturn | None = None,
    ) -> tuple:
        recent = []
        for attempt in range(3):
            if bounded_return:
                # A free-space scan may wait for a cloud. Recheck the actual departure
                # pose and flight reserve after that wait, including on rescans.
                state = await self._localized(moving=True)
                start = self.navigation_position(state)
                self._check_return_departure(bounded_return, state, local, start, position)
            if state.get('odom_frame') and local.get('frame_id') != state['odom_frame']:
                raise SkillError('local map and odometry frames differ')
            try:
                free = FreeSpace.from_recent_maps(local, recent)
            except ValueError as exc:
                raise UnconfirmedCorridor(str(exc), free_stamp_s=local.get('free_stamp_s')) from exc
            departure = None
            if self.survey_frontier is not None and self.limit_global_survey_height:
                departure = self.survey_frontier.confirmed_departure(local, state, start)
            issue = free.corridor_issue(start, position, clearance_m=clearance_m, departure_cell=departure)
            if issue is None:
                return start
            if attempt < 2:
                recent.append(local)
                await asyncio.sleep(0.15)
                if not bounded_return:
                    state = await self._localized(moving=True)
                    start = self.navigation_position(state)
                local = await self.read_map()
        raise UnconfirmedCorridor(issue, free_stamp_s=local.get('free_stamp_s'))

    async def preview_return_recovery(
        self, route: list[tuple[float, float, float]], *, allow_progress: bool = True
    ) -> tuple[list[Waypoint], bool]:
        """Try a verified shortcut or a local detour to the next return waypoint."""
        max_leg, clearance = self.mission.max_leg_m, self.mission.clearance_m
        recent = []
        for _ in range(3):
            state = await self._localized(moving=True)
            start = self.navigation_position(state)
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
        self,
        position: tuple[float, float, float],
        yaw: float,
        *,
        turn_only: bool = False,
        transit: bool = False,
    ) -> dict:
        self.motion_attempted = True
        if turn_only:
            return await self.robot.goal(position, yaw, turn_only=True)
        if self.maps is not None and self.maps.reference is not None:
            await self._localized(moving=True)
            context = dict(zip(('session', 'frame', 'epoch'), self.maps.context))
            options = {'map_context': context}
        else:
            options = {}
        if transit:
            options['arrival_mode'] = 'transit'
        goal = await self.robot.goal(position, yaw, **options)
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
        handover=None,
        timeout_s: float | None = None,
        view_height_tolerance_m: float = 0.15,
    ) -> dict:
        timeout = self.profile.timeout_s if timeout_s is None else timeout_s
        pause = _TurnPause(time.monotonic())
        deadline = pause.started + timeout
        settled_since = None
        anchor = None
        while time.monotonic() < deadline + pause.credit_s:
            state = await self._localized(moving=True)
            if 'flight' in self.profile.capabilities and not state.get('airborne'):
                raise RobotUnavailable('flight ended during waypoint execution')
            navigation = state.get('navigation') or {}
            if handover and (successor := await handover(goal, state)) is not None:
                goal, position, yaw = successor
                pause = _TurnPause(time.monotonic())
                deadline = pause.started + timeout
            measured = self.navigation_position(state)
            if pause.observe(goal, navigation, time.monotonic()):
                # A protective hold is not arrival, even when close to the desired view.
                anchor = settled_since = None
                await asyncio.sleep(0.16)
                continue
            distance = math.dist(measured, position)
            yaw_error = abs(math.remainder(state['heading'] - yaw, 2 * math.pi))
            if on_approach and distance < 0.15 and yaw_error < math.radians(8):
                on_approach()
                on_approach = None
            if goal.get('id') and navigation.get('id') == goal['id']:
                if navigation.get('state') in ('failed', 'cancelled', 'superseded'):
                    if (
                        self.limit_global_survey_height
                        and navigation['state'] == 'failed'
                        and navigation.get('failure_reason') == 'survey_height_plan_rejected'
                    ):
                        raise SurveyPlanRejected(navigation)
                    if (
                        navigation['state'] == 'failed'
                        and navigation.get('failure_reason') == 'mission_bounds_plan_rejected'
                    ):
                        raise PlanBoundsRejected(navigation)
                    if navigation.get('failure_reason') in (
                        'trajectory_bounds_violation',
                        'localization_unavailable',
                    ):
                        raise RobotUnavailable(
                            navigation.get('error') or navigation['state'],
                            reason=navigation['failure_reason'],
                        )
                    raise SkillError(navigation.get('error') or navigation['state'])
                if navigation.get('state') == 'arrived':
                    return compact_state(state)
                if reconsider and navigation.get('state') == 'executing':
                    replacement = await reconsider(goal, state)
                    if replacement is not None:
                        goal, position, yaw = replacement
                        pause = _TurnPause(time.monotonic())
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
        if pause.credit_s:
            raise SkillError(
                f'waypoint did not settle before its deadline (turn pause credit {pause.credit_s:.2f}s)'
            )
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
        x, y, z = self.navigation_position(state)
        if self.height_reference is not None:
            z = self.frame.position[2]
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
        if isinstance(self.robot, SdkRobot):
            await self.robot.verify_trajectory_bounds()
        state = await self._localized(moving=True)
        if state.get('armed') is not False or state.get('grounded') is not True:
            raise SkillError('takeoff requires a disarmed aircraft on the ground')
        self._check_camera(state)
        clearance = await self.verify_takeoff_clearance(state)
        self.flight_owned = self.motion_attempted = True
        result = await self._job('takeoff', 30, height_m=self.mission.takeoff_height)
        if self.height_reference is not None:
            reference = result.get('height_reference')
            if (
                not isinstance(reference, dict)
                or not reference.get('ready')
                or (reference.get('frame'), reference.get('epoch'))
                != (self.height_reference['frame'], self.frame.epoch)
            ):
                raise RobotUnavailable(
                    'takeoff lost the surveyed height reference', reason='localization_unavailable'
                )
            z = number(reference.get('ground_z_m'), 'takeoff ground height reference')
            self.height_reference = reference
            self.frame = MissionFrame((*self.frame.position[:2], z), self.frame.heading, self.frame.epoch)
            if isinstance(self.robot, SdkRobot) and self.robot.trajectory_bounds is not None:
                self.robot.trajectory_bounds['origin'] = self.frame.position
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
