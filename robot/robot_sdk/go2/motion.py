"""Bounded planar jobs and one exclusive writer for the Go2 avoidance service."""

import math
import re
import threading
import time
import uuid

from .background_map import BackgroundMap
from .navigation import (
    DestinationOccupied,
    GroundGrid,
    NoGroundPath,
    NoObservedCorridor,
    NoStartSpace,
    NoTurnSpace,
    inside_region,
)
from .recovery import BRAKE_RESERVE_S, find_recovery, recovery_safe
from .terminal import TerminalPose


def motion_limits(raw=None):
    raw = {} if raw is None else raw
    defaults = dict(
        max_speed_m_s=0.30,
        max_yaw_rate_rad_s=0.52,
        min_speed_m_s=0.0,
        min_yaw_rate_rad_s=0.0,
        acceleration_m_s2=0.60,
    )
    caps = dict(
        max_speed_m_s=1.0,
        max_yaw_rate_rad_s=math.radians(60),
        min_speed_m_s=0.22,
        min_yaw_rate_rad_s=0.52,
        acceleration_m_s2=1.0,
    )
    if not isinstance(raw, dict) or set(raw) - set(defaults):
        raise ValueError('invalid Go2 motion limits')
    result = {key: number(raw.get(key, value), caps[key]) for key, value in defaults.items()}
    if (
        not 0 < result['max_speed_m_s']
        or not 0 < result['max_yaw_rate_rad_s']
        or not 0 < result['acceleration_m_s2']
        or min(result.values()) < 0
        or result['min_speed_m_s'] > result['max_speed_m_s']
        or result['min_yaw_rate_rad_s'] > result['max_yaw_rate_rad_s']
    ):
        raise ValueError('inconsistent Go2 motion limits')
    return result


def ramp(previous, desired, dt, limits):
    # Arrival, cancellation and obstacle stops bypass the acceleration ramp.
    if desired == (0.0, 0.0, 0.0):
        return desired
    if desired[:2] == (0.0, 0.0):
        previous = (0.0, 0.0, previous[2])
    if desired[2] == 0.0:
        previous = (previous[0], previous[1], 0.0)
    dx, dy = desired[0] - previous[0], desired[1] - previous[1]
    delta = math.hypot(dx, dy)
    # A slow planning tick must not hold an old high forward speed while braking.
    dt = min(0.1, max(0.0, dt))
    fraction = min(1.0, limits['acceleration_m_s2'] * dt / max(1e-9, delta))
    if math.hypot(*desired[:2]) < math.hypot(*previous[:2]):
        fraction = 1.0
    step = math.radians(100) * dt
    yaw_delta = max(-step, min(step, desired[2] - previous[2]))
    if fraction == 1.0:
        return desired[0], desired[1], previous[2] + yaw_delta
    return previous[0] + dx * fraction, previous[1] + dy * fraction, previous[2] + yaw_delta


def number(value, limit):
    if type(value) not in (float, int) or not math.isfinite(value) or abs(value) > limit:
        raise ValueError('invalid or out-of-bounds motion parameter')
    return float(value)


def context(s):
    return dict(session=s['localization_session'], frame=s['odom_frame'], epoch=s['odom_epoch'])


def stationary(s):
    if 'measured_velocity_world' not in s:
        return True
    measured = s['measured_velocity_world']
    if not measured or math.hypot(*measured[:2]) > 0.025 or abs(measured[2]) > 0.045:
        return False
    sport = s.get('sport_velocity_m_s')
    return (not sport or math.hypot(*sport[:2]) <= 0.04) and abs(s.get('sport_yaw_rate_rad_s') or 0) <= 0.07


def target(s, op, p):
    """Absolute target in the live odometry frame. Body axes are forward, left, CCW."""
    x, y, _ = s['position']
    a = s['heading']
    fields = {
        'goto': {'x', 'y', 'z', 'yaw', 'frame', 'rolling'},
        'move_by': {'dx', 'dy', 'dz', 'frame'},
        'rotate': {'dyaw'},
        'set_yaw': {'yaw'},
    }
    if op not in fields or set(p) - fields[op] - {'map_context', 'timeout_s', 'motion_timeout_s', 'region'}:
        raise ValueError('unsupported Go2 command or parameters')
    if p.get('map_context') is not None and p['map_context'] != context(s):
        raise ValueError('localization context changed')
    if op == 'goto':
        if type(p.get('rolling', False)) is not bool:
            raise ValueError('invalid rolling navigation flag')
        if p.get('frame', 'world') != 'world' or p.get('z') is not None:
            raise ValueError('Go2 uses planar odometry goals')
        x, y = number(p.get('x'), 1000), number(p.get('y'), 1000)
        a = a if p.get('yaw') is None else number(p['yaw'], math.tau)
    elif op == 'move_by':
        dx, dy = number(p.get('dx'), 5), number(p.get('dy'), 5)
        if number(p.get('dz', 0), 0) or p.get('frame', 'body') != 'body':
            raise ValueError('Go2 offsets must be planar and body-relative')
        x += math.cos(a) * dx - math.sin(a) * dy
        y += math.sin(a) * dx + math.cos(a) * dy
    elif op == 'rotate':
        a += number(p.get('dyaw'), math.pi)
    else:
        a = number(p.get('yaw'), math.tau)
    # A fixed 5 m goal may be a few cm farther away after standing sway.
    # Only the checked rolling planner gets that admission tolerance.
    leg_limit = 8.0 if op == 'goto' and p.get('rolling') else 5.000001
    if math.hypot(x - s['position'][0], y - s['position'][1]) > leg_limit:
        raise ValueError('Go2 leg exceeds 5 m')
    region = p.get('region')
    if region is not None:
        if (
            not isinstance(region, (list, tuple))
            or len(region) != 7
            or not all(type(n) in (float, int) and math.isfinite(n) for n in region)
            or not inside_region((x, y), region)
            or not inside_region(s['position'], region)
        ):
            raise ValueError('invalid or out-of-bounds Go2 exploration region')
    return x, y, math.remainder(a, math.tau)


def steer(s, goal, velocity, limits, *, final, steering):
    """Track the segment in world XY while steering the body toward travel."""
    x, y, _ = s['position']
    dx, dy = goal[0] - x, goal[1] - y
    distance = math.hypot(dx, dy)
    facing = math.remainder(math.atan2(dy, dx) - s['heading'], math.tau)
    if distance > 0.18 and abs(facing) >= math.pi / 2:
        # A goal behind the robot needs a turn only until it enters the
        # forward half-plane. Never walk backwards to chase a distant goal.
        rate = min(limits['max_yaw_rate_rad_s'], 2.5 * abs(facing))
        return (0.0, 0.0, math.copysign(rate, facing)), abs(facing) * 0.15
    error = facing
    if final and distance < 0.50:
        # Suppress a noisy/reversed path bearing near the target, including
        # small XY corrections after a final yaw adjustment.
        terminal = math.remainder(goal[2] - s['heading'], math.tau)
        blend = min(1.0, (0.50 - distance) / 0.32)
        error = math.remainder(facing + blend * math.remainder(terminal - facing, math.tau), math.tau)
    elif distance <= 0.18:
        error = 0.0
    if abs(error) < (0.035 if steering else 0.075):
        return velocity, distance
    rate = min(limits['max_yaw_rate_rad_s'], max(limits['min_yaw_rate_rad_s'], 2.5 * abs(error)))
    return (velocity[0], velocity[1], math.copysign(rate, error)), distance


def aligning(s, goal, op, correcting_yaw, translating=False, approach_m=0.045):
    # A pivot can shift the body centre by several centimetres. Finish the
    # heading correction first, then re-evaluate XY before declaring arrival.
    return (
        op in ('rotate', 'set_yaw')
        or math.dist(s['position'][:2], goal[:2]) <= (approach_m if translating else 0.065)
        or (correcting_yaw and abs(math.remainder(goal[2] - s['heading'], math.tau)) > 0.025)
    )


def differential_drive(s, goal, limits, previous=(0, 0, 0), phase=None):
    """Use forward speed and yaw, with backing for closely aligned rear goals."""
    dx, dy = goal[0] - s['position'][0], goal[1] - s['position'][1]
    distance = math.hypot(dx, dy)
    facing = math.remainder(math.atan2(dy, dx) - s['heading'], math.tau)
    near = distance <= (0.020 if previous[0] else 0.045)
    finishing = phase == 'final_turn'
    if near or finishing:
        v, error = drive(s, (*s['position'][:2], goal[2]), turn_only=True, limits=limits, correcting_yaw=True)
        if previous[2] * v[2] < 0 and abs(math.remainder(goal[2] - s['heading'], math.tau)) <= 0.045:
            v, error = (0.0, 0.0, 0.0), 0.0
        return v, error, 'final_turn'
    reverse = distance <= 0.35 and abs(facing) >= math.radians(125)
    if reverse:
        facing = math.remainder(facing + math.pi, math.tau)
    if abs(facing) > math.radians(55):
        v, error = drive(s, (*s['position'][:2], s['heading'] + facing), turn_only=True, limits=limits)
        return v, error, 'path_turn'
    speed = min(limits['max_speed_m_s'], max(limits['min_speed_m_s'], 1.1 * distance))
    speed = max(limits['min_speed_m_s'], speed * max(0.15, math.cos(facing) ** 2))
    rate = (
        0
        if abs(facing) < 0.035
        else math.copysign(
            min(limits['max_yaw_rate_rad_s'], max(limits['min_yaw_rate_rad_s'], 2.5 * abs(facing))), facing
        )
    )
    return ((-speed if reverse else speed), 0.0, rate), distance, 'steer' if rate else 'translate'


def drive(
    s, goal, *, turn_only=False, limits=None, correcting_yaw=False, translating=False, approach_m=0.045
):
    limits = motion_limits() if limits is None else limits
    x, y, _ = s['position']
    dx, dy = goal[0] - x, goal[1] - y
    a = s['heading']
    dist = math.hypot(dx, dy)
    error = math.remainder(goal[2] - a, math.tau)
    # Body-relative translations hold heading. Waypoints add yaw in steer().
    if turn_only and dist > 0.15:
        raise ValueError('Go2 translated during an in-place turn')
    if not turn_only and dist > (approach_m if translating else 0.065):
        speed = min(limits['max_speed_m_s'], max(limits['min_speed_m_s'], 1.1 * dist))
        gain = speed / dist
        return (
            gain * (math.cos(a) * dx + math.sin(a) * dy),
            gain * (-math.sin(a) * dx + math.cos(a) * dy),
            0.0,
        ), dist + abs(error) * 0.15
    if abs(error) > (0.010 if correcting_yaw else 0.045):
        rate = min(limits['max_yaw_rate_rad_s'], max(limits['min_yaw_rate_rad_s'], 1.6 * abs(error)))
        return (0.0, 0.0, math.copysign(rate, error)), abs(error) * 0.15
    return (0.0, 0.0, 0.0), 0.0


def blocked(s, *, minimum_battery_fraction=0.25):
    if not s['localisation_ok'] or not s['lidar_ok']:
        return '定位或激光雷达数据已过期'
    if not s['avoidance_enabled'] or s['mode'] != 'mcf':
        return '未确认原厂避障服务及 MCF 模式'
    if not 0.20 <= (s['body_height_m'] or 0) <= 0.50:
        return '请先确认机器狗已站立'
    missing = s.get('bms_status') == 'no_cell_voltage'
    if not (missing and s.get('battery_telemetry_override_active')):
        if missing:
            if s.get('battery_telemetry_override_requested'):
                if s.get('battery_telemetry_override_remaining_s', 0) <= 0:
                    return '本次电池遥测临时放行已到期'
                voltage = s.get('supply_voltage_v')
                if type(voltage) not in (int, float) or not math.isfinite(voltage):
                    return '主电源电压遥测失效，停止本次临时测试'
                if voltage < 28:
                    return '主电源电压低于本次测试的 28V 门槛'
            return '电池遥测无效，所有电芯电压为空或为零'
        if s['battery_fraction'] is None or not 0 <= s['battery_fraction'] <= 1:
            return '电池遥测失效'
        if s['battery_fraction'] < minimum_battery_fraction:
            return f'电量不足 {minimum_battery_fraction:.0%}'
    temps = s['motor_temperatures_c']
    if len(temps) != 12 or not all(0 < t < 60 for t in temps):
        return '关节温度缺失或达到本项目 60°C 限制'
    if (
        s['motor_modes'] != [1] * 12
        or len(s['joint_torques_nm']) != 12
        or max(map(abs, s['joint_torques_nm'])) < 0.5
    ):
        return '关节未就绪或未检测到支撑力矩'
    if len(s['roll_pitch_deg']) != 2 or max(map(abs, s['roll_pitch_deg'])) > 15:
        return '姿态无效或机身倾角超过 15°'
    if s['sport_code'] not in (100, 1005, 1013, 2007):
        return 'MCF 状态未通过行走检查，请用原厂遥控器核实'


class Controller:
    """Admission, ownership, heartbeat and stop share a lock with last-mile velocity writes."""

    def __init__(
        self,
        hardware,
        allow_motion=False,
        limits=None,
        navigation=None,
        *,
        battery_telemetry_override=False,
        battery_telemetry_override_ttl_s=180,
        drive_model='holonomic',
        background_mapping=False,
        minimum_battery_fraction=0.25,
    ):
        self.hw = hardware
        self.allow_motion = allow_motion is True
        self.limits = motion_limits(limits)
        if (
            type(minimum_battery_fraction) not in (int, float)
            or not 0.20 <= minimum_battery_fraction <= 0.25
            or (minimum_battery_fraction < 0.25 and self.limits['max_speed_m_s'] > 0.28)
        ):
            raise ValueError('Go2 battery floor must be 20–25%; below 25% requires speed <= 0.28 m/s')
        self.minimum_battery_fraction = minimum_battery_fraction
        if drive_model not in ('holonomic', 'differential'):
            raise ValueError('invalid Go2 drive model')
        self.drive_model = drive_model
        if type(battery_telemetry_override) is not bool:
            raise ValueError('invalid battery telemetry override')
        if (
            type(battery_telemetry_override_ttl_s) not in (int, float)
            or not 1 <= battery_telemetry_override_ttl_s <= 360
        ):
            raise ValueError('invalid battery telemetry override duration')
        if battery_telemetry_override and self.limits['max_speed_m_s'] > 0.28:
            raise ValueError('battery telemetry override is limited to 0.28 m/s')
        self.battery_override_until = (
            time.monotonic() + battery_telemetry_override_ttl_s if battery_telemetry_override else None
        )
        nav = {} if navigation is None else navigation
        if not isinstance(nav, dict) or set(nav) - {
            'enabled',
            'cell_m',
            'clearance_m',
            'side_clearance_m',
            'max_path_length_m',
            'obstacle_height_min_m',
            'obstacle_height_max_m',
            'ground_clearance_m',
            'footprint_mode',
        }:
            raise ValueError('invalid Go2 navigation settings')
        if type(nav.get('enabled', False)) is not bool:
            raise ValueError('invalid Go2 navigation.enabled')
        self.path_limit_m = number(nav.get('max_path_length_m', 8.0), 200.0)
        if self.path_limit_m < 1:
            raise ValueError('invalid Go2 path length limit')
        self.grid_options = {k: v for k, v in nav.items() if k not in ('enabled', 'max_path_length_m')}
        self.grid = GroundGrid(**self.grid_options) if nav.get('enabled') else None
        self.grid_at, self.grid_error = -math.inf, None
        self.ground_supported = False
        self.lock = threading.RLock()
        self.watch_lock = threading.RLock()
        self.owner = self.watch = self.intent = self.current = self.fault = None
        self.revoked = set()
        self.jobs = {}
        self.navigation = {}
        self.closing = False
        self.worker = None
        self.guard_failure = None
        self.link_at = time.monotonic()
        self.last_motion = ((0.0, 0.0, 0.0), time.monotonic())
        self.control_stop_reason = None
        self.guard_done = threading.Event()
        self.guard_thread = threading.Thread(target=self._guard, daemon=True)
        self.guard_thread.start()
        self.mapping = (
            BackgroundMap(hardware, self.grid_options) if background_mapping and self.grid else None
        )
        self.mapping_sequence = -1
        self.mapping_processing_s = 0.0
        self.last_move_s = 0.0

    def _stop_now(self, reason=None):
        """Caller holds watch_lock; stop is independent of the planning lock."""
        self.intent = 'stop'
        task = self.current
        if task is None:
            return
        if reason:
            task['guard_stop_reason'] = reason
            self.control_stop_reason = reason
        task['stop'] = True
        if task.get('released'):
            return
        try:
            self.hw.move(0.0, 0.0, 0.0)
            self.last_motion = ((0.0, 0.0, 0.0), time.monotonic())
        except Exception as exc:
            self.fault = 'Stop unconfirmed: ' + str(exc)

    def _guard(self):
        while not self.guard_done.wait(0.05):
            with self.watch_lock:
                task = self.current
                if task is None or task.get('stop') or self.intent or self.closing:
                    continue
                now = time.monotonic()
                reason = None
                if self.watch is not None and now - self.watch['time'] > 1.5:
                    reason = 'control heartbeat expired'
                elif now - self.link_at > 1.5:
                    reason = 'SSH heartbeat expired'
                elif any(self.last_motion[0]) and now - self.last_motion[1] > 0.8:
                    reason = 'validated motion command window expired'
                if reason:
                    self._stop_now(reason)

    def _move_checked(self, task, velocity):
        with self.watch_lock:
            if any(velocity) and (
                task['stop']
                or self.closing
                or self.intent
                or task['owner'] != self.owner
                or self._expired()
                or time.monotonic() - self.link_at > 1.5
            ):
                raise ValueError(
                    task.get('guard_stop_reason') or 'control link unavailable or ownership changed'
                )
            sent_at = time.monotonic()
            self.hw.move(*velocity)
            self.last_move_s = time.monotonic() - sent_at
            self.last_motion = tuple(velocity), sent_at

    def state(self):
        with self.lock:
            s = self.hw.state()
            supported = 0.20 <= (s.get('body_height_m') or 0.0) <= 0.50
            if self.grid and supported != self.ground_supported:
                self.grid = GroundGrid(**self.grid_options)
                self.grid_at, self.grid_error = -math.inf, None
            self.ground_supported = supported
            interval = 0.12 if self.current else 0.25
            if self.grid and supported and self.mapping:
                sequence, view, error, cost = self.mapping.latest()
                if sequence != self.mapping_sequence and view is not None:
                    self.grid = view
                    self.mapping_sequence = sequence
                self.mapping_processing_s = cost
                self.grid_error = error
            if self.grid and supported and not self.mapping and time.monotonic() - self.grid_at >= interval:
                try:
                    expected = (s['localization_session'], s['odom_frame'], s['odom_epoch'])
                    if not self.current and self.grid.context not in (None, expected):
                        self.grid = GroundGrid(**self.grid_options)
                    self.grid.update(self.hw.frame())
                    self.grid_error = (
                        (self.grid.warning or 'validated ground scan is stale')
                        if time.monotonic() - self.grid.accepted_at > 0.6
                        else None
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    self.grid_error = str(exc)
                self.grid_at = time.monotonic()
                # Use the pose after processing the cloud, especially near a stop.
                s = self.hw.state()
            if self.grid and supported and time.monotonic() - self.grid.accepted_at > 0.6:
                self.grid_error = self.grid_error or 'validated ground scan is stale'
            if self.grid and supported and s.get('localisation_ok') and s.get('position'):
                self.grid.mark_support(s['position'])
                if self.mapping:
                    self.mapping.note_support(
                        s['position'], (s['localization_session'], s['odom_frame'], s['odom_epoch'])
                    )
            # An explicitly authorized short test may tolerate the known all-zero
            # BMS fault. Keep raw BMS data, real low charge and all other guards.
            s.pop('battery_telemetry_override_active', None)
            s['battery_telemetry_override_requested'] = self.battery_override_until is not None
            if self.battery_override_until is not None:
                voltage = s.get('supply_voltage_v')
                s['battery_telemetry_override_active'] = (
                    s.get('bms_status') == 'no_cell_voltage'
                    and time.monotonic() < self.battery_override_until
                    and type(voltage) in (int, float)
                    and math.isfinite(voltage)
                    and voltage >= 28.0
                )
                s['battery_telemetry_override_remaining_s'] = max(
                    0.0, self.battery_override_until - time.monotonic()
                )
            reason = (
                self.fault
                or blocked(s, minimum_battery_fraction=self.minimum_battery_fraction)
                or self.grid_error
                or ('只读连接' if not self.allow_motion else None)
            )
            return dict(
                s,
                allow_motion=self.allow_motion,
                minimum_battery_fraction=self.minimum_battery_fraction,
                motion_ready=not reason,
                motion_blocked=reason,
                motion_active=self.current is not None,
                navigation=dict(self.navigation),
                motion_limits=dict(self.limits),
                control_mode='waypoint_velocity_closed_loop',
                drive_model=self.drive_model,
                path_planning=self.grid is not None,
                rolling_navigation=self.grid is not None and self.grid.side_clearance_m is not None,
                max_path_length_m=self.path_limit_m,
                motion_rpc_s=self.last_move_s,
                mapping_processing_s=self.mapping_processing_s,
                background_mapping=self.mapping is not None,
                ground_grid=dict(
                    free=len(self.grid.free),
                    occupied=len(self.grid.occupied),
                    error=self.grid_error,
                    rejected_scans=self.grid.rejected_scans,
                    generation=self.grid.generation,
                    scan_stamp_s=self.grid.stamp,
                    warning=self.grid.warning,
                    support=self.grid.footprint_diagnostics(s['position']) if s.get('position') else None,
                    side_clearance_m=self.grid.side_clearance_m,
                    obstacle_height_offsets_m=[
                        self.grid.obstacle_height_min_m,
                        self.grid.obstacle_height_max_m,
                    ],
                    ground_clearance_m=self.grid.ground_clearance_m,
                    footprint_mode=self.grid.footprint_mode,
                    height_filter=dict(self.grid.height_filter),
                    body_clear=self.grid.swept_clear(s['position'], s['position'], s['heading'])
                    if s.get('position') and s.get('heading') is not None
                    else False,
                )
                if self.grid
                else None,
                velocity={'active': self.current is not None and self.current['op'] == 'velocity'},
            )

    def _expired(self):
        with self.watch_lock:
            return self.watch is not None and time.monotonic() - self.watch['time'] > 1.5

    def preview(self, x, y, *, fixed=False):
        with self.lock:
            if self.current is not None:
                raise ValueError('ground preview requires a stopped robot')
            s = self.state()
            reason = blocked(s, minimum_battery_fraction=self.minimum_battery_fraction)
            if not self.grid or reason or self.grid_error:
                raise ValueError(self.grid_error or reason or 'ground path planner disabled')
            goal = number(x, 1000), number(y, 1000)
            if math.dist(s['position'][:2], goal) > 5:
                raise ValueError('Go2 leg exceeds 5 m')
            route = self.grid.plan(s['position'], goal, fixed_heading=s['heading'] if fixed else None)
            return dict(
                status='ready',
                position=s['position'],
                target=list(goal),
                route=route,
                context=context(s),
                stamp_s=self.grid.stamp,
                clearance_m=self.grid.clearance_m,
                side_clearance_m=self.grid.side_clearance_m,
                fixed_heading=fixed,
            )

    def _cancel(self):
        task = self.current
        if task:
            task['stop'] = True

    def operator(self, owner, action, sequence=None):
        if not isinstance(owner, str) or not re.fullmatch('[a-f0-9]{32}', owner):
            raise ValueError('invalid owner')
        if action in ('link_beat', 'stop'):
            received_at = time.monotonic()
            with self.watch_lock:
                if owner != self.owner:
                    if self.owner is None and action == 'stop':
                        self.revoked.add(owner)
                        return dict(phase='idle')
                    raise ValueError('wrong Go2 owner')
                if action == 'stop':
                    self._stop_now()
                else:
                    if self.watch is not None and received_at - self.watch['time'] > 1.5:
                        self._stop_now('control heartbeat expired')
                    if (
                        not self.watch
                        or self.intent
                        or self.closing
                        or type(sequence) is not int
                        or sequence <= self.watch['sequence']
                    ):
                        raise ValueError('invalid or expired heartbeat')
                    self.watch.update(time=received_at, sequence=sequence)
                return dict(
                    phase='unverified'
                    if self.fault
                    else 'stopping'
                    if self.intent and self.current
                    else 'stopped'
                    if self.intent
                    else 'running',
                    error=self.fault,
                    link_watch=dict(expired=self._expired(), sequence=(self.watch or {}).get('sequence', 0)),
                )
        with self.lock, self.watch_lock:
            if action == 'acquire' and self.owner is None:
                if self.current or owner in self.revoked or self.fault:
                    raise ValueError('Go2 busy, faulted or run revoked')
                self.owner = owner
            if owner != self.owner:
                if self.owner is None and action in ('stop', 'release', 'status'):
                    if action != 'status':
                        self.revoked.add(owner)
                    return dict(phase='idle')
                raise ValueError('wrong Go2 owner')
            if self._expired():
                self.intent = 'stop'
                self._cancel()
            if action == 'link_watch' and self.watch is None:
                self.watch = {'time': time.monotonic(), 'sequence': 0}
            elif action == 'link_beat':
                if (
                    not self.watch
                    or self.intent
                    or type(sequence) is not int
                    or sequence <= self.watch['sequence']
                ):
                    raise ValueError('invalid or expired heartbeat')
                self.watch.update(time=time.monotonic(), sequence=sequence)
            elif action == 'release':
                if self.current or self.fault:
                    raise ValueError('Go2 still moving or handover unconfirmed')
                self.revoked.add(owner)
                self.owner = self.watch = self.intent = None
            elif action == 'stop':
                self.intent = 'stop'
                self._cancel()
            elif action not in ('acquire', 'link_watch', 'status'):
                raise ValueError('unknown ground operator action')
            phase = 'running' if self.owner else 'idle'
            if self.intent:
                phase = 'stopping' if self.current else 'stopped'
            return dict(
                phase='unverified' if self.fault else phase,
                error=self.fault,
                link_watch=dict(expired=self._expired(), sequence=(self.watch or {}).get('sequence', 0)),
            )

    def stop(self, owner, expected=None):
        with self.watch_lock:
            if self.owner != owner:
                raise ValueError('wrong Go2 owner')
            task = self.current
            if expected is not None and (not task or task['id'] != expected):
                return False
            self._cancel()
            if task and not task.get('released'):
                self.hw.move(0.0, 0.0, 0.0)
                self.last_motion = ((0.0, 0.0, 0.0), time.monotonic())
            return True

    def _check(self, owner):
        if (
            owner != self.owner
            or self.intent
            or self.closing
            or self._expired()
            or (owner and (not self.watch or not self.watch['sequence']))
            or time.monotonic() - self.link_at > 1.5
        ):
            raise ValueError('control link unavailable or ownership changed')
        state = self.state()
        if not state['motion_ready']:
            self.guard_failure = {
                k: state.get(k)
                for k in (
                    'motion_blocked',
                    'supply_voltage_v',
                    'bms_status',
                    'battery_fraction',
                    'battery_telemetry_override_active',
                    'battery_telemetry_override_remaining_s',
                    'odom_stamp_s',
                    'motor_temperatures_c',
                )
            }
            raise ValueError(state['motion_blocked'])
        return state

    def submit(self, owner, op, p):
        with self.lock:
            s = self._check(owner)
            now = time.monotonic()
            if op == 'velocity':
                if (
                    p.get('frame', 'body') != 'body'
                    or number(p.get('vz', 0), 0)
                    or set(p) - {'vx', 'vy', 'vz', 'yaw_rate', 'frame', 'timeout_s'}
                ):
                    raise ValueError('only planar body velocity is supported')
                v = (
                    number(p.get('vx'), self.limits['max_speed_m_s']),
                    number(p.get('vy'), self.limits['max_speed_m_s']),
                    number(p.get('yaw_rate', 0), self.limits['max_yaw_rate_rad_s']),
                )
                duration = number(0.45 if p.get('timeout_s') is None else p['timeout_s'], 0.65)
                if math.hypot(*v[:2]) > self.limits['max_speed_m_s'] + 1e-6 or duration <= 0:
                    raise ValueError('invalid velocity or deadline')
                if self.drive_model == 'differential' and v[1]:
                    raise ValueError('differential Go2 does not support lateral velocity')
                if self.current and self.current['op'] == 'velocity' and not self.current['stop']:
                    self.current.update(velocity=v, deadline=now + duration)
                    return dict(self.current['job'])
                goal = None
            else:
                goal = target(s, op, p)
                if p.get('rolling') and not s['rolling_navigation']:
                    raise ValueError('rolling navigation requires onboard footprint checks')
                v = None
                duration = number(p.get('motion_timeout_s', p.get('timeout_s', 45)), 300)
                if duration <= 0:
                    raise ValueError('invalid deadline')
            if self.current:
                raise ValueError('motion already active')
            key = uuid.uuid4().hex
            self.guard_failure = None
            job = dict(id=key, op=op, status='running', motion_timeout_s=duration)
            if len(self.jobs) >= 64:
                del self.jobs[next(iter(self.jobs))]
            self.jobs[key] = job
            self.current = dict(
                id=key,
                job=job,
                op=op,
                goal=goal,
                position_only=op == 'goto' and p.get('yaw') is None,
                region=p.get('region'),
                rolling=p.get('rolling', False),
                velocity=v,
                deadline=now + duration,
                context=context(s),
                owner=owner,
                stop=False,
            )
            self.navigation = dict(
                id=key,
                state='planning' if self.grid else 'executing',
                target=list(goal) if goal else None,
                commanded_velocity=[0.0, 0.0, 0.0],
                motion_timeout_s=duration,
                arrival_mode='position' if self.current['position_only'] else 'pose',
            )
            self.worker = threading.Thread(target=self._run, args=(self.current,), daemon=True)
            self.worker.start()
            return dict(job)

    def _plan(self, s, task):
        started = time.monotonic()
        try:
            return self._plan_route(s, task)
        finally:
            self.navigation['last_planning_s'] = time.monotonic() - started

    def _plan_route(self, s, task):
        if self._terminal(s, task) is not None:
            return [task['goal'][:2]]
        if task['rolling']:
            return self.grid.rolling_route(
                s['position'],
                s['heading'],
                self._planning_goal(s, task),
                task['region'],
                differential=self.drive_model == 'differential',
                max_path_length_m=self.path_limit_m,
            )
        return self.grid.plan(
            s['position'],
            task['goal'],
            region=task['region'],
            fixed_heading=s['heading'] if task['op'] == 'move_by' else None,
        )

    def _planning_goal(self, s, task):
        goal = task['goal']
        if not task.get('position_only'):
            return goal
        yaw = (
            s['heading']
            if math.dist(s['position'][:2], goal[:2]) <= 0.15
            else math.atan2(goal[1] - s['position'][1], goal[0] - s['position'][0])
        )
        return (*goal[:2], yaw)

    def _at_goal(self, s, task):
        goal = task['goal']
        if goal is None or not stationary(s):
            return False
        rotation = task.get('op') in ('rotate', 'set_yaw')
        return math.dist(s['position'][:2], goal[:2]) <= (0.15 if rotation else 0.065) and (
            task.get('position_only') or abs(math.remainder(s['heading'] - goal[2], math.tau)) <= 0.045
        )

    def _waypoint_command(self, s, task, route, index, phase, previous):
        goal = (*route[index], task['goal'][2]) if route else task['goal']
        if task['op'] in ('rotate', 'set_yaw'):
            v, error = drive(
                s, task['goal'], turn_only=True, limits=self.limits, correcting_yaw=previous[2] != 0
            )
            return v, error, ('turn_only', index)
        terminal = not route or (index == len(route) - 1 and route[-1] == task['goal'][:2])
        if terminal and task.get('position_only'):
            if math.dist(s['position'][:2], goal[:2]) <= 0.045:
                return (0.0, 0.0, 0.0), 0.0, ('position_settle', index)
            goal = (*goal[:2], math.atan2(goal[1] - s['position'][1], goal[0] - s['position'][0]))
        if self.drive_model == 'differential':
            if route and index < len(route) - 1:
                goal = (*goal[:2], math.atan2(goal[1] - s['position'][1], goal[0] - s['position'][0]))
            terminal = not route or index == len(route) - 1
            current_phase = phase[0] if phase and phase[1] == index and terminal else None
            if current_phase == 'final_turn' and math.dist(s['position'][:2], goal[:2]) > 0.20:
                raise ValueError('Go2 translated too far during terminal heading alignment')
            v, error, name = differential_drive(s, goal, self.limits, previous, current_phase)
            return v, error, (name, index)
        correcting = phase == ('final_turn', index) and previous[2] != 0
        translating = any(previous[:2])
        # Go2 can spring back several centimetres once Move goes to zero.
        # Aim farther inside the unchanged acceptance band on the final leg.
        intermediate = bool(route) and index < len(route) - 1
        approach = 0.020 if task.get('rolling') else 0.045
        # Replanning to a nearby corner starts with zero velocity. Its
        # remaining centimetres still matter if the next leg is occluded.
        translating = translating or (intermediate and task.get('rolling', False))
        align = aligning(s, goal, task['op'], correcting, translating, approach)
        v, residual = drive(
            s,
            goal,
            turn_only=align,
            limits=self.limits,
            correcting_yaw=correcting,
            translating=translating,
            approach_m=approach,
        )
        # Stop at a zero crossing even if a single tick skipped the fine yaw band.
        if correcting and align and previous[2] * v[2] < 0:
            v = (0.0, 0.0, 0.0)
        name = 'final_turn' if align else 'translate'
        if task['op'] == 'goto' and not align:
            v, residual = steer(
                s, goal, v, self.limits, final=goal[:2] == task['goal'][:2], steering=previous[2] != 0
            )
            if v[2]:
                name = 'steer' if any(v[:2]) else 'path_turn'
        return v, residual, (name, index)

    def _initial_route(self, s, task):
        entry = pocket = None
        corner = False
        if self._terminal(s, task) is not None:
            return [task['goal'][:2]], None, None, False, None
        if self._at_goal(s, task):
            return [task['goal'][:2]], None, None, False, None
        if task['rolling']:
            args = s['position'], s['heading'], self._planning_goal(s, task), task['region']
            try:
                entry = self.grid.turn_entry(*args, differential=self.drive_model == 'differential')
            except NoTurnSpace:
                if self.drive_model == 'differential':
                    yaw = self.grid.turn_toward_corridor(*args)
                    if yaw is None:
                        raise
                    point = tuple(s['position'][:2])
                    return [point], point, None, False, (*point, yaw)
                path = self.grid.corner_path(*args)
                if not path:
                    raise
                entry, pocket = path
            if entry is not None:
                x, y = s['position'][:2]
                dx, dy = task['goal'][0] - x, task['goal'][1] - y
                corner = (
                    math.dist((x, y), entry) >= 0.35 - 1e-6
                    and dx * math.cos(s['heading']) + dy * math.sin(s['heading']) >= 0
                )
        return ([entry] if entry is not None else self._plan(s, task)), entry, pocket, corner, None

    def _buffer_recovery(self, s, task):
        if not self.grid or not task['rolling'] or self.drive_model != 'differential' or not stationary(s):
            return None
        if self._terminal(s, task) is not None:
            return None
        if self._at_goal(s, task):
            return None
        cells = self.grid.swept_cells(s['position'], s['position'], s['heading'])
        if not (cells & self.grid.occupied or cells - self.grid.free):
            return None
        if not cells & self.grid.occupied and self._normal_route_available(s, task):
            return None
        started = time.monotonic()
        plan = find_recovery(
            self.grid, s['position'], s['heading'], task['goal'], self.limits, task['region']
        )
        self.navigation['recovery_search_s'] = time.monotonic() - started
        if plan is not None:
            plan.started_at = time.monotonic()
            self.navigation['recovery'] = plan.record()
        return plan

    def _normal_route_available(self, s, task):
        try:
            route = self._plan(s, task)
            if not route:
                return False
            velocity, _, _ = self._waypoint_command(s, task, route, 0, None, (0.0, 0.0, 0.0))
            if not self.grid.swept_clear(s['position'], route[0], s['heading']):
                return False
            choices = [velocity]
            if any(velocity[:2]) and velocity[2]:
                choices += [(velocity[0], velocity[1], velocity[2] * scale) for scale in (0.65, 0.35, 0.15)]
            return any(
                self.grid.arc_clear(s['position'], s['heading'], v, 0.8, task['region']) for v in choices
            )
        except ValueError:
            return False

    def _terminal(self, s, task):
        terminal = task.get('terminal')
        if terminal is not None:
            return terminal
        if (
            self.grid is not None
            and self.drive_model == 'differential'
            and task.get('rolling')
            and task.get('op') == 'goto'
            and math.dist(s['position'][:2], task['goal'][:2]) <= TerminalPose.ENTER_M
        ):
            terminal = task['terminal'] = TerminalPose(
                task['goal'], task.get('position_only', False), s, time.monotonic()
            )
        return terminal

    def _run(self, task):
        error = None
        claimed = False
        best = {}
        progress = time.monotonic()
        settled = None
        route, route_index, replans = [], 0, 0
        replan_burst, replan_budget_at = 0, 0.0
        last_tick = time.monotonic()
        previous_velocity = (0.0, 0.0, 0.0)
        phase = None
        fixed = task['op'] == 'move_by'
        stopped_for_obstacle = None
        destination_wait_at = None
        extended_at = -math.inf
        extensions = 0
        travelled = 0.0
        entry = pivot = pocket = None
        corner_entry = False
        initial_pending = False
        initial_error = ''
        initial_started = time.monotonic()
        initial_retry_generation = -2
        initial_retry_at = -math.inf
        recovery = None
        recoveries = 0
        terminal_retries = 0
        arrival_settled_at = None
        try:
            with self.lock:
                if task['stop']:
                    return
                initial = self._check(task['owner'])
                if self.grid:
                    if not self.mapping:
                        self.grid.update(self.hw.frame())
                    self.grid.mark_support(initial['position'])
                    if task['goal'] is not None:
                        recovery = self._buffer_recovery(initial, task)
                        if recovery is not None:
                            recoveries += 1
                        else:
                            try:
                                route, entry, pocket, corner_entry, pivot = self._initial_route(initial, task)
                            except (
                                NoTurnSpace,
                                NoGroundPath,
                                NoStartSpace,
                                NoObservedCorridor,
                                DestinationOccupied,
                            ) as exc:
                                if not task['rolling']:
                                    raise
                                initial_pending, initial_error = True, str(exc)
                        self.navigation.update(
                            route=route,
                            state='recovering'
                            if recovery
                            else 'planning'
                            if initial_pending
                            else 'executing',
                            replans=0,
                            rolling=task['rolling'],
                            recoveries=recoveries,
                        )
                        last_position = initial['position'][:2]
            claimed = True
            self.hw.route(True)
            while True:
                if (
                    stopped_for_obstacle is not None
                    or initial_pending
                    or recovery is not None
                    or arrival_settled_at is not None
                    or task.get('terminal') is not None
                ):
                    time.sleep(0.05)
                with self.lock:
                    if task['stop']:
                        if task.get('guard_stop_reason'):
                            raise ValueError(task['guard_stop_reason'])
                        break
                    s = self._check(task['owner'])
                    if context(s) != task['context']:
                        raise ValueError('odometry reset')
                    if not inside_region(s['position'], task['region']):
                        raise ValueError('outside Go2 exploration region')
                    now = time.monotonic()
                    if now >= task['deadline']:
                        if task['goal'] is None:
                            break
                        raise ValueError('Go2 motion timed out')
                    if task['rolling']:
                        pos = s['position'][:2]
                        travelled += math.dist(last_position, pos)
                        last_position = pos
                        if travelled > self.path_limit_m:
                            raise ValueError('Go2 rolling path exceeds distance budget')
                        if travelled - replan_budget_at > 0.75:
                            replan_burst, replan_budget_at = 0, travelled
                        self.navigation['travelled_m'] = travelled
                    terminal = self._terminal(s, task)
                    if terminal is not None:
                        # Local arrival owns the rest of this goal, including
                        # resuming after a sensor stop. Global recovery, entry
                        # pockets and replanning may no longer move it away.
                        recovery = None
                        initial_pending = False
                        v, name = terminal.command(
                            s,
                            self.grid,
                            self.limits,
                            previous_velocity,
                            now - last_tick,
                            now,
                            task['region'],
                        )
                        self.navigation.update(
                            state='terminal',
                            phase=name,
                            terminal=terminal.record(now),
                            route=[],
                            partial=not terminal.done,
                            commanded_velocity=list(v),
                            tick_s=now - last_tick,
                        )
                        self._move_checked(task, v)
                        previous_velocity, last_tick = v, now
                        if terminal.done:
                            break
                        continue
                    # Once the requested arrival condition is met, stop before
                    # checking hypothetical paths or turns that are no longer needed.
                    if self._at_goal(s, task):
                        self._move_checked(task, (0.0, 0.0, 0.0))
                        previous_velocity = (0.0, 0.0, 0.0)
                        self.navigation.update(
                            phase='settling_at_goal', commanded_velocity=list(previous_velocity)
                        )
                        if arrival_settled_at is None:
                            arrival_settled_at = now
                        if now - arrival_settled_at >= 0.55:
                            break
                        continue
                    arrival_settled_at = None
                    if recovery is not None:
                        if (
                            now - recovery.started_at > 4.0
                            or math.dist(s['position'][:2], recovery.position) > 0.45
                            or abs(math.remainder(s['heading'] - recovery.heading, math.tau)) > math.pi / 2
                        ):
                            raise ValueError('Go2 bounded margin recovery exceeded its limit')
                        clear = self.grid.swept_clear(s['position'], s['position'], s['heading'])
                        remaining = recovery.remaining_s(s['position'], s['heading'])
                        if clear or remaining <= 0 or recovery.clear_at is not None:
                            self._move_checked(task, (0.0, 0.0, 0.0))
                            previous_velocity = (0.0, 0.0, 0.0)
                            self.navigation.update(
                                commanded_velocity=[0.0, 0.0, 0.0], phase='recovery_braking'
                            )
                            if recovery.clear_at is None:
                                recovery.clear_at = now, self.grid.generation
                            stopped_at, generation = recovery.clear_at
                            if (
                                now - stopped_at < 0.4
                                or self.grid.generation < generation + 2
                                or not stationary(s)
                            ):
                                continue
                            if not clear:
                                cells = self.grid.swept_cells(s['position'], s['position'], s['heading'])
                                debt = len((cells & self.grid.occupied) | (cells - self.grid.free))
                                route_available = self._normal_route_available(s, task)
                                if debt >= len(recovery.occupied | recovery.unknown) and not route_available:
                                    raise ValueError('Go2 recovery ended without reducing its margin overlap')
                                self.navigation['recovery_route_available'] = route_available
                                self.navigation['recovery_partial_progress'] = True
                            recovery = None
                            initial_pending = True
                            initial_started = now
                            route = []
                            entry = pivot = pocket = None
                            route_index = 0
                            best.clear()
                            phase = None
                            progress = last_tick = now
                            self.navigation.update(
                                state='planning', phase='replanning_after_recovery', route=[]
                            )
                            continue
                        v = ramp(previous_velocity, recovery.velocity, now - last_tick, self.limits)
                        rejection = {}
                        if not recovery_safe(
                            self.grid,
                            recovery,
                            s['position'],
                            s['heading'],
                            v,
                            min(0.8, remaining + BRAKE_RESERVE_S),
                            task['region'],
                            clearance_tolerance_m=min(0.005, self.grid.cell_m * 0.1),
                            diagnostics=rejection,
                        ):
                            self.navigation['recovery_rejection'] = rejection
                            raise ValueError('Go2 recovery rejected: ' + rejection['reason'])
                        previous_velocity, last_tick = v, now
                        self.navigation.update(
                            state='recovering',
                            phase=recovery.phase,
                            commanded_velocity=list(v),
                            recoveries=recoveries,
                        )
                        self._move_checked(task, v)
                        continue
                    if initial_pending:
                        self._move_checked(task, (0.0, 0.0, 0.0))
                        self.navigation['phase'] = 'initial_planning'
                        if now - initial_started > 4.0:
                            raise NoObservedCorridor(initial_error)
                        if (
                            self.grid.generation < initial_retry_generation + 2
                            or now - initial_retry_at < 0.15
                        ):
                            continue
                        initial_retry_generation, initial_retry_at = self.grid.generation, now
                        if recoveries < 2:
                            recovery = self._buffer_recovery(s, task)
                            if recovery is not None:
                                recoveries += 1
                                initial_pending = False
                                initial = s
                                continue
                        try:
                            route, entry, pocket, corner_entry, pivot = self._initial_route(s, task)
                        except (
                            NoTurnSpace,
                            NoGroundPath,
                            NoStartSpace,
                            NoObservedCorridor,
                            DestinationOccupied,
                        ) as exc:
                            initial_error = str(exc)
                            continue
                        initial = s
                        initial_pending = False
                        last_position = s['position'][:2]
                        self.navigation.update(route=route, state='executing')
                        progress = last_tick = now
                        continue
                    v = task['velocity']
                    frontier_stop = False
                    destination_stop = False
                    if task['rolling']:
                        pos = s['position'][:2]
                        partial = route[-1] != task['goal'][:2]
                        remaining = math.dist(pos, route[-1])
                        try:
                            self.grid.check_destination(
                                pos,
                                self._planning_goal(s, task),
                                self._planning_goal(s, task)[2]
                                if self.drive_model == 'differential'
                                else None,
                                approach=task['rolling'],
                            )
                        except DestinationOccupied:
                            destination_stop = True
                            self.navigation['destination_evidence'] = self.grid.destination_evidence(
                                self._planning_goal(s, task),
                                self._planning_goal(s, task)[2]
                                if self.drive_model == 'differential'
                                else None,
                            )
                        if destination_stop or stopped_for_obstacle is not None:
                            pass
                        elif entry is not None:
                            if pocket is not None and (
                                self.grid.turn_clear(pos, 0.02)
                                and self.grid.segment_clear(pos, pocket)
                                and self.grid.swept_clear(pos, pocket, s['heading'])
                                and self.grid.turn_clear(pocket, 0.06)
                            ):
                                entry, pocket, corner_entry = pocket, None, True
                                route = [entry]
                                self.navigation.update(route=route)
                                best.clear()
                                progress = now
                            buffer = (
                                0
                                if (
                                    self.drive_model == 'differential'
                                    or math.dist(initial['position'][:2], entry) < 0.01
                                )
                                else 0.055
                            )
                            # Follow the visible corner exit before turning back
                            # toward a goal hidden behind the near obstruction.
                            near_exit = pocket is None and (not corner_entry or math.dist(pos, entry) < 0.23)
                            if pivot is None and near_exit and self.grid.turn_clear(pos, buffer):
                                pivot = (*pos, math.atan2(task['goal'][1] - pos[1], task['goal'][0] - pos[0]))
                                route = [pos]
                                self.navigation.update(route=route)
                            if pivot is None and (
                                math.dist(pos, entry)
                                < (0.015 if self.drive_model == 'differential' else 0.035)
                                or math.dist(pos, initial['position'][:2])
                                > max(0.30, math.dist(initial['position'][:2], entry))
                            ):
                                frontier_stop = True
                            scanned = None
                            if pivot and abs(
                                math.remainder(pivot[2] - s['heading'], math.tau)
                            ) < math.radians(24):
                                try:
                                    scanned = self._plan(s, task)
                                except ValueError:
                                    # Finish the checked scan turn if the lateral exit
                                    # is not visible yet. Never drive into a blind cell.
                                    if abs(math.remainder(pivot[2] - s['heading'], math.tau)) < 0.045:
                                        frontier_stop = True
                            if scanned:
                                route = scanned
                                entry = pivot = None
                                phase = None
                                best.clear()
                                progress = now
                                partial = route[-1] != task['goal'][:2]
                                self.navigation.update(route=route)
                        elif partial and stopped_for_obstacle is None:
                            if (
                                remaining <= 0.65
                                and now - extended_at > 0.24
                                and self.grid.segment_clear(pos, route[route_index])
                            ):
                                extended_at = now
                                try:
                                    new = self._plan(s, task)
                                except ValueError:
                                    new = None
                                if new and (
                                    new[-1] == task['goal'][:2]
                                    or math.dist(new[-1], task['goal'][:2]) + 0.18
                                    < math.dist(route[-1], task['goal'][:2])
                                ):
                                    route, route_index = new, 0
                                    extensions += 1
                                    self.navigation.update(route=route, extensions=extensions)
                                    best.clear()
                                    progress = now
                                    partial = route[-1] != task['goal'][:2]
                                    remaining = math.dist(pos, route[-1])
                            # A frontier can never satisfy terminal pose tolerances.
                            if partial and remaining <= 0.16:
                                frontier_stop = True
                        self.navigation.update(partial=partial, travelled_m=travelled)
                    if route and route_index < len(route) - 1:
                        distance = math.dist(s['position'][:2], route[route_index])
                        # Cut a corner only when the new segment is already observed clear.
                        if distance <= (0.10 if fixed else 0.30):
                            nxt = route[route_index + 1]
                            if fixed:
                                visible = self.grid.swept_clear(s['position'], nxt, s['heading'])
                            else:
                                visible = self.grid.segment_clear(s['position'], nxt)
                            if visible:
                                route_index += 1
                            elif distance <= 0.020:
                                frontier_stop = True
                    if pivot is not None:
                        self.navigation['turn_target_heading_rad'] = pivot[2]
                        v, residual = drive(s, pivot, turn_only=True, limits=self.limits)
                        phase = ('turn_to_goal', 0)
                        self.navigation['phase'] = phase[0]
                    elif entry is not None:
                        # Hold heading until there is room to steer into the gap.
                        left = math.dist(pos, entry)
                        a = s['heading']
                        dx, dy = entry[0] - pos[0], entry[1] - pos[1]
                        # Keep the dominant axis responsive for diagonal entry,
                        # subject to the existing tight-path cap and sweep check.
                        forward = dx * math.cos(a) + dy * math.sin(a)
                        lateral = dy * math.cos(a) - dx * math.sin(a)
                        axis = max(abs(forward), abs(lateral))
                        gain = min(
                            0.22 / left
                            if not self.limits['min_speed_m_s']
                            else self.limits['min_speed_m_s'] / axis,
                            0.28 / left,
                            1 / 0.8,
                            self.limits['max_speed_m_s'] / left,
                        )
                        v, residual = (
                            (
                                gain * forward,
                                gain * lateral,
                                0.0,
                            ),
                            left,
                        )
                        phase = ('turn_approach', 0)
                        if self.drive_model == 'differential':
                            v, residual, _ = differential_drive(
                                s, (*entry, math.atan2(dy, dx)), self.limits, previous_velocity
                            )
                            # The short observation approach ends at entry. Its
                            # 0.8 s collision prediction must not drive beyond it.
                            cap = left / 0.8
                            v = (max(-cap, min(cap, v[0])), 0.0, v[2])
                            self.navigation['approach_speed_cap_m_s'] = cap
                            if not self.grid.turn_clear(pos, 0.02) and v[0] > 0:
                                v = (v[0], 0.0, 0.0)
                        if (
                            self.drive_model != 'differential'
                            and corner_entry
                            and left > 0.18
                            and self.grid.turn_clear(pos, 0.02)
                        ):
                            candidate, _ = steer(
                                s, entry, v, self.limits, final=False, steering=previous_velocity[2] != 0
                            )
                            if candidate[2] and any(candidate[:2]):
                                v = candidate
                                phase = ('corner_steer', 0)
                        self.navigation['phase'] = phase[0]
                    elif task['goal'] is not None:
                        v, residual, phase = self._waypoint_command(
                            s, task, route, route_index, phase, previous_velocity
                        )
                        self.navigation['phase'] = phase[0]
                    if self.grid:
                        endpoint = (
                            route[route_index]
                            if route
                            else (
                                s['position'][0]
                                + math.cos(s['heading']) * v[0] * 0.8
                                - math.sin(s['heading']) * v[1] * 0.8,
                                s['position'][1]
                                + math.sin(s['heading']) * v[0] * 0.8
                                + math.cos(s['heading']) * v[1] * 0.8,
                            )
                        )
                        hold_heading = (
                            fixed
                            or self.drive_model == 'differential'
                            or (
                                any(v[:2])
                                and not v[2]
                                and (entry is not None or not self.grid.turn_clear(s['position']))
                            )
                        )
                        corridor = (
                            self.grid.swept_clear(s['position'], endpoint, s['heading'])
                            if hold_heading
                            else self.grid.segment_clear(s['position'], endpoint)
                        )
                        speed = math.hypot(*v[:2])
                        if corridor and self.grid.side_clearance_m is not None and speed:
                            # Full speed is reserved for open forward paths.
                            tight = not self.grid.swept_clear(s['position'], endpoint, s['heading'], 0.20)
                            self.navigation['tight'] = tight
                            cap = 0.28 if tight or v[0] <= 0 or abs(v[1]) > 0.3 * speed else 1.0
                            if speed > cap:
                                v = (v[0] * cap / speed, v[1] * cap / speed, v[2])
                    self.navigation['tick_s'] = now - last_tick
                    v = ramp(previous_velocity, v, now - last_tick, self.limits)
                    if self.grid:
                        if corridor and v[2]:
                            corridor = self.grid.arc_clear(
                                s['position'], s['heading'], v, 0.8, task['region']
                            )
                            if not corridor and task['op'] == 'goto' and any(v[:2]):
                                # Keep the checked XY direction. A shallower turn
                                # may fit where a fast outside corner would sweep
                                # into an unobserved cell. Never accept a blind arc.
                                for scale in (0.65, 0.35, 0.15):
                                    slower = (v[0], v[1], v[2] * scale)
                                    if self.grid.arc_clear(
                                        s['position'], s['heading'], slower, 0.8, task['region']
                                    ):
                                        v, corridor = slower, True
                                        break
                        elif corridor and any(v[:2]):
                            corridor = self.grid.swept_clear(
                                s['position'], endpoint, s['heading']
                            ) and self.grid.arc_clear(s['position'], s['heading'], v, 0.8, task['region'])
                        if (
                            not corridor
                            or frontier_stop
                            or destination_stop
                            or stopped_for_obstacle is not None
                        ):
                            self._move_checked(task, (0.0, 0.0, 0.0))
                            previous_velocity = (0.0, 0.0, 0.0)
                            self.navigation.update(
                                commanded_velocity=list(previous_velocity), phase='obstacle_stop'
                            )
                            settled = None
                            if task['op'] not in ('goto', 'move_by'):
                                raise ValueError('ground corridor blocked or no longer observed')
                            if stopped_for_obstacle is None:
                                stopped_for_obstacle = (now, self.grid.generation)
                                self.navigation['obstacle_stops'] = replans + 1
                            stopped_at, generation = stopped_for_obstacle
                            # Do not plan from a coasting pose or reuse the cloud
                            # that triggered braking. Keep checking the watchdog.
                            if (
                                now - stopped_at < 0.4
                                or self.grid.generation < generation + 2
                                or not stationary(s)
                            ):
                                self.navigation['brake_verification'] = dict(
                                    elapsed_s=now - stopped_at,
                                    new_scans=self.grid.generation - generation,
                                    stationary=stationary(s),
                                    measured_velocity_world=s.get('measured_velocity_world'),
                                    sport_velocity_m_s=s.get('sport_velocity_m_s'),
                                    sport_yaw_rate_rad_s=s.get('sport_yaw_rate_rad_s'),
                                )
                                if now - stopped_at > 2.5:
                                    raise ValueError('Go2 obstacle stop could not be verified')
                                self.navigation['state'] = 'braking'
                                continue
                            self.navigation['brake_verified'] = True
                            if recoveries < 2:
                                recovery = self._buffer_recovery(s, task)
                                if recovery is not None:
                                    recoveries += 1
                                    initial = s
                                    stopped_for_obstacle = None
                                    route = []
                                    entry = pivot = pocket = None
                                    phase = None
                                    best.clear()
                                    progress = last_tick = now
                                    self.navigation.update(
                                        state='recovering', route=[], recoveries=recoveries
                                    )
                                    continue
                            if destination_stop:
                                if destination_wait_at is None:
                                    destination_wait_at = now
                                self.navigation['destination_wait_s'] = now - destination_wait_at
                                if now - destination_wait_at > 8.0:
                                    raise DestinationOccupied(
                                        'Go2 destination remains occupied after 8 s of fresh scans'
                                    )
                                self.navigation['state'] = 'waiting_for_destination'
                                continue
                            destination_wait_at = None
                            if replan_burst >= 3:
                                raise ValueError('ground corridor blocked or no longer observed')
                            try:
                                route = self._plan(s, task)
                            except ValueError:
                                if not task['rolling']:
                                    raise
                                try:
                                    route, entry, pocket, corner_entry, pivot = self._initial_route(s, task)
                                except (NoTurnSpace, NoGroundPath, NoStartSpace, NoObservedCorridor) as exc:
                                    # A single near-floor hit can temporarily
                                    # invalidate every start sweep. Stay stopped
                                    # and reobserve; never erase the hit or drive
                                    # through it just to force a replan.
                                    initial_pending = True
                                    initial_started = now
                                    initial_error = str(exc)
                                    initial_retry_generation = self.grid.generation
                                    initial_retry_at = now
                                    stopped_for_obstacle = None
                                    route, route_index = [], 0
                                    entry = pivot = pocket = None
                                    phase = None
                                    best.clear()
                                    self.navigation.update(
                                        state='waiting_for_corridor',
                                        phase='waiting_for_fresh_route',
                                        last_route_error=initial_error,
                                        route=[],
                                    )
                                    continue
                                initial = s
                            else:
                                entry = pivot = pocket = None
                            route_index, replans = 0, replans + 1
                            replan_burst += 1
                            best.clear()
                            phase = None
                            stopped_for_obstacle = None
                            progress = last_tick = time.monotonic()
                            self.navigation.update(
                                route=route, replans=replans, state='executing', phase='replanned'
                            )
                            continue
                    if task['goal'] is not None:
                        # Revisiting an existing phase is not progress on its own.
                        if residual < best.get(phase, math.inf) - 0.008:
                            progress, best[phase] = now, residual
                        at_terminal = not route or (
                            route_index == len(route) - 1 and route[-1] == task['goal'][:2]
                        )
                        # A stationary differential robot inside the existing
                        # pose tolerance should settle instead of restarting yaw
                        # pulses until the no-progress timer expires.
                        if (
                            self.drive_model == 'differential'
                            and entry is None
                            and pivot is None
                            and at_terminal
                            and self._at_goal(s, task)
                        ):
                            v, residual = (0.0, 0.0, 0.0), 0.0
                        if residual == 0 and at_terminal and stationary(s):
                            settled = settled or now
                            if now - settled >= 0.55:
                                enforce_xy = self.drive_model == 'differential' and task['op'] not in (
                                    'rotate',
                                    'set_yaw',
                                )
                                if enforce_xy and math.dist(s['position'][:2], task['goal'][:2]) > 0.065:
                                    terminal_retries += 1
                                    self.navigation['terminal_retries'] = terminal_retries
                                    if terminal_retries > 3:
                                        raise ValueError(
                                            'Go2 terminal pose did not stabilize after three position corrections'
                                        )
                                    phase = None
                                    best.clear()
                                    settled = None
                                    progress = now
                                    self.navigation['phase'] = 'terminal_position_correction'
                                else:
                                    break
                        else:
                            settled = None
                        if settled is None and now - progress > 3.5:
                            raise ValueError('Go2 blocked or not making progress')
                    previous_velocity, last_tick = v, now
                    self.navigation['commanded_velocity'] = list(v)
                    self._move_checked(task, v)
                time.sleep(0.05)
        except Exception as exc:
            error = str(exc)
        finally:
            with self.lock:
                task['stop'], cancelled = True, task['stop']
            if claimed:
                with self.watch_lock:
                    for fn, args in (
                        (self._move_checked, (task, (0.0, 0.0, 0.0))),
                        (self.hw.route, (False,)),
                    ):
                        try:
                            fn(*args)
                        except Exception as exc:
                            self.fault = error = 'Stop or release unconfirmed: ' + str(exc)
                    task['released'] = True
            with self.lock:
                job = task['job']
                job['status'] = 'error' if error else 'cancelled' if cancelled else 'done'
                self.navigation.update(
                    state='failed' if error else 'cancelled' if cancelled else 'arrived',
                    commanded_velocity=[0.0, 0.0, 0.0],
                )
                if error:
                    job['error'] = {'message': error}
                    if task.get('terminal') is not None:
                        self.navigation['terminal'] = task['terminal'].record(time.monotonic())
                        job['error']['terminal'] = self.navigation['terminal']
                    if self.navigation.get('recovery_rejection'):
                        job['error']['recovery_rejection'] = self.navigation['recovery_rejection']
                    if self.guard_failure:
                        job['error']['guard_sample'] = dict(self.guard_failure)
                    self.navigation['error'] = error
                    if self.grid and task['goal'] is not None:
                        job['error']['goal_footprint'] = self.grid.footprint_diagnostics(task['goal'])
                        job['error']['goal_evidence'] = self.grid.destination_evidence(
                            task['goal'], task['goal'][2] if self.drive_model == 'differential' else None
                        )
                        state = self.hw.state()
                        if state.get('position'):
                            job['error']['current_footprint'] = self.grid.footprint_diagnostics(
                                state['position']
                            )
                self.current = None

    def close(self):
        with self.watch_lock:
            self.closing = True
            self._stop_now()
            self.guard_done.set()
        if self.worker:
            self.worker.join()
        self.guard_thread.join(1.0)
        if self.mapping:
            self.mapping.close()
        self.hw.close()
