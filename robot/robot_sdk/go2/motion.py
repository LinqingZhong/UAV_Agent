"""Bounded planar jobs and one exclusive writer for the Go2 avoidance service."""

import math
import re
import threading
import time
import uuid
from concurrent.futures import Future

from .background_map import BackgroundMap
from .entry_arc import EntryArc
from .hardware import HandoverError
from .navigation import (
    LIDAR_FRESH_S,
    LIDAR_RECEIVE_TIMEOUT_S,
    LIDAR_SLOW_AFTER_S,
    DestinationOccupied,
    GroundGrid,
    NoGroundPath,
    NoObservedCorridor,
    NoStartSpace,
    NoTurnSpace,
    inside_region,
    survey_continuation,
)
from .recovery import BRAKE_RESERVE_S, find_recovery, recovery_safe
from .terminal import ObservationPose, ObservationShifted, TerminalPose


class DriveStalled(ValueError):
    """Sustained forward command without measured displacement needs inspection."""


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
        min_speed_m_s=0.50,
        min_yaw_rate_rad_s=math.radians(30),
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


def limit_delayed_scan(state, velocity, cruise=None):
    """Shorten an already checked arc, preserving curvature and stop commands."""
    if cruise is not None:
        scale = max(1.0, math.hypot(*velocity[:2]) / cruise)
        velocity = tuple(v / scale for v in velocity)
    if not state.get('lidar_degraded'):
        return velocity
    scale = max(1.0, math.hypot(*velocity[:2]) / 0.22, abs(velocity[2]) / math.radians(30))
    return tuple(v / scale for v in velocity)


def resample_turn_approach(state, observation, phase, remaining, velocity, moved, idle_s):
    """Give up a short, low-speed survey approach after actual travel, never the final goal."""
    return (
        observation
        and phase == ('turn_approach', 0)
        and moved >= 0.12
        and idle_s >= 1.0
        and 0 < remaining <= 0.10
        and 0 < math.hypot(*velocity[:2]) <= 0.125
        and abs(velocity[2]) <= 0.15
        and not state.get('lidar_degraded')
        and stationary(state)
        and len(state.get('roll_pitch_deg') or []) == 2
        and max(map(abs, state['roll_pitch_deg'])) <= 5
    )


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
        'goto': {'x', 'y', 'z', 'yaw', 'frame', 'rolling', 'observation', 'entry_arc_deg'},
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
        if type(p.get('observation', False)) is not bool or (
            p.get('observation') and (not p.get('rolling') or p.get('yaw') is None)
        ):
            raise ValueError('Go2 observation requires a rolling pose goal')
        if p.get('frame', 'world') != 'world' or p.get('z') is not None:
            raise ValueError('Go2 uses planar odometry goals')
        x, y = number(p.get('x'), 1000), number(p.get('y'), 1000)
        a = a if p.get('yaw') is None else number(p['yaw'], math.tau)
        if 'entry_arc_deg' in p:
            arc = EntryArc(s['position'], s['heading'], p['entry_arc_deg'])
            if (
                not p.get('observation')
                or math.dist((x, y), arc.endpoint) > 0.04
                or abs(math.remainder(a - arc.end_heading, math.tau)) > 0.05
            ):
                raise ValueError('Go2 entry arc requires a matching autonomous observation')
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
    if s.get('sensor_error'):
        return s['sensor_error']
    if (s.get('lidar_self_filter') or {}).get('status') == 'waiting for original self window':
        return '正在复核原雷达帧的机身和关节姿态'
    if not s['localisation_ok'] or not s['lidar_ok']:
        return '定位或激光雷达数据已过期'
    return _chassis_blocked(s, minimum_battery_fraction)


def _chassis_blocked(s, minimum_battery_fraction):
    if s['mode'] != 'mcf' and not s.get('mode_check_pending'):
        return '未确认 MCF 运动模式'
    if not s['avoidance_enabled']:
        if (s.get('avoidance_check') or {}).get('switch_code') == 3104:
            return '原厂避障开关查询超时 (SwitchGet 3104)'
        return '未确认原厂避障服务已开启'
    return _body_blocked(s, minimum_battery_fraction)


def _body_blocked(s, minimum_battery_fraction):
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
        self.autonomy_owner = None
        self.revoked = set()
        self.jobs = {}
        self.navigation = {}
        self.continuation = None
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
            self.control_stop_reason = task.setdefault('guard_stop_reason', reason)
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
                elif not self._onboard_owner(self.owner) and now - self.link_at > 1.5:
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
                or (not self._onboard_owner(self.owner) and time.monotonic() - self.link_at > 1.5)
            ):
                raise ValueError(
                    task.get('guard_stop_reason') or 'control link unavailable or ownership changed'
                )
            sent_at = time.monotonic()
            self.hw.move(*velocity)
            self.last_move_s = time.monotonic() - sent_at
            self.last_motion = tuple(velocity), sent_at

    def _release_after_job(self, task):
        # This is the sole writer, still inside watch_lock, before a new
        # owner can be admitted. A timeout does not tell us whether the
        # requested False reached the server. Repeat only that same setter.
        try:
            self._move_checked(task, (0.0, 0.0, 0.0))
        except Exception as exc:
            self.fault = 'Stop or release unconfirmed: ' + str(exc)
        for attempt in range(2):
            try:
                if attempt and hasattr(self.hw, 'retry_release'):
                    self.hw.retry_release()
                else:
                    self.hw.route(False)
            except HandoverError as exc:
                task.setdefault('release_failures', []).append(dict(exc.details))
                if (
                    not self.fault
                    and not attempt
                    and exc.details['stage'] == 'release'
                    and exc.details['code'] == 3104
                ):
                    continue
                self.fault = self.fault or 'Stop or release unconfirmed: ' + str(exc)
            except Exception as exc:
                self.fault = self.fault or 'Stop or release unconfirmed: ' + str(exc)
            else:
                task['released'] = True
            break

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
                        if time.monotonic() - self.grid.accepted_at > LIDAR_FRESH_S
                        else None
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    self.grid_error = str(exc)
                self.grid_at = time.monotonic()
                # Use the pose after processing the cloud, especially near a stop.
                s = self.hw.state()
            if self.grid and supported and time.monotonic() - self.grid.accepted_at > LIDAR_FRESH_S:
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
            # Idle status describes readiness to request a task, never a
            # cached grant to move. Admission requires a fresh MCF reply.
            s['mode_check_pending'] = (
                self.owner is None and self.current is None and hasattr(self.hw, 'check_task_mode')
            )
            reason = (
                self.fault
                or blocked(s, minimum_battery_fraction=self.minimum_battery_fraction)
                or self.grid_error
                or ('只读连接' if not self.allow_motion else None)
            )
            # Diagnostic only. Even a short interruption still ends the motion job.
            lidar_gap_only = bool(
                self.allow_motion
                and not self.fault
                and s['localisation_ok']
                and not s.get('sensor_error')
                and (
                    not self.grid
                    or self.grid.context == (s['localization_session'], s['odom_frame'], s['odom_epoch'])
                )
                and (
                    # DDS can still be receiving while the last *accepted*
                    # scan expires during processing. Both stop motion and
                    # may wait for fresh registered data in the same context.
                    (
                        not s['lidar_ok']
                        and (
                            (s.get('lidar_receive_age_s') or 0) > LIDAR_RECEIVE_TIMEOUT_S
                            or (s.get('lidar_age_s') or 0) > LIDAR_FRESH_S
                            or (s.get('lidar_self_filter') or {}).get('status')
                            == 'waiting for original self window'
                        )
                    )
                    or (s['lidar_ok'] and self.grid_error == 'validated ground scan is stale')
                )
                and self.grid_error
                in (
                    None,
                    'validated ground scan is stale',
                    'ground navigation requires a fresh registered scan',
                )
                and not _chassis_blocked(s, self.minimum_battery_fraction)
            )
            odom_gap_only = bool(
                self.allow_motion
                and not self.fault
                and not s['localisation_ok']
                and s['lidar_ok']
                and 0.35 < (s.get('odom_receive_age_s') or 0) <= 0.60
                and not s.get('sensor_error')
                and self.grid_error in (None, 'validated ground scan is stale')
                and (
                    not self.grid
                    or self.grid.context == (s['localization_session'], s['odom_frame'], s['odom_epoch'])
                )
                and not _chassis_blocked(s, self.minimum_battery_fraction)
            )
            grid_age = None
            if self.grid and supported and math.isfinite(self.grid.accepted_at):
                grid_age = max(0.0, time.monotonic() - self.grid.accepted_at)
            floor_recheck_only = bool(
                self.allow_motion
                and not self.fault
                and s['localisation_ok']
                and s.get('sensor_error') == 'registered ground exceeds the flat-floor navigation envelope'
                and self.grid
                and self.grid.context == (s['localization_session'], s['odom_frame'], s['odom_epoch'])
                and self.grid_error in (None, 'validated ground scan is stale')
                and not _chassis_blocked(s, self.minimum_battery_fraction)
            )
            check = s.get('avoidance_check') or {}
            avoidance_timeout_only = bool(
                self.allow_motion
                and not self.fault
                and not self.grid_error
                and s.get('mode') == 'mcf'
                and not s.get('avoidance_enabled')
                and check.get('switch_code') == 3104
                and check.get('version_match') is True
                and self.grid
                and self.grid.context == (s['localization_session'], s['odom_frame'], s['odom_epoch'])
                and not blocked(
                    dict(s, avoidance_enabled=True), minimum_battery_fraction=self.minimum_battery_fraction
                )
            )
            return dict(
                s,
                avoidance_timeout_only=avoidance_timeout_only,
                floor_recheck_only=floor_recheck_only,
                lidar_degraded=max(s.get('lidar_age_s') or 0, grid_age or 0) > LIDAR_SLOW_AFTER_S,
                validated_grid_age_s=grid_age,
                lidar_gap_only=lidar_gap_only,
                odom_gap_only=odom_gap_only,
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
                autonomous_control=self.owner is not None and self.owner == self.autonomy_owner,
                control_heartbeat=dict(
                    age_s=time.monotonic() - self.watch['time'] if self.watch else None,
                    sequence=self.watch['sequence'] if self.watch else None,
                    expired=self._expired(),
                    stop_reason=self.control_stop_reason,
                ),
                transport_heartbeat_age_s=time.monotonic() - self.link_at,
                ground_grid=dict(
                    free=len(self.grid.free),
                    occupied=len(self.grid.occupied),
                    error=self.grid_error,
                    rejected_scans=self.grid.rejected_scans,
                    generation=self.grid.generation,
                    scan_stamp_s=self.grid.stamp,
                    warning=self.grid.warning,
                    support=self.grid.footprint_diagnostics(s['position'], s.get('heading'))
                    if s.get('position')
                    else None,
                    physical_support=self.grid.footprint_diagnostics(
                        s['position'], s.get('heading'), physical=True
                    )
                    if s.get('position') and s.get('heading') is not None
                    else None,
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

    def _onboard_owner(self, owner):
        return owner is not None and owner == self.autonomy_owner

    def set_autonomy_owner(self, owner):
        """Only the in-process mission manager grants local mission authority."""
        with self.lock, self.watch_lock:
            if owner is not None:
                if not isinstance(owner, str) or not re.fullmatch('[a-f0-9]{32}', owner):
                    raise ValueError('invalid onboard owner')
                if self.current or self.owner not in (None, owner):
                    raise ValueError('Go2 already controlled by another task')
            elif self.current and self._onboard_owner(self.owner):
                raise ValueError('stop onboard motion before clearing its owner')
            self.autonomy_owner = owner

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
                self.continuation = None
                if self.allow_motion and hasattr(self.hw, 'check_task_mode'):
                    self.hw.check_task_mode()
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
            or (not self._onboard_owner(owner) and time.monotonic() - self.link_at > 1.5)
        ):
            raise ValueError('control link unavailable or ownership changed')
        state = self.state()
        if state['mode'] != 'mcf' and state['mode_check_pending']:
            raise ValueError('Go2 task mode has not been confirmed')
        if not state['motion_ready']:
            self.guard_failure = {
                k: state.get(k)
                for k in (
                    'motion_blocked',
                    'avoidance_check',
                    'avoidance_timeout_only',
                    'avoidance_sequence',
                    'avoidance_faults',
                    'avoidance_age_s',
                    'task_mode_check',
                    'lidar_gap_only',
                    'floor_recheck_only',
                    'odom_gap_only',
                    'lidar_ok',
                    'lidar_age_s',
                    'lidar_receive_age_s',
                    'lidar_odom_offset_s',
                    'lidar_paired_odom_offset_s',
                    'unpaired_lidar_frames',
                    'rejected_lidar_frames',
                    'sensor_error',
                    'lidar_stream',
                    'lidar_recent_gaps',
                    'ground_grid',
                    'supply_voltage_v',
                    'bms_status',
                    'battery_fraction',
                    'battery_telemetry_override_active',
                    'battery_telemetry_override_remaining_s',
                    'odom_stamp_s',
                    'odom_receive_age_s',
                    'localisation_ok',
                    'motor_temperatures_c',
                )
            }
            raise ValueError(state['motion_blocked'])
        return state

    def submit(self, owner, op, p, *, previous_goal_id=None, more_legs=False, survey_pass=False):
        with self.lock:
            if survey_pass and not (
                self._onboard_owner(owner)
                and op == 'goto'
                and p.get('rolling')
                and p.get('observation')
                and p.get('entry_arc_deg') is None
            ):
                raise ValueError('only onboard moving survey views support a pass')
            cruise = None
            if 'cruise_speed_m_s' in p:
                if not self._onboard_owner(owner) or op not in ('goto', 'move_by'):
                    raise ValueError('cruise speed requires an onboard navigation task')
                p = dict(p)
                cruise = number(p.pop('cruise_speed_m_s'), 1.0)
                if cruise < 0.30:
                    raise ValueError('invalid onboard cruise speed')
            if self.allow_motion and self.current is None and owner is None and self.owner is None:
                # A standalone map click may be split into several short legs.
                # Only the immediately preceding successful leg can continue.
                previous, self.continuation = self.continuation, None
                if previous_goal_id is not None:
                    if (
                        op != 'goto'
                        or not previous
                        or previous_goal_id != previous[0]
                        or previous[1] != p.get('map_context')
                        or time.monotonic() > previous[2]
                    ):
                        raise ValueError('Go2 map leg is no longer current')
                elif hasattr(self.hw, 'check_task_mode'):
                    self.hw.check_task_mode()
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
                if 'entry_arc_deg' in p and (self.drive_model != 'differential' or not stationary(s)):
                    raise ValueError('Go2 entry arc requires a stationary differential chassis')
                v = None
                duration = number(p.get('motion_timeout_s', p.get('timeout_s', 45)), 300)
                if duration <= 0:
                    raise ValueError('invalid deadline')
            if self.current:
                raise ValueError('motion already active')
            key = uuid.uuid4().hex
            self.guard_failure = None
            self.control_stop_reason = None
            job = dict(id=key, op=op, status='running', motion_timeout_s=duration)
            if len(self.jobs) >= 64:
                del self.jobs[next(iter(self.jobs))]
            self.jobs[key] = job
            self.current = dict(
                id=key,
                job=job,
                cruise_speed_m_s=cruise,
                op=op,
                more_legs=more_legs is True and owner is None and op == 'goto',
                goal=goal,
                position_only=op == 'goto' and p.get('yaw') is None,
                region=p.get('region'),
                rolling=p.get('rolling', False),
                observation=p.get('observation', False),
                survey_pass=survey_pass,
                entry_arc_deg=p.get('entry_arc_deg'),
                velocity=v,
                deadline=now + duration,
                context=context(s),
                owner=owner,
                stop=False,
            )
            self.navigation = dict(
                id=key,
                cruise_speed_m_s=cruise,
                state='planning' if self.grid else 'executing',
                target=list(goal) if goal else None,
                commanded_velocity=[0.0, 0.0, 0.0],
                motion_timeout_s=duration,
                arrival_mode='observation'
                if self.current['observation']
                else ('position' if self.current['position_only'] else 'pose'),
            )
            self.worker = threading.Thread(target=self._run, args=(self.current,), daemon=True)
            self.worker.start()
            return dict(job)

    def _observation_route(self, s, task, goal, *, max_turn_deg=None):
        """A straight, fully observed, forward continuation with a modest heading change."""
        if not inside_region(goal, task['region']):
            raise NoObservedCorridor('observation continuation is outside the exploration region')
        pos = s['position'][:2]
        bearing = math.atan2(goal[1] - pos[1], goal[0] - pos[0])
        max_turn = task.get('stream_turn_deg', 20) if max_turn_deg is None else max_turn_deg
        kind = survey_continuation(pos, s['heading'], task['goal'], goal, max_turn)
        if (
            not kind
            or (kind == 'bend' and not task.get('survey_pass'))
            or abs(math.remainder(goal[2] - bearing, math.tau)) > math.radians(20)
        ):
            raise NoObservedCorridor('observation continuation requires a gentle forward segment')
        self.grid.check_destination(pos, goal, goal[2], approach=True)
        if not self.grid.segment_clear(pos, goal[:2]):
            raise NoObservedCorridor('observation continuation lacks observed segment clearance')
        if not self.grid.swept_clear(pos, goal[:2], s['heading']):
            raise NoObservedCorridor('observation continuation lacks swept footprint clearance')
        if not self.grid.arc_clear(pos, s['heading'], self.last_motion[0], 0.8, task['region']):
            raise NoObservedCorridor('observation continuation lacks current arc clearance')
        return [tuple(goal[:2])]

    def append_observation(
        self, owner, job_id, parameters, *, deadline=None, max_turn_deg=20, handoff_distance_m=0.45
    ):
        """In-process native exploration only. This API is never exposed over HTTP."""
        with self.lock:
            task = self.current
            if (
                not owner
                or owner != self.autonomy_owner
                or owner != self.owner
                or not task
                or task['id'] != job_id
                or task['owner'] != owner
                or task['stop']
                or task['op'] != 'goto'
                or not task['rolling']
                or not task['observation']
                or task.get('entry_arc_deg') is not None
                or task.get('terminal') is not None
                or task.get('queued_observation') is not None
            ):
                raise ValueError('only the current native observation job can append one goal')
            s = self._check(owner)
            if context(s) != task['context'] or parameters.get('map_context') != task['context']:
                raise ValueError('observation continuation context changed')
            if set(parameters) != {'x', 'y', 'yaw', 'map_context'}:
                raise ValueError('invalid observation continuation parameters')
            goal = target(s, 'goto', parameters)
            if not 10 <= number(max_turn_deg, 55) <= 55:
                raise ValueError('invalid observation continuation turn limit')
            if not 0.40 <= number(handoff_distance_m, 0.80) <= 0.80:
                raise ValueError('invalid observation handoff distance')
            self._observation_route(s, task, goal, max_turn_deg=max_turn_deg)
            now = time.monotonic()
            if deadline is not None:
                number(deadline, now + 900)
                if deadline <= now or (
                    task.get('stream_deadline') is not None and task['stream_deadline'] != deadline
                ):
                    raise ValueError('invalid observation stream deadline')
            task.setdefault('stream_deadline', deadline if deadline is not None else task['deadline'])
            task['stream_turn_deg'] = max_turn_deg
            task['handoff_distance_m'] = handoff_distance_m
            task['queued_observation'] = goal
            task['queued_bend'] = (
                survey_continuation(s['position'], s['heading'], task['goal'], goal, max_turn_deg) == 'bend'
            )
            task['job']['queued_observation'] = list(goal)
            self.navigation['queued_observation'] = list(goal)
            return dict(queued=True, job_id=job_id, goal=list(goal))

    def discard_observation(self, owner, job_id):
        with self.lock:
            task = self.current
            if (
                not owner
                or owner != self.autonomy_owner
                or owner != self.owner
                or not task
                or task['id'] != job_id
                or task['owner'] != owner
            ):
                return False
            task.pop('queued_observation', None)
            task.pop('queued_bend', None)
            task['job'].pop('queued_observation', None)
            self.navigation.pop('queued_observation', None)
            return True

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

    def _poll_extension(self, state, task, endpoint, now):
        """One speculative search per job. Only the control thread may adopt it."""
        pos = tuple(state['position'][:2])
        yaw = state['heading']
        key = (tuple(task['goal']), tuple(endpoint), self.grid.context)
        pending = task.get('extension_search')
        if pending is not None:
            future, started, origin, heading, original = pending
            if not future.done():
                return None
            task.pop('extension_search')
            self.navigation['extension_pending'] = False
            self.navigation['extension_latency_s'] = now - started
            route = future.result()
            if not route or original != key or task.get('stop') or now - started > 1.0:
                return None
            if math.dist(origin, pos) > 0.25 or abs(math.remainder(yaw - heading, math.tau)) > 0.25:
                return None
            # A long or changed path is handled from rest. Never install a
            # detour based on an older map. Validate the new direct leg on
            # the current grid before the usual per-command swept arc test.
            if len(route) != 1 or not self.grid.swept_clear(pos, route[0], yaw):
                return None
            if not self.grid.segment_clear(pos, route[0]):
                return None
            if route[0] == key[0][:2] and self.drive_model == 'differential':
                goal = self._planning_goal(state, task)
                if not self.grid.swept_clear(goal, goal, goal[2]):
                    return None
            return route
        if now - task.get('extension_started', -math.inf) < 0.24:
            return None
        grid = self.grid.snapshot()
        goal = tuple(self._planning_goal(state, task))
        region = tuple(task['region']) if task.get('region') else None
        differential = self.drive_model == 'differential'
        limit = self.path_limit_m
        future = Future()

        def search():
            try:
                result = grid.rolling_route(
                    pos, yaw, goal, region, differential=differential, max_path_length_m=limit
                )
            except ValueError:
                result = None
            except Exception as exc:
                future.set_exception(exc)
                return
            future.set_result(result)

        task['extension_search'] = future, now, pos, yaw, key
        task['extension_started'] = now
        self.navigation['extension_pending'] = True
        threading.Thread(target=search, name='go2-route-extension', daemon=True).start()
        return None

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
            task.get('position_only')
            or abs(math.remainder(s['heading'] - goal[2], math.tau))
            <= (0.045 if rotation else TerminalPose.RELEASE_YAW_TOLERANCE_RAD)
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
            arrival = ObservationPose if task.get('observation') else TerminalPose
            terminal = task['terminal'] = arrival(
                task['goal'], task.get('position_only', False), s, time.monotonic()
            )
            if task.get('observation'):
                terminal.onboard_view = self._onboard_owner(task.get('owner'))
            terminal.scan_turn = bool(
                task.get('observation')
                and self._onboard_owner(task.get('owner'))
                and math.dist(task['goal'][:2], s['position'][:2]) <= 0.02
                and abs(math.remainder(task['goal'][2] - s['heading'], math.tau)) <= math.radians(92)
            )
        return terminal

    def _run(self, task):
        error = None
        arc = None
        route_blocked = False
        view_shifted = False
        inspection_required = False
        claimed = False
        handover_failure = None
        best = {}
        progress = time.monotonic()
        stalled_at = None
        settled = None
        route, route_index, replans = [], 0, 0
        replan_burst, replan_budget_at = 0, 0.0
        last_tick = time.monotonic()
        previous_velocity = (0.0, 0.0, 0.0)
        phase = None
        fixed = task['op'] == 'move_by'
        stopped_for_obstacle = None
        destination_wait_at = None
        extensions = 0
        travelled = 0.0
        segment_offset = 0.0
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
                survey_origin = tuple(initial['position'][:2]) if task.get('survey_pass') else None
                if self.grid:
                    if not self.mapping:
                        self.grid.update(self.hw.frame())
                    self.grid.mark_support(initial['position'])
                    if task.get('entry_arc_deg') is not None:
                        arc = EntryArc(initial['position'], initial['heading'], task['entry_arc_deg'])
                        if (
                            not stationary(initial)
                            or math.dist(arc.endpoint, task['goal'][:2]) > 0.04
                            or abs(math.remainder(arc.end_heading - task['goal'][2], math.tau)) > 0.05
                            or not arc.clear(self.grid, task['region'])
                        ):
                            raise NoObservedCorridor('Go2 entry arc not available on the onboard grid')
                        self.navigation.update(
                            state='executing',
                            rolling=True,
                            phase='entry_arc_start',
                            entry_arc_deg=arc.degrees,
                            route=[arc.pose(i / 10)[0] for i in range(1, 7)],
                        )
                        last_position = initial['position'][:2]
                    elif task['goal'] is not None:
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
            try:
                self.hw.route(True)
            except HandoverError as exc:
                handover_failure = exc.details
                raise
            while True:
                if (
                    stopped_for_obstacle is not None
                    or arc is not None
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
                        # A sustained forward command with no measured displacement
                        # can indicate a snag below the LiDAR slice. Never auto-retry.
                        if not task.get('observation') or self.last_motion[0][0] < 0.20:
                            stalled_at = None
                        elif stalled_at is None or math.dist(pos, stalled_at[1]) >= 0.015:
                            stalled_at = now, tuple(pos)
                        elif now - stalled_at[0] >= 1.25:
                            raise DriveStalled(
                                'Go2 sustained drive without displacement; inspect feet and cables'
                            )
                        travelled += math.dist(last_position, pos)
                        last_position = pos
                        if travelled - segment_offset > self.path_limit_m:
                            raise ValueError('Go2 rolling path exceeds distance budget')
                        if travelled - replan_budget_at > 0.75:
                            replan_burst, replan_budget_at = 0, travelled
                        self.navigation['travelled_m'] = travelled
                        self.navigation['segment_travelled_m'] = travelled - segment_offset
                    queued = task.get('queued_observation')
                    bend = task.get('queued_bend', False)
                    if (
                        queued is not None
                        and arc is None
                        and recovery is None
                        and not initial_pending
                        and stopped_for_obstacle is None
                        and entry is None
                        and pivot is None
                        and task.get('terminal') is None
                        and arrival_settled_at is None
                        and (
                            math.dist(s['position'][:2], task['goal'][:2])
                            <= task.get('handoff_distance_m', 0.45)
                            or (bend and math.dist(s['position'][:2], survey_origin) >= 0.15)
                        )
                    ):
                        self.discard_observation(task['owner'], task['id'])
                        try:
                            next_route = self._observation_route(s, task, queued)
                        except (ValueError, NoGroundPath) as exc:
                            # The old destination remains authoritative and stops normally.
                            self.navigation['continuation_rejected'] = str(exc)
                        else:
                            observed = dict(
                                rerouted=bend,
                                position=list(s['position']),
                                heading=s['heading'],
                                target=list(task['goal']),
                                odom_stamp_s=s.get('odom_stamp_s'),
                            )
                            task['job'].setdefault('observations', []).append(observed)
                            task['goal'] = queued
                            # Only a validated native handoff starts a new bounded leg.
                            # Preserve total travel for diagnostics and manager budgeting.
                            segment_offset = travelled
                            if survey_origin is not None:
                                survey_origin = tuple(s['position'][:2])
                            task['job']['current_goal'] = list(queued)
                            task['deadline'] = min(task['stream_deadline'], now + 180)
                            task.pop('terminal', None)
                            route, route_index = next_route, 0
                            entry = pivot = pocket = None
                            corner_entry = initial_pending = False
                            destination_wait_at = arrival_settled_at = settled = None
                            task.pop('extension_started', None)
                            extensions = terminal_retries = 0
                            phase = None
                            best.clear()
                            progress = now
                            initial = s
                            for key in ('terminal', 'continuation_rejected'):
                                self.navigation.pop(key, None)
                            self.navigation.update(
                                target=list(queued),
                                route=route,
                                partial=False,
                                phase='observation_continuation',
                                state='executing',
                                observation_passes=len(task['job']['observations']),
                            )
                    if arc is not None:
                        if travelled > 0.90:
                            raise ValueError('Go2 entry arc exceeded its local travel bound')
                        v, name = arc.command(
                            s, self.grid, self.limits, previous_velocity, now - last_tick, now, task['region']
                        )
                        v = limit_delayed_scan(s, v, task.get('cruise_speed_m_s'))
                        self.navigation.update(phase=name, commanded_velocity=list(v), tick_s=now - last_tick)
                        self._move_checked(task, v)
                        previous_velocity, last_tick = v, now
                        if arc.done:
                            break
                        continue
                    # A moving survey samples the actual pose. With no valid
                    # continuation, finish the pass before entering precision
                    # control. The manager verifies rest and takes a new scan.
                    if (
                        survey_origin is not None
                        and task.get('terminal') is None
                        and previous_velocity[0] > 0
                        and recovery is None
                        and entry is None
                        and pivot is None
                        and not initial_pending
                        and stopped_for_obstacle is None
                    ):
                        remaining = math.dist(s['position'][:2], task['goal'][:2])
                        if (
                            remaining <= TerminalPose.ENTER_M
                            and math.dist(survey_origin, task['goal'][:2]) - remaining >= 0.10
                        ):
                            self._move_checked(task, (0.0, 0.0, 0.0))
                            task['job']['survey_stop'] = list(s['position'][:2])
                            self.navigation.update(
                                phase='survey_resample', commanded_velocity=[0.0, 0.0, 0.0]
                            )
                            break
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
                        v = limit_delayed_scan(s, v, task.get('cruise_speed_m_s'))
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
                        remaining = recovery.remaining_s(s['position'], s['heading'])
                        if recovery.clear_at is None and remaining > 0:
                            clear = recovery.clear_for_braking(self.grid, s['position'], s['heading'])
                        else:
                            clear = self.grid.swept_clear(s['position'], s['position'], s['heading'])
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
                                    if not recovery.occupied and not cells & self.grid.occupied:
                                        raise NoObservedCorridor(
                                            'Go2 turn ended with an unobserved outer margin'
                                        )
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
                        v = limit_delayed_scan(s, v, task.get('cruise_speed_m_s'))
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
                            if rejection['reason'] == 'measured_clearance_decreased' and recoveries < 2:
                                # Brake before evaluating a new measured start.
                                # The next escape must pass the complete kernel;
                                # never keep driving the rejected prediction.
                                self._move_checked(task, (0.0, 0.0, 0.0))
                                previous_velocity = (0.0, 0.0, 0.0)
                                recovery = None
                                initial_pending = True
                                initial_error = 'Go2 recovery rejected: ' + rejection['reason']
                                initial_started = now
                                initial_retry_at = now + 0.25
                                initial_retry_generation = self.grid.generation
                                route = []
                                entry = pivot = pocket = None
                                route_index = 0
                                best.clear()
                                phase = None
                                progress = last_tick = now
                                self.navigation.update(
                                    state='braking',
                                    phase='recovery_reobserve',
                                    route=[],
                                    commanded_velocity=[0.0, 0.0, 0.0],
                                )
                                continue
                            raise NoObservedCorridor('Go2 recovery rejected: ' + rejection['reason'])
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
                            if remaining <= 0.65 and self.grid.segment_clear(pos, route[route_index]):
                                new = self._poll_extension(s, task, route[-1], now)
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
                    v = limit_delayed_scan(s, v, task.get('cruise_speed_m_s'))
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
                                raise NoObservedCorridor('ground corridor blocked or no longer observed')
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
                                raise NoObservedCorridor('ground corridor blocked or no longer observed')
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
                        if (
                            entry is not None
                            and pivot is None
                            and resample_turn_approach(
                                s,
                                task.get('observation'),
                                phase,
                                residual,
                                v,
                                math.dist(pos, initial['position'][:2]),
                                now - progress,
                            )
                        ):
                            # Reject only the temporary view. The manager waits
                            # for release and fresh support before replanning.
                            raise NoObservedCorridor(
                                'short survey turn approach settled; choose another view'
                            )
                        if settled is None and now - progress > 3.5:
                            raise ValueError('Go2 blocked or not making progress')
                    previous_velocity, last_tick = v, now
                    self.navigation['commanded_velocity'] = list(v)
                    self._move_checked(task, v)
                time.sleep(0.05)
        except Exception as exc:
            error = str(exc)
            inspection_required = isinstance(exc, DriveStalled)
            view_shifted = isinstance(exc, ObservationShifted)
            route_blocked = isinstance(
                exc, (NoGroundPath, NoObservedCorridor, DestinationOccupied, NoTurnSpace)
            ) or (
                isinstance(exc, NoStartSpace)
                and task['op'] == 'move_by'
                and self._onboard_owner(task['owner'])
            )
        finally:
            with self.lock:
                task['stop'], cancelled = True, task['stop']
                task.pop('queued_observation', None)
                task['job'].pop('queued_observation', None)
            if claimed:
                with self.watch_lock:
                    self._release_after_job(task)
                    if self.fault:
                        error = self.fault
            with self.lock:
                job = task['job']
                if task.get('release_failures'):
                    job['release_failures'] = list(task['release_failures'])
                    job['release_confirmed'] = bool(task.get('released') and not self.fault)
                    self.navigation.update(
                        release_failures=job['release_failures'], release_confirmed=job['release_confirmed']
                    )
                job['status'] = 'error' if error else 'cancelled' if cancelled else 'done'
                if job['status'] == 'done' and task.get('more_legs'):
                    self.continuation = (job['id'], task['context'], time.monotonic() + 3.0)
                self.navigation.update(
                    state='failed' if error else 'cancelled' if cancelled else 'arrived',
                    commanded_velocity=[0.0, 0.0, 0.0],
                )
                if error:
                    job['error'] = {'message': error}
                    if handover_failure:
                        job['error']['handover'] = handover_failure
                        # The first nonzero write follows a successful claim.
                        # A missed claim reply may be reconsidered only after
                        # BOTH the zero write and the release returned success.
                        if (
                            handover_failure['code'] == 3104
                            and handover_failure['stage'] in ('switch check', 'acquire')
                            and self._onboard_owner(task['owner'])
                            and not (self.fault or self.guard_failure or cancelled)
                        ):
                            job['error']['handover_timeout_released'] = True
                    if inspection_required:
                        job['error']['inspection_required'] = True
                    if route_blocked and not (self.fault or self.guard_failure or cancelled):
                        job['error']['route_blocked'] = True
                    if view_shifted and not (self.fault or self.guard_failure or cancelled):
                        job['error']['view_shifted'] = True
                    if task.get('terminal') is not None:
                        self.navigation['terminal'] = task['terminal'].record(time.monotonic())
                        job['error']['terminal'] = self.navigation['terminal']
                    if self.navigation.get('recovery_rejection'):
                        job['error']['recovery_rejection'] = self.navigation['recovery_rejection']
                    if self.guard_failure:
                        job['error']['guard_sample'] = dict(self.guard_failure)
                    self.navigation['error'] = error
                    if self.grid and task['goal'] is not None:
                        job['error']['goal_footprint'] = self.grid.footprint_diagnostics(
                            task['goal'], task['goal'][2]
                        )
                        job['error']['goal_evidence'] = self.grid.destination_evidence(
                            task['goal'], task['goal'][2] if self.drive_model == 'differential' else None
                        )
                        state = self.hw.state()
                        if state.get('position'):
                            job['error']['current_footprint'] = self.grid.footprint_diagnostics(
                                state['position'], state.get('heading')
                            )
                            job['error']['current_evidence'] = self.grid.destination_evidence(
                                state['position'], state.get('heading')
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
