"""Persistent onboard exploration. All movement remains subject to Controller guards.

The worker and its local heartbeat run on the robot. HTTP clients only start, inspect
or cancel a task and do not supply its heartbeat. A process restart never resumes it.
"""

from __future__ import annotations

import json
import math
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path

import numpy as np

from ..ground_route import new_grid
from ..survey_map import Capture, Scan, context_key, map_stem, state_context
from .exploration import GroundExplorer
from .home import compare_home, local_points
from .motion import stationary
from .navigation import NoStartSpace, fit_ground_plane, inside_region
from .recovery import scan_turn
from .terminal import TerminalPose, heading_conflict

FLOOR_WARNING = 'registered ground exceeds the flat-floor navigation envelope'


class TaskStopped(RuntimeError):
    pass


class GuardStopped(TaskStopped):
    pass


class LidarGap(TaskStopped):
    pass


class OdomGap(LidarGap):
    pass


class AvoidanceTimeout(TaskStopped):
    def __init__(self, sample):
        super().__init__('Go2 avoidance service timeout (3104)')
        self.sample = sample


class FloorCheck(TaskStopped):
    def __init__(self, sample):
        super().__init__(FLOOR_WARNING)
        self.sample = sample


class JobRejected(TaskStopped):
    def __init__(self, error):
        super().__init__(error.get('message') or 'onboard motion failed')
        self.details = error


def _observed_passage(grid, start, end, heading):
    cells = grid.swept_cells(start, end, heading)
    return not (cells & grid.occupied or cells - grid.free)


def home_turn_approach(grid, position, heading, home, region, *, candidate=None):
    """Find a fully observed, forward-only approach along the original home yaw."""
    start = position[:2]
    if (
        grid.warning
        or not inside_region(start, region)
        or not inside_region(home, region)
        or math.dist(start, home[:2]) > TerminalPose.ENTER_M
    ):
        return None
    yaw = home[2]
    for distance in (0.60, 0.75):
        point = (home[0] - distance * math.cos(yaw), home[1] - distance * math.sin(yaw))
        if candidate is not None and point != candidate:
            continue
        if not inside_region(point, region) or not grid.turn_clear(point, TerminalPose.POSITION_TOLERANCE_M):
            continue
        bearing = math.atan2(point[1] - start[1], point[0] - start[0])
        if (
            heading_conflict(grid, start, heading, bearing) is None
            and _observed_passage(grid, start, point, bearing)
            and _observed_passage(grid, point, home, yaw)
        ):
            return point, bearing
    return None


def sensor_diagnostic(state):
    return {
        key: state.get(key)
        for key in (
            'mode',
            'task_mode_check',
            'avoidance_enabled',
            'avoidance_age_s',
            'avoidance_check',
            'avoidance_sequence',
            'avoidance_faults',
            'avoidance_streak',
            'avoidance_timeout_only',
            'handover',
            'lidar_ok',
            'lidar_age_s',
            'lidar_degraded',
            'lidar_fresh_limit_s',
            'validated_grid_age_s',
            'lidar_gap_only',
            'lidar_receive_age_s',
            'lidar_odom_offset_s',
            'lidar_paired_odom_offset_s',
            'unpaired_lidar_frames',
            'rejected_lidar_frames',
            'sensor_error',
            'lidar_stream',
            'lidar_recent_gaps',
            'lidar_self_filter',
            'last_near_body_sample',
            'localisation_ok',
            'measured_velocity_world',
            'sport_velocity_m_s',
            'roll_pitch_deg',
            'odom_stamp_s',
            'odom_receive_age_s',
            'odom_epoch',
            'mapping_processing_s',
            'ground_grid',
            'control_heartbeat',
        )
    }


def _number(value, low, high, label):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('invalid ' + label)
    return value


def _point(value, size, label):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError('invalid ' + label)
    return [_number(v, -1000, 1000, label) for v in value]


def settings(raw):
    if not isinstance(raw, dict) or set(raw) - {
        'max_leg_m',
        'spacing_m',
        'timeout_s',
        'max_actions',
        'distance_budget_m',
        'return_home',
        'return_only',
        'return_time_reserve_s',
        'return_battery_fraction',
        'map_name',
        'home_pose',
        'return_trail',
        'device_id',
        'request_id',
        'planning_distance_m',
        'planning_period_s',
        'handoff_distance_m',
        'continuation_turn_deg',
        'cruise_speed_m_s',
        'region',
    }:
        raise ValueError('unsupported onboard task settings')
    cfg = dict(
        max_leg_m=3.0,
        spacing_m=0.4,
        timeout_s=900,
        max_actions=160,
        distance_budget_m=200,
        return_home=True,
        return_battery_fraction=0.30,
        map_name='map',
        device_id='GO2-01',
        planning_distance_m=2.2,
        planning_period_s=0.25,
        handoff_distance_m=0.60,
        continuation_turn_deg=45,
    )
    cfg.update(raw)
    request_id = cfg.get('request_id')
    if request_id is not None and (
        not isinstance(request_id, str)
        or len(request_id) != 32
        or any(ch not in '0123456789abcdef' for ch in request_id)
    ):
        raise ValueError('invalid request_id')
    _number(cfg['spacing_m'], 0.35, 1.5, 'spacing_m')
    _number(cfg['max_leg_m'], cfg['spacing_m'], 3.0, 'max_leg_m')
    _number(cfg['timeout_s'], 20, 900, 'timeout_s')
    _number(cfg['distance_budget_m'], 1, 2000, 'distance_budget_m')
    _number(cfg['return_battery_fraction'], 0.25, 1.0, 'return_battery_fraction')
    _number(cfg['planning_distance_m'], 0.8, 3.0, 'planning_distance_m')
    _number(cfg['planning_period_s'], 0.10, 1.0, 'planning_period_s')
    _number(cfg['handoff_distance_m'], 0.40, 0.80, 'handoff_distance_m')
    _number(cfg['continuation_turn_deg'], 10, 55, 'continuation_turn_deg')
    if 'cruise_speed_m_s' in cfg:
        _number(cfg['cruise_speed_m_s'], 0.30, 1.0, 'cruise_speed_m_s')
    if 'region' in cfg:
        region = cfg['region'] = _point(cfg['region'], 7, 'region')
        if not (region[3] < region[5] and region[4] < region[6]):
            raise ValueError('invalid onboard exploration region')
    _number(cfg['max_actions'], 1, 1000, 'max_actions')
    if type(cfg['max_actions']) is not int or type(cfg['return_home']) is not bool:
        raise ValueError('invalid action budget or return_home')
    if type(cfg.get('return_only', False)) is not bool or (
        cfg.get('return_only') and (not cfg['return_home'] or 'home_pose' not in cfg)
    ):
        raise ValueError('return_only requires return_home and an explicit home_pose')
    name = cfg['map_name']
    # A task directory already has a unique ID. Keep unnamed retries deterministic.
    cfg['map_name'] = map_stem(
        'map' if name is None or (isinstance(name, str) and not name.strip()) else name
    )
    if not isinstance(cfg['device_id'], str) or not 1 <= len(cfg['device_id']) <= 128:
        raise ValueError('invalid device_id')
    cfg.setdefault('return_time_reserve_s', min(120, cfg['timeout_s'] / 3))
    _number(cfg['return_time_reserve_s'], 0, cfg['timeout_s'] - 1, 'return_time_reserve_s')
    if 'home_pose' in cfg:
        cfg['home_pose'] = _point(cfg['home_pose'], 3, 'home_pose')
        cfg['home_pose'][2] = math.remainder(cfg['home_pose'][2], math.tau)
    trail = cfg.get('return_trail', [])
    if not isinstance(trail, list) or len(trail) > 10000 or (trail and 'home_pose' not in cfg):
        raise ValueError('return_trail requires home_pose and at most 10000 points')
    cfg['return_trail'] = [_point(p, 2, 'return_trail') for p in trail]
    if any(math.dist(a, b) > 3.0 for a, b in zip(cfg['return_trail'], cfg['return_trail'][1:])):
        raise ValueError('return trail contains a gap larger than 3 m')
    return cfg


class AutonomyManager:
    def __init__(self, controller, directory):
        self.controller = controller
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.active = None
        self.tasks = {}
        self.closed = False
        for path in self.directory.glob('*/manifest.json'):
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                if data.get('task_id') != path.parent.name:
                    continue
                if data.get('status') == 'running':
                    data.update(
                        status='interrupted',
                        phase='finished',
                        error='onboard service restarted',
                        stopped=None,
                        returned_home=False,
                        updated_at=time.time(),
                    )
                    self._write(path, data)
                self.tasks[data['task_id']] = data
            except (ValueError, OSError):
                continue

    @staticmethod
    def _write(path, data):
        temporary = path.with_suffix('.tmp')
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8'
        )
        temporary.replace(path)

    def _update(self, run, **values):
        with self.lock:
            run['manifest'].update(values, updated_at=time.time())
            self._write(run['path'] / 'manifest.json', run['manifest'])

    def _event(self, run, kind, **payload):
        record = dict(at=time.time(), kind=kind, **payload)
        with (run['path'] / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')

    def status(self, task_id=None):
        with self.lock:
            if task_id is None:
                task_id = (
                    self.active['id']
                    if self.active
                    else max(self.tasks, key=lambda key: self.tasks[key].get('created_at', 0), default=None)
                )
            if task_id not in self.tasks:
                raise ValueError('unknown onboard task')
            return json.loads(json.dumps(self.tasks[task_id], allow_nan=False))

    def list_tasks(self):
        with self.lock:
            return [self.status(key) for key in self.tasks]

    def start(self, raw):
        cfg = settings(raw)
        with self.lock:
            request_id = cfg.get('request_id')
            if request_id in self.tasks:
                if settings(self.tasks[request_id]['settings']) != cfg:
                    raise ValueError('request_id already exists with different task settings')
                return self.status(request_id)
            if self.closed or self.active is not None:
                raise ValueError('onboard task manager is closed or busy')
            s = self.controller.state()
            if (
                not s.get('motion_ready')
                or not s.get('rolling_navigation')
                or s.get('motion_active')
                or getattr(self.controller, 'owner', None) is not None
                or not s.get('localisation_ok')
                or not s.get('avoidance_enabled')
                or not s.get('lidar_ok')
                or not stationary(s)
                or state_context(s) is None
            ):
                raise ValueError(s.get('motion_blocked') or 'onboard task requires a ready stationary Go2')
            start = _point(s.get('position'), 3, 'starting position')
            home = cfg.get('home_pose', [start[0], start[1], s['heading']])
            trail = cfg['return_trail']
            if not all(inside_region(point, cfg.get('region')) for point in (start, home, *trail)):
                raise ValueError('start, home or return trail outside onboard exploration region')
            if math.dist(home[:2], start[:2]) > 3 and not trail:
                raise ValueError('distant custom home requires an observed return trail')
            if trail and (math.dist(trail[0], home[:2]) > 3 or math.dist(trail[-1], start[:2]) > 3):
                raise ValueError('custom return trail does not connect home to the current position')
            key = request_id or uuid.uuid4().hex
            path = self.directory / key
            path.mkdir()
            manifest = dict(
                task_id=key,
                status='running',
                phase='starting',
                created_at=time.time(),
                updated_at=time.time(),
                settings=cfg,
                home_pose=home,
                custom_home='home_pose' in cfg,
                start_pose=[start[0], start[1], s['heading']],
                context=list(state_context(s)),
                complete=False,
                returned_home=False,
                stopped=None,
                map_file=None,
                images={},
                error=None,
                distance_travelled_m=0.0,
                waypoints=0,
                lidar_recoveries=0,
                odom_recoveries=0,
            )
            run = dict(
                id=key,
                path=path,
                manifest=manifest,
                cancel=threading.Event(),
                beat_done=threading.Event(),
                context=state_context(s),
                avoidance_faults=s.get('avoidance_faults'),
                home=home,
                trail=list(trail),
                previous=None,
                distance=0.0,
                capture=Capture(cfg['device_id'], ground=new_grid(s)),
                heartbeat_error=None,
                stopping=False,
                acquired=False,
                home_clouds=[],
                checkpoint_at=time.monotonic(),
                progress_at=0.0,
            )
            self.tasks[key] = manifest
            self.active = run
            try:
                self._update(run)
                self.controller.set_autonomy_owner(key)
                self.controller.operator(key, 'acquire')
                run['acquired'] = True
                self.controller.operator(key, 'link_watch')
                self.controller.operator(key, 'link_beat', sequence=1)
                run['beat'] = threading.Thread(
                    target=self._beat, args=(run,), daemon=True, name='go2-autonomy-beat'
                )
                run['thread'] = threading.Thread(
                    target=self._run, args=(run,), daemon=True, name='go2-autonomy-task'
                )
                run['beat'].start()
                run['thread'].start()
            except Exception as exc:
                run['beat_done'].set()
                if run['acquired']:
                    with suppress(Exception):
                        self.controller.operator(key, 'stop')
                    with suppress(Exception):
                        self.controller.operator(key, 'release')
                with suppress(Exception):
                    self.controller.set_autonomy_owner(None)
                self.active = None
                with suppress(Exception):
                    self._update(run, status='failed', phase='finished', error=str(exc))
                raise
            return self.status(key)

    def _beat(self, run):
        sequence = 1
        while not run['beat_done'].wait(0.35):
            try:
                sequence += 1
                self.controller.operator(run['id'], 'link_beat', sequence=sequence)
            except Exception as exc:
                if not run['stopping'] and not run['cancel'].is_set():
                    run['heartbeat_error'] = str(exc)
                    with suppress(Exception):
                        self.controller.operator(run['id'], 'stop')
                return

    def cancel(self, task_id):
        with self.lock:
            if task_id not in self.tasks:
                raise ValueError('unknown onboard task')
            run = self.active
            if not run or run['id'] != task_id:
                return self.status(task_id)
            run['cancel'].set()
        self.controller.operator(task_id, 'stop')
        return self.status(task_id)

    def _state(self, run, *, allow_gap=False):
        if run['cancel'].is_set():
            raise TaskStopped('task cancelled')
        if run['heartbeat_error']:
            reason = getattr(self.controller, 'control_stop_reason', None)
            if reason:
                raise GuardStopped(reason)
            raise GuardStopped('local heartbeat failed: ' + run['heartbeat_error'])
        s = self.controller.state()
        if state_context(s) != run['context']:
            raise GuardStopped('localization context changed')
        if s.get('avoidance_faults') != run.get('avoidance_faults'):
            self._event(run, 'avoidance_fault', diagnostics=sensor_diagnostic(s))
            raise GuardStopped('factory avoidance disabled or service fault')
        if not s.get('motion_ready'):
            if (s.get('lidar_self_filter') or {}).get('status') == 'inspection required':
                self._update(run, inspection_required=True)
                self._event(run, 'inspection_required', diagnostics=sensor_diagnostic(s))
                raise GuardStopped(
                    s.get('sensor_error') or 'unresolved near-body return; inspection required'
                )
            if (s.get('lidar_gap_only') or s.get('odom_gap_only')) and allow_gap:
                return s
            self._event(
                run,
                'motion_guard_unavailable',
                reason=s.get('motion_blocked'),
                diagnostics=sensor_diagnostic(s),
            )
            if s.get('odom_gap_only'):
                raise OdomGap(s.get('motion_blocked') or 'odometry gap')
            if s.get('lidar_gap_only'):
                raise LidarGap(s.get('motion_blocked') or 'lidar gap')
            if s.get('floor_recheck_only'):
                raise FloorCheck(s)
            if s.get('avoidance_timeout_only') and not allow_gap:
                raise AvoidanceTimeout(s)
            raise GuardStopped(s.get('motion_blocked') or 'motion guard unavailable')
        return s

    def _sample(self, run, *, allow_gap=False):
        s = self._state(run, allow_gap=allow_gap)
        capture = run['capture']
        p = s['position']
        previous = run['previous']
        if previous is not None and math.dist(previous, p[:2]) >= 0.002:
            run['distance'] += math.dist(previous, p[:2])
        run['previous'] = list(p[:2])
        if not run['trail'] or math.dist(run['trail'][-1], p[:2]) >= 0.20:
            run['trail'].append(list(p[:2]))
        frame = self.controller.hw.frame()
        if frame.get('status') == 'ready':
            if context_key(frame.get('context')) != run['context']:
                raise GuardStopped('scan context changed')
            if frame['stamp_s'] > capture.stamp:
                scan = Scan.parse(frame, run['context'])
                if frame.get('late_obstacles'):
                    grid = capture.ground.snapshot()
                    grid.restore_late_hits(frame['late_obstacles'], run['context'], scan.stamp)
                    capture.ground = grid
                capture.ingest(scan)
                capture.ground.mark_support(p)
                if len(run['home_clouds']) < 3 and not run['manifest']['custom_home']:
                    if math.dist(p[:2], run['home'][:2]) < 0.10:
                        run['home_clouds'].append(local_points(scan.points, scan.position, scan.heading))
        if capture.stop_reason:
            raise TaskStopped(capture.stop_reason)
        row = dict(
            at=time.time(),
            position=list(p),
            heading=s['heading'],
            motion_active=s.get('motion_active'),
            navigation=s.get('navigation'),
            temperatures_c=s.get('motor_temperatures_c'),
            battery_fraction=s.get('battery_fraction'),
            sensors=sensor_diagnostic(s),
        )
        with (run['path'] / 'states.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        now = time.monotonic()
        if now - run['progress_at'] >= 2:
            self._update(
                run,
                distance_travelled_m=run['distance'],
                frames=capture.count,
                position=list(p),
                heading=s['heading'],
                return_trail=run['trail'],
            )
            run['progress_at'] = now
        if capture.count and now - run['checkpoint_at'] >= 30:
            reference = capture.finish()
            temporary = run['path'] / 'map_live.tmp'
            temporary.write_bytes(reference.encode())
            temporary.replace(run['path'] / 'map_live.uavmap')
            self._update(run, map_file='map_live.uavmap')
            run['checkpoint_at'] = now
        return s

    def _frames(self, run, count=1, *, recovering=False, timeout_s=5):
        deadline = min(run['deadline'], time.monotonic() + timeout_s)
        initial = run['capture'].count
        stable = None
        while time.monotonic() < deadline:
            try:
                s = self._sample(run, allow_gap=recovering)
            except FloorCheck as exc:
                if not recovering:
                    raise
                # A route rejection may already be waiting for a stopped
                # rescan. The floor still needs its own stricter verification.
                s = self._recheck_floor(run, exc.sample)
                initial, stable = run['capture'].count, None
                continue
            if recovering and (
                not s.get('motion_ready')
                or s.get('motion_active')
                or not stationary(s)
                or s.get('lidar_degraded')
            ):
                stable = None
                initial = run['capture'].count
            elif stable is None:
                stable = time.monotonic()
            if (
                stable is not None
                and run['capture'].count >= initial + count
                and (not recovering or time.monotonic() - stable >= 0.6)
            ):
                return s
            if run['cancel'].wait(0.10):
                raise TaskStopped('task cancelled')
        if deadline == run['deadline']:
            raise GuardStopped('task deadline reached while waiting for fresh scans')
        raise GuardStopped(f'fresh scans or stopped posture did not recover within {timeout_s} s')

    def _recover_lidar(self, run, *, odometry=False):
        key = 'odom_recoveries' if odometry else 'lidar_recoveries'
        self.controller.stop(run['id'])
        started = time.monotonic()
        phase = run['manifest'].get('phase', 'exploring')
        if odometry:
            if run['manifest'].get(key, 0) >= 3:
                raise GuardStopped('odometry recovery limit reached')
        else:
            recent = [t for t in run.get('lidar_pauses', ()) if started - t < 60]
            if len(recent) >= 3 and run.get('lidar_retries', 0) >= 3:
                raise GuardStopped('lidar recovery limit reached within 60 s')
            run['lidar_pauses'] = [*recent, started]
            run['lidar_retries'] = run.get('lidar_retries', 0) + 1 if recent else 1
            self._update(run, phase='waiting_lidar')
        self._event(
            run,
            'odom_pause' if odometry else 'lidar_pause',
            diagnostics=sensor_diagnostic(self.controller.state()),
        )
        # Extend only the stopped reacquisition window. Neither the raw
        # receive watchdog nor the validated-grid age changes during motion.
        s = self._frames(run, 3, recovering=True, timeout_s=5 if odometry else 15)
        s = self._verify_support(run, s)
        self._event(
            run,
            'odom_recovered' if odometry else 'lidar_recovered',
            wait_s=time.monotonic() - started,
            position=s['position'],
        )
        self._update(run, phase=phase, **{key: run['manifest'].get(key, 0) + 1})
        return s

    def _recheck_avoidance(self, run, sample):
        """Stop on a missing reply. Only new, affirmative SwitchGet results can release the pause."""
        self.controller.stop(run['id'])
        count = run['manifest'].get('avoidance_recoveries', 0)
        # Count consecutive retries between confirmed motion completions.
        # A good switch poll alone must never reset a failed control claim.
        retries = run.get('avoidance_retries', 0)
        seq = sample.get('avoidance_sequence')
        handover = sample.get('handover') or {}
        if retries >= 3:
            raise GuardStopped('avoidance recovery limit reached')
        if (
            type(seq) is not int
            or type(run.get('avoidance_faults')) is not int
            or sample.get('avoidance_faults') != run['avoidance_faults']
            or (
                (sample.get('avoidance_check') or {}).get('switch_code') != 3104
                and not (
                    handover.get('code') == 3104 and handover.get('stage') in ('switch check', 'acquire')
                )
            )
        ):
            raise GuardStopped('avoidance timeout cannot be recovered')
        phase = run['manifest']['phase']
        self._event(run, 'avoidance_pause', diagnostics=sensor_diagnostic(sample))
        self._update(run, phase='verifying_avoidance')
        until = min(run['deadline'], time.monotonic() + 5)
        stable = None
        initial = run['capture'].count
        while time.monotonic() < until:
            if run['cancel'].wait(0.1):
                raise TaskStopped('task cancelled')
            try:
                s = self._sample(run)
            except AvoidanceTimeout as exc:
                # Several requests can expire during one service interruption.
                # Stay at zero and start counting positive replies from the most
                # recent timeout, without extending the original deadline.
                current = exc.sample.get('avoidance_sequence')
                if type(current) is not int or current < seq:
                    raise GuardStopped('avoidance sequence reset') from exc
                seq = current
                stable = None
                continue
            check = s.get('avoidance_check') or {}
            if (
                s.get('avoidance_sequence', 0) < seq + 2
                or s.get('avoidance_streak', 0) < 2
                or s.get('mode') != 'mcf'
                or check.get('switch_code') != 0
                or check.get('version_match') is not True
                or check.get('switch_enabled') is not True
                or not s.get('avoidance_enabled')
                or s.get('motion_active')
                or not stationary(s)
                or s.get('lidar_degraded')
            ):
                stable = None
                continue
            now = time.monotonic()
            if now >= until:
                break
            if stable is None:
                stable, initial = now, run['capture'].count
            if now - stable < 0.6 or run['capture'].count < initial + 3:
                continue
            support = (s.get('ground_grid') or {}).get('physical_support') or {}
            if support.get('occupied_cells') != 0 or support.get('unknown_cells') != 0:
                raise GuardStopped('avoidance recovery stopped without verified clearance')
            run['avoidance_retries'] = retries + 1
            self._update(run, phase=phase, avoidance_recoveries=count + 1)
            self._event(run, 'avoidance_recovered', consecutive=retries + 1, diagnostics=sensor_diagnostic(s))
            return s
        raise GuardStopped('no fresh confirmed avoidance replies within 5 s')

    def _retry_step(self, run, operation, *args):
        while True:
            try:
                return operation(run, *args)
            except AvoidanceTimeout as exc:
                fresh = self._recheck_avoidance(run, exc.sample)
            except FloorCheck as exc:
                if run.get('alignment_attempted'):
                    raise
                fresh = self._recheck_floor(run, exc.sample)
            except OdomGap:
                raise
            except LidarGap:
                if run.get('alignment_attempted'):
                    raise
                fresh = self._recover_lidar(run)
            except JobRejected as exc:
                guard = exc.details.get('guard_sample') or {}
                if run.get('alignment_attempted') or exc.details.get('inspection_required'):
                    raise
                if guard.get('floor_recheck_only') is True:
                    fresh = self._recheck_floor(run, guard)
                elif guard.get('lidar_gap_only') is True:
                    fresh = self._recover_lidar(run)
                else:
                    raise
            # Replan from the measured stop. Never repeat the previous twist
            # or use a pre-pause pose to decide whether a home turn is safe.
            if operation == self._finish_return:
                args = (fresh,)

    def _recheck_floor(self, run, sample):
        # Do not convert a slope into a lidar gap. Recheck one isolated
        # rejection from rest, before allowing the explorer to plan again.
        self.controller.stop(run['id'])
        rejected = sample.get('rejected_lidar_frames')
        phase = run['manifest'].get('phase', 'exploring')
        previous = run.get('floor_rechecked_at')
        if type(rejected) is not int or (
            previous and math.dist(previous, sample.get('position', previous)[:2]) < 1.0
        ):
            raise GuardStopped(FLOOR_WARNING)
        self._event(run, 'floor_pause', diagnostics=sensor_diagnostic(sample))
        self._update(run, phase='verifying_floor')
        until = min(run['deadline'], time.monotonic() + 5)
        last = run['capture'].stamp
        count, stable = 0, None
        while time.monotonic() < until:
            if run['cancel'].wait(0.10):
                raise TaskStopped('task cancelled')
            try:
                state = self._sample(run)
            except FloorCheck as exc:
                if exc.sample.get('rejected_lidar_frames') != rejected:
                    raise GuardStopped(FLOOR_WARNING) from exc
                count, stable = 0, None
                continue
            if state.get('rejected_lidar_frames') != rejected:
                raise GuardStopped(FLOOR_WARNING)
            support = (state.get('ground_grid') or {}).get('physical_support') or {}
            tilt = state.get('roll_pitch_deg') or []
            if (
                state.get('motion_active')
                or not stationary(state)
                or state.get('lidar_degraded')
                or support.get('occupied_cells') != 0
                or support.get('unknown_cells') != 0
                or len(tilt) != 2
                or max(map(abs, tilt)) > 8
            ):
                count, stable = 0, None
                last = run['capture'].stamp
                continue
            frame = self.controller.hw.frame()
            if frame.get('status') != 'ready' or frame['stamp_s'] <= last:
                continue
            if context_key(frame.get('context')) != run['context']:
                raise GuardStopped('floor recheck context changed')
            plane = fit_ground_plane(frame['points'], frame['position'])
            if plane is None or math.hypot(*plane[:2]) > math.tan(math.radians(8)):
                raise GuardStopped(FLOOR_WARNING)
            last = frame['stamp_s']
            stable = time.monotonic() if stable is None else stable
            count += 1
            if count >= 8 and time.monotonic() - stable >= 0.8:
                self._event(run, 'floor_recovered', scans=count)
                run['floor_rechecked_at'] = list(state['position'][:2])
                self._update(
                    run, phase=phase, floor_recoveries=run['manifest'].get('floor_recoveries', 0) + 1
                )
                return state
        raise GuardStopped('stationary floor recheck did not pass within 5 s')

    def _wait_stopped(self, run):
        deadline = min(run['deadline'], time.monotonic() + 3)
        while True:
            s = self._sample(run)
            if not s.get('motion_active') and stationary(s):
                return s
            now = time.monotonic()
            if now >= deadline:
                if now >= run['deadline']:
                    raise TaskStopped('task deadline reached while waiting for a stopped chassis')
                raise GuardStopped('chassis did not stop within 3 s before the next leg')
            if run['cancel'].wait(min(0.10, deadline - now)):
                raise TaskStopped('task cancelled')

    def _verify_support(self, run, stopped):
        """Allow independent free rays to clear a transient hit while staying stopped."""

        def occupied(state):
            grid = state.get('ground_grid') or {}
            # A flank/tail margin violation requires a checked escape, not an
            # assertion that an obstacle is underneath the physical chassis.
            footprint = grid.get('physical_support')
            if footprint is None:
                footprint = grid.get('support') or {}
            return footprint.get('occupied_cells', 0)

        if not occupied(stopped):
            return stopped
        phase = run['manifest'].get('phase', 'exploring')
        self.controller.stop(run['id'])
        self._event(run, 'support_observation_pause', diagnostics=sensor_diagnostic(stopped))
        self._update(run, phase='verifying_support')
        started = time.monotonic()
        deadline = min(run['deadline'], started + 4)
        while time.monotonic() < deadline:
            stopped = self._frames(run, 3, recovering=True)
            if not occupied(stopped):
                self._event(run, 'support_observation_recovered', diagnostics=sensor_diagnostic(stopped))
                self._update(run, phase=phase)
                return stopped
        # A cell overlapping the footprint does not prove the last measured
        # point was underneath. Retain all collision checks and report both.
        evidence = None
        with self.controller.lock:
            live = getattr(self.controller, 'grid', None)
            if live is not None and live.context == run['context']:
                evidence = live.snapshot()
        if evidence is not None:
            evidence = evidence.support_sources(stopped['position'], stopped['heading'])
        # A single old flank endpoint or an isolated return already weakened
        # by an independent free ray can need more time. Keep zero motion.
        # Only normal ray carving may retire it, never age or heading drift.
        samples = (evidence or {}).get('samples', [])
        if (
            len(samples) == 1
            and len(evidence['overlapping_cells']) == 1
            and (
                samples[0]['weight'] == 1 or (not samples[0]['endpoint_inside'] and samples[0]['weight'] == 2)
            )
            and stopped.get('odom_stamp_s', 0) - samples[0]['stamp_s'] >= 3
        ):
            sample = samples[0]
            voxel = tuple(sample['voxel'])
            self._event(run, 'support_rescan', support_sources=evidence)
            until = min(run['deadline'], started + 60)
            while time.monotonic() < until:
                stopped = self._frames(run, 3, recovering=True)
                with self.controller.lock:
                    grid = self.controller.grid
                    if grid.warning or grid.context != run['context']:
                        break
                    current = grid.hit_sources.get(voxel)
                    cleared = voxel[:2] in grid.free and voxel[:2] not in grid.occupied
                if current and current['stamp_s'] != sample['stamp_s']:
                    break
                if occupied(stopped) > 1:
                    break
                if cleared and not occupied(stopped):
                    self._event(
                        run,
                        'support_observation_recovered',
                        wait_s=time.monotonic() - started,
                        diagnostics=sensor_diagnostic(stopped),
                    )
                    self._update(run, phase=phase)
                    return stopped
        self._event(
            run,
            'support_inspection_required',
            diagnostics=sensor_diagnostic(stopped),
            support_sources=evidence,
        )
        self._update(run, inspection_required=True)
        raise GuardStopped('occupied grid cells still overlap the chassis footprint; inspection required')

    def _append_view(self, run, planner, job, state, goal, attempted):
        """Plan from actual fresh moving observations and queue at most one forward view."""
        sequence = len(job.get('observations', []))
        cfg = run['manifest']['settings']
        battery = state.get('battery_fraction')
        if (
            run.get('exploration_actions', 0) >= cfg['max_actions']
            or time.monotonic()
            >= run['deadline'] - (cfg['return_time_reserve_s'] if cfg['return_home'] else 0)
            or run['distance'] >= cfg['distance_budget_m']
            or (
                cfg['return_home']
                and type(battery) in (int, float)
                and math.isfinite(battery)
                and battery <= cfg['return_battery_fraction']
            )
        ):
            if job.get('queued_observation'):
                self.controller.discard_observation(run['id'], job['id'])
            return sequence
        remaining = math.dist(state['position'][:2], goal[:2])
        if not TerminalPose.ENTER_M < remaining <= cfg['planning_distance_m']:
            return attempted
        now = time.monotonic()
        if now < run.get('next_plan_at', 0):
            return attempted
        capture = run['capture']
        if capture.ground.generation <= planner.last_generation:
            return attempted
        run['next_plan_at'] = now + cfg['planning_period_s']
        queued = job.get('queued_observation')
        if queued:
            cells = capture.ground.swept_cells(state['position'], queued, state['heading'])
            if not cells & capture.ground.occupied:
                return attempted
            self.controller.discard_observation(run['id'], job['id'])
            self._event(
                run,
                'observation_queue_invalidated',
                target=list(queued),
                reason='new occupied evidence in the queued corridor',
            )
        planner.grid = capture.ground
        try:
            if isinstance(planner, GroundExplorer) and hasattr(planner, 'stream_grid'):
                # Snapshot only. Route searches must not hold the control lock.
                with self.controller.lock:
                    live = getattr(self.controller, 'grid', None)
                    if live is None or live.warning or live.context != run['context']:
                        return attempted
                    planner.stream_grid = live.snapshot()
            if hasattr(planner, 'next_stream_view'):
                view = planner.next_stream_view(
                    state['position'], state['heading'], goal, cfg['continuation_turn_deg']
                )
            else:
                view = planner.next_view(state['position'], state['heading'])
            if view is None or planner.entry_distance is not None or planner.entry_arc_deg is not None:
                if attempted != sequence:
                    self._event(
                        run,
                        'no_stream_view',
                        remaining_m=remaining,
                        target=list(goal),
                        generation=capture.ground.generation,
                        progress=dict(planner.stats),
                    )
                return sequence
            xy, yaw = view
            parameters = dict(
                x=xy[0],
                y=xy[1],
                yaw=yaw,
                map_context=dict(zip(('session', 'frame', 'epoch'), run['context'])),
            )
            self.controller.append_observation(
                run['id'],
                job['id'],
                parameters,
                deadline=run['deadline'],
                max_turn_deg=cfg['continuation_turn_deg'],
                handoff_distance_m=cfg['handoff_distance_m'],
            )
        except ValueError as exc:
            self._event(run, 'observation_append_rejected', error=str(exc))
            return sequence
        run['stream_actions'] = run.get('stream_actions', 0) + 1
        run['exploration_actions'] = run.get('exploration_actions', 0) + 1
        self._update(run, actions=run['exploration_actions'], progress=dict(planner.stats))
        self._event(
            run,
            'observation_queued',
            target=list(xy),
            yaw=yaw,
            planned_from=list(state['position']),
            planned_heading=state['heading'],
        )
        return sequence

    def _record_release(self, run):
        # A guard can interrupt _move before the motion worker finishes its
        # handover. Collect the same job on the next stop or task shutdown.
        job_id = run.get('pending_release')
        if job_id is None:
            return
        with self.controller.lock:
            job = dict(self.controller.jobs.get(job_id, {}))
        if job.get('status') == 'running':
            return
        if job.get('release_failures'):
            self._event(
                run,
                'motion_release',
                job_id=job_id,
                failures=job['release_failures'],
                release_confirmed=job.get('release_confirmed', False),
            )
        run.pop('pending_release', None)

    def _move(self, run, xy, yaw=None, *, observation=False, arc=None, straight=None, planner=None):
        if time.monotonic() >= run['deadline']:
            raise TaskStopped('task deadline reached')
        self._wait_stopped(run)
        self._record_release(run)
        if time.monotonic() >= run['deadline']:
            raise TaskStopped('task deadline reached')
        p = dict(map_context=dict(zip(('session', 'frame', 'epoch'), run['context'])), motion_timeout_s=180)
        region = run['manifest']['settings'].get('region')
        if region is not None:
            p['region'] = list(region)
        speed = run['manifest']['settings'].get('cruise_speed_m_s')
        if speed is not None:
            p['cruise_speed_m_s'] = speed
        if straight is not None:
            op = 'move_by'
            p.update(dx=straight, dy=0, frame='body')
        else:
            op = 'goto'
            p.update(x=xy[0], y=xy[1], rolling=True, observation=observation)
            if yaw is not None:
                p['yaw'] = math.remainder(yaw, math.tau)
            if arc is not None:
                p['entry_arc_deg'] = arc
        self._event(run, 'waypoint_submitted', target=list(xy), yaw=yaw, observation=observation, arc=arc)
        streaming = (
            planner is not None
            and observation
            and arc is None
            and straight is None
            and hasattr(self.controller, 'append_observation')
        )
        if streaming:
            job = self.controller.submit(run['id'], op, p, survey_pass=True)
        else:
            job = self.controller.submit(run['id'], op, p)
        run['pending_release'] = job['id']
        deadline = run['deadline'] if streaming else min(run['deadline'], time.monotonic() + 180)
        attempted = -1
        observed = 0
        current_goal = [*xy, yaw]
        while job['status'] == 'running':
            if time.monotonic() >= deadline:
                self.controller.stop(run['id'])
                raise TaskStopped('task deadline reached during motion')
            state = self._sample(run)
            current_goal = job.get('current_goal') or current_goal
            if streaming:
                attempted = self._append_view(run, planner, job, state, current_goal, attempted)
            if run['cancel'].wait(0.10):
                raise TaskStopped('task cancelled')
            with self.controller.lock:
                job = dict(self.controller.jobs[job['id']])
                passes = list(job.get('observations', []))
            for passed in passes[observed:]:
                if passed.get('rerouted'):
                    self._event(run, 'observation_rerouted', **passed)
                    continue
                self._event(run, 'observation_passed', **passed)
                self._update(run, waypoints=run['manifest']['waypoints'] + 1)
            observed = len(passes)
        self._record_release(run)
        current_goal = job.get('current_goal') or current_goal
        xy, yaw = current_goal[:2], current_goal[2]
        # A finished job is not itself proof of a stationary chassis.
        stopped = self._frames(run, 1)
        settle_deadline = time.monotonic() + 3
        while stopped.get('motion_active') or not stationary(stopped):
            if time.monotonic() >= settle_deadline:
                raise GuardStopped('chassis did not stop after the completed job')
            if run['cancel'].wait(0.10):
                raise TaskStopped('task cancelled')
            stopped = self._sample(run)
        if job['status'] != 'done':
            error = dict(job.get('error') or dict(message='motion cancelled'))
            guard = error.get('guard_sample') or {}
            if error.get('handover_timeout_released') and not error.get('inspection_required'):
                raise AvoidanceTimeout(dict(stopped, handover=error.get('handover')))
            if guard.get('avoidance_timeout_only') and not error.get('inspection_required'):
                raise AvoidanceTimeout(guard)
            error.update(target=list(xy), heading=yaw)
            raise JobRejected(error)
        if streaming and job.get('survey_stop') is not None:
            # Only the real scan pose enters the map. Never mark a planned
            # frontier or its desired yaw as visited on a rolling pass.
            brake = job['survey_stop']
            offset = math.dist(stopped['position'][:2], xy)
            if math.dist(brake, xy) > TerminalPose.ENTER_M or (
                offset > 0.25 and offset > math.dist(brake, xy) + 0.08
            ):
                raise GuardStopped('chassis shifted too far after survey braking')
            self._event(
                run,
                'observation_sampled',
                target=list(xy),
                position=stopped['position'],
                heading=stopped['heading'],
                offset_m=offset,
            )
            run['avoidance_retries'] = 0
            run['lidar_retries'] = 0
            return stopped
        tolerance = 0.25 if observation else 0.065
        if math.dist(stopped['position'][:2], xy) > tolerance:
            raise GuardStopped('released waypoint position exceeds tolerance')
        if yaw is not None and abs(math.remainder(stopped['heading'] - yaw, math.tau)) > math.radians(15):
            raise GuardStopped('released waypoint heading exceeds 15 degrees')
        self._event(run, 'waypoint_arrived', position=stopped['position'], heading=stopped['heading'])
        run['avoidance_retries'] = 0
        run['lidar_retries'] = 0
        return stopped

    def _scan_exit(self, run, state, straight=None):
        if not stationary(state) or state.get('motion_active') or state.get('lidar_degraded'):
            return None
        with self.controller.lock:
            grid = getattr(self.controller, 'grid', None)
            if not grid or grid.context != run['context'] or grid.warning:
                return None
            grid = grid.snapshot()
        position, yaw = state['position'], state['heading']
        if straight is not None and grid.swept_clear(position, straight, yaw):
            return None
        attempts = [(p, a) for p, a in run.get('scan_turns', []) if math.dist(p, position[:2]) < 0.35]
        if len(attempts) >= 2:
            return None
        angle = scan_turn(grid, position, yaw, [a for _, a in attempts])
        if angle is None:
            return None
        run['scan_turns'] = [*attempts, (position[:2], angle)]
        self._event(run, 'scan_turn', position=position, heading=yaw, target_heading=angle)
        return position[:2], angle

    def _explore(self, run):
        cfg = run['manifest']['settings']
        s = self._retry_step(run, self._frames, 8)
        planner = GroundExplorer(
            (s['position'], s['heading']), None, cfg['max_leg_m'], rolling=True, spacing_m=cfg['spacing_m']
        )
        # Only exploration scores the driven trail. Return and clicked goals
        # keep their original destination and collision checks.
        planner.travel_history = run.get('trail', [])
        if 'region' in cfg:
            planner.region = list(cfg['region'])
        for action in range(cfg['max_actions']):
            if action + run.get('stream_actions', 0) >= cfg['max_actions']:
                return 'action_budget'
            if time.monotonic() >= run['deadline'] - (
                cfg['return_time_reserve_s'] if cfg['return_home'] else 0
            ):
                return 'return_reserve' if cfg['return_home'] else 'timeout'
            if run['distance'] >= cfg['distance_budget_m']:
                return 'distance_budget'
            try:
                s = self._retry_step(run, self._frames)
            except FloorCheck as exc:
                s = self._recheck_floor(run, exc.sample)
            except OdomGap:
                s = self._recover_lidar(run, odometry=True)
            # Resource reserve is evaluated before admitting another exploration leg.
            # A running short leg retains its existing Controller completion checks.
            battery = s.get('battery_fraction')
            if (
                cfg['return_home']
                and type(battery) in (int, float)
                and math.isfinite(battery)
                and battery <= cfg['return_battery_fraction']
            ):
                return 'battery_reserve'
            planner.grid = run['capture'].ground
            scan_view = None
            # The live collision grid can see an obstruction between two
            # survey integrations. Check both maps before choosing an exit.
            if hasattr(planner, 'entry_grid'):
                planner.entry_grid = None
                if planner.grid.cell(s['position']) not in planner.grid.allowed():
                    with self.controller.lock:
                        live = getattr(self.controller, 'grid', None)
                        if live is not None and live.context == run['context'] and not live.warning:
                            planner.entry_grid = live.snapshot()
            try:
                view = planner.next_view(s['position'], s['heading'])
            except ValueError as exc:
                self._event(run, 'exploration_blocked', error=str(exc))
                if isinstance(exc, NoStartSpace) and planner.region is None:
                    scan_view = self._scan_exit(run, s)
                if scan_view is None:
                    return 'no_safe_view'
            else:
                if view is not None and planner.entry_distance is not None:
                    scan_view = self._scan_exit(run, s, view[0])
            if scan_view is not None:
                view = scan_view
                planner.entry_arc_deg = planner.entry_distance = None
                planner.stable = 0
            run['exploration_actions'] = action + run.get('stream_actions', 0) + 1
            self._update(
                run,
                progress=dict(planner.stats),
                distance_travelled_m=run['distance'],
                actions=run['exploration_actions'],
            )
            if view is None:
                if planner.stable >= 3:
                    return 'reachable_views_exhausted'
                continue
            xy, yaw = view
            run['trail'].append(list(s['position'][:2]))
            try:
                self._move(
                    run,
                    xy,
                    yaw,
                    observation=scan_view is not None or math.dist(s['position'][:2], xy) >= 0.35,
                    arc=planner.entry_arc_deg,
                    straight=planner.entry_distance,
                    planner=None if scan_view is not None else planner,
                )
            except AvoidanceTimeout as exc:
                self._recheck_avoidance(run, exc.sample)
                planner.stable = 0
                continue
            except FloorCheck as exc:
                self._recheck_floor(run, exc.sample)
                planner.stable = 0
                continue
            except LidarGap as exc:
                self._recover_lidar(run, odometry=isinstance(exc, OdomGap))
                planner.stable = 0
                continue
            except JobRejected as exc:
                if exc.details.get('inspection_required'):
                    raise GuardStopped(str(exc))
                if (exc.details.get('guard_sample') or {}).get('floor_recheck_only') is True:
                    self._recheck_floor(run, exc.details['guard_sample'])
                    planner.stable = 0
                    continue
                if (exc.details.get('guard_sample') or {}).get('odom_gap_only') is True:
                    self._recover_lidar(run, odometry=True)
                    planner.stable = 0
                    continue
                # The Controller can reject a stale grid and finish between
                # manager samples. A recovered current frame must not erase
                # the recorded lidar-only stop or make it a terminal failure.
                if (exc.details.get('guard_sample') or {}).get('lidar_gap_only') is True:
                    self._recover_lidar(run)
                    planner.stable = 0
                    continue
                if not (exc.details.get('route_blocked') or exc.details.get('view_shifted')):
                    raise GuardStopped(str(exc))
                stopped = self._frames(run, 3, recovering=True)
                stopped = self._verify_support(run, stopped)
                planner.grid = run['capture'].ground
                failed_target = exc.details.get('target', xy)
                failed_heading = exc.details.get('heading', yaw)
                planner.defer(failed_target, stopped['position'], failed_heading)
                self._event(run, 'view_deferred', target=list(failed_target), error=str(exc))
                continue
            self._update(run, waypoints=run['manifest']['waypoints'] + 1)
        return 'action_budget'

    def _save(self, run):
        saved = run['capture'].finish()
        path = saved.save(run['path'], run['manifest']['settings']['map_name'])
        self._update(
            run,
            map_file=path.name,
            frames=run['capture'].count,
            observed_m2=round(len(saved.ground.free | saved.ground.occupied) * saved.ground.cell_m**2, 2),
        )
        self._event(run, 'map_saved', file=path.name)

    def _alignment_grid(self, run, stopped):
        if (
            run['cancel'].is_set()
            or time.monotonic() >= run['deadline']
            or not stopped.get('motion_ready')
            or stopped.get('motion_active')
            or stopped.get('lidar_degraded')
            or not stationary(stopped)
        ):
            raise GuardStopped('home alignment requires a fresh stationary observation')
        with self.controller.lock:
            grid = getattr(self.controller, 'grid', None)
            if (
                not grid
                or grid.warning
                or grid.context != run['context']
                or not grid.generation
                or grid.stamp <= run.get('alignment_stamp', 0)
            ):
                raise GuardStopped('home alignment requires a new validated grid')
            run['alignment_stamp'] = grid.stamp
            return grid.snapshot()

    def _align_home(self, run, stopped, rejection):
        """One alternate approach after a confirmed stop. Never change the home pose."""
        home = run['home']
        cfg = run['manifest']['settings']
        region = cfg.get('region')
        pos, heading = stopped['position'], stopped['heading']
        offset = math.dist(pos[:2], home[:2])
        diagnostic = dict(
            position_error_m=offset,
            heading_error_deg=math.degrees(math.remainder(heading - home[2], math.tau)),
            turn_blocked=True,
            sweep=rejection,
        )
        self._update(run, home_alignment=diagnostic, returned_home=False)
        self._event(run, 'home_turn_blocked', **diagnostic)
        if run.get('alignment_attempted') or offset > 0.10:
            raise GuardStopped('home turn blocked; no further alignment attempt')
        run['alignment_attempted'] = True
        run['alignment_stamp'] = rejection['scan_stamp_s']
        grid = self._alignment_grid(run, stopped)
        conflict = heading_conflict(grid, pos, heading, home[2])
        if conflict is None:
            return self._move(run, home[:2], home[2])
        if (
            not conflict['occupied_cells']
            or conflict['unknown_cells']
            or conflict['physical_occupied_cells']
            or conflict['physical_unknown_cells']
        ):
            raise GuardStopped('home rotation lacks verified body clearance')
        approach = home_turn_approach(grid, pos, heading, home, region)
        if approach is None:
            raise GuardStopped('home turn blocked; no fully observed alignment approach')
        point, bearing = approach
        self._event(run, 'home_turn_approach', position=pos, target=list(point), heading=bearing)
        # Use normal protected jobs, never a raw velocity or a modified grid.
        # First align in place so the next leg starts as a straight translation.
        if abs(math.remainder(bearing - heading, math.tau)) > TerminalPose.YAW_TOLERANCE_RAD:
            self._move(run, pos[:2], bearing)
            stopped = self._verify_support(run, self._frames(run, 3, recovering=True))
            grid = self._alignment_grid(run, stopped)
            checked = home_turn_approach(
                grid, stopped['position'], stopped['heading'], home, region, candidate=point
            )
            if (
                not checked
                or abs(math.remainder(checked[1] - stopped['heading'], math.tau)) >= 0.16
                or not _observed_passage(grid, stopped['position'], point, stopped['heading'])
            ):
                raise GuardStopped('home alignment passage changed after initial turn')
        elif not _observed_passage(grid, pos, point, heading):
            raise GuardStopped('home alignment lacks observed approach clearance')
        self._move(run, point, home[2])
        stopped = self._verify_support(run, self._frames(run, 3, recovering=True))
        grid = self._alignment_grid(run, stopped)
        pos, heading = stopped['position'], stopped['heading']
        bearing = math.atan2(home[1] - pos[1], home[0] - pos[0])
        if (
            math.dist(pos[:2], point) > TerminalPose.POSITION_TOLERANCE_M
            or abs(math.remainder(bearing - heading, math.tau)) >= 0.16
            or not _observed_passage(grid, pos, home, heading)
            or heading_conflict(grid, home, heading, home[2])
        ):
            raise GuardStopped('home alignment passage changed before final approach')
        return self._move(run, home[:2], home[2])

    def _return_step(self, run, xy, yaw=None):
        if run.get('alignment_attempted'):
            raise GuardStopped('home alignment interrupted; no second alignment attempt')
        try:
            return self._move(run, xy, yaw)
        except JobRejected as exc:
            if (
                not exc.details.get('route_blocked')
                or exc.details.get('inspection_required')
                or exc.details.get('guard_sample')
            ):
                raise
            # Rebuild a blocked route once from a verified stop. A persistent
            # support hit must end the attempt before another job is admitted.
            stopped = self._frames(run, 3, recovering=True)
            stopped = self._verify_support(run, stopped)
            terminal = exc.details.get('terminal') or {}
            rejection = terminal.get('local_sweep_rejection') or {}
            if (
                yaw is not None
                and terminal.get('stage') == 'heading'
                and rejection.get('check') == 'heading_sweep'
                and tuple(run.get('home', ())) == (*xy, yaw)
            ):
                return self._align_home(run, stopped, rejection)
            self._event(run, 'return_replan', target=list(xy), reason=str(exc))
            return self._move(run, xy, yaw)

    def _finish_return(self, run, state):
        home = run['home']
        offset = math.dist(state['position'][:2], home[:2])
        # A resumed return can start millimetres outside position tolerance.
        # Check the pending rotation before a short translation takes away
        # the last safe departure angle. This never credits the offset as home.
        if (
            TerminalPose.POSITION_TOLERANCE_M < offset <= 0.10
            and abs(math.remainder(state['heading'] - home[2], math.tau)) > TerminalPose.YAW_TOLERANCE_RAD
            and getattr(self.controller, 'grid', None) is not None
        ):
            grid = self._alignment_grid(run, state)
            conflict = heading_conflict(grid, state['position'], state['heading'], home[2])
            if conflict:
                conflict['scan_stamp_s'] = grid.stamp
                stopped = self._verify_support(run, self._frames(run, 3, recovering=True))
                return self._align_home(run, stopped, conflict)
        return self._return_step(run, home[:2], home[2])

    def _return(self, run):
        self._update(run, phase='returning')
        home = run['home']
        s = self._retry_step(run, self._sample)
        trail = list(run['trail'])
        while math.dist(s['position'][:2], home[:2]) > 3:
            while trail and math.dist(trail[-1], s['position'][:2]) < 0.50:
                trail.pop()
            if not trail:
                raise GuardStopped('no observed return trail remains')
            chosen = len(trail) - 1
            while chosen > 0 and math.dist(trail[chosen - 1], s['position'][:2]) <= 3:
                chosen -= 1
            xy = trail[chosen]
            del trail[chosen:]
            if math.dist(xy, s['position'][:2]) > 3.0:
                raise GuardStopped('return trail has an unobserved gap')
            s = self._retry_step(run, self._return_step, xy)
        s = self._retry_step(run, self._finish_return, s)
        result = dict(
            position_error_m=math.dist(s['position'][:2], home[:2]),
            heading_error_deg=math.degrees(math.remainder(s['heading'] - home[2], math.tau)),
        )
        if len(run['home_clouds']) == 3:
            current = []
            stamp = 0
            for _ in range(8):
                frame = self.controller.hw.frame()
                if frame.get('status') == 'ready' and frame.get('stamp_s', 0) > stamp:
                    if context_key(frame.get('context')) != run['context']:
                        raise GuardStopped('home scan context changed')
                    stamp = frame['stamp_s']
                    current.append(local_points(frame['points'], frame['position'], frame['heading']))
                    if len(current) == 3:
                        break
                if run['cancel'].wait(0.12):
                    raise TaskStopped('task cancelled')
            if len(current) == 3:
                result['lidar_home_check'] = compare_home(
                    np.concatenate(run['home_clouds']), np.concatenate(current)
                )
        self._update(run, returned_home=True, home_result=result)
        self._event(run, 'returned_home', **result)

    def _picture(self, run, label):
        try:
            raw = self.controller.hw.camera()
            if not isinstance(raw, bytes) or not raw.startswith(b'\xff\xd8'):
                raise ValueError('camera did not return JPEG')
            name = label + '.jpg'
            (run['path'] / name).write_bytes(raw)
            images = dict(run['manifest']['images'])
            images[label] = name
            self._update(run, images=images)
        except Exception as exc:
            self._event(run, 'camera_unavailable', label=label, error=str(exc))

    def _run(self, run):
        run['deadline'] = time.monotonic() + run['manifest']['settings']['timeout_s']
        status, error, reason = 'partial', None, None
        try:
            self._picture(run, 'before')
            if run['manifest']['settings'].get('return_only'):
                self._update(run, phase='verifying_return')
                state = self._retry_step(run, self._frames, 8)
                self._verify_support(run, state)
                reason = 'return_requested'
            else:
                self._update(run, phase='exploring')
                reason = self._explore(run)
            self._update(run, complete=reason == 'reachable_views_exhausted', reason=reason, phase='saving')
            self._save(run)
            if run['manifest']['settings']['return_home']:
                self._return(run)
            status = 'completed' if run['manifest']['complete'] else 'partial'
        except Exception as exc:
            error = str(exc)
            status = 'cancelled' if run['cancel'].is_set() else 'failed'
            self._event(run, 'task_stopped', error=error, exception=type(exc).__name__)
        finally:
            run['stopping'] = True
            run['beat_done'].set()
            with suppress(Exception):
                self.controller.operator(run['id'], 'stop')
            stopped = False
            release_confirmed = False
            release_error = None
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                try:
                    s = self.controller.state()
                    if not s.get('motion_active') and stationary(s):
                        stopped = True
                        break
                except Exception as exc:
                    release_error = str(exc)
                time.sleep(0.10)
            if stopped:
                try:
                    reply = self.controller.operator(run['id'], 'release')
                    if not reply or reply.get('phase') != 'idle' or reply.get('error'):
                        raise GuardStopped((reply or {}).get('error') or 'control release not confirmed')
                    self.controller.set_autonomy_owner(None)
                except Exception as exc:
                    release_error = str(exc) or 'control release not confirmed'
                else:
                    release_confirmed = True
                    release_error = None
                with suppress(Exception):
                    self._record_release(run)
            cause = error
            if not release_confirmed:
                status = 'unverified'
                release_error = (
                    getattr(self.controller, 'fault', None) or release_error or 'stop not confirmed'
                )
                error = (
                    release_error if not cause or cause == release_error else release_error + ' / ' + cause
                )
                with suppress(Exception):
                    self._event(run, 'release_unverified', error=release_error, task_error=cause)
            try:
                self._save(run)
            except Exception as exc:
                with suppress(Exception):
                    self._event(run, 'map_save_failed', error=str(exc))
            with suppress(Exception):
                self._picture(run, 'after')
            try:
                self._update(
                    run,
                    status=status,
                    phase='finished',
                    error=error,
                    task_error=cause,
                    release_confirmed=release_confirmed,
                    release_error=release_error,
                    stopped=stopped,
                    distance_travelled_m=run['distance'],
                    finished_at=time.time(),
                    return_trail=run['trail'],
                )
            finally:
                run['beat'].join(1)
                with self.lock:
                    if self.active is run:
                        self.active = None

    def close(self):
        with self.lock:
            self.closed = True
            run = self.active
        if run:
            with suppress(Exception):
                self.cancel(run['id'])
            run['thread'].join(6)
