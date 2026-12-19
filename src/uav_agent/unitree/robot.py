"""Translate Agent waypoints into owned Go2 FollowWaypoints jobs."""

from __future__ import annotations

import asyncio
import logging
import math
import uuid

from robot_sdk.client import RobotClientError, UnitreeClient

from ..mission import number, point3
from ..robot import RobotSkills, RobotUnavailable, SkillError, compact_state
from .communication import PendingReads


class ObservationArrival:
    """Only for intermediate sensing stops. Use fresh odometry, not polling time."""

    radius_m = 0.20

    def __init__(self, position):
        self.target = position
        self.anchor = self.previous = None
        self.samples = 0

    def settled(self, state):
        pos = tuple(state['position'])
        stamp, yaw = state['odom_stamp_s'], state['heading']
        distance = math.dist(pos[:2], self.target[:2])
        if distance > self.radius_m or abs(pos[2] - self.target[2]) > 0.15:
            self.anchor = self.previous = None
            return False
        # _pose independently checks freshness (<0.5 s). HTTP polling can
        # space fresh frames farther apart. Require three distinct samples.
        if self.previous is not None and not 0 < stamp - self.previous <= 1.0:
            self.anchor = None
        self.previous = stamp
        if (
            self.anchor is None
            or math.dist(pos[:2], self.anchor[0][:2]) > 0.02
            or abs(math.remainder(yaw - self.anchor[1], math.tau)) > math.radians(2)
        ):
            self.anchor = pos, yaw, stamp
            self.samples = 0
        self.samples += 1
        return self.samples >= 3 and stamp - self.anchor[2] >= 1.0


class UnitreeRobot:
    def __init__(
        self,
        host: str,
        port: int,
        token: str,
        *,
        robot_id: str,
        execution: str = 'preview',
        min_battery: float = 0.20,
    ):
        if execution not in ('preview', 'live'):
            raise ValueError('Go2 execution must be preview or live')
        self.client = UnitreeClient(host, port, token=token, timeout_s=2.0)
        self.robot_id = robot_id
        self.execution = execution
        self.min_battery = min_battery
        self.approach_epoch = None
        self.approach_target = None
        self._dispatch_lock = asyncio.Lock()
        self._reads = PendingReads()
        self._job_id = None
        self._pending_task = None
        self._last_pose = None
        self._epoch = 0
        self._idle = False
        self._completed = None
        self._dispatch_generation = 0
        self.turn_anchor = None
        self.sweep_rate = None
        self.transit_pair = None
        self.return_via_target = None
        self.return_via_checked = False
        self.observation_epoch = None

    def validate_steps(self, steps):
        for step in steps:
            if step.skill == 'move' and (step.offset[2] or step.yaw_deg or not any(step.offset)):
                raise SkillError('Go2 supports planar displacements without a requested turn')

    def _telemetry_event(self, source, attempt, status):
        logging.getLogger(__name__).info('Go2 %s attempt %d: %s', source, attempt, status)

    def _can_retry(self, generation):
        return (
            self._idle
            and not self._pending_task
            and generation == self._dispatch_generation
            and (not self._job_id or self._completed is not None)
        )

    async def _read_telemetry(self, source, read):
        # An idle observation can wait for Wi-Fi. Don't extend an in-motion watchdog.
        generation = self._dispatch_generation
        for attempt in range(1, 4):
            try:
                key = (source, generation, self._job_id, self._pending_task)
                result = (
                    await asyncio.to_thread(read)
                    if self._dispatch_lock.locked()
                    else await self._reads.read(key, read)
                )
            except (TimeoutError, RobotClientError) as exc:
                if not (
                    isinstance(exc, TimeoutError)
                    or (exc.status == 0 and isinstance(getattr(exc.__cause__, 'reason', None), TimeoutError))
                ):
                    raise
                self._telemetry_event(source, attempt, 'timeout')
                if attempt == 3 or not self._can_retry(generation):
                    raise RobotUnavailable(f'Go2 {source} timed out after {attempt} attempt(s)') from exc
                await asyncio.sleep(0.15 * attempt)
                if not self._can_retry(generation):
                    raise RobotUnavailable(f'Go2 {source} retry interrupted') from exc
            else:
                if attempt > 1:
                    self._telemetry_event(source, attempt, 'recovered')
                return result

    async def monitor_state(self):
        generation = self._dispatch_generation
        raw = await self._read_telemetry('state', self.client.state)
        if raw.get('kind') != 'unitree' or raw.get('robot_id') != self.robot_id:
            raise RobotUnavailable('Go2 gateway identity mismatch')
        if generation == self._dispatch_generation:
            chassis = raw.get('chassis') or {}
            motion = (raw.get('monitor') or {}).get('motion') or {}
            speed = motion.get('velocity_mps')
            self._idle = (
                not raw.get('active_job')
                and not self._pending_task
                and not chassis.get('manual_active')
                and not chassis.get('forwarding')
                and 0 <= motion.get('age_s', math.inf) < 0.5
                and isinstance(speed, (list, tuple))
                and len(speed) == 3
                and math.hypot(*speed) < 0.11
            )
        return raw

    async def _snapshot(self):
        return await self.monitor_state()

    def _check_dispatch(self):
        """A live runner may veto dispatch after a slow preflight read."""

    def _pose(self, odom):
        if (
            not odom
            or odom.get('frame', '').lstrip('/') != 'odom'
            or odom.get('child_frame', '').lstrip('/') != 'base_link'
            or not 0 <= number(odom.get('received_age_s'), 'odom age') < 0.5
        ):
            raise RobotUnavailable('Go2 odometry unavailable, stale or in the wrong frame')
        position = point3(odom['position'], 'odometry position')
        stamp = number(odom['stamp_s'], 'odometry timestamp')
        x, y, z, w = (number(v, 'quaternion') for v in odom['orientation_xyzw'])
        if stamp <= 0 or abs(math.hypot(x, y, z, w) - 1.0) > 0.01:
            raise RobotUnavailable('invalid Go2 odometry')
        if self._last_pose:
            previous, last_stamp = self._last_pose
            dt = stamp - last_stamp
            if dt < 0 or math.dist(previous, position) > max(1.5, 2 * dt):
                self._epoch += 1
        self._last_pose = position, stamp
        heading = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        if self.turn_anchor is not None and math.dist(self.turn_anchor, position) > 0.12:
            raise RobotUnavailable('Go2 cumulative observation turn drift exceeds 12 cm')
        return dict(
            position=list(position),
            heading=heading,
            localisation_ok=True,
            odom_frame='odom',
            odom_stamp_s=stamp,
            odom_epoch=self._epoch,
        )

    def _ready(self, raw):
        chassis = raw.get('chassis') or {}
        if not raw.get('action_available') or chassis.get('manual_active'):
            raise RobotUnavailable('Go2 waypoint action unavailable or manual control active')
        if self.execution == 'live' and not (chassis.get('ready') and chassis.get('lease_confirmed')):
            raise RobotUnavailable(chassis.get('reason') or 'Go2 chassis or Sport lease unavailable')
        battery = (raw.get('monitor') or {}).get('battery') or {}
        soc = battery.get('soc_pct')
        if (
            not 0 <= battery.get('age_s', math.inf) < 2
            or type(soc) not in (float, int)
            or not 0 <= soc <= 100
        ):
            raise RobotUnavailable('Go2 battery telemetry unavailable')
        return soc / 100

    async def state(self):
        raw = await self._snapshot()
        active = raw.get('active_job')
        if active and active['id'] != self._job_id:
            raise RobotUnavailable('another Go2 waypoint job is active')
        navigation = {}
        if self._job_id:
            # Completed jobs disappear from /state. Only their terminal receipt proves arrival.
            job = active or self._completed or await self.job(self._job_id)
            if job['id'] != self._job_id:
                raise RobotUnavailable('Go2 job receipt mismatch')
            if job.get('drive_stop_reason') or job.get('phase') == 'canceled':
                raise RobotUnavailable(job.get('drive_stop_reason') or 'Go2 job cancelled')
            phase = job.get('phase')
            if job['status'] == 'running':
                status = 'executing'
            elif (
                job['status'] == 'done'
                and phase == 'succeeded'
                and not job.get('drive_stop_reason')
                and not job['result']['missed_waypoints']
            ):
                status = 'arrived'
                self._completed = job
            else:
                status = 'cancelled' if phase == 'canceled' else 'failed'
            navigation = dict(
                id=job['id'],
                state=status,
                error=job.get('drive_stop_reason') or (job.get('error') or {}).get('message'),
            )
        battery = self._ready(raw)
        motion = (raw.get('monitor') or {}).get('motion') or {}
        return dict(
            **self._pose(raw.get('odometry')),
            backend='unitree',
            planner={'ready': True},
            observation_turn=self.execution == 'live' and 'observation_turn' in raw.get('capabilities', []),
            search_sweep=self.execution == 'live' and 'search_sweep' in raw.get('capabilities', []),
            linear_velocity=motion.get('velocity_mps'),
            forwarding=(raw.get('chassis') or {}).get('forwarding'),
            battery_fraction=battery,
            navigation=navigation,
            mode=motion.get('mode'),
        )

    def _camera_event(self, source, attempt, status):
        logging.getLogger(__name__).info('Go2 %s attempt %d: %s', source, attempt, status)

    async def _read_frame(self, source, read):
        # Only retry idempotent image reads. Do not repeat a waypoint, or use
        # a late frame from a different bearing while a turn is in progress.
        for attempt, delay in enumerate((0.0, 0.30, 0.50), start=1):
            if delay:
                await asyncio.sleep(delay)
                raw = await self._snapshot()
                self._ready(raw)
                active = raw.get('active_job')
                if active and active.get('id') == self._job_id and self._job_id:
                    self._camera_event(source, attempt, 'skip_moving_frame')
                    raise SkillError('camera timeout during motion; skip this frame')
                if active or raw['chassis'].get('forwarding'):
                    raise RobotUnavailable('Go2 not idle for camera retry')
            try:
                frame = await asyncio.to_thread(read)
            except (TimeoutError, RobotClientError) as exc:
                timeout = (
                    isinstance(exc, TimeoutError)
                    or (exc.status == 503 and str(exc) == 'front camera timed out')
                    or (exc.status == 0 and isinstance(getattr(exc.__cause__, 'reason', None), TimeoutError))
                )
                if not timeout:
                    raise
                self._camera_event(source, attempt, 'timeout')
                if attempt == 3:
                    raise RobotUnavailable('Go2 camera timed out after 3 attempts') from exc
            else:
                if attempt > 1:
                    self._camera_event(source, attempt, 'recovered')
                return frame

    async def camera(self):
        return await self._read_frame('rgb', self.client.camera_jpeg)

    async def projection_frame(self):
        return await self._read_frame('projection', self.client.projection_frame)

    async def local_map(self):
        return await self._read_telemetry('map3d', self.client.local_map)

    async def job(self, id_):
        return await asyncio.to_thread(self.client.wait_job, id_, 0)

    async def goal(self, position, yaw, *, turn_only=False):
        async with self._dispatch_lock:
            return await self._submit(position, yaw if turn_only else None)

    async def _submit(self, position, observe_yaw=None):
        if self._pending_task:
            raise RobotUnavailable('previous Go2 dispatch has no confirmed receipt')
        raw = await self._snapshot()
        if self._ready(raw) < self.min_battery:
            raise RobotUnavailable('Go2 battery below mission threshold')
        if raw.get('active_job'):
            raise RobotUnavailable('another Go2 waypoint job is active')
        epoch = self._epoch
        pose = self._pose(raw.get('odometry'))
        if self._epoch != epoch:
            raise RobotUnavailable('Go2 odometry changed before dispatch')
        target = point3(position, 'Go2 target')
        if observe_yaw is not None:
            if self.sweep_rate is not None and (
                self.turn_anchor is None or 'search_sweep' not in raw.get('capabilities', [])
            ):
                raise SkillError('search sweep unavailable')
            if self.execution != 'live' or 'observation_turn' not in raw.get('capabilities', []):
                raise SkillError('Go2 gateway does not support observation turns')
            if math.dist(target, pose['position']) > 0.08:
                raise SkillError('Go2 moved before observation turn')
            observe_yaw = math.remainder(number(observe_yaw, 'observation yaw'), 2 * math.pi)
        if abs(target[2] - pose['position'][2]) > 0.15:
            raise SkillError('Go2 requires a planar waypoint at body height')
        # MissionFrame has already rotated the offset. The Go2 planner uses map == odom.
        points = [target]
        via = self.return_via_checked and 'return_via' in raw.get('capabilities', ())
        if via and (
            self.execution != 'live'
            or self.return_via_target is None
            or math.dist(target, self.return_via_target) > 1e-5
            or observe_yaw is not None
            or self.approach_epoch
            or self.approach_target is not None
            or self.turn_anchor is not None
        ):
            raise SkillError('invalid Go2 return via dispatch')
        pair = self.transit_pair
        if pair is not None:
            if (
                self.execution != 'live'
                or observe_yaw is not None
                or self.approach_epoch
                or self.approach_target is not None
                or self.turn_anchor is not None
                or tuple(target) != tuple(pair.end)
                or not pair.bounded(pose)
            ):
                raise SkillError('invalid Go2 transit dispatch')
            points.insert(0, pair.via)
        self._check_dispatch()
        self._dispatch_generation += 1
        self._idle = False
        self._completed = None
        self._job_id = None
        self._pending_task = uuid.uuid4().hex
        try:
            job = await asyncio.to_thread(
                self.client.follow_waypoints,
                points,
                frame='map',
                task_id=self._pending_task,
                execution=self.execution,
                observe_yaw_rad=observe_yaw,
                **({'return_via': True} if via else {}),
                **(
                    {'sweep_rate_rad_s': self.sweep_rate}
                    if observe_yaw is not None and self.sweep_rate is not None
                    else {}
                ),
                **(
                    {'search_anchor': self.turn_anchor}
                    if observe_yaw is not None and self.turn_anchor is not None
                    else {}
                ),
                **({'approach_epoch': self.approach_epoch} if self.approach_epoch else {}),
                **({'approach_target': self.approach_target} if self.approach_target is not None else {}),
            )
        except RobotClientError as exc:
            if exc.status in (400, 401, 403, 404, 409, 503):
                self._pending_task = None
            raise
        self._job_id = job['id']
        self._pending_task = None
        return job

    async def finish_observation(self, job_id):
        # Stop just our still-running observation leg. Never turn an aborted
        # route, a remote takeover or a previously cancelled job into success.
        async with self._dispatch_lock:
            if not job_id or self._job_id != job_id or self._pending_task:
                raise RobotUnavailable('Go2 observation job changed')
            raw = await self._snapshot()
            self._ready(raw)
            active = raw.get('active_job')
            if active is None:
                return False  # Normal completion raced us. Read the real result.
            if (
                active['id'] != job_id
                or active.get('phase') != 'tracking'
                or active.get('drive_stop_reason')
                or active['params'].get('approach_epoch') != self.approach_epoch
            ):
                raise RobotUnavailable('Go2 observation control changed')
            ack = await asyncio.to_thread(self.client.cancel_job, job_id)
            if ack.get('id') != job_id or ack.get('drive_stop_reason'):
                raise RobotUnavailable('Go2 observation stop rejected')
            if not ack.get('cancel_requested'):
                return False
            if ack.get('already_canceling'):
                raise RobotUnavailable('Go2 observation was already canceled')
            receipt = await asyncio.to_thread(self.client.wait_job, job_id, 2.0)
            result = receipt.get('result') or {}
            # A ROS success may land between our stop and its acknowledgement.
            # Only reconcile our own cancellation of this exact tracked leg.
            completed = (
                result.get('ros_status') == 4
                and result.get('missed_waypoints') == []
                and ack.get('already_canceling') is False
                and active['params'].get('task_id')
                and active['params'] == ack.get('params') == receipt.get('params')
                and active.get('goal_id')
                and active['goal_id'] == ack.get('goal_id') == receipt.get('goal_id')
            )
            if (
                receipt.get('id') != job_id
                or receipt.get('phase') != 'canceled'
                or receipt.get('status') != 'error'
                or receipt.get('drive_stop_reason')
                or not (result.get('ros_status') == 5 or completed)
            ):
                raise RobotUnavailable('Go2 observation stop unconfirmed')
            if completed:
                stopped = await self._snapshot()
                self._ready(stopped)
                if stopped.get('active_job') or stopped['chassis'].get('forwarding') is not False:
                    raise RobotUnavailable('Go2 observation still active')
            self._job_id = None
            return True

    async def hold(self):
        async with self._dispatch_lock:
            await self._cancel_owned_job()

    async def _cancel_owned_job(self):
        if not self._job_id and not self._pending_task:
            return
        self._idle = False
        raw = await self._snapshot()
        active = raw.get('active_job')
        if self._pending_task:
            # Lost POST reply: never resend a movement or cancel a different operator's route.
            if not active or active['params'].get('task_id') != self._pending_task:
                raise RobotUnavailable('cannot confirm the outcome of Go2 dispatch')
            self._job_id = active['id']
            self._pending_task = None
        if active and active['id'] == self._job_id:
            await asyncio.to_thread(self.client.cancel_job, self._job_id)
        receipt = await asyncio.to_thread(self.client.wait_job, self._job_id, 2.0)
        if receipt['status'] not in ('done', 'error') or receipt['id'] != self._job_id:
            raise RobotUnavailable('Go2 cancellation unconfirmed')
        self._job_id = None

    async def command(self, op, **params):
        raise SkillError(f'unsupported Go2 command: {op}')

    async def velocity(self, vx, vy, vz, yaw_rate, duration):
        raise SkillError('Go2 Agent control requires waypoints')

    async def teleop(self, keys):
        raise SkillError('Go2 Agent control requires waypoints')


class Go2Skills(RobotSkills):
    """Wait for the owned terminal job receipt, including for observation poses."""

    def __init__(self, robot, profile, mission):
        if (
            not isinstance(robot, UnitreeRobot)
            or profile.allowed_backends != {'unitree'}
            or not {'camera', 'waypoint'} <= profile.capabilities
            or profile.capabilities - {'camera', 'waypoint', 'map3d'}
        ):
            raise ValueError('Go2 skills require a Unitree adapter and a ground-only profile')
        super().__init__(robot, profile, mission)
        self.turn_scan = None
        self.arrival_scan = None
        self.bearing_monitor = None

    async def get_state(self) -> dict:
        state = await self.robot.state()
        return {
            **compact_state(state),
            'observation_turn': state.get('observation_turn', False),
            'search_sweep': state.get('search_sweep', False),
        }

    async def wait_waypoint(self, goal, position, yaw, *, view_pose=False, **kwargs) -> dict:
        if (
            view_pose
            and self.robot.execution == 'live'
            and self.turn_scan is None
            and (self.robot.approach_epoch or '').startswith('static:')
            and goal.get('params', {}).get('approach_epoch') == self.robot.approach_epoch
        ):
            return await self._wait_observation(goal, position, kwargs.get('timeout_s'))
        # Other jobs require the normal terminal receipt.
        if self.turn_scan is not None:
            kwargs['reconsider'] = self.turn_scan.progress
        elif self.bearing_monitor is not None:
            kwargs['reconsider'] = self.bearing_monitor
        elif self.arrival_scan is not None and not kwargs.get('reconsider'):
            kwargs['reconsider'] = self.arrival_scan.progress
        return await super().wait_waypoint(goal, position, yaw, view_pose=False, **kwargs)

    async def _wait_observation(self, goal, position, timeout_s):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (self.profile.timeout_s if timeout_s is None else timeout_s)
        arrival = ObservationArrival(position)
        while loop.time() < deadline:
            state = await self._localized(moving=True)
            nav = state.get('navigation') or {}
            if nav.get('id') != goal['id']:
                raise RobotUnavailable('Go2 observation route changed')
            if nav['state'] == 'arrived':
                return compact_state(state)
            if nav['state'] != 'executing':
                raise SkillError(nav.get('error') or nav['state'])
            if self.bearing_monitor is not None:
                await self.bearing_monitor(goal, state)
            if arrival.settled(state) and await self.robot.finish_observation(goal['id']):
                held = await self._localized(moving=True)
                if (
                    held.get('navigation')
                    or held.get('odom_epoch') != state.get('odom_epoch')
                    or held['odom_stamp_s'] < state['odom_stamp_s']
                    or math.dist(position[:2], held['position'][:2]) > arrival.radius_m
                    or abs(position[2] - held['position'][2]) > 0.15
                    or math.dist(state['position'][:2], held['position'][:2]) > 0.02
                    or abs(math.remainder(held['heading'] - state['heading'], math.tau)) > math.radians(2)
                ):
                    raise SkillError('Go2 moved after observation stop')
                return {**compact_state(held), 'reached_view_pose': True, 'stopped_job': goal['id']}
            await asyncio.sleep(0.16)
        raise SkillError('Go2 observation waypoint did not settle before its deadline')
