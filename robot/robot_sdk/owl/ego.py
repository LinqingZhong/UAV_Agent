"""Waypoint planning through OWL's EGO and execution through the native MAVROS stream."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import threading
import time
import uuid

import numpy as np

from . import topics
from .control import ControlError, SafetyError
from .native import NativeControl


ZERO = (0.0, 0.0, 0.0)
ARRIVAL_M = 0.03
ARRIVAL_WINDOW_S = 0.5
HANDOVER_LIMITS = (0.08, 0.2, 1.0)  # m, m/s, m/s² at the handover time
TERMINAL_Z_TRIM_M = 0.18


class Polynomial:
    """The vendor PolyTraj message is an XYZ piecewise quintic in world coordinates."""

    def __init__(self, msg):
        self.id = int(msg.traj_id)
        self.start = float(msg.start_time.to_sec())
        duration = np.asarray(msg.duration, dtype=float)
        coeff = np.asarray([msg.coef_x, msg.coef_y, msg.coef_z], dtype=float)
        if (msg.order != 5 or not 0 < len(duration) <= 256 or coeff.shape != (3, 6 * len(duration))
                or not np.isfinite(coeff).all() or not np.isfinite(duration).all()
                or (duration <= 0).any() or duration.sum() > 120 or not math.isfinite(self.start) or self.start <= 0):
            raise ValueError('invalid EGO polynomial')
        self.ends = np.cumsum(duration)
        self.end = self.start + float(self.ends[-1])
        p = coeff.reshape(3, -1, 6)
        v = p[..., :-1] * np.arange(5, 0, -1)
        self.derivatives = (p, v, v[..., :-1] * np.arange(4, 0, -1))
        self.stationary = bool(np.max(np.abs(v)) < 1e-6 and np.max(np.ptp(p[..., -1], axis=1)) < 1e-6)

    def sample(self, stamp):
        elapsed = min(max(stamp - self.start, 0.0), float(self.ends[-1]))
        piece = min(int(np.searchsorted(self.ends, elapsed, side='right')), len(self.ends) - 1)
        local = elapsed - (self.ends[piece - 1] if piece else 0.0)
        return tuple(tuple(float(np.polyval(axis, local)) for axis in deriv[:, piece, :])
                     for deriv in self.derivatives)


@dataclass
class Goal:
    id: str
    xyz: tuple
    yaw: float
    epoch: int
    issued: float
    plan_by: float
    finish_by: float
    plan_required: bool
    observation: float | None
    delta: tuple
    state: str = 'planning'
    error: str | None = None
    rejection: str | None = None
    poses: deque = field(default_factory=deque)

    def status(self):
        return dict(id=self.id, x=self.xyz[0], y=self.xyz[1], z=self.xyz[2], yaw=self.yaw,
                    state=self.state, error=self.error, trajectory_rejection=self.rejection,
                    observation_stamp_s=self.observation, delta_from_current_world=self.delta)


class EgoControl(NativeControl):
    """Replace the current goal through EGO and splice only continuous trajectory references."""

    def __init__(self, telemetry, *, ego=None, **native):
        super().__init__(telemetry, **native)
        self._lock = threading.RLock()
        ego = ego or {}
        self._topic_names = dict(goal='/planning/goal', command='/planning/cmd', trajectory='/planning/trajectory',
                                 heartbeat='/traj_server/heartbeat', cloud='/ego_planner_node/grid_map/cloud')
        self._topic_names.update(ego.get('topics', {}))
        self._observation_max_age = float(ego.get('observation_max_age_s', 15.0))
        self._planning_timeout = float(ego.get('planning_timeout_s', 2.0))
        self._cloud_timeout = float(ego.get('cloud_timeout_s', 0.5))
        self._max_acceleration = float(ego.get('max_acceleration_mps2', 3.0))
        if any(not math.isfinite(v) or v <= 0 for v in (self._observation_max_age, self._planning_timeout,
                                                        self._cloud_timeout, self._max_acceleration)):
            raise ValueError('EGO timeouts and acceleration limit must be positive and finite')
        self._goal_pub = self._command_pub = None
        self._planner_subs = []
        self._request: Goal | None = None
        self._last_request: Goal | None = None
        self._active: Polynomial | None = None
        self._pending: Polynomial | None = None
        self._last_trajectory_start = 0.0
        self._cloud_stamp = 0.0
        self._cloud_frame = ''
        self._heartbeat = -math.inf
        self._observation_watermark = (-1, 0.0)

    def _tick(self):
        with self._lock:
            super()._tick()

    def start(self, *, namespace='', wait_captain_s=0.0):
        import rospy
        from controller_msgs.msg import cmd
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Empty
        from traj_utils.msg import PolyTraj

        self._claim_control(rospy, namespace)
        self._PoseStamped, self._Command = PoseStamped, cmd
        self._goal_pub = rospy.Publisher(namespace + self._topic_names['goal'], PoseStamped, queue_size=1)
        self._command_pub = rospy.Publisher(namespace + self._topic_names['command'], cmd, queue_size=1)
        try:
            self._planner_subs = [
                rospy.Subscriber(namespace + self._topic_names['trajectory'], PolyTraj, self._on_trajectory, queue_size=1),
                rospy.Subscriber(namespace + self._topic_names['heartbeat'], Empty, self._on_heartbeat, queue_size=1),
                rospy.Subscriber(namespace + self._topic_names['cloud'], PointCloud2, self._on_cloud, queue_size=1),
            ]
            super().start(namespace=namespace, wait_captain_s=wait_captain_s)
        except Exception:
            self.stop()
            raise

    def _claim_control(self, rospy, namespace):
        """Require one motion owner and one goal source for the factory planner."""
        import rosgraph

        master = rosgraph.Master(rospy.get_name())
        topics_owned = (namespace + topics.t('setpoint_raw'), namespace + self._topic_names['goal'])

        def competitors():
            publishers = dict(master.getSystemState()[0])
            return {node for topic in topics_owned for node in publishers.get(topic, ())} - {rospy.get_name()}

        conflicts = competitors()
        vendor_nodes = {namespace + '/captain', namespace + '/mavros_controller'}
        if conflicts and self.stop_vendors and conflicts <= vendor_nodes:
            s = self.tele.snapshot()
            deadline = time.monotonic() + 2.0
            while s['landed_state'] is None and not s['armed'] and time.monotonic() < deadline:
                time.sleep(0.05)
                s = self.tele.snapshot()
            if s['armed'] or s['landed_state'] != topics.LANDED_ON_GROUND:
                raise SafetyError('pause vendor motion publishers only when confirmed disarmed and on the ground')
            import rosnode
            _, failed = rosnode.kill_nodes(sorted(conflicts))
            if failed:
                raise ControlError('could not pause motion publishers: ' + ', '.join(failed))
            deadline = time.monotonic() + 3.0
            while conflicts and time.monotonic() < deadline:
                time.sleep(0.1)
                conflicts = competitors()
        if conflicts:
            raise SafetyError('EGO requires sole ownership of the goal and setpoint topics: ' + ', '.join(sorted(conflicts)))

    def stop(self):
        with self._lock:
            self._finish('cancelled', 'controller stopped')
        super().stop()
        for sub in self._planner_subs:
            sub.unregister()
        for pub in (self._goal_pub, self._command_pub):
            if pub is not None:
                pub.unregister()

    def _on_cloud(self, msg):
        with self._lock:
            if msg.width > 0 and msg.height > 0 and msg.data and {'x', 'y', 'z'} <= {field.name for field in msg.fields}:
                stamp = msg.header.stamp.to_sec()
                if stamp < self._cloud_stamp:
                    self._cloud_stamp = 0.0
                    return
                self._cloud_stamp = stamp
                self._cloud_frame = msg.header.frame_id

    def _on_heartbeat(self, _msg):
        with self._lock:
            now = time.monotonic()
            if self._request is None and now - self._heartbeat > 1.0:
                self._last_trajectory_start = 0.0
            self._heartbeat = now

    def _planner_ready(self, snapshot, ros_now, now):
        return (0 < self._cloud_stamp and -0.03 <= ros_now - self._cloud_stamp <= self._cloud_timeout
                and self._cloud_frame.lstrip('/') == snapshot['odom_frame'].lstrip('/')
                and now - self._heartbeat <= 1.0)

    def planner_status(self):
        s = self.tele.snapshot()
        with self._lock:
            if self._ros is None:
                return dict(ready=False, cloud_age_s=None, heartbeat_age_s=None, cloud_frame=None)
            now, ros_now = time.monotonic(), self._ros.Time.now().to_sec()
            return dict(ready=bool(s['localisation_ok'] and s['odom_stamp_s']
                                   and -0.03 <= ros_now - s['odom_stamp_s'] <= self._cloud_timeout
                                   and s['odom_frame'] and self._planner_ready(s, ros_now, now)),
                        cloud_age_s=ros_now - self._cloud_stamp if self._cloud_stamp else None,
                        heartbeat_age_s=now - self._heartbeat if math.isfinite(self._heartbeat) else None,
                        cloud_frame=self._cloud_frame or None)

    def _on_trajectory(self, msg):
        with self._lock:
            request = self._request
            if request is None or not request.plan_required:
                return
            try:
                candidate = Polynomial(msg)
            except (ValueError, OverflowError) as exc:
                request.rejection = str(exc)
                return
            now = self._ros.Time.now().to_sec()
            # The vendor resets traj_id when a new global waypoint is accepted.
            if (candidate.start <= request.issued or candidate.start <= self._last_trajectory_start
                    or candidate.start > now + 0.5 or candidate.end <= now or now - candidate.start > 0.25):
                return
            self._pending = candidate
            self._last_trajectory_start = candidate.start

    def _finish(self, state, error=None):
        request = self._request
        if request is None:
            return
        request.state, request.error = state, error
        self._last_request = request
        self._request = self._active = self._pending = None
        if request.plan_required and state != 'arrived':
            try:
                self._command_pub.publish(self._Command(cmd=1))
            except Exception as exc:
                self.tick_errors.append(f'EGO stop command failed: {exc}')

    def _submit(self, x, y, z, yaw, frame, observation_stamp_s, odom_epoch, timeout_s):
        self._guard('ego goal', self.min_flight_battery)
        with self._lock:
            s = self.tele.snapshot()
            stamp = self._ros.Time.now()
            ros_now, now = stamp.to_sec(), time.monotonic()
            if not (s['armed'] and self.airborne(s) and s['mode'] == 'OFFBOARD' and s['localisation_ok']
                    and not self._landing and not self._takeoff_climb and not self.yaw_runaway):
                raise SafetyError('EGO goal requires an airborne, localized OWL in OFFBOARD')
            if not s['odom_stamp_s'] or not -0.03 <= ros_now - s['odom_stamp_s'] <= self._cloud_timeout:
                raise SafetyError('EGO goal requires fresh source-stamped odometry')
            if frame not in ('world', 'observation_world', 'observation_body'):
                raise ValueError('goal frame must be world, observation_world or observation_body')
            observation = None
            if observation_stamp_s is not None:
                observation = float(observation_stamp_s)
                if not math.isfinite(observation) or not 0 <= ros_now - observation <= self._observation_max_age:
                    raise SafetyError('goal observation timestamp is expired or in the future')
                if type(odom_epoch) is not int or (odom_epoch, observation) <= self._observation_watermark:
                    raise SafetyError('goal requires the observation epoch and a newer observation timestamp')
                source = self.tele.observation_pose(observation, odom_epoch)
                if source is None or source['frame'] != s['odom_frame'] or odom_epoch != s['odom_epoch']:
                    raise SafetyError('goal observation does not match this localization epoch')
            elif frame != 'world' or odom_epoch is not None:
                raise ValueError('observation-relative goals require observation_stamp_s and odom_epoch')

            x, y = float(x), float(y)
            if frame == 'world':
                xyz = x, y, s['position'][2] if z is None else float(z)
            else:
                if frame == 'observation_body':
                    x, y = topics.body_to_world(x, y, source['heading'])
                px, py, pz = source['position']
                xyz = px + x, py + y, pz + (0.0 if z is None else float(z))
            yaw = s['heading'] if yaw is None else float(yaw)
            if not all(math.isfinite(n) for n in (*xyz, yaw, timeout_s)) or timeout_s <= 0:
                raise ValueError('goal coordinates, yaw and timeout must be finite, with a positive timeout')
            if math.hypot(*xyz) > self.tele.max_position_m:
                raise SafetyError('EGO goal outside the localization bounds')
            delta = tuple(target - current for target, current in zip(xyz, s['position']))
            plan_required = math.hypot(*delta) > ARRIVAL_M or math.hypot(*s['velocity'][:2]) > 0.1
            if self._active is not None and ros_now < self._active.end:
                plan_required = True
            if plan_required and (xyz[2] < max(0.50, self.ground_z + self.min_height_m)
                                  or not self._planner_ready(s, ros_now, now)
                                  or not self._goal_pub.get_num_connections()):
                raise SafetyError('EGO requires a supported goal height, a live planner and fresh world-aligned FAST-LIO cloud')
            request = Goal(uuid.uuid4().hex, xyz, yaw, s['odom_epoch'], ros_now, now + self._planning_timeout,
                           now + timeout_s, plan_required, observation, delta)
            old = self._request
            if plan_required:
                message = self._PoseStamped()
                message.header.stamp, message.header.frame_id = stamp, s['odom_frame']
                message.pose.position.x, message.pose.position.y, message.pose.position.z = xyz
                message.pose.orientation.w = 1.0
                self._goal_pub.publish(message)
            if old is not None:
                if plan_required:
                    old.state, old.error = 'superseded', 'a newer waypoint was accepted'
                else:
                    self._finish('superseded', 'a newer waypoint was accepted')
            self._request = request
            self._pending = None
            self._goal = self._vel = None
            self._z_lock = None
            if self._hold is None or not plan_required:
                self._hold = dict(zip(('x', 'y', 'z', 'yaw'), (*s['position'], s['heading'])))
            if observation is not None:
                self._observation_watermark = odom_epoch, observation
            return request

    def set_goal(self, x, y, z=None, yaw=None, restart=None, *, frame='world', observation_stamp_s=None, odom_epoch=None):
        return self._submit(x, y, z, yaw, frame, observation_stamp_s, odom_epoch, 120.0).status()

    def goto(self, x, y, z=None, *, yaw=None, timeout_s=120.0):
        request = self._submit(x, y, z, yaw, 'world', None, None, float(timeout_s))
        while True:
            with self._lock:
                if request.state == 'arrived':
                    return dict(ok=True, target=list(request.xyz), position=self.tele.snapshot()['position'], goal_id=request.id)
                if request.error:
                    raise ControlError(f'EGO goal {request.id}: {request.error}')
            time.sleep(0.05)

    def current_goal(self):
        with self._lock:
            return self._request.status() if self._request else None

    def navigation_status(self):
        with self._lock:
            request = self._request or self._last_request
            return request.status() if request else None

    def takeoff(self, height_m=None, timeout_s=40.0):
        if not self.planner_status()['ready'] or not self._goal_pub.get_num_connections():
            raise SafetyError('EGO takeoff requires live planning, fresh odometry and a fresh world-aligned cloud')
        return dict(super().takeoff(height_m, timeout_s), backend='ego_planner')

    def hover(self):
        with self._lock:
            self._finish('cancelled', 'hover requested')
            return super().hover()

    def stop_goal(self):
        self.hover()

    def set_velocity(self, *args, **kwargs):
        with self._lock:
            result = super().set_velocity(*args, **kwargs)
            self._finish('cancelled', 'direct velocity requested')
            return result

    def land(self, timeout_s=60.0):
        with self._lock:
            self._finish('cancelled', 'landing requested')
            self._landing = True
            self._vel = None
        return super().land(timeout_s)

    @staticmethod
    def _sample_reference(trajectory, stamp):
        position, velocity, acceleration = trajectory.sample(stamp)
        return (position, ZERO, ZERO) if stamp >= trajectory.end else (position, velocity, acceleration)

    def _navigation_tick(self, s, now):
        with self._lock:
            request = self._request
            if request is None:
                return False
            stamp = self._ros.Time.now().to_sec()
            if (not s['localisation_ok'] or s['odom_epoch'] != request.epoch or not s['odom_stamp_s']
                    or not -0.03 <= stamp - s['odom_stamp_s'] <= self._cloud_timeout):
                self._finish('failed', 'localization lost or changed during navigation')
                self._hold = None
                return True
            if self._landing or not s['armed'] or s['mode'] != 'OFFBOARD':
                self._finish('cancelled', 'OFFBOARD control ended')
                self._hold = None
                return True
            if (now >= request.finish_by or (request.state == 'planning' and now >= request.plan_by)
                    or (request.plan_required and not self._planner_ready(s, stamp, now))):
                self._finish('failed', request.rejection or 'planner, cloud or trajectory deadline expired')
                super().hover()
                return True

            candidate = self._pending
            if candidate is not None and stamp >= candidate.start:
                self._pending = None
                sample = candidate.sample(stamp)
                endpoint, terminal_velocity, _ = candidate.sample(candidate.end)
                if candidate.stationary and math.dist(endpoint, request.xyz) > ARRIVAL_M:
                    self._finish('failed', 'EGO issued a stop trajectory')
                    super().hover()
                    return True
                if math.hypot(*terminal_velocity) < 0.02 and math.dist(endpoint, request.xyz) > 0.15:
                    request.rejection = 'trajectory endpoint belongs to a different goal'
                    candidate = None
            if candidate is not None and stamp >= candidate.start:
                if self._active is None:
                    continuous = (math.dist(sample[0], s['position']) <= 0.15
                                  and math.dist(sample[1][:2], s['velocity'][:2]) <= 0.25)
                else:
                    previous = self._sample_reference(self._active, stamp)
                    if stamp >= self._active.end:
                        px, py, pz = previous[0]
                        previous = ((px, py, pz + self._z_trim), previous[1], previous[2])
                    continuous = all(math.dist(a, b) <= limit for a, b, limit in zip(sample, previous, HANDOVER_LIMITS))
                if continuous and stamp < candidate.end:
                    self._active = candidate
                    self._z_trim = 0.0
                    request.state, request.rejection = 'executing', None
                else:
                    request.rejection = 'EGO trajectory missed the continuous handover window'
                    if request.state == 'executing':
                        self._finish('failed', request.rejection)
                        super().hover()
                        return True

            active = self._active
            if active is None:
                position, velocity, acceleration = tuple(self._hold[axis] for axis in 'xyz'), ZERO, ZERO
            else:
                position, velocity, acceleration = self._sample_reference(active, stamp)
                if stamp > active.end + 0.6 and math.dist(position, request.xyz) > ARRIVAL_M:
                    self._finish('failed', request.rejection or 'local trajectory ended before reaching the goal')
                    super().hover()
                    return True
            dt = min(0.1, max(0.0, now - self._last_out)) if self._last_out else 0.05
            command_position = position
            if active is None or stamp >= active.end:
                px, py, pz = position
                if active is not None and request.state == 'executing' and math.dist(position, request.xyz) <= ARRIVAL_M:
                    floor = self.ground_z + self.min_height_m
                    pz = max(floor, self._trim_altitude(pz, s['position'][2], dt, TERMINAL_Z_TRIM_M))
                    self._z_trim = pz - position[2]
                else:
                    pz += self._z_trim
                command_position = px, py, pz
            if (math.dist(command_position, s['position']) > 0.5 or math.hypot(*command_position) > self.tele.max_position_m
                    or math.hypot(*velocity) > self.max_vel or math.hypot(*acceleration) > self._max_acceleration
                    or (active is not None and command_position[2] < self.ground_z + self.min_height_m)
                    or not all(math.isfinite(n) for n in (*command_position, *velocity, *acceleration))):
                self._finish('failed', 'trajectory sample exceeds tracking or motion bounds')
                super().hover()
                return True
            yaw = self._hold['yaw']
            turn = math.remainder(request.yaw - yaw, 2 * math.pi)
            yaw = math.remainder(yaw + max(-self.yaw_rate * dt, min(self.yaw_rate * dt, turn)), 2 * math.pi)
            self._hold = dict(zip(('x', 'y', 'z', 'yaw'), (*position, yaw)))
            reference = dict(zip(('x', 'y', 'z', 'yaw'), (*command_position, yaw)))
            self._publish(reference, velocity=velocity, acceleration=acceleration, s=s)
            self._last_out = now
            if active is None or stamp >= active.end:
                self._check_arrival(request, s)
            return True

    def _check_arrival(self, request, s):
        if ((request.plan_required and request.state != 'executing')
                or math.dist(s['position'], request.xyz) > ARRIVAL_M
                or abs(math.remainder(s['heading'] - request.yaw, 2 * math.pi)) > self.YAW_TOL):
            request.poses.clear()
            return
        stamp = s['odom_stamp_s']
        if request.poses and stamp <= request.poses[-1][0]:
            return
        request.poses.append((stamp, tuple(s['position'])))
        while len(request.poses) > 2 and request.poses[1][0] <= stamp - ARRIVAL_WINDOW_S:
            request.poses.popleft()
        if (len(request.poses) >= 5 and stamp - request.poses[0][0] >= ARRIVAL_WINDOW_S
                and math.hypot(*(max(axis) - min(axis) for axis in zip(*(p for _, p in request.poses)))) <= ARRIVAL_M):
            self._hold = dict(zip(('x', 'y', 'z', 'yaw'), (*request.xyz, request.yaw)))
            self._finish('arrived')
