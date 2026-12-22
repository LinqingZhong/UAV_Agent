"""Waypoint planning through OWL's EGO and execution through the native MAVROS stream."""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from ..turn_stability import TurnStability
from . import topics
from .control import ControlError, SafetyError
from .hover_compensation import TURN_DRIFT_LIMIT_M
from .map_feed import cloud_xyz
from .native import PHYSICAL_VZ_BIAS_MAX_MPS, TAKEOFF_OVERSHOOT_M, NativeControl

LOGGER = logging.getLogger('rosout.robot_sdk.ego')
ZERO = (0.0, 0.0, 0.0)
ARRIVAL_M = 0.06
# Relaxing the endpoint tolerance must not skip short plans or accept ongoing drift.
MIN_PLAN_DISPLACEMENT_M = 0.03
ARRIVAL_SPREAD_M = 0.03
ARRIVAL_WINDOW_S = 0.5
TRANSIT_HANDOVER_M = 0.45
HANDOVER_LIMITS = (0.08, 0.2, 1.0)  # m, m/s, m/s² at the handover time
TERMINAL_Z_TRIM_M = 0.18
SURVEY_HEIGHT_TRACKING_MARGIN_M = 0.05
SURVEY_Z_WINDOW_S = 0.10  # two stream ticks
SURVEY_VZ_HORIZON_S = 1.0  # OWL MPC_Z_P = 1/s, velocity feed-forward adds to position feedback
SURVEY_HEIGHT_REJOIN_M = 0.10  # require 5 cm of recovery before resuming adaptive corrections
LOOKAHEAD_S = 1.5
SWEEP_SAMPLE_S = 0.10
OBSTACLE_HISTORY_S = 1.0
TURN_PAUSE_M = 0.12
TURN_RESUME_M = 0.08


@dataclass(frozen=True)
class SurveyHeightGuard:
    """Limit additional OFFBOARD corrections, never the measured or planned path."""

    lower: float
    upper: float
    residual_mps: float | None

    def attenuate(self, value):
        # A fast estimator correction can move local Z opposite to reported vz.
        # Withdraw only the opposing part, without differentiating delayed LiDAR
        # samples or introducing a new velocity command.
        residual = self.residual_mps
        if residual is None or residual * value >= 0:
            return value
        scale = max(0.0, min(1.0, 2.0 - abs(residual) / PHYSICAL_VZ_BIAS_MAX_MPS))
        return value * scale

    def position(self, measured, command):
        # Both inputs are already in bounds and in the same height datum.
        # Progressively preserve inward recovery near a boundary, without
        # switching the entire position loop on/off at the tracking margin.
        delta = command - measured
        limited = self.attenuate(delta)
        if limited == delta:
            return command
        remaining = self.upper - measured if delta < 0 else measured - self.lower
        weight = max(0.0, min(1.0, remaining / SURVEY_HEIGHT_TRACKING_MARGIN_M))
        return command + weight * (limited - delta)

    def velocity(self, command, planned_vz, bias):
        # Budget only the *additional* bias. Don't reverse it, clip the planner
        # or assume the position and velocity loops have separate headroom.
        # A large learned bias must never expand the available height band.
        lo = (self.lower - command) / SURVEY_VZ_HORIZON_S - planned_vz
        hi = (self.upper - command) / SURVEY_VZ_HORIZON_S - planned_vz
        return max(min(0.0, lo), min(max(0.0, hi), bias))


@dataclass(frozen=True)
class TrajectoryBounds:
    origin: np.ndarray
    rotation: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    epoch: int | None = None

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError('trajectory_bounds must be an object')
        vectors = [raw.get(key) for key in ('origin', 'min_m', 'max_m')]
        yaw = raw.get('heading')
        epoch = raw.get('epoch')
        if epoch is not None and type(epoch) is not int:
            raise ValueError('trajectory_bounds epoch must be an integer')
        if not all(isinstance(v, (list, tuple)) and len(v) == 3 for v in vectors):
            raise ValueError('trajectory_bounds requires three coordinates for origin, min_m and max_m')
        origin, lower, upper = vectors
        height_only = all(value is None for value in (*lower[:2], *upper[:2]))
        limits = (lower[2], upper[2]) if height_only else (*lower, *upper)
        if not all(type(value) in (int, float) and math.isfinite(value) for value in (yaw, *origin, *limits)):
            raise ValueError('trajectory_bounds requires finite coordinates on each constrained axis')
        if height_only:
            lower, upper = (-math.inf, -math.inf, lower[2]), (math.inf, math.inf, upper[2])
        origin, lower, upper = (np.asarray(v, dtype=float) for v in (origin, lower, upper))
        if np.any(lower >= upper):
            raise ValueError('trajectory_bounds min_m must be below max_m')
        c, s = math.cos(yaw), math.sin(yaw)
        return cls(origin, np.asarray(((c, s, 0), (-s, c, 0), (0, 0, 1))), lower, upper, epoch)

    @property
    def height_only(self):
        return not math.isfinite(self.lower[0])

    def contains(self, points):
        local = (np.asarray(points) - self.origin) @ self.rotation.T
        return bool(np.all(local >= self.lower - 1e-8) and np.all(local <= self.upper + 1e-8))

    def matches(self, other):
        return (
            other is not None
            and self.epoch == other.epoch
            and all(
                np.array_equal(a, b)
                for a, b in zip(
                    (self.origin, self.rotation, self.lower, self.upper),
                    (other.origin, other.rotation, other.lower, other.upper),
                )
            )
        )

    def contains_polynomial(self, trajectory, *, height_margin=0.0, violation=None):
        # Transform the polynomial into task axes and check each segment's exact extrema.
        positions = trajectory.derivatives[0].copy()
        positions[..., -1] -= self.origin[:, None]
        local = np.einsum('ij,jpk->ipk', self.rotation, positions)
        for axis, pieces in enumerate(local):
            if axis < 2 and self.height_only:
                continue
            lower = self.lower[axis] + (height_margin if axis == 2 else 0.0)
            upper = self.upper[axis] - (height_margin if axis == 2 else 0.0)
            for index, (coefficients, duration) in enumerate(
                zip(pieces, np.diff(trajectory.ends, prepend=0))
            ):
                times = [0.0, duration]
                roots = np.roots(np.polyder(coefficients))
                times.extend(
                    root.real for root in roots if abs(root.imag) < 1e-8 and 0 < root.real < duration
                )
                values = np.polyval(coefficients, times)
                if not np.all((values >= lower - 1e-8) & (values <= upper + 1e-8)):
                    if violation is not None and np.isfinite(values).all():
                        below = float(lower - values.min())
                        above = float(values.max() - upper)
                        violation.update(
                            piece=index,
                            axis=axis,
                            axis_name='xyz'[axis],
                            side='lower' if below > above else 'upper',
                            excess_m=max(below, above),
                            minimum_m=float(values.min()),
                            maximum_m=float(values.max()),
                            lower_m=float(lower),
                            upper_m=float(upper),
                        )
                    return False
        return True


class Polynomial:
    """The vendor PolyTraj message is an XYZ piecewise quintic in world coordinates."""

    def __init__(self, msg):
        self.id = int(msg.traj_id)
        self.start = float(msg.start_time.to_sec())
        duration = np.asarray(msg.duration, dtype=float)
        coeff = np.asarray([msg.coef_x, msg.coef_y, msg.coef_z], dtype=float)
        if (
            msg.order != 5
            or not 0 < len(duration) <= 256
            or coeff.shape != (3, 6 * len(duration))
            or not np.isfinite(coeff).all()
            or not np.isfinite(duration).all()
            or (duration <= 0).any()
            or duration.sum() > 120
            or not math.isfinite(self.start)
            or self.start <= 0
        ):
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
        return tuple(
            tuple(float(np.polyval(axis, local)) for axis in deriv[:, piece, :]) for deriv in self.derivatives
        )

    def positions(self, start, end):
        """Sample each piece intersecting the time window, including its boundaries."""
        start = min(max(start - self.start, 0.0), float(self.ends[-1]))
        end = min(max(end - self.start, start), float(self.ends[-1]))
        interior = self.ends[(start < self.ends) & (self.ends < end)]
        steps = max(1, math.ceil((end - start) / SWEEP_SAMPLE_S))
        elapsed = np.unique(np.r_[np.linspace(start, end, steps + 1), interior])
        pieces = np.clip(np.searchsorted(self.ends, elapsed, side='right'), 0, len(self.ends) - 1)
        local = elapsed - np.r_[0.0, self.ends[:-1]][pieces]
        result = np.zeros((len(elapsed), 3))
        for coefficients in self.derivatives[0][:, pieces, :].transpose(2, 1, 0):
            result = result * local[:, None] + coefficients
        return result


def swept_obstacle(path, points, radius, half_height):
    """Return an occupied point inside the swept horizontal disk and vertical clearance."""
    margin = np.array((radius, radius, half_height))
    low, high = path.min(axis=0) - margin, path.max(axis=0) + margin
    points = points[((low <= points) & (points <= high)).all(axis=1)]
    for start, end in zip(path[:-1], path[1:]):
        nearby = points[
            (points[:, 2] >= min(start[2], end[2]) - half_height)
            & (points[:, 2] <= max(start[2], end[2]) + half_height)
        ]
        step = end[:2] - start[:2]
        delta = nearby[:, :2] - start[:2]
        length_sq = step @ step
        if length_sq > 0:
            along = np.clip(np.sum(delta * step, axis=1) / length_sq, 0, 1)
            delta -= along[:, None] * step
        hits = nearby[np.sum(delta * delta, axis=1) <= radius**2]
        if len(hits):
            return tuple(float(axis) for axis in hits[0])
    return None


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
    trajectory_bounds: TrajectoryBounds | None = None
    turn_only: bool = False
    turn_guard: bool = False
    arrival_mode: str = 'precise'
    previous_goal_id: str | None = None
    state: str = 'planning'
    error: str | None = None
    failure_reason: str | None = None
    rejection: str | None = None
    rejected_height: dict | None = None
    rejected_bounds: dict | None = None
    poses: deque = field(default_factory=deque)
    height_difference: dict | None = None
    height_log_at: float = -math.inf
    guard_log_at: float = -math.inf
    terminal_hold: dict | None = None
    turn_start_xy: tuple | None = None
    turn_paused: bool = False
    turn_paused_s: float = 0.0
    turn_peak_m: float = 0.0

    def status(self):
        return dict(
            id=self.id,
            x=self.xyz[0],
            y=self.xyz[1],
            z=self.xyz[2],
            yaw=self.yaw,
            state=self.state,
            error=self.error,
            failure_reason=self.failure_reason,
            trajectory_rejection=self.rejection,
            **({'rejected_height': self.rejected_height} if self.rejected_height else {}),
            **({'rejected_bounds': self.rejected_bounds} if self.rejected_bounds else {}),
            observation_stamp_s=self.observation,
            delta_from_current_world=self.delta,
            turn_only=self.turn_only,
            arrival_mode=self.arrival_mode,
            previous_goal_id=self.previous_goal_id,
            height_difference=self.height_difference,
            **(
                dict(
                    turn_peak_m=self.turn_peak_m,
                    turn_paused=self.turn_paused,
                    turn_paused_s=self.turn_paused_s,
                )
                if self.turn_only
                else {}
            ),
        )


class EgoControl(NativeControl):
    """Replace the current goal through EGO and splice only continuous trajectory references."""

    def __init__(self, telemetry, *, ego=None, **native):
        super().__init__(telemetry, **native)
        self._lock = threading.RLock()
        ego = ego or {}
        self.turn_settle_action = ego.get('turn_settle_action', 'abort')
        if self.turn_settle_action not in ('abort', 'warn'):
            raise ValueError('turn_settle_action must be abort or warn')
        self._turn_stability = TurnStability()
        self._global_height_difference_action = ego.get('global_height_difference_action', 'abort')
        if self._global_height_difference_action not in ('abort', 'record'):
            raise ValueError('global_height_difference_action must be abort or record')
        self._topic_names = dict(
            goal='/planning/goal',
            command='/planning/cmd',
            trajectory='/planning/trajectory',
            heartbeat='/traj_server/heartbeat',
            cloud='/ego_planner_node/grid_map/cloud',
            occupancy='/ego_planner_node/grid_map/occupancy',
        )
        self._topic_names.update(ego.get('topics', {}))
        self._observation_max_age = float(ego.get('observation_max_age_s', 15.0))
        self._planning_timeout = float(ego.get('planning_timeout_s', 2.0))
        self._cloud_timeout = float(ego.get('cloud_timeout_s', 0.5))
        self._max_acceleration = float(ego.get('max_acceleration_mps2', 3.0))
        self._sweep_radius = float(ego.get('trajectory_clearance_m', 0.40))
        self._sweep_half_height = float(ego.get('trajectory_half_height_m', 0.22))
        self._transit_arrival_m = float(ego.get('transit_arrival_m', 0.12))
        self._transit_arrival_window = float(ego.get('transit_arrival_window_s', 0.20))
        if not (
            ARRIVAL_M <= self._transit_arrival_m <= 0.20
            and 0.10 <= self._transit_arrival_window <= ARRIVAL_WINDOW_S
        ):
            raise ValueError('EGO transit arrival requires 0.06–0.20 m and 0.10–0.50 s')
        if any(
            not math.isfinite(v) or v <= 0
            for v in (
                self._observation_max_age,
                self._planning_timeout,
                self._cloud_timeout,
                self._max_acceleration,
            )
        ):
            raise ValueError('EGO timeouts and acceleration limit must be positive and finite')
        if not (0.30 <= self._sweep_radius <= 2.0 and 0.10 <= self._sweep_half_height <= 1.0):
            raise ValueError(
                'EGO trajectory footprint must have a 0.30–2.0 m radius and 0.10–1.0 m half-height'
            )
        self._goal_pub = self._command_pub = None
        self._height_odom_pub = None
        self._height_odom_updated = -math.inf
        self._height_odom_topic = ego.get('height_odometry_topic')
        if self._height_odom_topic is not None and (
            self.flight_height_reference != 'vision'
            or not isinstance(self._height_odom_topic, str)
            or not self._height_odom_topic.startswith('/robot_sdk/')
        ):
            raise ValueError('height_odometry_topic requires vision height and a dedicated /robot_sdk/ topic')
        self._planner_subs = []
        self._request: Goal | None = None
        self._last_request: Goal | None = None
        self._active: Polynomial | None = None
        self._pending: Polynomial | None = None
        self._successor: Goal | None = None
        self._ignore_replans = False
        self._last_trajectory_start = 0.0
        self._cloud_stamp = 0.0
        self._cloud_frame = ''
        self._cloud_epoch = None
        self._obstacle_scans = deque(maxlen=12)
        self._occupied_maps = deque(maxlen=3)
        self._heartbeat = -math.inf
        self._observation_watermark = (-1, 0.0)

    def _tick(self):
        with self._lock:
            super()._tick()

    def start(self, *, namespace='', wait_captain_s=0.0):
        import rospy
        from controller_msgs.msg import cmd
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Empty
        from traj_utils.msg import PolyTraj

        self._claim_control(rospy, namespace)
        self._PoseStamped, self._Command = PoseStamped, cmd
        self._goal_pub = rospy.Publisher(namespace + self._topic_names['goal'], PoseStamped, queue_size=1)
        self._command_pub = rospy.Publisher(namespace + self._topic_names['command'], cmd, queue_size=1)
        try:
            self._planner_subs = [
                rospy.Subscriber(
                    namespace + self._topic_names['trajectory'], PolyTraj, self._on_trajectory, queue_size=1
                ),
                rospy.Subscriber(
                    namespace + self._topic_names['heartbeat'], Empty, self._on_heartbeat, queue_size=1
                ),
                rospy.Subscriber(
                    namespace + self._topic_names['cloud'], PointCloud2, self._on_cloud, queue_size=1
                ),
                rospy.Subscriber(
                    namespace + self._topic_names['occupancy'], PointCloud2, self._on_occupancy, queue_size=1
                ),
            ]
            if self._height_odom_topic:
                self._height_odom_pub = rospy.Publisher(
                    namespace + self._height_odom_topic, Odometry, queue_size=1
                )
                self._planner_subs.append(
                    rospy.Subscriber(
                        namespace + topics.t('odom'), Odometry, self._on_height_odometry, queue_size=1
                    )
                )
            super().start(namespace=namespace, wait_captain_s=wait_captain_s)
        except Exception:
            self.stop()
            raise

    def _claim_control(self, rospy, namespace):
        """Require one motion owner and one goal source for the factory planner."""
        import rosgraph

        master = rosgraph.Master(rospy.get_name())
        topics_owned = (namespace + topics.t('setpoint_raw'), namespace + self._topic_names['goal'])
        if self._height_odom_topic:
            topics_owned += (namespace + self._height_odom_topic,)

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
                raise SafetyError(
                    'pause vendor motion publishers only when confirmed disarmed and on the ground'
                )
            import rosnode

            _, failed = rosnode.kill_nodes(sorted(conflicts))
            if failed:
                raise ControlError('could not pause motion publishers: ' + ', '.join(failed))
            deadline = time.monotonic() + 3.0
            while conflicts and time.monotonic() < deadline:
                time.sleep(0.1)
                conflicts = competitors()
        if conflicts:
            raise SafetyError(
                'EGO requires sole ownership of the goal and setpoint topics: ' + ', '.join(sorted(conflicts))
            )

    def stop(self):
        with self._lock:
            self._finish('cancelled', 'controller stopped')
        super().stop()
        for sub in self._planner_subs:
            sub.unregister()
        for pub in (self._goal_pub, self._command_pub, self._height_odom_pub):
            if pub is not None:
                pub.unregister()

    def _on_height_odometry(self, message):
        """Keep EGO's horizontal odometry, but plan Z in the map/goal height datum."""
        state = self.tele.snapshot()
        reference = self.height_reference_status(state)
        vision = state.get('vision_height')
        if (
            reference is None
            or not reference['ready']
            or vision['vz_mps'] is None
            or message.header.frame_id.lstrip('/') != vision['frame']
            or abs(message.header.stamp.to_sec() - vision['stamp_s']) > 0.25
        ):
            return
        adapted = deepcopy(message)
        adapted.pose.pose.position.z = vision['z']
        adapted.twist.twist.linear.z = vision['vz_mps']
        self._height_odom_pub.publish(adapted)
        self._height_odom_updated = time.monotonic()

    def _on_cloud(self, msg):
        frame, epoch = self.tele.localization_frame()
        stamp = msg.header.stamp.to_sec()
        try:
            points = cloud_xyz(msg, max_samples=max(1, msg.width * msg.height))
        except (ValueError, TypeError, OverflowError):
            points = np.empty((0, 3))
        with self._lock:
            cloud_frame = msg.header.frame_id.lstrip('/')
            if (frame, epoch) != self.tele.localization_frame() or cloud_frame != frame or not stamp > 0:
                return
            if stamp < self._cloud_stamp:
                self._cloud_stamp = 0.0
                self._obstacle_scans.clear()
                self._occupied_maps.clear()
                return
            if not len(points):
                self._cloud_stamp = 0.0
                return
            self._cloud_stamp, self._cloud_frame, self._cloud_epoch = stamp, cloud_frame, epoch
            self._obstacle_scans.append((stamp, cloud_frame, epoch, points))

    def _on_occupancy(self, msg):
        import rospy

        frame, epoch = self.tele.localization_frame()
        # The factory occupancy publisher emits fresh snapshots with an unset ROS header stamp.
        stamp = msg.header.stamp.to_sec() or rospy.Time.now().to_sec()
        if not stamp > 0 or msg.header.frame_id.lstrip('/') != frame:
            return
        try:
            points = cloud_xyz(msg, max_samples=max(1, msg.width * msg.height))
        except (ValueError, TypeError, OverflowError):
            return
        with self._lock:
            if len(points) and (frame, epoch) == self.tele.localization_frame():
                self._occupied_maps.append((stamp, frame, epoch, points))

    def _on_heartbeat(self, _msg):
        with self._lock:
            now = time.monotonic()
            if self._request is None and now - self._heartbeat > 1.0:
                self._last_trajectory_start = 0.0
            self._heartbeat = now

    def _cloud_ready(self, snapshot, ros_now):
        return (
            0 < self._cloud_stamp
            and -0.03 <= ros_now - self._cloud_stamp <= self._cloud_timeout
            and self._cloud_epoch == snapshot['odom_epoch']
            and self._cloud_frame == snapshot['odom_frame']
        )

    def _planner_ready(self, snapshot, ros_now, now):
        height_ready = not self._height_odom_topic or (
            self._height_odom_pub is not None
            and self._height_odom_pub.get_num_connections() > 0
            and now - self._height_odom_updated <= 0.25
        )
        return height_ready and self._cloud_ready(snapshot, ros_now) and now - self._heartbeat <= 1.0

    def _sweep_issue(self, path, snapshot, stamp, *, turn=False):
        if not np.isfinite(path).all():
            return 'trajectory sweep contains non-finite positions'
        frame, epoch = snapshot['odom_frame'], snapshot['odom_epoch']
        radius = self._sweep_radius + (TURN_DRIFT_LIMIT_M if turn else 0)
        motion = 'in-place turn' if turn else 'EGO trajectory'
        for source, history in (('LiDAR', self._obstacle_scans), ('occupancy', self._occupied_maps)):
            for observed, observed_frame, observed_epoch, points in reversed(history):
                if (observed_frame, observed_epoch) == (
                    frame,
                    epoch,
                ) and -0.03 <= stamp - observed <= OBSTACLE_HISTORY_S:
                    hit = swept_obstacle(path, points, radius, self._sweep_half_height)
                    if hit is not None:
                        return f'{motion} clearance blocked by {source} at ({hit[0]:.2f}, {hit[1]:.2f}, {hit[2]:.2f})'
        return None

    def _turn_issue(self, position, snapshot, stamp, start_xy=None, hold_radius=0.0):
        if not self._cloud_ready(snapshot, stamp):
            return 'in-place turn requires fresh world-aligned LiDAR'
        if hold_radius is None:
            return 'in-place turn lost its horizontal hold reference'
        xy = snapshot['position'][:2]
        if (
            max(
                hold_radius,
                math.dist(position[:2], xy),
                math.dist(start_xy, xy) if start_xy is not None else 0.0,
            )
            >= TURN_DRIFT_LIMIT_M - 1e-9
        ):
            return 'in-place turn exceeded the horizontal drift limit'
        measured = snapshot['position']
        reference = self.height_reference_status(snapshot)
        if reference is not None:
            if not reference['ready']:
                return 'in-place turn requires the current FAST-LIO height reference'
            measured = (*measured[:2], snapshot['vision_height']['z'])
        return self._sweep_issue(np.asarray((measured, position)), snapshot, stamp, turn=True)

    def planner_status(self):
        s = self.tele.snapshot()
        with self._lock:
            if self._ros is None:
                return dict(ready=False, cloud_age_s=None, heartbeat_age_s=None, cloud_frame=None)
            now, ros_now = time.monotonic(), self._ros.Time.now().to_sec()
            return dict(
                ready=bool(
                    s['localisation_ok']
                    and s['odom_stamp_s']
                    and -0.03 <= ros_now - s['odom_stamp_s'] <= self._cloud_timeout
                    and s['odom_frame']
                    and self._planner_ready(s, ros_now, now)
                ),
                cloud_age_s=ros_now - self._cloud_stamp if self._cloud_stamp else None,
                heartbeat_age_s=now - self._heartbeat if math.isfinite(self._heartbeat) else None,
                cloud_frame=self._cloud_frame or None,
                height_odometry_topic=self._height_odom_topic,
                height_odometry_age_s=(
                    now - self._height_odom_updated if math.isfinite(self._height_odom_updated) else None
                ),
            )

    def _on_trajectory(self, msg):
        with self._lock:
            request = self._successor or self._request
            if request is None or not request.plan_required or self._ignore_replans:
                return
            try:
                candidate = Polynomial(msg)
            except (ValueError, OverflowError) as exc:
                request.rejection = str(exc)
                request.rejected_height = None
                request.rejected_bounds = None
                return
            now = self._ros.Time.now().to_sec()
            # The vendor resets traj_id when a new global waypoint is accepted.
            if (
                candidate.start <= request.issued
                or candidate.start <= self._last_trajectory_start
                or candidate.start > now + 0.5
                or candidate.end <= now
                or now - candidate.start > 0.25
            ):
                return
            if request.trajectory_bounds is not None:
                envelope = request.trajectory_bounds
                request.rejected_bounds = None
                # A curve grazing the hard altitude limit leaves no room for physical
                # tracking error. Reject it before execution, without clipping its XYZ
                # geometry/derivatives or changing the measured-position safety band.
                margin = SURVEY_HEIGHT_TRACKING_MARGIN_M if envelope.height_only else 0.0
                violation = {}
                request.rejected_height = None
                try:
                    inside = envelope.contains_polynomial(
                        candidate, height_margin=margin, violation=violation
                    )
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    inside = False
                if not inside:
                    if violation:
                        detail = dict(violation, trajectory_id=candidate.id)
                        if envelope.height_only:
                            request.rejected_height = detail
                        else:
                            request.rejected_bounds = detail
                        LOGGER.warning(
                            '%s goal=%s state=%s relative_to_origin=%s',
                            'survey_height_rejected' if envelope.height_only else 'mission_bounds_rejected',
                            request.id,
                            request.state,
                            detail,
                        )
                    request.rejection = (
                        f'EGO trajectory leaves the global survey height band tracking reserve ({margin:.2f} m)'
                        if envelope.height_only
                        else 'EGO trajectory leaves the mission bounds'
                    )
                    return
            self._pending = candidate
            self._last_trajectory_start = candidate.start

    def _finish(self, state, error=None, *, reason=None):
        request = self._request
        if request is None:
            return
        request.state, request.error = state, error
        request.failure_reason = reason
        self._last_request = request
        self._request = self._active = self._pending = None
        self._successor = None
        self._ignore_replans = False
        if request.plan_required and state != 'arrived':
            try:
                self._command_pub.publish(self._Command(cmd=1))
            except Exception as exc:
                self.tick_errors.append(f'EGO stop command failed: {exc}')

    def _submit(
        self,
        x,
        y,
        z,
        yaw,
        frame,
        observation_stamp_s,
        odom_epoch,
        timeout_s,
        *,
        turn_only=False,
        expected_goal_id=None,
        expected_localization=None,
        trajectory_bounds=None,
        arrival_mode='precise',
        queue_successor=False,
    ):
        self._guard('ego goal', self.min_flight_battery)
        with self._lock:
            if expected_goal_id is not None and (
                self._request is None or self._request.id != expected_goal_id
            ):
                raise ControlError('active EGO goal changed before replacement')
            if arrival_mode not in ('precise', 'transit') or (turn_only and arrival_mode != 'precise'):
                raise ValueError('transit arrival requires a translation goal')
            s = self.tele.snapshot()
            if expected_localization is not None and expected_localization != (
                s['odom_frame'],
                s['odom_epoch'],
            ):
                raise SafetyError('map goal belongs to a different localization frame or epoch')
            stamp = self._ros.Time.now()
            ros_now, now = stamp.to_sec(), time.monotonic()
            if not (
                s['armed']
                and self.airborne(s)
                and s['mode'] == 'OFFBOARD'
                and s['localisation_ok']
                and not self._landing
                and not self._takeoff_climb
                and not self.yaw_runaway
            ):
                raise SafetyError('EGO goal requires an airborne, localized OWL in OFFBOARD')
            if not s['odom_stamp_s'] or not -0.03 <= ros_now - s['odom_stamp_s'] <= self._cloud_timeout:
                raise SafetyError('EGO goal requires fresh source-stamped odometry')
            if frame not in ('world', 'observation_world', 'observation_body'):
                raise ValueError('goal frame must be world, observation_world or observation_body')
            observation = None
            if observation_stamp_s is not None:
                observation = float(observation_stamp_s)
                if (
                    not math.isfinite(observation)
                    or not 0 <= ros_now - observation <= self._observation_max_age
                ):
                    raise SafetyError('goal observation timestamp is expired or in the future')
                if type(odom_epoch) is not int or (odom_epoch, observation) <= self._observation_watermark:
                    raise SafetyError('goal requires the observation epoch and a newer observation timestamp')
                source = self.tele.observation_pose(observation, odom_epoch)
                if source is None or source['frame'] != s['odom_frame'] or odom_epoch != s['odom_epoch']:
                    raise SafetyError('goal observation does not match this localization epoch')
            elif frame != 'world' or odom_epoch is not None:
                raise ValueError('observation-relative goals require observation_stamp_s and odom_epoch')

            x, y = float(x), float(y)
            keep_hold = False
            turn_start_xy = None
            if turn_only:
                motion = self._turn_stability.observe(s, now)
                speed_warning = math.hypot(*s['velocity'][:2]) > 0.12 or abs(s['velocity'][2]) > 0.20
                if (
                    observation is not None
                    or self._active is not None
                    or (
                        speed_warning
                        and not (self.turn_settle_action == 'warn' and motion['status'] == 'holding')
                    )
                ):
                    raise SafetyError(
                        'in-place turns require a settled aircraft without an active translation'
                    )
                if speed_warning:
                    LOGGER.warning('turn_settle warning: continuing from bounded fresh poses %s', motion)
                xyz = tuple(s['position'])
                turn_start_xy = xyz[:2]
                keep_hold = self._horizontal_compensation.enabled and self._settled_hold_valid(s)
                if keep_hold:
                    # Keep the pre-arm / verified arrival setpoint. The measured
                    # start of the turn remains a separate drift reference.
                    xyz = (self._hold['x'], self._hold['y'], xyz[2])
                previous_turn = self._request or self._last_request
                if (
                    previous_turn is not None
                    and previous_turn.turn_only
                    and previous_turn.state in ('executing', 'arrived')
                    and previous_turn.epoch == s['odom_epoch']
                    and self._hold is not None
                    and math.dist(tuple(self._hold[key] for key in ('x', 'y', 'z')), previous_turn.xyz) < 1e-6
                ):
                    # Consecutive yaw segments must not ratchet their anchor along with drift.
                    xyz = (*previous_turn.xyz[:2], xyz[2])
                    turn_start_xy = previous_turn.turn_start_xy or previous_turn.xyz[:2]
                reference = self.height_reference_status(s)
                if reference is not None:
                    if not reference['ready']:
                        raise SafetyError('in-place turn requires the current FAST-LIO height reference')
                    xyz = (*xyz[:2], self._hold_z(s['vision_height']['z']))
            elif frame == 'world':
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
            measured = tuple(s['position'])
            reference = self.height_reference_status(s)
            if reference is not None:
                if not reference['ready']:
                    raise SafetyError('navigation requires the current FAST-LIO height reference')
                measured = (*measured[:2], s['vision_height']['z'])
            delta = tuple(target - current for target, current in zip(xyz, measured))
            bounds = TrajectoryBounds.parse(trajectory_bounds) if trajectory_bounds is not None else None
            if bounds is not None:
                if bounds.epoch is not None and bounds.epoch != s['odom_epoch']:
                    raise SafetyError('mission bounds belong to a different localization epoch')
                if not bounds.contains((measured, xyz)):
                    raise SafetyError('EGO position or goal is outside the mission bounds')
                if self._active is not None and not bounds.contains_polynomial(self._active):
                    raise SafetyError('active EGO trajectory leaves the requested mission bounds')
            plan_required = not turn_only and (
                math.hypot(*delta) > MIN_PLAN_DISPLACEMENT_M or math.hypot(*s['velocity'][:2]) > 0.1
            )
            if self._active is not None and ros_now < self._active.end:
                plan_required = True
            if queue_successor:
                current = self._request
                handover_distance = math.dist(measured, current.xyz) if current is not None else math.inf
                horizontal_speed = math.hypot(*s['velocity'][:2])
                # Keep each acceptance condition unchanged, but name every failed
                # condition so a delayed request is distinguishable from bad bounds.
                rejected = [
                    name
                    for name, failed in (
                        ('missing_expected_goal', expected_goal_id is None),
                        ('missing_map_context', expected_localization is None),
                        ('observation_relative_goal', observation is not None),
                        ('translation_not_required', not plan_required),
                        ('turn_only', turn_only),
                        ('not_transit', current is None or current.arrival_mode != 'transit'),
                        ('not_executing', current is None or current.state != 'executing'),
                        ('no_active_trajectory', self._active is None),
                        ('trajectory_ended', self._active is not None and ros_now >= self._active.end),
                        ('successor_already_queued', self._successor is not None),
                        ('replans_disabled', self._ignore_replans),
                        ('outside_handover_area', handover_distance > TRANSIT_HANDOVER_M),
                        ('insufficient_speed', horizontal_speed < 0.10),
                        (
                            'bounds_mismatch',
                            current is not None
                            and (
                                current.trajectory_bounds is not None
                                if bounds is None
                                else not bounds.matches(current.trajectory_bounds)
                            ),
                        ),
                    )
                    if failed
                ]
                if rejected:
                    raise ControlError(
                        'successor requires the active moving transit goal, current map context and matching bounds '
                        f'[{",".join(rejected)}]: handover_distance_m={handover_distance:.3f}/'
                        f'{TRANSIT_HANDOVER_M:.3f}, horizontal_speed_mps={horizontal_speed:.3f}/0.100'
                    )
            if plan_required and (
                xyz[2] < max(0.50, self.ground_z + self.min_height_m)
                or not self._planner_ready(s, ros_now, now)
                or not self._goal_pub.get_num_connections()
            ):
                raise SafetyError(
                    'EGO requires a supported goal height, a live planner and fresh world-aligned FAST-LIO cloud'
                )
            turn_guard = not plan_required and (
                turn_only or abs(math.remainder(yaw - s['heading'], 2 * math.pi)) > self.YAW_TOL
            )
            if turn_guard:
                radius = self._horizontal_compensation.turn_radius(s, self._hold) if turn_only else 0.0
                issue = self._turn_issue(xyz if turn_only else measured, s, ros_now, turn_start_xy, radius)
                if issue:
                    raise SafetyError(issue)
            request = Goal(
                uuid.uuid4().hex,
                xyz,
                yaw,
                s['odom_epoch'],
                ros_now,
                now + self._planning_timeout,
                now + timeout_s,
                plan_required,
                observation,
                delta,
                trajectory_bounds=bounds,
                turn_only=turn_only,
                turn_guard=turn_guard,
                turn_start_xy=turn_start_xy,
                arrival_mode=arrival_mode,
                previous_goal_id=expected_goal_id if queue_successor else None,
                state='planning' if plan_required else 'executing',
            )
            old = self._request
            if expected_localization is not None and expected_localization != self.tele.localization_frame():
                raise SafetyError('localization changed while preparing map goal')
            if plan_required:
                message = self._PoseStamped()
                message.header.stamp, message.header.frame_id = stamp, s['odom_frame']
                message.pose.position.x, message.pose.position.y, message.pose.position.z = xyz
                message.pose.orientation.w = 1.0
                self._goal_pub.publish(message)
            if queue_successor:
                self._successor = request
                self._pending = None
                return request
            if old is not None:
                if plan_required:
                    old.state, old.error = 'superseded', 'a newer waypoint was accepted'
                else:
                    self._finish('superseded', 'a newer waypoint was accepted')
            self._request = request
            self._pending = None
            self._successor = None
            self._ignore_replans = False
            self._goal = self._vel = None
            if (
                self.flight_height_reference != 'vision'
                or self._z_lock is None
                or abs(xyz[2] - self._z_lock) > MIN_PLAN_DISPLACEMENT_M
            ):
                self._z_lock = None
            if self._hold is None or not plan_required:
                anchor = xyz if turn_only else measured
                previous_hold = self._hold
                if keep_hold:
                    # Preserve the existing compensation filter and its two
                    # ground references across a pure change of heading.
                    self._hold.update(z=anchor[2], yaw=s['heading'])
                else:
                    self._hold = dict(zip(('x', 'y', 'z', 'yaw'), (*anchor, s['heading'])))
                if not plan_required and arrival_mode == 'precise' and reference is not None:
                    request.terminal_hold = self._hold
                    self._horizontal_compensation.terminal(
                        s,
                        previous_hold,
                        self._hold,
                        xyz[:2],
                        translated=False,
                    )
            if observation is not None:
                self._observation_watermark = odom_epoch, observation
            return request

    def set_goal(
        self,
        x,
        y,
        z=None,
        yaw=None,
        restart=None,
        *,
        frame='world',
        observation_stamp_s=None,
        odom_epoch=None,
        turn_only=False,
        expected_goal_id=None,
        expected_localization=None,
        trajectory_bounds=None,
        arrival_mode='precise',
        queue_successor=False,
    ):
        return self._submit(
            x,
            y,
            z,
            yaw,
            frame,
            observation_stamp_s,
            odom_epoch,
            120.0,
            turn_only=turn_only,
            expected_goal_id=expected_goal_id,
            expected_localization=expected_localization,
            trajectory_bounds=trajectory_bounds,
            arrival_mode=arrival_mode,
            queue_successor=queue_successor,
        ).status()

    def goto(self, x, y, z=None, *, yaw=None, timeout_s=120.0):
        request = self._submit(x, y, z, yaw, 'world', None, None, float(timeout_s))
        return self._wait_goal(request)

    def rotate(self, dyaw, timeout_s=20.0):
        state = self.tele.snapshot()
        yaw = math.remainder(state['heading'] + dyaw, 2 * math.pi)
        return self._wait_goal(
            self._submit(*state['position'], yaw, 'world', None, None, timeout_s, turn_only=True)
        )

    def _wait_goal(self, request):
        while True:
            with self._lock:
                if request.state == 'arrived':
                    return dict(
                        ok=True,
                        target=list(request.xyz),
                        position=self.tele.snapshot()['position'],
                        goal_id=request.id,
                    )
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

    def takeoff(self, height_m=None, timeout_s=40.0, *, cancelled=None):
        if not self.planner_status()['ready'] or not self._goal_pub.get_num_connections():
            raise SafetyError(
                'EGO takeoff requires live planning, fresh odometry and a fresh world-aligned cloud'
            )
        return dict(super().takeoff(height_m, timeout_s, cancelled=cancelled), backend='ego_planner')

    def hover(self):
        with self._lock:
            self._finish('cancelled', 'hover requested')
            return super().hover()

    def prepare_operator_landing(self):
        with self._lock:
            # A planner cancellation must still stop active or queued motion.
            idle = all(x is None for x in (self._request, self._active, self._pending, self._successor))
            if (
                idle
                and self._landing
                and self._settled_hold is not None
                and self._settled_hold[0] is self._hold
            ):
                # A timed-out mode request may be retried while still in OFFBOARD.
                # The stream already handles lost references without a fresh hover.
                return
            if idle and not self._landing and self._settled_hold_valid(self.tele.snapshot()):
                self._landing_hold = 'active'
                return
            self.hover()

    def failsafe_land(self):
        s = self.tele.snapshot()
        if s.get('armed') and s.get('mode') == 'OFFBOARD':
            self.prepare_operator_landing()
        return super().failsafe_land()

    def stop_goal(self):
        self.hover()

    def stop_navigation(self, expected_goal_id):
        with self._lock:
            if self._request is not None and self._request.previous_goal_id == expected_goal_id:
                # A stop raced the on-device handover. It still owns this immediate successor.
                self.hover()
                return {'ok': True, 'stopped': True}
            if self._request is None or self._request.id != expected_goal_id:
                return {'ok': True, 'stopped': False}
            self.hover()
            return {'ok': True, 'stopped': True}

    def set_velocity(self, *args, **kwargs):
        with self._lock:
            result = super().set_velocity(*args, **kwargs)
            self._finish('cancelled', 'direct velocity requested')
            return result

    def land(self, timeout_s=60.0):
        with self._lock:
            # A normal Agent land goes straight here, bypassing operator preparation.
            # Retain the encoded height and both trims until PX4 acknowledges LAND.
            if (
                not self._landing
                and self._landing_hold is None
                and self._request is None
                and self._settled_hold_valid(self.tele.snapshot())
            ):
                self._landing_hold = 'active'
            self._finish('cancelled', 'landing requested')
            self._landing = True
            self._vel = None
        return super().land(timeout_s)

    @staticmethod
    def _sample_reference(trajectory, stamp):
        position, velocity, acceleration = trajectory.sample(stamp)
        return (position, ZERO, ZERO) if stamp >= trajectory.end else (position, velocity, acceleration)

    def _try_successor(self, current, s, now, stamp, measured):
        successor = self._successor
        if now >= successor.plan_by or stamp >= self._active.end:
            current.rejection = (
                successor.rejection or 'successor was not ready before the current trajectory ended'
            )
            self._successor = self._pending = None
            self._ignore_replans = True
            return current
        candidate = self._pending
        if candidate is None or stamp < candidate.start:
            return current
        self._pending = None
        if (
            stamp >= candidate.end
            or candidate.stationary
            or math.dist(candidate.sample(candidate.end)[0], successor.xyz) > 0.15
        ):
            successor.rejection = 'successor trajectory did not end at its goal'
            return current
        sample = candidate.sample(stamp)
        previous = self._sample_reference(self._active, stamp)
        if any(math.dist(a, b) > limit for a, b, limit in zip(sample, previous, HANDOVER_LIMITS)):
            successor.rejection = 'successor trajectory was not continuous'
            return current
        if math.dist(measured, current.xyz) > TRANSIT_HANDOVER_M or math.hypot(*s['velocity'][:2]) < 0.10:
            successor.rejection = 'aircraft left the moving successor handover area'
            return current
        position, velocity, acceleration = sample
        if (
            math.dist(position, measured) > 0.5
            or math.hypot(*velocity) > self.max_vel
            or math.hypot(*acceleration) > self._max_acceleration
            or math.hypot(*position) > self.tele.max_position_m
            or self.ground_z is None
            or position[2] < self.ground_z + self.min_height_m
        ):
            successor.rejection = 'successor trajectory exceeded tracking or motion bounds'
            return current
        future = candidate.positions(stamp, stamp + LOOKAHEAD_S)
        if issue := self._sweep_issue(np.vstack((measured, sample[0], future)), s, stamp):
            successor.rejection = issue
            return current
        current.state = 'passed'
        self._last_request = current
        self._request, self._active = successor, candidate
        self._successor = None
        if self.flight_height_reference == 'odometry':
            self._z_trim = 0.0
        successor.state, successor.rejection = 'executing', None
        return successor

    def _vertical_residual(self, s):
        """Compare PX4 displacement with its velocity on the same odometry clock."""
        end = s['odom_stamp_s']
        prev = self.tele.observation_pose(end - SURVEY_Z_WINDOW_S, s['odom_epoch'])
        if prev is None:
            return None
        dz = s['position'][2] - prev['position'][2]
        mean_vz = 0.5 * (s['velocity'][2] + prev['velocity'][2])
        residual = dz / SURVEY_Z_WINDOW_S - mean_vz
        return residual if math.isfinite(residual) else None

    def _navigation_tick(self, s, now):
        with self._lock:
            request = self._request
            self._turn_stability.observe(
                dict(s, navigation={'state': 'executing'})
                if self._active is not None or (request is not None and request.plan_required)
                else s,
                now,
            )
            if request is None:
                # Keep the inter-leg hover from learning the same bad bias.
                if self._height_correction_suspended:
                    reference = self.height_reference_status(s)
                    if reference and reference['ready']:
                        difference = s['position'][2] - s['vision_height']['z']
                        if abs(difference - (self._flight_height_offset or 0.0)) <= SURVEY_HEIGHT_REJOIN_M:
                            self._height_correction_suspended = False
                return False
            stamp = self._ros.Time.now().to_sec()
            if (
                not s['localisation_ok']
                or s['odom_epoch'] != request.epoch
                or not s['odom_stamp_s']
                or not -0.03 <= stamp - s['odom_stamp_s'] <= self._cloud_timeout
            ):
                self._finish('failed', 'localization lost or changed during navigation')
                self._hold = None
                return True
            if self._landing or not s['armed'] or s['mode'] != 'OFFBOARD':
                self._finish('cancelled', 'OFFBOARD control ended')
                self._hold = None
                return True
            reference = self.height_reference_status(s)
            height_offset = self._flight_height_offset or 0.0
            height_action = (
                self._global_height_difference_action
                if request.trajectory_bounds is not None and request.trajectory_bounds.height_only
                else 'abort'
            )
            height_exceeded = False
            suspend_correction = False
            if reference is not None and reference['ready']:
                difference = s['position'][2] - s['vision_height']['z']
                deviation = difference - height_offset
                height_exceeded = abs(deviation) > TAKEOFF_OVERSHOOT_M
                previous = request.height_difference
                # Drift can be consistent with PX4 vz. Check the calibrated
                # difference as well, across successive goals in this flight.
                was_suspended = self._height_correction_suspended
                suspend_correction = (height_action == 'record' and height_exceeded) or (
                    was_suspended and abs(deviation) > SURVEY_HEIGHT_REJOIN_M
                )
                self._height_correction_suspended = suspend_correction
                if suspend_correction:
                    self._height_velocity_bias = 0.0
                    self._height_velocity_at = None
                request.height_difference = dict(
                    difference_m=difference,
                    takeoff_offset_m=height_offset,
                    deviation_m=deviation,
                    limit_m=TAKEOFF_OVERSHOOT_M,
                    exceeded=height_exceeded,
                    action=height_action,
                    correction_suspended=suspend_correction,
                    max_abs_deviation_m=max(abs(deviation), (previous or {}).get('max_abs_deviation_m', 0)),
                )
                if (
                    now >= request.height_log_at
                    or previous is None
                    or previous['exceeded'] != height_exceeded
                    or was_suspended != suspend_correction
                ):
                    log = LOGGER.warning if height_exceeded else LOGGER.info
                    log(
                        'navigation_height goal=%s action=%s difference_m=%.3f takeoff_offset_m=%.3f '
                        'deviation_m=%.3f limit_m=%.3f exceeded=%s controller_z_m=%.3f vision_z_m=%.3f '
                        'correction_suspended=%s',
                        request.id,
                        height_action,
                        difference,
                        height_offset,
                        deviation,
                        TAKEOFF_OVERSHOOT_M,
                        height_exceeded,
                        s['position'][2],
                        s['vision_height']['z'],
                        suspend_correction,
                    )
                    request.height_log_at = now + 0.5
            if reference is not None and (
                not reference['ready'] or (height_exceeded and height_action == 'abort')
            ):
                vision_z = (s.get('vision_height') or {}).get('z')
                self._finish(
                    'failed',
                    'FAST-LIO flight height is unavailable or disagrees with odometry '
                    f'(ready={reference["ready"]}, odometry_z={s["position"][2]:.3f}, '
                    f'vision_z={vision_z}, takeoff_offset_z={height_offset:.3f})',
                    reason='localization_unavailable',
                )
                super().hover()
                return True
            vision = s['vision_height'] if reference is not None else None
            measured = (*s['position'][:2], vision['z']) if vision is not None else s['position']
            if request.turn_paused:
                # Count the preceding hold interval once, including the tick
                # that resumes yaw. The SDK's wall-clock deadline stays fixed.
                request.turn_paused_s += max(0.0, now - self._last_out)
            plan_expired = request.plan_required and request.state == 'planning' and now >= request.plan_by
            planner_lost = request.plan_required and not self._planner_ready(s, stamp, now)
            if now >= request.finish_by or plan_expired or planner_lost:
                # Only a rejected *initial* plan can prompt a new, shorter goal. Never
                # confuse a stale rejection with a control, sensor or execution failure.
                reason = None
                if (
                    plan_expired
                    and now < request.finish_by
                    and not planner_lost
                    and self._active is None
                    and self._pending is None
                    and (request.rejected_height or request.rejected_bounds)
                    and not height_exceeded
                    and request.trajectory_bounds.contains((measured,))
                ):
                    reason = (
                        'survey_height_plan_rejected'
                        if request.rejected_height
                        else 'mission_bounds_plan_rejected'
                    )
                self._finish(
                    'failed',
                    request.rejection or 'planner, cloud or trajectory deadline expired',
                    reason=reason,
                )
                super().hover()
                return True

            if self._successor is not None:
                request = self._try_successor(request, s, now, stamp, measured)
            candidate = self._pending if self._successor is None else None
            if candidate is not None and stamp >= candidate.start:
                self._pending = None
                sample = candidate.sample(stamp)
                endpoint, terminal_velocity, _ = candidate.sample(candidate.end)
                if candidate.stationary and math.dist(endpoint, request.xyz) > ARRIVAL_M:
                    self._finish('failed', 'EGO issued a stop trajectory')
                    super().hover()
                    return True
                if math.hypot(*terminal_velocity) < 0.02 and math.dist(endpoint, request.xyz) > 0.15:
                    dx, dy, dz = (actual - expected for actual, expected in zip(endpoint, request.xyz))
                    request.rejection = (
                        'trajectory endpoint belongs to a different goal '
                        f'(horizontal error {math.hypot(dx, dy):.3f} m, '
                        f'height {endpoint[2]:.3f} m vs {request.xyz[2]:.3f} m)'
                    )
                    candidate = None
            if candidate is not None and stamp >= candidate.start:
                if self._active is None:
                    continuous = (
                        math.dist(sample[0], measured) <= 0.15
                        and math.dist(sample[1][:2], s['velocity'][:2]) <= 0.25
                    )
                else:
                    previous = self._sample_reference(self._active, stamp)
                    if vision is None and stamp >= self._active.end:
                        px, py, pz = previous[0]
                        previous = ((px, py, pz + self._z_trim), previous[1], previous[2])
                    continuous = all(
                        math.dist(a, b) <= limit for a, b, limit in zip(sample, previous, HANDOVER_LIMITS)
                    )
                if continuous and stamp < candidate.end:
                    self._active = candidate
                    if vision is None:
                        self._z_trim = 0.0
                    request.state, request.rejection = 'executing', None
                else:
                    request.rejection = 'EGO trajectory missed the continuous handover window'
                    LOGGER.warning(
                        'handover_rejected goal=%s active=%s candidate=%s candidate_age_s=%.3f',
                        request.id,
                        self._active.id if self._active is not None else None,
                        candidate.id,
                        stamp - candidate.start,
                    )
                    # A rejected replan must not discard the last accepted trajectory.
                    # Its remaining samples still pass the live sweep/bounds checks below;
                    # if it ends short of this goal, the existing terminal timeout applies.
                    if request.state == 'executing' and self._active is None:
                        self._finish('failed', request.rejection)
                        super().hover()
                        return True

            active = self._active
            if active is None:
                position, velocity, acceleration = tuple(self._hold[axis] for axis in 'xyz'), ZERO, ZERO
            else:
                position, velocity, acceleration = self._sample_reference(active, stamp)
                if (
                    request.state == 'executing'
                    and stamp > active.end + 0.6
                    and math.dist(position, request.xyz) > ARRIVAL_M
                ):
                    self._finish(
                        'failed', request.rejection or 'local trajectory ended before reaching the goal'
                    )
                    super().hover()
                    return True
            dt = min(0.1, max(0.0, now - self._last_out)) if self._last_out else 0.05
            command_position = position
            survey = None
            previous_trim = self._z_trim
            if vision is not None:
                px, py, pz = position
                command_z_limits = None
                envelope = request.trajectory_bounds
                if envelope is not None and envelope.contains((measured, position)):
                    # Limit the controller correction in its own datum before validating the
                    # emitted setpoint. Measured/trajectory excursions still fail below.
                    offset = s['position'][2] - vision['z']
                    command_z_limits = (
                        envelope.origin[2] + envelope.lower[2] + offset,
                        envelope.origin[2] + envelope.upper[2] + offset,
                    )
                    if envelope.height_only:
                        survey = SurveyHeightGuard(*command_z_limits, self._vertical_residual(s))
                command_position = (
                    px,
                    py,
                    self._physical_altitude_command(
                        pz,
                        vision,
                        dt,
                        command_z_limits=command_z_limits,
                        controller_z=s['position'][2],
                    ),
                )
                if survey is not None:
                    raw_z = command_position[2]
                    guarded_z = survey.position(s['position'][2], raw_z)
                    if guarded_z != raw_z:
                        # Don't integrate an error whose correction was withheld.
                        self._z_trim = previous_trim
                        command_position = (px, py, guarded_z)
            elif active is None or stamp >= active.end:
                px, py, pz = position
                terminal_hold = (
                    active is not None
                    and request.state == 'executing'
                    and math.dist(position, request.xyz) <= ARRIVAL_M
                )
                if request.turn_guard or terminal_hold:
                    floor = self.ground_z + self.min_height_m
                    pz = max(floor, self._trim_altitude(pz, s['position'][2], dt, TERMINAL_Z_TRIM_M))
                    self._z_trim = pz - position[2]
                else:
                    pz += self._z_trim
                command_position = px, py, pz
            # The compensated setpoint is consumed in PX4's height datum. Compare it
            # with the LiDAR map only after removing the currently measured offset.
            height_offset = s['position'][2] - vision['z'] if vision is not None else 0.0
            map_command = (*command_position[:2], command_position[2] - height_offset)
            position_error = math.dist(map_command, measured)
            if request.trajectory_bounds is not None and not request.trajectory_bounds.contains(
                (measured, position, map_command)
            ):
                self._z_trim = previous_trim
                bounds = (
                    'global survey height band' if request.trajectory_bounds.height_only else 'mission bounds'
                )
                envelope = request.trajectory_bounds
                self._finish(
                    'failed',
                    f'EGO position or setpoint is outside the {bounds} '
                    f'(measured_z={measured[2]:.3f}, reference_z={position[2]:.3f}, '
                    f'command_z={command_position[2]:.3f}, map_command_z={map_command[2]:.3f}, '
                    f'offset_z={height_offset:.3f}, '
                    f'z_limits=[{envelope.origin[2] + envelope.lower[2]:.3f}, '
                    f'{envelope.origin[2] + envelope.upper[2]:.3f}])',
                    reason='trajectory_bounds_violation',
                )
                super().hover()
                return True
            speed, acceleration_norm = math.hypot(*velocity), math.hypot(*acceleration)
            position_radius = math.hypot(*command_position)
            ground_z = self.ground_z
            min_z = ground_z + self.min_height_m if ground_z is not None else math.nan
            checks = (
                ('tracking_error', position_error > 0.5),
                ('trajectory_speed', speed > self.max_vel),
                ('trajectory_acceleration', acceleration_norm > self._max_acceleration),
                ('position_radius', position_radius > self.tele.max_position_m),
                ('minimum_height', active is not None and (ground_z is None or map_command[2] < min_z)),
                (
                    'non_finite_sample',
                    not all(math.isfinite(n) for n in (*command_position, *velocity, *acceleration)),
                ),
            )
            violations = ', '.join(name for name, exceeded in checks if exceeded)
            if violations:
                earlier = self.tele.observation_pose(s['odom_stamp_s'] - 0.10, s['odom_epoch'])
                odom_accel = 'unavailable'
                if earlier is not None:
                    elapsed = s['odom_stamp_s'] - earlier['stamp_s']
                    odom_accel = f'{math.dist(s["velocity"], earlier["velocity"]) / elapsed:.6f} m/s^2'
                error = (
                    f'trajectory sample exceeds tracking or motion bounds [{violations}]: '
                    f'tracking_error={position_error:.6f}/0.500000 m, '
                    f'trajectory_speed={speed:.6f}/{self.max_vel:.6f} m/s, '
                    f'trajectory_acceleration={acceleration_norm:.6f}/{self._max_acceleration:.6f} m/s^2, '
                    f'odom_speed={math.hypot(*s["velocity"]):.6f} m/s, '
                    f'odom_acceleration_estimate={odom_accel}, '
                    f'position_radius={position_radius:.6f}/{self.tele.max_position_m:.6f} m, '
                    f'command_z={command_position[2]:.6f} m (min_z={min_z:.6f} m)'
                )
                self._finish('failed', error)
                super().hover()
                LOGGER.warning('EGO goal %s at ROS time %.6f: %s', request.id, stamp, error)
                return True
            issue = None
            yaw_rate = self.yaw_rate
            if request.turn_guard:
                radius = (
                    self._horizontal_compensation.turn_radius(s, self._hold) if request.turn_only else 0.0
                )
                issue = self._turn_issue(map_command, s, stamp, request.turn_start_xy, radius)
                if request.turn_only and radius is not None:
                    px4_drift = math.dist(map_command[:2], s['position'][:2])
                    drift = max(px4_drift, radius)
                    request.turn_peak_m = max(request.turn_peak_m, drift)
                    if self._horizontal_compensation.enabled and vision is not None:
                        # Subtracting world coordinates can shift an exact boundary by a few ulps.
                        paused = (
                            drift > TURN_RESUME_M + 1e-9
                            if request.turn_paused
                            else drift >= TURN_PAUSE_M - 1e-9
                        )
                        if not paused and drift > TURN_RESUME_M:
                            # Slow down before pausing, without stalling just below the threshold.
                            yaw_rate *= max(0.25, (TURN_PAUSE_M - drift) / (TURN_PAUSE_M - TURN_RESUME_M))
                        if paused and not request.turn_paused and not issue:
                            self._hold['yaw'] = s['heading']
                        if paused != request.turn_paused or issue:
                            LOGGER.info(
                                'turn_hold goal=%s paused=%s drift_m=%.3f px4_m=%.3f peak_m=%.3f '
                                'paused_s=%.3f issue=%s',
                                request.id,
                                paused,
                                drift,
                                px4_drift,
                                request.turn_peak_m,
                                request.turn_paused_s,
                                issue,
                            )
                        request.turn_paused = paused
            elif active is not None:
                future = (
                    active.positions(stamp, stamp + LOOKAHEAD_S) if stamp < active.end else np.empty((0, 3))
                )
                issue = self._sweep_issue(np.vstack((measured, map_command, future)), s, stamp)
            if issue:
                self._finish('failed', issue)
                super().hover()
                return True
            yaw = self._hold['yaw']
            turn = math.remainder(request.yaw - yaw, 2 * math.pi)
            if request.turn_paused:
                # Keep publishing the fixed position and current yaw setpoint.
                # The deadline, live obstacle sweep and drift limit still apply.
                turn = 0.0
            yaw = math.remainder(yaw + max(-yaw_rate * dt, min(yaw_rate * dt, turn)), 2 * math.pi)
            stopped = active is None or stamp >= active.end
            terminal = (
                vision is not None
                and request.arrival_mode == 'precise'
                and request.state == 'executing'
                and stopped
                and math.dist(position, request.xyz) <= ARRIVAL_M
            )
            translated = request.plan_required and math.hypot(*request.delta[:2]) > MIN_PLAN_DISPLACEMENT_M
            # A polynomial can end before the aircraft finishes braking. Do not
            # bind a new trim outside its capture region and immediately lose it.
            if terminal and request.terminal_hold is None and translated:
                terminal = self._horizontal_compensation.can_bind_terminal(s, request.xyz[:2])
            # Waiting for the first polynomial is still a fixed hold. Retain
            # its identity only until the first actual trajectory sample.
            waiting = request.state == 'planning' and active is None and self._settled_hold_valid(s)
            if not terminal:
                request.terminal_hold = None
            if terminal and request.terminal_hold is None:
                request.terminal_hold = dict(zip(('x', 'y', 'z', 'yaw'), (*position, yaw)))
                self._horizontal_compensation.terminal(
                    s,
                    self._hold,
                    request.terminal_hold,
                    request.xyz[:2],
                    translated=translated,
                )
            if terminal:
                self._hold = request.terminal_hold
            if terminal or waiting:
                self._hold['yaw'] = yaw
            else:
                self._hold = dict(zip(('x', 'y', 'z', 'yaw'), (*position, yaw)))
            reference = dict(zip(('x', 'y', 'z', 'yaw'), (*command_position, yaw)))
            correction = None
            if survey is not None:
                # Explicit zero prevents _publish from sampling the learner again.
                learned = 0.0 if suspend_correction else self._height_velocity_correction(s)
                # Retire a stale bias on a rapid datum reversal. An ordinary
                # budget limit affects only this output, not the slow learner.
                self._height_velocity_bias = survey.attenuate(learned)
                planned_vz = 0.0 if terminal or waiting else velocity[2]
                correction = survey.velocity(command_position[2], planned_vz, self._height_velocity_bias)
                if now >= request.guard_log_at and (guarded_z != raw_z or correction != learned):
                    LOGGER.info(
                        'survey_height_guard goal=%s residual_mps=%s measured_z=%.3f reference_z=%.3f '
                        'raw_map_z=%.3f applied_map_z=%.3f planned_vz=%.3f learned_vz=%.3f applied_vz=%.3f',
                        request.id,
                        survey.residual_mps,
                        measured[2],
                        position[2],
                        raw_z - height_offset,
                        map_command[2],
                        planned_vz,
                        learned,
                        correction,
                    )
                    request.guard_log_at = now + 0.20
                if request.height_difference is not None:
                    request.height_difference.update(
                        z_residual_mps=survey.residual_mps,
                        learned_vz_mps=learned,
                        applied_vz_mps=correction,
                    )
            if terminal or waiting:
                # At a fixed endpoint both derivatives are zero. Use the same
                # position-control publisher as hover, never a moving polynomial.
                self._publish(
                    reference, s=s, height_correction_mps=correction, turn_recovery=request.turn_paused
                )
            else:
                self._publish(
                    reference,
                    velocity=velocity,
                    acceleration=acceleration,
                    s=s,
                    height_correction_mps=correction,
                )
            self._last_out = now
            if request.turn_paused:
                request.poses.clear()
            elif stopped:
                self._check_arrival(request, s, vision)
                if vision is not None and request.state == 'arrived':
                    frame = (s['odom_epoch'], s['odom_frame'])
                    self._settled_hold = (self._hold, *frame)
                    self._last_controller_hold = (self._hold, frame, reference)
            return True

    def _check_arrival(self, request, s, vision=None):
        transit = request.arrival_mode == 'transit'
        arrival_m = self._transit_arrival_m if transit else ARRIVAL_M
        window = self._transit_arrival_window if transit else ARRIVAL_WINDOW_S
        min_samples = 3 if transit else 5
        spread_m = 0.06 if transit else ARRIVAL_SPREAD_M
        measured = (*s['position'][:2], vision['z']) if vision is not None else s['position']
        vz = vision['vz_mps'] if vision is not None else s['velocity'][2]
        if (
            (request.plan_required and request.state != 'executing')
            or math.dist(measured, request.xyz) > arrival_m
            or abs(math.remainder(s['heading'] - request.yaw, 2 * math.pi)) > self.YAW_TOL
            or (transit and (vz is None or math.hypot(*s['velocity'][:2], vz) > 0.18))
        ):
            request.poses.clear()
            return
        stamp = s['odom_stamp_s']
        if request.poses and stamp <= request.poses[-1][0]:
            return
        request.poses.append((stamp, tuple(measured)))
        while len(request.poses) > 2 and request.poses[1][0] <= stamp - window:
            request.poses.popleft()
        if (
            len(request.poses) >= min_samples
            and stamp - request.poses[0][0] >= window
            and math.hypot(*(max(axis) - min(axis) for axis in zip(*(p for _, p in request.poses))))
            <= spread_m
        ):
            arrived = dict(zip(('x', 'y', 'z', 'yaw'), (*request.xyz, request.yaw)))
            if request.terminal_hold is not None:
                request.terminal_hold.update(arrived)
                self._hold = request.terminal_hold
            else:
                self._hold = arrived
            if self.flight_height_reference == 'vision':
                self._z_lock = request.xyz[2]
            self._finish('arrived')
