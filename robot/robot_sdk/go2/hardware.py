"""Read Unitree DDS directly. Do not load rclpy's second CycloneDDS runtime here."""

import math
import multiprocessing
import os
import threading
import time
import uuid
from collections import deque

import numpy as np

from .navigation import LIDAR_FRESH_S, LIDAR_RECEIVE_TIMEOUT_S, flat_ground_error
from .self_filter import PendingSelfReturns, filter_swept_returns, quaternion_matrix, swept_model

LIDAR_RADIUS_M = 3.0
# Unitree go2_description radar_joint, metres in the base frame.
RADAR_TRANSLATION_M = (0.28945, 0.0, -0.046825)
# Circumscribe every heading of the buffered chassis, plus up to 80 ms
# of travel at 1 m/s. This bounds waiting, never point removal.
SELF_WAIT_RADIUS_M = math.hypot(0.35, 0.155) + 0.05 + 0.08


def requires_body_window(relative, yaw, offset_s, period):
    """Only decide whether to wait. Flank hits remain obstacles at their measured positions."""
    nearby = relative[np.linalg.norm(relative[:, :2], axis=1) <= SELF_WAIT_RADIUS_M]
    if not len(nearby):
        return False
    if period is None or period > 0.08 or abs(offset_s) > 0.01 or not math.isfinite(yaw):
        return True
    # Over 90 ms, bound translation at 1 m/s and corner travel at
    # 60 deg/s, in addition to the normal 5 cm buffer and 5 cm slack.
    lateral = -math.sin(yaw) * nearby[:, 0] + math.cos(yaw) * nearby[:, 1]
    bound = 0.155 + 0.05 + 0.09 + 0.04 + 0.05
    return bool((np.abs(lateral) <= bound).any())


class HandoverError(ValueError):
    def __init__(self, stage, code, elapsed):
        self.details = dict(stage=stage, code=code, elapsed_s=elapsed)
        super().__init__('Go2 control %s failed (code %s, %.3f s)' % (stage, code, elapsed))


def local_returns(points, position):
    """Keep measured returns only. A distant hit cannot carve free cells on the way in."""
    offset = points - np.asarray(position, dtype=float)
    return points[np.einsum('ij,ij->i', offset, offset) <= LIDAR_RADIUS_M**2]


def registered_ray_origin(position, attitude, frame, translation=RADAR_TRANSLATION_M):
    """Registered endpoints are already in world coordinates. Move only the ray origin."""
    if not attitude or attitude[2:] != ('base_link', frame):
        return position
    offset = quaternion_matrix(attitude[1]) @ translation
    return tuple(float(x) for x in position + offset)


def stamp(message):
    t = message.header.stamp
    return t.sec + t.nanosec * 1e-9


def xyz(message, *, stats=None):
    """Decode organized or unorganized FLOAT32 fields, respecting padding and endianness."""
    offsets = {f.name: f.offset for f in message.fields if f.datatype == 7 and f.count == 1}
    size, stride = message.point_step, message.row_step
    if size < 12 or stride < size * message.width or len(message.data) != stride * message.height:
        raise ValueError('invalid PointCloud2 layout')
    data = bytes(message.data)
    axes = []
    for name in 'xyz':
        offset = offsets.get(name, -1)
        if not 0 <= offset <= size - 4:
            raise ValueError('invalid XYZ field')
        axes.append(
            np.ndarray(
                (message.height, message.width),
                '>f4' if message.is_bigendian else '<f4',
                data,
                offset,
                (stride, size),
            ).ravel()
        )
    points = np.column_stack(axes)
    finite = np.isfinite(points).all(axis=1)
    zero = (points == 0).all(axis=1)
    if stats is not None:
        stats.update(
            raw=len(points),
            nonfinite=int((~finite).sum()),
            zero_padding=int(zero.sum()),
            valid=int((finite & ~zero).sum()),
        )
    # Go2 registered clouds contain all-zero padding slots. These are
    # neither floor returns nor free rays to the world origin.
    points = points[finite & ~zero]
    if len(points) < 32:
        raise ValueError('insufficient LiDAR returns')
    return points[:: math.ceil(len(points) / 8192)]


class Telemetry:
    def __init__(self, *, registered_lidar_origin_m=None):
        # The deskewed stream can be registered with a different origin
        # from the nominal URDF. Its endpoints are already in odometry.
        origin = RADAR_TRANSLATION_M if registered_lidar_origin_m is None else registered_lidar_origin_m
        if (
            not isinstance(origin, (tuple, list))
            or len(origin) != 3
            or not all(type(v) in (int, float) and math.isfinite(v) for v in origin)
            or math.dist(origin, RADAR_TRANSLATION_M) > 0.05
        ):
            raise ValueError('invalid Go2 registered LiDAR origin')
        self.registered_lidar_origin_m = tuple(origin)
        self.lock = threading.RLock()
        self.session = uuid.uuid4().hex
        self.epoch = 0
        self.poses = deque(maxlen=300)
        self.scan = None
        self.battery = self.height = self.mode = None
        self.power_v = None
        self.bms_status = 'unavailable'
        self.bms_sample = None
        self.temps = []
        self.effort = []
        self.tilt = []
        self.motor_modes = []
        self.sport_code = None
        self.sport_velocity = None
        self.sport_yaw_rate = None
        self.sport_mode = self.gait_type = self.foot_force = None
        self.feet = None
        self.near_body_sample = None
        self.last_tick = None
        self.low_at = self.sport_at = self.avoid_at = self.cloud_at = -math.inf
        self.avoidance = False
        self.avoidance_check = None
        self.avoidance_sequence = 0
        self.avoidance_faults = 0
        self.avoidance_streak = 0
        self.mode_check_id = 0
        self.task_mode_check = None
        self.switch_generation = 0
        self.mode_timeout = None
        self.api_version = None
        self.sensor_error = None
        self.rejected_lidar_frames = 0
        self.lidar_point_counts = {}
        self.cloud_received_at = -math.inf
        self.cloud_offset_s = None
        self.cloud_pair_offset_s = None
        self.unpaired_lidar_frames = 0
        self.last_cloud_stamp = None
        self.lidar_stream = dict(
            received_frames=0,
            decode_failures=0,
            max_receive_gap_s=0.0,
            max_sensor_stamp_gap_s=0.0,
            max_decode_s=0.0,
            max_lock_wait_s=0.0,
            max_callback_s=0.0,
            max_lock_hold_s=0.0,
        )
        self.lidar_recent_gaps = deque(maxlen=16)
        self.joint_positions_rad = None
        self.joint_history = deque(maxlen=256)
        self.joint_samples = deque(maxlen=256)
        self.fast_joints = deque(maxlen=640)
        self.body_poses = deque(maxlen=300)
        self.self_filter = dict(status='waiting for synchronized body and joints', removed_points=0)
        self.model_updated = threading.Event()
        self.cloud_periods = deque(maxlen=20)
        self.pending_self = PendingSelfReturns()

    def fast_joint_state(self, msg):
        """Read motor angles only. Do not refresh health, BMS or posture watchdogs."""
        now = time.monotonic()
        tick = float(msg.tick) / 1000
        if not math.isfinite(tick):
            return
        with self.lock:
            if self.fast_joints:
                prev, received, _ = self.fast_joints[-1]
                if tick < prev or now - received > 1:
                    self.fast_joints.clear()
                elif tick - prev < 0.0055:
                    return
            angles = [float(m.q) for m in msg.motor_state[:12]]
            if len(angles) == 12 and all(map(math.isfinite, angles)):
                self.fast_joints.append((tick, now, angles))
                self.model_updated.set()

    def _model_history(self):
        # Choose one source for the entire interpolation. Never splice the
        # two receive-time baselines or extrapolate beyond a missing packet.
        fast = self.fast_joints
        ready = len(fast) >= 6 and fast[-1][0] - fast[0][0] >= 0.25 and time.monotonic() - fast[-1][1] < 0.10
        source = fast if ready else self.joint_samples
        history = tuple(self.poses), tuple(self.body_poses), tuple(source)
        return history, 'rt/lowstate' if ready else 'rt/lf/lowstate'

    def low(self, msg):
        with self.lock:
            if msg.tick == self.last_tick:
                return
            self.last_tick = msg.tick
            bms = msg.bms_state
            cells = tuple(getattr(bms, 'cell_vol', ()))
            self.bms_sample = dict(
                tick=msg.tick,
                soc_raw=bms.soc,
                cell_slots=len(cells),
                nonzero_cells=sum(value > 0 for value in cells),
                cycle=getattr(bms, 'cycle', None),
                current_raw=getattr(bms, 'current', None),
            )
            self.bms_status = 'ok'
            if not self.bms_sample['nonzero_cells']:
                self.bms_status = 'no_cell_voltage'
            elif not 0 <= bms.soc <= 100:
                self.bms_status = 'invalid_soc'
            self.battery = bms.soc / 100 if self.bms_status == 'ok' else None
            voltage = getattr(msg, 'power_v', None)
            self.power_v = voltage if voltage is not None and math.isfinite(voltage) else None
            self.temps = [m.temperature for m in msg.motor_state[:12]]
            self.motor_modes = [m.mode for m in msg.motor_state[:12]]
            self.effort = [float(m.tau_est) for m in msg.motor_state[:12] if math.isfinite(m.tau_est)]
            self.tilt = [math.degrees(a) for a in msg.imu_state.rpy[:2] if math.isfinite(a)]
            self.low_at = time.monotonic()
            positions = [getattr(m, 'q', math.nan) for m in msg.motor_state[:12]]
            if len(positions) == 12 and all(math.isfinite(q) for q in positions):
                self.joint_positions_rad = positions
                self.joint_history.append((self.low_at, positions))
                tick_s = float(msg.tick) / 1000
                if self.joint_samples and (
                    tick_s <= self.joint_samples[-1][0] or self.low_at - self.joint_samples[-1][1] > 1
                ):
                    self.joint_samples.clear()
                self.joint_samples.append((tick_s, self.low_at, positions))
                self.model_updated.set()

    def sport(self, msg):
        with self.lock:
            self.height = msg.body_height if math.isfinite(msg.body_height) else None
            self.sport_code = msg.error_code
            self.sport_mode = getattr(msg, 'mode', None)
            self.gait_type = getattr(msg, 'gait_type', None)
            forces = tuple(getattr(msg, 'foot_force', ()))
            self.foot_force = (
                list(map(float, forces)) if len(forces) == 4 and all(map(math.isfinite, forces)) else None
            )
            feet = tuple(getattr(msg, 'foot_position_body', ()))
            self.feet = feet if len(feet) == 12 and all(map(math.isfinite, feet)) else None
            velocity = tuple(getattr(msg, 'velocity', ()))
            self.sport_velocity = (
                list(map(float, velocity))
                if len(velocity) == 3 and all(map(math.isfinite, velocity))
                else None
            )
            yaw_rate = getattr(msg, 'yaw_speed', None)
            self.sport_yaw_rate = (
                float(yaw_rate) if yaw_rate is not None and math.isfinite(yaw_rate) else None
            )
            self.sport_at = time.monotonic()

    def odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        t, frame = stamp(msg), msg.header.frame_id
        pos = (p.x, p.y, p.z)
        norm = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z
        if not frame or t <= 0 or not all(map(math.isfinite, pos)) or not 0.95 <= norm <= 1.05:
            return
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        now = time.monotonic()
        with self.lock:
            if self.poses:
                prev, last, old_frame, old_pos, old_yaw = self.poses[-1]
                if t == prev and frame == old_frame:
                    return
                if (
                    frame != old_frame
                    or t < prev
                    or t - prev > 0.6
                    or now - last > 0.6
                    or math.dist(pos, old_pos) > 0.30
                    or abs(math.remainder(yaw - old_yaw, math.tau)) > 0.45
                ):
                    self.epoch += 1
                    self.poses.clear()
                    self.body_poses.clear()
                    self.cloud_periods.clear()
                    self.near_body_sample = None
                    self.scan = None
                    self.cloud_at = -math.inf
            self.poses.append((t, now, frame, pos, yaw))
            self.body_poses.append((t, (q.x, q.y, q.z, q.w), getattr(msg, 'child_frame_id', ''), frame))
            self.model_updated.set()

    def cloud(self, msg):
        t = stamp(msg)
        received = time.monotonic()
        try:
            counts = {}
            points = xyz(msg, stats=counts)
        except (TypeError, ValueError, OverflowError) as exc:
            with self.lock:
                self.lidar_stream['decode_failures'] += 1
                self.sensor_error = str(exc)
                self.cloud_at = -math.inf
            return
        decoded_at = time.monotonic()
        with self.lock:
            lock_began = time.monotonic()
            decode_s = decoded_at - received
            gap = received - self.cloud_received_at if math.isfinite(self.cloud_received_at) else 0.0
            sensor_gap = t - self.last_cloud_stamp if self.last_cloud_stamp is not None else 0.0
            if 0.020 <= sensor_gap <= 0.080:
                self.cloud_periods.append(sensor_gap)
            stats = self.lidar_stream
            stats['received_frames'] += 1
            stats['max_receive_gap_s'] = max(stats['max_receive_gap_s'], gap)
            stats['max_sensor_stamp_gap_s'] = max(stats['max_sensor_stamp_gap_s'], sensor_gap)
            stats['max_decode_s'] = max(stats['max_decode_s'], decode_s)
            stats['max_lock_wait_s'] = max(stats['max_lock_wait_s'], time.monotonic() - decoded_at)
            if gap > 0.25 or sensor_gap > 0.25:
                self.lidar_recent_gaps.append(
                    dict(stamp_s=t, receive_gap_s=gap, sensor_stamp_gap_s=sensor_gap, decode_s=decode_s)
                )
            self.last_cloud_stamp = t
            self.cloud_received_at = received
            if self.pending_self.error:
                self.sensor_error = self.pending_self.error
                self.cloud_at = -math.inf
                return
            if not self.poses or (self.scan and self.scan['stamp_s'] >= t):
                return
            self.cloud_offset_s = t - self.poses[-1][0]
            when, pose_received_at, frame, pos, yaw = min(self.poses, key=lambda a: abs(a[0] - t))
            self.cloud_pair_offset_s = when - t
            if (
                frame != msg.header.frame_id
                or abs(when - t) > 0.08
                or abs(self.poses[-1][0] - t) > LIDAR_FRESH_S
            ):
                self.unpaired_lidar_frames += 1
                return
            epoch = self.epoch
            joints = tuple(self.joint_history)
            attitude = next((item for item in reversed(self.body_poses) if item[0] == when), None)
            history, joint_topic = self._model_history()
            periods = tuple(self.cloud_periods)
            feet, sport_at = self.feet, self.sport_at
            stats['max_lock_hold_s'] = max(stats['max_lock_hold_s'], time.monotonic() - lock_began)

        # Filtering and floor fitting may be delayed by CPU load. Odometry,
        # low-state and control status must remain free to update meanwhile.
        points = local_returns(points, pos)
        points = local_returns(points.astype(float).round(4), pos)
        counts.update(in_radius=len(points), radius_m=LIDAR_RADIUS_M)
        near_points = points
        self_filter = dict(status='waiting for synchronized body and joints', removed_points=0)
        model = None
        verified_body = attitude and attitude[2:] == ('base_link', frame)
        relative = points - pos
        potential_mask = (
            (np.linalg.norm(relative, axis=1) <= 0.73) & (relative[:, 2] >= -0.20) & (relative[:, 2] <= 0.30)
        )
        potential_self = potential_mask.any()
        # A late joint window must not turn an ordinary obstacle beside
        # the robot into an underbody inspection. Keep the original scan
        # unfiltered if no point could overlap the support envelope.
        period = float(np.quantile(periods, 0.9)) if len(periods) >= 4 else None
        wait_for_model = potential_self and requires_body_window(
            relative[potential_mask], yaw, when - t, period
        )
        wait_began = time.monotonic()
        if verified_body:
            model = swept_model(t, period, *history)
            # Wait only on the independent perception callback. Odometry,
            # LowState, the motion loop and its watchdog retain their threads.
            while model is None and wait_for_model and time.monotonic() - wait_began < 0.20:
                self.model_updated.clear()
                self.model_updated.wait(0.010)
                with self.lock:
                    if self.epoch != epoch:
                        return
                    history, joint_topic = self._model_history()
                model = swept_model(t, period, *history)
        if model is not None:
            model_ready_at = time.monotonic()
            points, excluded = filter_swept_returns(points, model)
            self_filter = dict(
                status='active',
                model='time-swept go2 collision solids; 5 mm surface tolerance',
                removed_points=len(excluded),
                removed_samples=excluded[:10].tolist(),
                joint_positions_rad=model[len(model) // 2][3].tolist(),
                time_window_s=period,
                model_samples=len(model),
                pose_pair_offset_s=when - t,
                wait_s=model_ready_at - wait_began,
                processing_s=time.monotonic() - model_ready_at,
            )
            if potential_self:
                self_filter['classification_poses'] = [
                    dict(stamp_s=stamp, position=p.tolist(), quaternion=q.tolist(), joints=j.tolist())
                    for stamp, p, q, j in model
                ]
        elif attitude and attitude[2] != 'base_link':
            self_filter['status'] = 'body frame is not base_link; no removal'
        elif verified_body and not wait_for_model:
            self_filter.update(
                status='outside support envelope; no removal',
                pose_pair_offset_s=when - t,
                retained_near_points=int(potential_mask.sum()),
            )
        self_filter['joint_topic'] = joint_topic
        if len(history[2]) >= 2:
            self_filter['joint_interval_s'] = (history[2][-1][0] - history[2][0][0]) / (len(history[2]) - 1)
        self.pending_self.resolve(epoch, *history)
        pending = self.pending_self.snapshot()
        baseline = (
            period is not None
            and len(history[0]) >= 10
            and len(history[2]) >= 6
            and history[0][-1][0] - history[0][0][0] >= 0.25
            and history[2][-1][0] - history[2][0][0] >= 0.25
        )
        if (
            verified_body
            and potential_self
            and ((model is None and wait_for_model) or pending['pending_frames'] or pending['error'])
            and (baseline or model is not None)
        ):
            self.pending_self.add(epoch, t, period, near_points[potential_mask])
            pending = self.pending_self.snapshot()
        if pending['pending_frames'] or pending['error']:
            # An unclassified near-body frame is not free-space evidence and
            # must not seed a permanent world obstacle. Invalidate admission;
            # the existing lidar-only pause/recovery waits for valid inputs.
            with self.lock:
                if self.epoch != epoch:
                    return
                self.self_filter = dict(
                    self_filter,
                    status='inspection required' if pending['error'] else 'waiting for original self window',
                    wait_s=time.monotonic() - wait_began,
                    stamp_s=t,
                    position=list(pos),
                    time_window_s=period,
                    **pending,
                )
                self.lidar_point_counts = counts
                self.cloud_at = -math.inf
                if pending['error']:
                    self.sensor_error = pending['error']
                stats['max_callback_s'] = max(stats['max_callback_s'], time.monotonic() - received)
            return
        if verified_body and model is None and not baseline:
            # Before a source-clock baseline exists, no frame is admitted as
            # navigation evidence. Never queue a window whose pre-start poses
            # cannot exist; warm up while the robot remains motion-blocked.
            with self.lock:
                if self.epoch != epoch:
                    return
                self.self_filter = dict(self_filter, status='warming source clocks and body history')
                self.lidar_point_counts = counts
                self.cloud_at = -math.inf
            return
        self_filter['resolved_self_frames'] = pending['resolved_self_frames']
        counts['external_returns'] = len(points)
        insufficient = len(points) < 32
        warning = None if insufficient else flat_ground_error(points, pos)
        near_sample = None
        if not insufficient and not warning:
            relative = near_points - pos
            near = relative[
                (np.abs(relative[:, 0]) <= 0.42)
                & (np.abs(relative[:, 1]) <= 0.42)
                & (relative[:, 2] >= -0.20)
                & (relative[:, 2] <= 0.30)
            ]
            if len(near):
                c, s = math.cos(yaw), math.sin(yaw)
                body = near @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                body = body[(np.abs(body[:, 0]) <= 0.36) & (np.abs(body[:, 1]) <= 0.19)]
                if len(body):
                    joint = min(joints, key=lambda item: abs(item[0] - pose_received_at)) if joints else None
                    near_sample = dict(
                        stamp_s=t,
                        pose_offset_s=when - t,
                        position=pos,
                        heading=yaw,
                        returns=body[:10].round(5).tolist(),
                        count=len(body),
                        feet=feet,
                        sport_receive_offset_s=sport_at - received if feet else None,
                        joint_positions_rad=joint[1] if joint else None,
                        joint_receive_offset_s=joint[0] - pose_received_at if joint else None,
                        joint_pairing_basis='received odometry time; diagnostic only',
                        self_filter=self_filter,
                    )

        origin = registered_ray_origin(pos, attitude, frame, self.registered_lidar_origin_m)
        late_hits = self.pending_self.published_hits(epoch, t) if not insufficient and not warning else []
        with self.lock:
            lock_began = time.monotonic()
            # Never publish work computed for an earlier localization context,
            # or let an older concurrent callback replace a newer accepted scan.
            if self.epoch != epoch or not self.poses or self.poses[-1][2] != frame:
                return
            if self.scan and self.scan['stamp_s'] >= t:
                return
            if abs(self.poses[-1][0] - t) > LIDAR_FRESH_S:
                self.unpaired_lidar_frames += 1
                return
            self.lidar_point_counts = counts
            self.self_filter = self_filter
            stats['max_callback_s'] = max(stats['max_callback_s'], time.monotonic() - received)
            if insufficient or warning:
                self.sensor_error = warning or 'insufficient LiDAR returns within 3 m'
                self.rejected_lidar_frames += 1
                if insufficient:
                    self.cloud_at = -math.inf
                return
            if near_sample:
                self.near_body_sample = near_sample
            self.scan = dict(
                status='ready',
                stamp_s=t,
                context=dict(session=self.session, epoch=self.epoch, frame=frame),
                position=pos,
                heading=yaw,
                origin=origin,
                points=points,
                late_obstacles=late_hits,
                self_filter=self_filter,
                pose_quaternion=attitude[1] if attitude else None,
            )
            self.cloud_at = received
            self.sensor_error = None
            stats['max_callback_s'] = max(stats['max_callback_s'], time.monotonic() - received)
            stats['max_lock_hold_s'] = max(stats['max_lock_hold_s'], time.monotonic() - lock_began)

    def state(self):
        with self.lock:
            now = time.monotonic()
            t, at, frame, pos, yaw = self.poses[-1] if self.poses else (None, -math.inf, None, None, None)
            low_ok = now - self.low_at <= 0.6
            measured = None
            if self.poses and now - at <= 0.35:
                older = min(self.poses, key=lambda row: abs(row[0] - (t - 0.20)))
                dt = t - older[0]
                if 0.05 <= dt <= 0.35:
                    measured = [(pos[i] - older[3][i]) / dt for i in (0, 1)]
                    measured.append(math.remainder(yaw - older[4], math.tau) / dt)
            return dict(
                kind='dog',
                backend='go2',
                mode=self.mode,
                position=pos,
                heading=yaw,
                localisation_ok=now - at <= 0.35,
                odom_receive_age_s=now - at if math.isfinite(at) else None,
                odom_stamp_s=t,
                odom_frame=frame,
                odom_epoch=self.epoch,
                localization_session=self.session,
                battery_fraction=self.battery if low_ok else None,
                bms_status=self.bms_status if low_ok else 'stale',
                bms_sample=dict(self.bms_sample) if low_ok and self.bms_sample else None,
                supply_voltage_v=self.power_v if low_ok else None,
                motor_temperatures_c=self.temps if low_ok else [],
                motor_modes=self.motor_modes if low_ok else [],
                joint_torques_nm=self.effort if low_ok else [],
                joint_positions_rad=self.joint_positions_rad if low_ok else None,
                roll_pitch_deg=self.tilt if low_ok else [],
                sport_code=self.sport_code if now - self.sport_at <= 0.6 else None,
                sport_mode=self.sport_mode if now - self.sport_at <= 0.6 else None,
                gait_type=self.gait_type if now - self.sport_at <= 0.6 else None,
                foot_force=self.foot_force if now - self.sport_at <= 0.6 else None,
                last_near_body_sample=self.near_body_sample,
                sport_velocity_m_s=self.sport_velocity if now - self.sport_at <= 0.6 else None,
                sport_yaw_rate_rad_s=self.sport_yaw_rate if now - self.sport_at <= 0.6 else None,
                body_height_m=self.height if now - self.sport_at <= 0.6 else None,
                avoidance_enabled=self.avoidance and now - self.avoid_at <= 2,
                avoidance_check=self.avoidance_check,
                avoidance_sequence=self.avoidance_sequence,
                avoidance_faults=self.avoidance_faults,
                avoidance_streak=self.avoidance_streak,
                task_mode_check=self.task_mode_check,
                last_mode_timeout=self.mode_timeout,
                avoidance_age_s=now - self.avoid_at if math.isfinite(self.avoid_at) else None,
                avoidance_api=self.api_version,
                lidar_ok=(
                    now - self.cloud_at <= LIDAR_FRESH_S
                    and now - self.cloud_received_at <= LIDAR_RECEIVE_TIMEOUT_S
                    and not self.sensor_error
                ),
                lidar_fresh_limit_s=LIDAR_FRESH_S,
                lidar_receive_limit_s=LIDAR_RECEIVE_TIMEOUT_S,
                lidar_age_s=now - self.cloud_at if math.isfinite(self.cloud_at) else None,
                lidar_receive_age_s=now - self.cloud_received_at
                if math.isfinite(self.cloud_received_at)
                else None,
                lidar_odom_offset_s=self.cloud_offset_s,
                lidar_paired_odom_offset_s=self.cloud_pair_offset_s,
                unpaired_lidar_frames=self.unpaired_lidar_frames,
                sensor_error=self.sensor_error,
                rejected_lidar_frames=self.rejected_lidar_frames,
                lidar_point_counts=dict(self.lidar_point_counts),
                lidar_self_filter=dict(self.self_filter),
                lidar_stream=dict(self.lidar_stream),
                lidar_recent_gaps=list(self.lidar_recent_gaps),
                measured_velocity_world=measured,
                measured_speed_m_s=math.hypot(*measured[:2]) if measured else None,
            )

    def frame(self, occupancy=False):
        with self.lock:
            state = self.state()
            scan = self.scan
            if not state['localisation_ok'] or not state['lidar_ok'] or not scan:
                return dict(status='stale', error=self.sensor_error or 'waiting for paired odom and cloud')
        points = scan['points']
        if not occupancy:
            return dict(scan, points=points.tolist())
        cells = np.unique(np.floor(points / 0.10), axis=0)
        return dict(
            format='occupancy3d-v1',
            status='ready',
            frame_id=state['odom_frame'],
            epoch=self.session + '-' + str(state['odom_epoch']),
            stamp_s=scan['stamp_s'],
            timestamp_source='sensor',
            voxel_m=0.10,
            position=scan['position'],
            heading=scan['heading'],
            occupied=local_returns(((cells.astype(float) + 0.5) * 0.10).round(3), scan['position']).tolist(),
        )


def _read_switch(interface, pipe):
    """Read-only DDS client. No motion, control handover or mode calls."""
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import ObstaclesAvoidClient

    try:
        ChannelFactoryInitialize(0, interface)
        client = ObstaclesAvoidClient()
        client.SetTimeout(0.45)
        client.Init()
        pipe.send(client.GetApiVersion())
        while True:
            sequence = pipe.recv()
            if sequence is None:
                return
            start = time.monotonic()
            code, enabled = client.SwitchGet()
            pipe.send((sequence, code, enabled, time.monotonic() - start))
    except (EOFError, BrokenPipeError):
        return
    finally:
        pipe.close()


class SwitchReader:
    """Keep the response callback independent of point cloud and planning work."""

    def __init__(self, interface, version):
        # Never fork a process that has already initialized CycloneDDS.
        ctx = multiprocessing.get_context('spawn')
        self.pipe, remote = ctx.Pipe()
        self.worker = ctx.Process(target=_read_switch, args=(interface, remote), daemon=True)
        self.worker.start()
        remote.close()
        self.sequence = 0
        self.pending = False
        self.rpc_s = None
        try:
            if not self.pipe.poll(8) or self.pipe.recv() != version:
                raise RuntimeError('Go2 switch reader startup or version check failed')
        except Exception:
            self.close()
            raise

    def query(self):
        self.rpc_s = None
        if self.pending:
            # There can be only one outstanding call. Never let a late
            # affirmative reply authorize another observation or motion.
            if not self.pipe.poll(0):
                raise TimeoutError('Go2 switch reader did not finish its prior call')
            seq, code, enabled, elapsed = self.pipe.recv()
            self.pending = False
            if seq != self.sequence:
                raise ValueError('Go2 late switch reply sequence mismatch')
            if code != 3104 and (code != 0 or enabled is not True):
                self.rpc_s = elapsed
                return code, enabled
        self.sequence += 1
        start = time.monotonic()
        self.pipe.send(self.sequence)
        self.pending = True
        if not self.pipe.poll(max(0.0, 0.45 - (time.monotonic() - start))):
            return 3104, False
        seq, code, enabled, self.rpc_s = self.pipe.recv()
        self.pending = False
        if seq != self.sequence:
            raise ValueError('Go2 switch reply sequence mismatch')
        if code == 0 and enabled is True and time.monotonic() - start > 0.45:
            return 3104, False
        return code, enabled

    def close(self):
        try:
            self.pipe.send(None)
        except (EOFError, OSError):
            pass
        self.pipe.close()
        self.worker.join(1)
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join(1)


class Unitree(Telemetry):
    def __init__(self, interface, *, registered_lidar_origin_m=None):
        super().__init__(registered_lidar_origin_m=registered_lidar_origin_m)
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import ObstaclesAvoidClient
        from unitree_sdk2py.go2.video.video_client import VideoClient
        from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_
        from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
        from unitree_sdk2py.idl.unitree_api.msg.dds_ import Request_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_

        ChannelFactoryInitialize(0, interface)
        self.subs = []
        for topic, cls, callback in (
            ('lowstate', LowState_, self.fast_joint_state),
            ('lf/lowstate', LowState_, self.low),
            ('lf/sportmodestate', SportModeState_, self.sport),
            ('utlidar/robot_odom', Odometry_, self.odometry),
            ('utlidar/cloud_deskewed', PointCloud2_, self.cloud),
            ('api/motion_switcher/request', Request_, self._switch_request),
        ):
            sub = ChannelSubscriber('rt/' + topic, cls)
            sub.Init(callback, 8 if topic == 'lowstate' else 1)
            self.subs.append(sub)
        self.avoid, self.motion, self.video = ObstaclesAvoidClient(), MotionSwitcherClient(), VideoClient()
        self.camera_lock = threading.Lock()
        self.rpc_lock = threading.Lock()
        for client in (self.avoid, self.motion, self.video):
            client.SetTimeout(1.5 if client is self.video else 0.45)
            client.Init()
        self.switch_reader = SwitchReader(interface, self.avoid.GetApiVersion())
        self.closed = threading.Event()
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()

    def _switch_request(self, msg):
        # Passive notification only. A select/release request invalidates
        # the task's admission even if it races the initial CheckMode reply.
        if msg.header.identity.api_id in (1002, 1003):
            with self.lock:
                self.switch_generation += 1
                self.mode = None

    def check_task_mode(self):
        with self.lock:
            self.mode = None
            generation = self.switch_generation
            self.mode_check_id += 1
        started = time.monotonic()
        code, mode = self.motion.CheckMode()
        with self.lock:
            self.task_mode_check = dict(
                check_id=self.mode_check_id, mode_code=code, mode_s=time.monotonic() - started
            )
            if code == 3104:
                self.mode_timeout = dict(self.task_mode_check, cores=os.cpu_count())
                if hasattr(os, 'getloadavg'):
                    try:
                        self.mode_timeout['load_1min'] = os.getloadavg()[0]
                    except OSError:
                        pass
                raise ValueError('Go2 启动前运动模式查询超时 (3104)')
            if generation != self.switch_generation or code != 0 or not mode or mode.get('name') != 'mcf':
                raise ValueError('Go2 启动前未确认 MCF 模式')
            self.mode = 'mcf'

    def _monitor(self):
        while not self.closed.is_set():
            try:
                with self.rpc_lock:
                    if not self.api_version:
                        err, version = self.avoid.GetServerApiVersion()
                        if err == 0:
                            self.api_version = version
                    switch_at = time.monotonic()
                    reader = getattr(self, 'switch_reader', None)
                    status, enabled = reader.query() if reader is not None else self.avoid.SwitchGet()
                    switch_s = time.monotonic() - switch_at
                expected = self.avoid.GetApiVersion()
                with self.lock:
                    self.avoidance_check = dict(
                        switch_s=switch_s,
                        switch_code=status,
                        switch_enabled=enabled is True,
                        version_match=self.api_version == expected,
                    )
                    if reader is not None:
                        self.avoidance_check.update(isolated=True, sdk_s=reader.rpc_s)
                    self.avoidance = status == 0 and enabled is True and self.api_version == expected
                    self.avoidance_sequence += 1
                    self.avoidance_streak = self.avoidance_streak + 1 if self.avoidance else 0
                    if not self.avoidance and (status != 3104 or self.api_version != expected):
                        self.avoidance_faults += 1
                    self.avoid_at = time.monotonic()
            except Exception as exc:
                with self.lock:
                    self.avoidance = False
                    self.avoidance_sequence += 1
                    self.avoidance_streak = 0
                    self.avoidance_faults += 1
                    self.avoidance_check = dict(error=type(exc).__name__)
            self.closed.wait(0.65)

    def camera(self):
        with self.camera_lock:
            for attempt in range(2):
                code, data = self.video.GetImageSample()
                jpeg = bytes(data) if not code and data else b''
                if jpeg.startswith(b'\xff\xd8') and jpeg.endswith(b'\xff\xd9'):
                    return jpeg
                if not attempt:
                    time.sleep(0.10)
            raise ValueError('invalid Go2 JPEG' if jpeg else 'Go2 camera unavailable')

    def route(self, enabled):
        with self.rpc_lock:
            if enabled:
                started = time.monotonic()
                status, active = self.avoid.SwitchGet()
                if status != 0 or active is not True:
                    raise HandoverError(
                        'switch check' if status else 'avoidance disabled', status, time.monotonic() - started
                    )
            started = time.monotonic()
            code = self.avoid.UseRemoteCommandFromApi(enabled)
            if code != 0:
                raise HandoverError('acquire' if enabled else 'release', code, time.monotonic() - started)

    def retry_release(self):
        """One bounded, release-only retry after an acknowledged zero write."""
        with self.rpc_lock:
            started = time.monotonic()
            try:
                self.avoid.SetTimeout(1.5)
                code = self.avoid.UseRemoteCommandFromApi(False)
                if code != 0:
                    raise HandoverError('release', code, time.monotonic() - started)
            finally:
                self.avoid.SetTimeout(0.45)

    def move(self, vx, vy, yaw):
        if self.avoid.Move(vx, vy, yaw) != 0:
            raise ValueError('Go2 avoidance Move failed')

    def close(self):
        self.closed.set()
        self.monitor.join(2)
        self.switch_reader.close()
        for sub in self.subs:
            sub.Close()
