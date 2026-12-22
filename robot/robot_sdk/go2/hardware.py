"""Read Unitree DDS directly. Do not load rclpy's second CycloneDDS runtime here."""

import math
import threading
import time
import uuid
from collections import deque

import numpy as np

from .navigation import flat_ground_error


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
    def __init__(self):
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
        self.last_tick = None
        self.low_at = self.sport_at = self.avoid_at = self.cloud_at = -math.inf
        self.avoidance = False
        self.api_version = None
        self.sensor_error = None
        self.rejected_lidar_frames = 0
        self.lidar_point_counts = {}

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

    def sport(self, msg):
        with self.lock:
            self.height = msg.body_height if math.isfinite(msg.body_height) else None
            self.sport_code = msg.error_code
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
                    self.scan = None
                    self.cloud_at = -math.inf
            self.poses.append((t, now, frame, pos, yaw))

    def cloud(self, msg):
        t = stamp(msg)
        try:
            counts = {}
            points = xyz(msg, stats=counts)
        except (TypeError, ValueError, OverflowError) as exc:
            with self.lock:
                self.sensor_error = str(exc)
                self.cloud_at = -math.inf
            return
        with self.lock:
            if not self.poses or (self.scan and self.scan['stamp_s'] >= t):
                return
            when, _, frame, pos, yaw = min(self.poses, key=lambda a: abs(a[0] - t))
            if frame != msg.header.frame_id or abs(when - t) > 0.08 or abs(self.poses[-1][0] - t) > 0.6:
                return
            warning = flat_ground_error(points, pos)
            if warning:
                self.sensor_error = warning
                self.rejected_lidar_frames += 1
                return
            self.scan = dict(
                status='ready',
                stamp_s=t,
                context=dict(session=self.session, epoch=self.epoch, frame=frame),
                position=pos,
                heading=yaw,
                origin=pos,
                points=points,
            )
            self.cloud_at = time.monotonic()
            self.sensor_error = None
            self.lidar_point_counts = counts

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
                roll_pitch_deg=self.tilt if low_ok else [],
                sport_code=self.sport_code if now - self.sport_at <= 0.6 else None,
                sport_velocity_m_s=self.sport_velocity if now - self.sport_at <= 0.6 else None,
                sport_yaw_rate_rad_s=self.sport_yaw_rate if now - self.sport_at <= 0.6 else None,
                body_height_m=self.height if now - self.sport_at <= 0.6 else None,
                avoidance_enabled=self.avoidance and now - self.avoid_at <= 2,
                avoidance_api=self.api_version,
                lidar_ok=now - self.cloud_at <= 0.6,
                sensor_error=self.sensor_error,
                rejected_lidar_frames=self.rejected_lidar_frames,
                lidar_point_counts=dict(self.lidar_point_counts),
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
            return dict(scan, points=points.astype(float).round(4).tolist())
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
            occupied=((cells.astype(float) + 0.5) * 0.10).round(3).tolist(),
        )


class Unitree(Telemetry):
    def __init__(self, interface):
        super().__init__()
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import ObstaclesAvoidClient
        from unitree_sdk2py.go2.video.video_client import VideoClient
        from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_
        from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_

        ChannelFactoryInitialize(0, interface)
        self.subs = []
        for topic, cls, callback in (
            ('lf/lowstate', LowState_, self.low),
            ('lf/sportmodestate', SportModeState_, self.sport),
            ('utlidar/robot_odom', Odometry_, self.odometry),
            ('utlidar/cloud_deskewed', PointCloud2_, self.cloud),
        ):
            sub = ChannelSubscriber('rt/' + topic, cls)
            sub.Init(callback, 1)
            self.subs.append(sub)
        self.avoid, self.motion, self.video = ObstaclesAvoidClient(), MotionSwitcherClient(), VideoClient()
        self.camera_lock = threading.Lock()
        self.rpc_lock = threading.Lock()
        for client in (self.avoid, self.motion, self.video):
            client.SetTimeout(1.5 if client is self.video else 0.45)
            client.Init()
        self.closed = threading.Event()
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()

    def _monitor(self):
        while not self.closed.is_set():
            try:
                code, mode = self.motion.CheckMode()
                with self.rpc_lock:
                    if not self.api_version:
                        err, version = self.avoid.GetServerApiVersion()
                        if err == 0:
                            self.api_version = version
                    status, enabled = self.avoid.SwitchGet()
                with self.lock:
                    self.mode = mode.get('name') if code == 0 and mode else None
                    self.avoidance = (
                        status == 0 and enabled is True and self.api_version == self.avoid.GetApiVersion()
                    )
                    self.avoid_at = time.monotonic()
            except Exception:
                self.avoidance = False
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
            if enabled and self.avoid.SwitchGet() != (0, True):
                raise ValueError('Go2 avoidance is not enabled')
            if self.avoid.UseRemoteCommandFromApi(enabled) != 0:
                raise ValueError('Go2 control handover failed')

    def move(self, vx, vy, yaw):
        if self.avoid.Move(vx, vy, yaw) != 0:
            raise ValueError('Go2 avoidance Move failed')

    def close(self):
        self.closed.set()
        self.monitor.join(2)
        for sub in self.subs:
            sub.Close()
