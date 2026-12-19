"""Connect SDK-owned waypoint jobs to the installed Go2 velocity bridge."""

import json
import math
import struct
import time

from geometry_msgs.msg import PointStamped, Twist, TwistStamped
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from unitree_go.msg import LowState

from .approach_limit import ApproachLimit, sensor_guard

MAX_PLANAR_SPEED_MPS = 0.50
# Go2 URDF, base to the leading edge of the lower head: 0.285 + 0.008 + 0.047 m.
GO2_HEAD_FRONT_X_M = 0.34
MANUAL_FRONT_STOP_M = 0.20


class ManualFrontRange:
    def __init__(self):
        self.stamp = None
        self.received = -math.inf
        self.distance = None

    def update(self, msg, now):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if msg.header.frame_id.lstrip('/') != 'base_link' or stamp <= 0:
            return
        if stamp == self.stamp:
            return
        if self.stamp is not None and stamp < self.stamp and now - self.received < 0.30:
            return
        self.stamp, self.received = stamp, now
        distance = msg.point.x
        self.distance = distance if math.isfinite(distance) and distance > 0 else None

    def clearance(self, now):
        if now - self.received < 0.30 and self.distance is not None:
            return max(0.0, self.distance - GO2_HEAD_FRONT_X_M)
        return None

    def reason(self, now):
        clearance = self.clearance(now)
        if clearance is not None and clearance < MANUAL_FRONT_STOP_M:
            return '手动前进已停止：机头前方净距小于 0.20 米'
        return ''


class WaypointDrive:
    def __init__(self, node, routes, namespace, cfg):
        self.node, self.routes = node, routes
        self.namespace = namespace.rstrip('/')
        self.input = self.namespace + '/cmd_vel'
        self.target_pub = node.create_publisher(PointStamped, self.namespace + '/approach_target', 1)
        self.bridge_ns = cfg['bridge_namespace'].rstrip('/')
        self.output = self.bridge_ns + '/manual_cmd_vel'
        self.sport_topic = cfg['sport_topic']
        self.pub = node.create_publisher(Twist, self.output, 1)
        self.rc_at = self.nav_at = -math.inf
        self.rc_busy = True
        self.rc_tick = None
        self.job_id = None
        self.motion_origin = None
        self.lease_epoch = ''
        self.lease_until = 0.0
        self.lease_note = '等待速度桥确认 Sport 租约'
        self.lease_renewals = 0
        self.lease_topic = self.bridge_ns + '/sport_lease_status'
        node.create_subscription(String, self.lease_topic, self.lease_status, 1)
        self.floor_stamp = self.last_stamp = 0.0
        self.moving = False
        self.manual_until = 0.0
        self.manual_forward = False
        self.manual_stop_reason = ''
        self.front_range = ManualFrontRange()
        node.create_subscription(
            PointStamped,
            cfg.get('front_range_topic', '/utlidar/range_info'),
            self.front_scan,
            qos_profile_sensor_data,
        )
        self.manual_gesture = self.manual_seq = -1
        self.wiring = '等待底盘速度桥'
        self.nav_wiring = '等待航点速度源'
        self.next_graph = 0.0
        node.create_subscription(TwistStamped, self.input, self.command, 1)
        node.create_subscription(LowState, cfg['low_state_topic'], self.remote, qos_profile_sensor_data)
        node.create_timer(0.05, self.check)

    def graph_reason(self):
        n = self.node
        src = n.get_publishers_info_by_topic(self.input)
        writers = n.get_publishers_info_by_topic(self.output)
        targets = n.get_subscriptions_info_by_topic(self.output)
        self.nav_wiring = (
            ''
            if (
                len(src) == 1
                and (src[0].node_namespace, src[0].node_name) == (self.namespace, 'waypoint_sequence')
            )
            else '等待唯一航点速度源'
        )
        if len(writers) != 1 or (writers[0].node_namespace, writers[0].node_name) != (
            n.get_namespace(),
            n.get_name(),
        ):
            return '速度桥输入存在其他发布者'
        if len(targets) != 1 or (targets[0].node_namespace, targets[0].node_name) != (
            self.bridge_ns,
            'velocity_bridge',
        ):
            return '专用速度桥未就绪'
        status_writers = n.get_publishers_info_by_topic(self.lease_topic)
        if len(status_writers) != 1 or (status_writers[0].node_namespace, status_writers[0].node_name) != (
            self.bridge_ns,
            'velocity_bridge',
        ):
            return '等待专用速度桥的租约状态'
        if not self.pub.get_subscription_count() or not n.count_subscribers(self.sport_topic):
            return '等待底盘接口'
        sport = n.get_publishers_info_by_topic(self.sport_topic)
        if not any((p.node_namespace, p.node_name) == (self.bridge_ns, 'velocity_bridge') for p in sport):
            return '速度桥未连接 Sport'
        return ''

    def lease_status(self, msg):
        now = time.monotonic()
        try:
            data = json.loads(msg.data)
            stamp, expires = float(data['stamp']), float(data['expires'])
            if not math.isfinite(stamp) or not math.isfinite(expires) or not 0 <= now - stamp < 0.45:
                return
            held = data['held'] is True and bool(data['epoch']) and data['renewals'] >= 1
            until = min(expires, stamp + 0.45) if held else 0.0
        except (TypeError, KeyError, ValueError):
            return
        with self.routes.changed:
            if self.manual_until and (now >= until or self.lease_epoch != data.get('epoch')):
                self.stop()
            self.lease_epoch = data['epoch'] if held else ''
            self.lease_until, self.lease_renewals = until, data['renewals']
            self.lease_note = data['reason'] or 'Sport 租约确认已过期'
            job = self.live_job()
            if job and (now >= until or self.lease_epoch != job.drive_epoch):
                self.interrupt(job, self.lease_note if now >= until else 'Sport 租约已更换')

    def manual_reason(self):
        now = time.monotonic()
        if self.wiring:
            return self.wiring
        if now >= self.lease_until:
            return self.lease_note
        if now - self.rc_at > 0.35 or self.rc_busy:
            return '遥控输入过期或未回中'
        return ''

    def reason(self):
        reason = self.manual_reason() or self.nav_wiring
        if reason:
            return reason
        now = time.monotonic()
        odom = self.routes.backend.odom
        if not odom or now - odom[0] > 0.35:
            return '里程计过期'
        if now - self.nav_at > 0.30:
            return '航点速度流过期'
        return ''

    def state(self):
        with self.routes.changed:
            reason = self.reason()
            now = time.monotonic()
            clearance = self.front_range.clearance(now)
            return {
                'ready': not reason,
                'reason': reason,
                'forwarding': self.moving,
                'front_guard': {
                    'range_m': self.front_range.distance if clearance is not None else None,
                    'clearance_m': clearance,
                    'blocked': bool(self.front_range.reason(now)),
                },
                'manual_stop_reason': self.manual_stop_reason,
                'manual_active': bool(self.manual_until),
                'manual_ready': not self.manual_reason(),
                'lease_confirmed': time.monotonic() < self.lease_until,
                'renewals': self.lease_renewals,
                'max_speed_mps': MAX_PLANAR_SPEED_MPS,
            }

    def live_job(self):
        job = self.routes.active
        return job if job and job.params['execution'] == 'live' else None

    def track_target(self, job):
        """Send short-lived bearing hints to the planner, never chassis commands."""
        from .observation_turn import check_sweep, pose

        routes = self.routes
        epoch = job.params['approach_epoch']
        goal = job.params['points'][0]
        # Include scan processing in the 120 ms interval. Never queue missed ticks.
        next_sample = time.monotonic() + 0.12
        while not job.cancel.wait(max(0.04, next_sample - time.monotonic())):
            next_sample = time.monotonic() + 0.12
            with routes.changed:
                if routes.active is not job or job.drive_epoch != self.lease_epoch:
                    return
                if job.phase != 'tracking' or job.current_waypoint != 0 or not self.moving:
                    continue
            try:
                odom = routes.backend.odometry()
                p, _ = pose(odom)
                distance = math.dist(p[:2], goal[:2])
                if not 0.15 < distance < 1.25:
                    continue
                # Dense scans are read outside the command and cancellation lock.
                scan = routes.lidar.read_turn()
                # Validate the current body sweep after the dense conversion.
                odom = routes.backend.odometry()
                p, _ = pose(odom)
                distance = math.dist(p[:2], goal[:2])
                if not 0.15 < distance < 1.25:
                    continue
                check_sweep(scan, p)
                check_sweep(scan, goal)
                if (
                    'static:' + scan['epoch'] != epoch
                    or abs(scan['stamp_s'] - odom['stamp_s']) > 0.25
                    or sensor_guard(routes.approach_source(epoch), epoch)
                ):
                    continue
                msg = PointStamped()
                msg.header.frame_id = 'odom'
                sec, ns = divmod(round(odom['stamp_s'] * 1e9), 10**9)
                msg.header.stamp.sec, msg.header.stamp.nanosec = sec, ns
                msg.point.x, msg.point.y = map(float, job.params['approach_target'])
                # The private topic carries remaining path endpoint distance in z.
                msg.point.z = distance
                with routes.changed:
                    if (
                        self.live_job() is job
                        and not job.cancel.is_set()
                        and job.phase == 'tracking'
                        and self.moving
                        and not self.reason()
                        and job.drive_epoch == self.lease_epoch
                    ):
                        self.target_pub.publish(msg)
                        job.heading_hints += 1
            except (RuntimeError, ConnectionError, ValueError, KeyError, TypeError):
                continue  # A missing hint always falls back to normal tracking.

    def front_scan(self, msg):
        with self.routes.changed:
            now = time.monotonic()
            self.front_range.update(msg, now)
            self.check_manual_front(now)

    def check_manual_front(self, now):
        if self.manual_forward:
            reason = self.front_range.reason(now)
            if reason:
                self.manual_stop_reason = reason
                self.stop()

    def stop(self):
        self.manual_forward = False
        self.manual_until = 0.0
        if self.moving:
            self.pub.publish(Twist())
            self.moving = False

    def turn(self, rate):
        cmd = Twist()
        cmd.angular.z = rate
        self.pub.publish(cmd)
        self.moving = True

    def manual(self, body, *, release=False):
        seq = body.get('seq')
        if type(seq) is not int or not 0 <= seq < 2**53:
            raise ValueError('速度控制序号无效')
        with self.routes.changed:
            if seq <= self.manual_seq:
                return
            if release:
                self.manual_seq = seq
                self.manual_gesture = max(self.manual_gesture, seq)
                if self.manual_until:
                    self.stop()
                return
            gesture = body.get('gesture')
            rates = [body.get(k) for k in ('vx', 'vy', 'yaw_rate')]
            if (
                type(gesture) is not int
                or not 0 <= gesture <= seq
                or body.get('frame') != 'body'
                or body.get('vz') != 0
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in rates)
            ):
                raise ValueError('Go2 需要有效的机身平面速度')
            self.manual_seq = seq
            now = time.monotonic()
            if self.manual_until and now >= self.manual_until:
                self.stop()
            if gesture < self.manual_gesture or (not self.manual_until and gesture <= self.manual_gesture):
                raise RuntimeError(self.manual_stop_reason or '本次按键已停止，请松开后重新按键')
            self.manual_gesture = gesture
            if self.routes.active:
                raise RuntimeError('请先结束当前航点任务')
            reason = self.manual_reason()
            if reason:
                self.stop()
                raise RuntimeError(reason)
            vx, vy, yaw = rates
            self.manual_stop_reason = self.front_range.reason(now) if vx > 0.0 else ''
            if self.manual_stop_reason:
                self.stop()
                raise RuntimeError(self.manual_stop_reason)
            self.manual_forward = vx > 0.0
            cmd = Twist()
            scale = max(1.0, math.hypot(vx, vy) / MAX_PLANAR_SPEED_MPS, abs(vy) / 0.30)
            cmd.linear.x, cmd.linear.y = vx / scale, vy / scale
            cmd.angular.z = max(-0.55, min(0.55, yaw))
            self.manual_until = now + 0.4
            self.pub.publish(cmd)
            self.moving = True

    def interrupt(self, job, reason):
        self.stop()
        job.drive_stop_reason = reason
        job.cancel.set()

    def remote(self, msg):
        # Unitree BtnDataStruct: 2-byte header, button mask, lx/rx/ry/L2/ly.
        if self.rc_tick == msg.tick:
            return
        self.rc_tick = msg.tick
        data = bytes(msg.wireless_remote)
        keys, *axes = struct.unpack_from('<H5f', data, 2)
        with self.routes.changed:
            self.rc_at = time.monotonic()
            self.rc_busy = (
                data[:2] != b'\x55\x51'
                or keys != 0
                or any(not math.isfinite(v) or abs(v) > 0.12 for v in axes)
            )
            job = self.live_job()
            if self.rc_busy and self.manual_until:
                self.stop()
            if job and self.rc_busy:
                self.interrupt(job, '遥控器接管')

    def check(self):
        now = time.monotonic()
        with self.routes.changed:
            if now >= self.next_graph:
                self.wiring = self.graph_reason()
                self.next_graph = now + 0.25
            job = self.live_job()
            if self.manual_until:
                self.check_manual_front(now)
                if now >= self.manual_until or self.manual_reason():
                    self.stop()
                return
            if not job or job.cancel.is_set():
                self.stop()
            elif self.reason():
                self.interrupt(job, self.reason())
            elif 'approach_epoch' in job.params:
                epoch = job.params['approach_epoch']
                issue = sensor_guard(self.routes.approach_source(epoch), epoch)
                if issue:
                    self.interrupt(job, issue)

    def command(self, msg):
        now = time.monotonic()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        t = msg.twist
        with self.routes.changed:
            job = self.live_job()
            # A stream resuming after a gap cannot resume a previous movement.
            gap = now - self.nav_at
            self.nav_at = now
            if job and job.phase == 'aligning' and not job.cancel.is_set():
                return  # Only the turn controller owns the output until it stops.
            if self.manual_until:
                return
            if not job or job.cancel.is_set() or job.phase != 'tracking' or job.current_waypoint is None:
                self.stop()
                return
            reason = self.reason()
            if gap > 0.30 or reason:
                self.interrupt(job, reason or '航点速度流中断')
                return
            odom_stamp = self.routes.backend.odom[1]['stamp_s']
            if job.id != self.job_id:
                self.stop()
                self.job_id, self.floor_stamp, self.last_stamp = job.id, odom_stamp, 0.0
                self.motion_origin = None
                self.approach_limit = ApproachLimit(now) if 'approach_epoch' in job.params else None
            if not any((t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z)):
                if self.approach_limit:
                    self.approach_limit.scale(now, 0.0, 0.0)
                self.stop()
                return
            if stamp <= self.floor_stamp:
                self.stop()
                if odom_stamp - stamp > 0.3:
                    self.interrupt(job, '规划速度时间戳过期')
                return
            if (
                msg.header.frame_id not in ('vehicle', 'base_link')
                or not -0.1 <= odom_stamp - stamp <= 0.3
                or not all(math.isfinite(v) for v in (t.linear.x, t.linear.y, t.angular.z))
                or any((t.linear.z, t.angular.x, t.angular.y))
            ):
                self.interrupt(job, '规划速度的坐标系、时间戳或分量无效')
                return
            if stamp <= self.last_stamp:
                return
            self.last_stamp = stamp
            scale = max(
                1.0, math.hypot(t.linear.x, t.linear.y) / MAX_PLANAR_SPEED_MPS, abs(t.linear.y) / 0.20
            )
            cmd = Twist()
            cmd.linear.x, cmd.linear.y = t.linear.x / scale, t.linear.y / scale
            cmd.angular.z = max(-0.55, min(0.55, t.angular.z))
            pose = self.routes.backend.odom[1]
            position = pose['position']
            if self.approach_limit:
                remaining = math.dist(position[:2], job.params['points'][0][:2])
                factor = self.approach_limit.scale(now, math.hypot(cmd.linear.x, cmd.linear.y), remaining)
                if job.params['approach_epoch'].startswith('static:'):
                    factor = min(factor, 0.30 / max(1e-6, math.hypot(cmd.linear.x, cmd.linear.y)))
                cmd.linear.x *= factor
                cmd.linear.y *= factor
            x, y, z, w = pose['orientation_xyzw']
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            if self.motion_origin is None:
                self.motion_origin = (position[0], position[1], yaw)
            else:
                ox, oy, a = self.motion_origin
                turn = abs(math.atan2(math.sin(yaw - a), math.cos(yaw - a)))
                if math.hypot(position[0] - ox, position[1] - oy) >= 0.05 or turn >= math.radians(6):
                    job.odom_motion = True
            self.pub.publish(cmd)
            self.moving = True
