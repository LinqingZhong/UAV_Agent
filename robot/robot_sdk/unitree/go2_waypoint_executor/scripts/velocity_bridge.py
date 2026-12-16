#!/usr/bin/env python3
"""Translate manual body-frame Twist commands into Unitree Go2 Sport requests."""

import json
import math
import signal
import time

import rclpy
from geometry_msgs.msg import PointStamped, Twist
from native_avoidance import NativeAvoidance
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from unitree_api.msg import Request

MOVE = 1008
STOP_MOVE = 1003
MAX_XY_MPS = 0.50
MAX_LATERAL_MPS = 0.20
MAX_YAW_RAD_S = 0.55
COMMAND_TIMEOUT_S = 0.30
RANGE_TIMEOUT_S = 0.30
NO_RETURN_GRACE_S = 0.20


class ObstacleGuard:
    """Check the observed Go2 LiDAR sectors required by a body velocity."""

    def __init__(self, stop_distance, namespace, forward_only=False):
        self.stop_distance = stop_distance
        self.forward_only = forward_only
        self.frames = {'base_link', (namespace.rstrip('/') + '/base_link').lstrip('/')}
        self.ranges = None
        self.last_finite = [None] * 3
        self.source_stamp = None
        self.received_at = None
        self.latched = False

    def update(self, msg, now):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if msg.header.frame_id.lstrip('/') not in self.frames or stamp <= 0:
            self.ranges = self.source_stamp = self.received_at = None
            self.last_finite = [None] * 3
            return
        if stamp == self.source_stamp:
            return  # Replays of a frozen scan must not refresh the watchdog.
        # The LiDAR clock can differ from the onboard clock. After a gap or
        # a clock reset, require two advancing scans before permitting motion.
        continuous = (
            self.received_at is not None
            and now - self.received_at < RANGE_TIMEOUT_S
            and stamp > self.source_stamp
        )
        self.source_stamp, self.received_at = stamp, now
        self.ranges = (msg.point.x, msg.point.y, msg.point.z) if continuous else None
        if not continuous:
            self.last_finite = [None] * 3
            return
        for index, distance in enumerate(self.ranges):
            if math.isfinite(distance) and distance > 0.0:
                self.last_finite[index] = (distance, now)
            elif distance != math.inf:
                self.last_finite[index] = None

    def blockage(self, velocity, now):
        vx, vy, yaw = velocity
        if self.forward_only:
            if vx <= 0.0:
                return None
            vy = yaw = 0.0
        if vx < 0.0:
            return 'no rear range for reverse motion'
        if self.ranges is None or now - self.received_at >= RANGE_TIMEOUT_S:
            return 'waiting for fresh utlidar/range_info'
        required = (vx > 0.0 or yaw != 0.0, vy > 0.0 or yaw != 0.0, vy < 0.0 or yaw != 0.0)
        for index, name in enumerate(('front', 'left', 'right')):
            if not required[index]:
                continue
            distance = self.ranges[index]
            if distance == math.inf:
                last = self.last_finite[index]
                if last is None or now - last[1] >= NO_RETURN_GRACE_S:
                    return f'{name} has no recent finite range'
                # A missed return never increases the available clearance.
                distance = last[0] - MAX_XY_MPS * (now - last[1])
            if not math.isfinite(distance) or distance <= 0.0:
                return f'{name} range invalid'
            if distance < self.stop_distance or (not self.forward_only and distance == self.stop_distance):
                return f'{name} range {distance:.2f} m'
        return None


class VelocityBridge(Node):
    def __init__(self):
        super().__init__('velocity_bridge')

        def startup_param(name, default):
            return self.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value

        live = startup_param('enable_sport', False)
        guarded = startup_param('stop_on_obstacle', False)
        forward_only = startup_param('forward_stop_only', False)
        native = startup_param('use_native_avoidance', False)
        if not all(type(flag) is bool for flag in (live, guarded, native, forward_only)):
            raise ValueError('Velocity bridge mode parameters must be booleans')
        if forward_only and not guarded:
            raise ValueError('forward_stop_only requires stop_on_obstacle')
        self.max_lateral = startup_param('max_lateral_mps', MAX_LATERAL_MPS)
        if type(self.max_lateral) not in (int, float) or not 0 < self.max_lateral <= MAX_XY_MPS:
            raise ValueError('max_lateral_mps must be positive and within the planar speed limit')
        if native and guarded:
            raise ValueError('Select either use_native_avoidance or stop_on_obstacle')
        distance = startup_param('obstacle_stop_distance_m', 0.65)
        if type(distance) not in (int, float) or not math.isfinite(distance) or distance <= 0.0:
            raise ValueError('obstacle_stop_distance_m must be finite and positive')
        self.guard = None
        self.active_velocity = None
        if guarded:
            self.guard = ObstacleGuard(distance, self.get_namespace(), forward_only)
            ranges = self.create_subscription(
                PointStamped,
                'utlidar/range_info',
                self.on_range,
                QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT),
            )
            self.get_logger().info(f'Obstacle stop at {distance:.2f} m using {ranges.topic_name}')
        self.native = NativeAvoidance(self, live) if native else None
        if self.native is None:
            topic = 'api/sport/request' if live else 'sport_request_preview'
            self.sport = self.create_publisher(Request, topic, 1)
            self.get_logger().info(f'{"Sport" if live else "Preview"} output: {self.sport.topic_name}')
        use_lease = startup_param('require_sport_lease', False)
        if type(use_lease) is not bool or (use_lease and (not live or native)):
            raise ValueError('require_sport_lease requires the direct live Sport backend')
        self.lease = None
        if use_lease:
            from sport_lease import SportLease

            self.lease = SportLease(self, self.stop_if_active)
        self.commands = None
        self.expires_at = None

    def start(self, spin):
        if self.native:
            self.native.open(spin)
        # Only accept fresh input after ownership and avoidance are confirmed.
        self.commands = self.create_subscription(Twist, 'manual_cmd_vel', self.command, 1)
        self.get_logger().info(f'Ready for velocity commands on {self.commands.topic_name}')

    def close(self, spin):
        if self.native and self.native.live:
            if self.commands is not None:
                self.destroy_subscription(self.commands)
            self.native.close(spin)
        elif self.active_velocity is not None:
            self.stop()
            # Foxy lacks wait_for_all_acked. Let the final stop leave the DDS
            # writer before destroying it, without processing more commands.
            time.sleep(0.10)

    def stop_if_active(self):
        if self.active_velocity is not None:
            self.stop()

    def send_request(self, api_id, parameters):
        msg = Request()
        msg.header.identity.id = time.time_ns()
        msg.header.identity.api_id = api_id
        if self.lease is not None:
            if not self.lease.valid():
                return
            msg.header.lease.id = self.lease.lease_id
        msg.header.policy.noreply = api_id == MOVE
        msg.parameter = json.dumps(parameters, allow_nan=False)
        self.sport.publish(msg)

    def stop(self):
        if self.native:
            self.native.move(0.0, 0.0, 0.0)
        else:
            self.send_request(STOP_MOVE, {})
        self.expires_at = None
        self.active_velocity = None

    def on_range(self, msg):
        self.guard.update(msg, time.monotonic())
        if self.active_velocity is not None:
            self.blocked(self.active_velocity)

    def blocked(self, velocity):
        if self.guard is None:
            return False
        if self.guard.latched:
            return True
        reason = self.guard.blockage(velocity, time.monotonic())
        if reason:
            self.stop()
            self.guard.latched = True
            self.get_logger().warn(f'Obstacle stop: {reason}. Send zero before a new direction.')
            return True
        return False

    def command(self, msg):
        if self.lease is not None and not self.lease.valid():
            return
        vx, vy, yaw = msg.linear.x, msg.linear.y, msg.angular.z
        if not all(math.isfinite(v) for v in (vx, vy, yaw)) or (
            msg.linear.z,
            msg.angular.x,
            msg.angular.y,
        ) != (0.0, 0.0, 0.0):
            self.stop()
            return
        if vx == vy == yaw == 0.0:
            self.stop()
            if self.guard is not None:
                self.guard.latched = False
            return
        if self.blocked((vx, vy, yaw)):
            return

        # Preserve translation direction when either planar limit is exceeded.
        scale = max(1.0, math.hypot(vx, vy) / MAX_XY_MPS, abs(vy) / self.max_lateral)
        vx, vy = vx / scale, vy / scale
        yaw = max(-MAX_YAW_RAD_S, min(yaw, MAX_YAW_RAD_S))
        if self.native:
            self.native.monitor()
            self.native.move(vx, vy, yaw)
        else:
            self.send_request(MOVE, {'x': vx, 'y': vy, 'z': yaw})
        self.expires_at = time.monotonic() + COMMAND_TIMEOUT_S
        self.active_velocity = (vx, vy, yaw)

    def check_timeout(self):
        if self.lease is not None:
            self.lease.tick()
        if self.native:
            self.native.monitor()
        if self.active_velocity is None or self.blocked(self.active_velocity):
            return
        if time.monotonic() >= self.expires_at:
            self.stop()


def main():
    rclpy.init()
    node = VelocityBridge()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    closing = False

    def request_exit(signum, frame):
        nonlocal closing
        closing = True

    signal.signal(signal.SIGINT, request_exit)
    signal.signal(signal.SIGTERM, request_exit)

    def spin():
        executor.spin_once(timeout_sec=0.02)

    def spin_startup():
        if closing:
            raise InterruptedError('Startup interrupted')
        spin()

    success = True
    try:
        node.start(spin_startup)
        while rclpy.ok() and not closing:
            spin()
            node.check_timeout()
    except InterruptedError:
        pass
    except RuntimeError as exc:
        node.get_logger().error(str(exc))
        success = False
    finally:
        try:
            if rclpy.ok():
                node.close(spin)
        except RuntimeError as exc:
            node.get_logger().error(f'Failed to confirm remote handover: {exc}')
            success = False
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
