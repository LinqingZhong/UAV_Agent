#!/usr/bin/python3
"""Run ordered pass-through waypoints above the FAR and local planners."""

import math
import time

import rclpy
from geometry_msgs.msg import PointStamped, TwistStamped
from nav2_msgs.action import FollowWaypoints
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.task import Future
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker

FINAL_RADIUS_M = 0.15
FINAL_PATH_TOLERANCE_M = 0.12  # FAR reprojection limit, independent of stopping distance.


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_ns(header):
    return header.stamp.sec * 10**9 + header.stamp.nanosec


class WaypointSequence(Node):
    def __init__(self):
        super().__init__('waypoint_sequence')
        self.pass_radius = self.declare_parameter('pass_radius_m', 0.30).value
        self.final_radius = self.declare_parameter('final_radius_m', FINAL_RADIUS_M).value
        self.leg_timeout = self.declare_parameter('leg_timeout_s', 120.0).value
        if not all(
            math.isfinite(v) and v > 0 for v in (self.pass_radius, self.final_radius, self.leg_timeout)
        ):
            raise ValueError('Waypoint radii and leg timeout must be positive and finite')

        self.planner_goal = self.create_publisher(PointStamped, 'planner_goal', 1)
        self.output = self.create_publisher(TwistStamped, 'cmd_vel', 5)
        self.create_subscription(PointStamped, 'goal_point', self.single_goal, 1)
        self.create_subscription(PointStamped, 'way_point', self.waypoint, 5)
        self.create_subscription(TwistStamped, 'planner_cmd_vel', self.command, 5)
        self.create_subscription(Odometry, 'odometry', self.odometry, qos_profile_sensor_data)
        self.create_subscription(Float32, 'runtime', self.runtime, 5)
        self.create_subscription(Marker, 'viz_path_topic', self.global_path, qos_profile_sensor_data)
        self.pose = None
        self.odom_at = self.runtime_at = -math.inf
        self.odom_stamp = None
        self.reserved = self.enabled = False
        self.static_approach = False
        self.return_via = False
        self.shift_since = None
        self.waiting_stamp = self.settle_anchor = self.active_goal = None
        self.server = ActionServer(
            self,
            FollowWaypoints,
            'follow_waypoints',
            self.execute,
            goal_callback=self.accept,
            cancel_callback=lambda handle: CancelResponse.ACCEPT,
        )
        # All actions share the same reservation, stop logic and velocity publisher.
        self.approach_server = ActionServer(
            self,
            FollowWaypoints,
            'follow_static_approach',
            self.execute,
            goal_callback=self.accept_approach,
            cancel_callback=lambda handle: CancelResponse.ACCEPT,
        )
        self.via_server = ActionServer(
            self,
            FollowWaypoints,
            'follow_return_via',
            self.execute,
            goal_callback=self.accept_via,
            cancel_callback=lambda handle: CancelResponse.ACCEPT,
        )
        self.create_timer(0.05, self.tick)

    def runtime(self, _):
        self.runtime_at = time.monotonic()

    def odometry(self, msg):
        stamp = stamp_ns(msg.header)
        p = msg.pose.pose
        if msg.header.frame_id not in ('odom', 'map') or not all(
            math.isfinite(v)
            for v in (
                p.position.x,
                p.position.y,
                p.position.z,
                p.orientation.x,
                p.orientation.y,
                p.orientation.z,
                p.orientation.w,
            )
        ):
            self.pose = None
            return
        if stamp != self.odom_stamp:
            self.pose, self.odom_at, self.odom_stamp = p, time.monotonic(), stamp

    def ready(self, now):
        return (
            self.pose is not None
            and now - self.odom_at < 0.5
            and now - self.runtime_at < 2.0
            and self.planner_goal.get_subscription_count() > 0
        )

    def single_goal(self, msg):
        if self.reserved:
            self.get_logger().warning('Single goal ignored while a waypoint action owns the planner')
            return
        self.issue(msg)

    def issue(self, msg):
        self.sent_at = time.monotonic()
        self.waiting_stamp = self.get_clock().now().nanoseconds
        self.planner_goal.publish(msg)

    def global_path(self, msg):
        # Only the end of a fresh FAR global path is a destination. The local
        # path and the intermediate way_point are allowed to deviate for detours.
        if (
            not self.active_goal
            or not self.targets
            or self.settle_anchor is not None
            or msg.ns != 'global_path'
            or msg.type != Marker.LINE_STRIP
            or msg.action != Marker.ADD
            or msg.header.frame_id.lstrip('/') not in ('map', 'odom')
            or len(msg.points) < 2
            or stamp_ns(msg.header) < self.leg_stamp
        ):
            return
        goal = self.targets[self.index].point
        end = msg.points[-1]
        gap = math.hypot(end.x - goal.x, end.y - goal.y)
        radius = (
            min(self.final_radius, FINAL_PATH_TOLERANCE_M)
            if self.index == len(self.targets) - 1
            else self.pass_radius
        )
        if not math.isfinite(gap):
            self.finish('abort')
            return
        stamp = stamp_ns(msg.header)
        if self.shift_since is not None and stamp <= self.shift_stamp:
            return
        if gap > radius:
            if self.shift_since is None:
                self.boundary = None
                self.get_logger().warning(f'FAR endpoint differs by {gap:.3f} m; holding')
                self.shift_since = time.monotonic()
                self.hold()
            self.shift_stamp, self.restored = stamp, 0
        elif self.shift_since is not None:
            self.shift_stamp = stamp
            self.restored += 1
            if self.restored >= 2 and time.monotonic() - self.shift_since < 1.5:
                # Discard intermediate waypoints queued before recovery.
                self.waiting_stamp = self.get_clock().now().nanoseconds
                self.sent_at = time.monotonic()
                self.shift_since = None
                self.get_logger().info('FAR original endpoint recovered')

    def waypoint(self, msg):
        if self.waiting_stamp is not None and stamp_ns(msg.header) >= self.waiting_stamp:
            self.waiting_stamp = None
            self.enabled = True

    def command(self, msg):
        if self.waiting_stamp is not None and time.monotonic() - self.sent_at > 0.5:
            self.enabled = False
        if not self.enabled:
            msg.twist = TwistStamped().twist
        self.output.publish(msg)

    def hold(self):
        self.enabled, self.waiting_stamp = False, None
        stop = TwistStamped()
        stop.header.stamp = self.get_clock().now().to_msg()
        self.output.publish(stop)

    def accept_approach(self, request):
        if len(request.poses) != 1 or request.poses[0].header.frame_id != 'map':
            return GoalResponse.REJECT
        return self.accept(request, static_approach=True)

    def accept_via(self, request):
        if not 1 <= len(request.poses) <= 2 or any(p.header.frame_id != 'map' for p in request.poses):
            return GoalResponse.REJECT
        return self.accept(request, return_via=True)

    def accept(self, request, *, static_approach=False, return_via=False):
        if self.reserved or not request.poses:
            return GoalResponse.REJECT
        for waypoint in request.poses:
            p = waypoint.pose.position
            if waypoint.header.frame_id not in ('map', 'base_link') or not all(
                math.isfinite(v) for v in (p.x, p.y, p.z)
            ):
                return GoalResponse.REJECT
        self.reserved = True
        self.static_approach = static_approach
        self.return_via = return_via
        return GoalResponse.ACCEPT

    async def execute(self, handle):
        self.active_goal = handle
        self.done = Future()
        self.index = 0
        self.targets = []
        self.leg_started = time.monotonic()
        self.hold()
        result = await self.done
        self.reserved = False
        return result

    def begin_route(self):
        origin = self.pose.position
        heading = yaw(self.pose.orientation)
        c, s = math.cos(heading), math.sin(heading)
        for waypoint in self.active_goal.request.poses:
            p = waypoint.pose.position
            target = PointStamped()
            target.header.frame_id = 'map'
            x, y, z = p.x, p.y, p.z
            if waypoint.header.frame_id == 'base_link':
                x, y = origin.x + c * x - s * y, origin.y + s * x + c * y
                z += origin.z
            target.point.x, target.point.y, target.point.z = x, y, z
            self.targets.append(target)
        self.start_leg()

    def start_leg(self):
        self.leg_started = time.monotonic()
        self.shift_since = None
        self.settle_anchor = None
        target = self.targets[self.index]
        target.header.stamp = self.get_clock().now().to_msg()
        self.leg_stamp = stamp_ns(target.header)
        self.progress = None
        self.boundary = None
        self.retry_until = None
        self.issue(target)
        feedback = FollowWaypoints.Feedback()
        feedback.current_waypoint = self.index
        self.active_goal.publish_feedback(feedback)

    def reacquire(self, target, now, distance):
        # Same vetted goal, no direct velocity or extension of either timeout.
        # Avoid grabbing the first noisy 15 cm sample on the way back in.
        self.hold()
        self.boundary = None
        self.settle_anchor = None
        self.retry_until = now + 1.25
        self.get_logger().info(f'Reacquiring final waypoint, remaining {distance:.3f} m')
        self.issue(target)

    def stable_approach(self, distance, heading, now):
        # A follower at rest just outside the entry radius may already be inside
        # the hold band. Never brake a moving robot on a single boundary sample.
        if (
            not self.static_approach
            or self.final_radius != FINAL_RADIUS_M
            or self.settle_anchor is not None
            or not self.enabled
            or self.waiting_stamp is not None
            or not self.final_radius < distance <= self.final_radius + 0.01
            or (self.retry_until is not None and now < self.retry_until)
        ):
            self.boundary = None
            return False
        p = self.pose.position
        stamp = self.odom_stamp
        if self.boundary is not None:
            x, y, angle, start, last, count = self.boundary
            if stamp == last:
                return False
            if (
                0 < stamp - last <= 250_000_000
                and math.hypot(x - p.x, y - p.y) <= 0.005
                and abs(math.remainder(heading - angle, math.tau)) <= math.radians(1)
            ):
                self.boundary = (x, y, angle, start, stamp, count + 1)
                return count + 1 >= 6 and stamp - start >= 500_000_000
        self.boundary = (p.x, p.y, heading, stamp, stamp, 1)
        return False

    def finish(self, state):
        self.hold()
        result = FollowWaypoints.Result()
        if state != 'succeed':
            result.missed_waypoints = list(range(self.index, len(self.active_goal.request.poses)))
        getattr(self.active_goal, state)()
        self.active_goal = None
        self.done.set_result(result)

    def tick(self):
        if self.active_goal is None:
            return
        if self.active_goal.is_cancel_requested:
            self.finish('canceled')
            return
        now = time.monotonic()
        if not self.targets:
            if self.ready(now):
                self.begin_route()
            elif now - self.leg_started > 5.0:
                self.get_logger().warning('Route stopped while waiting for odometry and FAR')
                self.finish('abort')
            return
        if not self.ready(now) or now - self.leg_started > self.leg_timeout:
            self.get_logger().warning('Route stopped: planner/odometry unavailable or leg timed out')
            self.finish('abort')
            return
        if self.shift_since is not None:
            if now - self.shift_since >= 1.5:
                self.get_logger().warning('FAR endpoint did not recover within 1.5 s')
                self.finish('abort')
            return
        target = self.targets[self.index]
        p = self.pose.position
        distance = math.hypot(target.point.x - p.x, target.point.y - p.y)
        last = self.index == len(self.targets) - 1
        # A split return can end a job at a breadcrumb. Stop before asking the
        # agent to plan again. The final home leg always uses follow_waypoints.
        via = last and self.return_via and self.final_radius == FINAL_RADIUS_M
        radius = 0.18 if via else self.final_radius
        heading = yaw(self.pose.orientation)
        if self.progress is not None:
            x, y, angle, since = self.progress
            turn = math.atan2(math.sin(heading - angle), math.cos(heading - angle))
            if math.hypot(p.x - x, p.y - y) > 0.03 or abs(turn) > math.radians(5):
                self.progress = None
            elif now - since >= 6.0 and self.settle_anchor is None and distance > radius:
                self.get_logger().warning(f'No waypoint motion for 6 s, remaining {distance:.3f} m')
                self.finish('abort')
                return
        if self.progress is None:
            self.progress = (p.x, p.y, heading, now)
        # Only recovery changes the control aim. Fall back to the
        # normal entry radius if the planner stops short of the inner aim.
        entry = radius
        if self.retry_until is not None and now < self.retry_until:
            entry -= min(0.015, 0.1 * entry)
        at_boundary = last and self.stable_approach(distance, heading, now)
        if not last and distance <= self.pass_radius:
            self.index += 1
            self.start_leg()
        elif at_boundary or (
            last and distance <= (radius + 0.01 if self.settle_anchor is not None else entry)
        ):
            # Allow one centimetre of boundary noise only after entering the hold.
            if self.settle_anchor is None:
                if at_boundary:
                    self.get_logger().info(f'Static approach stable at {distance:.3f} m, starting hold')
                self.hold()
            else:
                x, y, angle, since = self.settle_anchor
                turn = math.atan2(math.sin(heading - angle), math.cos(heading - angle))
                fresh = True
                if via:
                    fresh = 0 <= self.odom_at - self.via_sample <= 0.20
                    self.via_sample = self.odom_at
                if fresh and math.hypot(p.x - x, p.y - y) <= 0.02 and abs(turn) <= math.radians(2):
                    if self.odom_at - since >= (0.4 if via else 1.0):
                        if via:
                            self.get_logger().info(f'Return via settled, remaining {distance:.3f} m')
                        self.finish('succeed')
                    return
            self.settle_anchor = (p.x, p.y, heading, self.odom_at)
            self.via_sample = self.odom_at
        elif self.settle_anchor is not None:
            self.reacquire(target, now, distance)
        elif (
            last
            and self.retry_until is None
            and self.waiting_stamp is None
            and radius < distance <= radius + 0.05
            and now - self.progress[3] >= 2.0
        ):
            # One fresh FAR request for a stationary near miss. Never pulse
            # the drive or count an out-of-radius stop as success.
            self.reacquire(target, now, distance)
        elif self.waiting_stamp is not None and now - self.sent_at >= 1.0:
            # FAR ignores goals sent before its visibility graph is initialized.
            self.issue(target)


def main():
    rclpy.init()
    node = WaypointSequence()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.approach_server.destroy()
        node.via_server.destroy()
        node.server.destroy()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
