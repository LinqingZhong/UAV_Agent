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


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


def stamp_ns(header):
    return header.stamp.sec * 10**9 + header.stamp.nanosec


class WaypointSequence(Node):
    def __init__(self):
        super().__init__('waypoint_sequence')
        self.pass_radius = self.declare_parameter('pass_radius_m', 0.30).value
        self.final_radius = self.declare_parameter('final_radius_m', 0.12).value
        self.leg_timeout = self.declare_parameter('leg_timeout_s', 120.0).value
        if not all(math.isfinite(v) and v > 0 for v in
                   (self.pass_radius, self.final_radius, self.leg_timeout)):
            raise ValueError('Waypoint radii and leg timeout must be positive and finite')

        self.planner_goal = self.create_publisher(PointStamped, 'planner_goal', 1)
        self.output = self.create_publisher(TwistStamped, 'cmd_vel', 5)
        self.create_subscription(PointStamped, 'goal_point', self.single_goal, 1)
        self.create_subscription(PointStamped, 'way_point', self.waypoint, 5)
        self.create_subscription(TwistStamped, 'planner_cmd_vel', self.command, 5)
        self.create_subscription(Odometry, 'odometry', self.odometry, qos_profile_sensor_data)
        self.create_subscription(Float32, 'runtime', self.runtime, 5)
        self.pose = None
        self.odom_at = self.runtime_at = -math.inf
        self.odom_stamp = None
        self.reserved = self.enabled = False
        self.waiting_stamp = self.settle_anchor = self.active_goal = None
        self.server = ActionServer(self, FollowWaypoints, 'follow_waypoints', self.execute,
                                   goal_callback=self.accept,
                                   cancel_callback=lambda handle: CancelResponse.ACCEPT)
        self.create_timer(0.05, self.tick)

    def runtime(self, _):
        self.runtime_at = time.monotonic()

    def odometry(self, msg):
        stamp = stamp_ns(msg.header)
        p = msg.pose.pose
        if (msg.header.frame_id not in ('odom', 'map') or
                not all(math.isfinite(v) for v in (p.position.x, p.position.y, p.position.z,
                        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w))):
            self.pose = None
            return
        if stamp != self.odom_stamp:
            self.pose, self.odom_at, self.odom_stamp = p, time.monotonic(), stamp

    def ready(self, now):
        return (self.pose is not None and now - self.odom_at < 0.5 and
                now - self.runtime_at < 2.0 and self.planner_goal.get_subscription_count() > 0)

    def single_goal(self, msg):
        if self.reserved:
            self.get_logger().warning('Single goal ignored while a waypoint action owns the planner')
            return
        self.issue(msg)

    def issue(self, msg):
        self.sent_at = time.monotonic()
        self.waiting_stamp = self.get_clock().now().nanoseconds
        self.planner_goal.publish(msg)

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

    def accept(self, request):
        if self.reserved or not request.poses:
            return GoalResponse.REJECT
        for waypoint in request.poses:
            p = waypoint.pose.position
            if (waypoint.header.frame_id not in ('map', 'base_link') or
                    not all(math.isfinite(v) for v in (p.x, p.y, p.z))):
                return GoalResponse.REJECT
        self.reserved = True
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
                x, y = origin.x + c*x - s*y, origin.y + s*x + c*y
                z += origin.z
            target.point.x, target.point.y, target.point.z = x, y, z
            self.targets.append(target)
        self.start_leg()

    def start_leg(self):
        self.leg_started = time.monotonic()
        self.settle_anchor = None
        target = self.targets[self.index]
        target.header.stamp = self.get_clock().now().to_msg()
        self.issue(target)
        feedback = FollowWaypoints.Feedback()
        feedback.current_waypoint = self.index
        self.active_goal.publish_feedback(feedback)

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
        target = self.targets[self.index]
        p = self.pose.position
        distance = math.hypot(target.point.x - p.x, target.point.y - p.y)
        last = self.index == len(self.targets) - 1
        if not last and distance <= self.pass_radius:
            self.index += 1
            self.start_leg()
        elif last and distance <= self.final_radius:
            heading = yaw(self.pose.orientation)
            if self.settle_anchor is None:
                self.hold()
            else:
                x, y, angle, since = self.settle_anchor
                turn = math.atan2(math.sin(heading-angle), math.cos(heading-angle))
                if math.hypot(p.x-x, p.y-y) <= .02 and abs(turn) <= math.radians(2):
                    if self.odom_at - since >= 1.0:
                        self.finish('succeed')
                    return
            self.settle_anchor = (p.x, p.y, heading, self.odom_at)
        elif self.settle_anchor is not None:
            self.settle_anchor = None
            self.issue(target)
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
        node.server.destroy()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
