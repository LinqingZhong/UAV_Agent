"""Read the Go2 planner visualization topics for the active SDK waypoint job."""

import math
import time


class PlannerMap:
    def __init__(self, node, routes, namespace):
        from geometry_msgs.msg import PointStamped
        from nav_msgs.msg import Path
        from rclpy.qos import qos_profile_sensor_data
        from visualization_msgs.msg import Marker

        self.routes = routes
        prefix = namespace.rstrip('/') + '/'
        for topic, msg, callback in (
            ('planner_goal', PointStamped, self.target),
            ('viz_path_topic', Marker, self.global_path),
            ('path', Path, self.local_path),
        ):
            node.create_subscription(msg, prefix + topic, callback, qos_profile_sensor_data)

    def target(self, msg):
        # waypoint_preview publishes an identity map -> odom transform.
        if msg.header.frame_id.lstrip('/') not in ('map', 'odom'):
            return
        pt = [msg.point.x, msg.point.y]
        if not all(map(math.isfinite, pt)):
            return
        with self.routes.changed:
            job = self.routes.active
            if job and (not job.plan or job.plan['target'] != pt):
                job.plan = dict(frame='odom', target=pt)
                job.plan_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9

    def store(self, kind, points, stamp=None):
        with self.routes.changed:
            job = self.routes.active
            if not job or not job.plan or (stamp is not None and stamp < job.plan_stamp):
                return
            if len(points) > 256:
                points = [points[round(i * (len(points) - 1) / 255)] for i in range(256)]
            if not all(math.isfinite(v) for p in points for v in p):
                points = []
            job.plan[kind] = (time.monotonic(), points if len(points) >= 2 else [])

    def global_path(self, msg):
        if msg.ns != 'global_path' or msg.header.frame_id.lstrip('/') not in ('map', 'odom'):
            return
        points = (
            [[p.x, p.y] for p in msg.points] if msg.type == msg.LINE_STRIP and msg.action == msg.ADD else []
        )
        self.store('global', points, msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9)

    def local_path(self, msg):
        if not self.routes.active or msg.header.frame_id.lstrip('/') != 'vehicle':
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        pose = self.routes.backend.pose_for_path(stamp)
        points = []
        if pose:
            ox, oy = pose['position'][:2]
            x, y, z, w = pose['orientation_xyzw']
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            c, s = math.cos(yaw), math.sin(yaw)
            for entry in msg.poses:
                p = entry.pose.position
                points.append([ox + c * p.x - s * p.y, oy + s * p.x + c * p.y])
        self.store('local', points)
