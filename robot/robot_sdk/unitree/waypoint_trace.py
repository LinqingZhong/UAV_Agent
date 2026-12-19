"""Passive Go2 waypoint trace. All ROS endpoints below are subscriptions."""

import argparse
import json
import math
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatusArray
from geometry_msgs.msg import PointStamped
from nav2_msgs.action import FollowWaypoints
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_action_status_default, qos_profile_sensor_data


def nanos(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


class Recorder(Node):
    def __init__(self, directory, radius, namespace, odometry, token):
        super().__init__('waypoint_trace_recorder')
        self.directory, self.radius, self.token = directory, radius, token
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.uid = self.file = self.target = self.pose = self.anchor = None
        self.index = self.last_sample = None
        self.feedback_indices = {}
        self.start_ns = 0
        for name in ('follow_waypoints', 'follow_static_approach', 'follow_return_via'):
            action = f'{namespace}/{name}/_action/'
            self.create_subscription(
                GoalStatusArray, action + 'status', self.status, qos_profile_action_status_default
            )
            self.create_subscription(
                FollowWaypoints.Impl.FeedbackMessage, action + 'feedback', self.feedback, 10
            )
        self.create_subscription(PointStamped, namespace + '/planner_goal', self.goal, 10)
        self.create_subscription(Odometry, odometry, self.odometry, qos_profile_sensor_data)
        self.create_timer(0.05, self.sample)

    def write(self, event, **fields):
        self.file.write(json.dumps(dict(unix_s=time.time(), event=event, **fields), allow_nan=False) + '\n')
        self.file.flush()

    def link_job(self, uid, path):
        # The gateway assigns the SDK job ID before it submits the ROS goal.
        request = urllib.request.Request(
            'http://127.0.0.1:8810/state', headers={'Authorization': 'Bearer ' + self.token}
        )
        for _ in range(12):
            if self.uid != uid:
                return
            try:
                with urllib.request.urlopen(request, timeout=0.6) as response:
                    job = json.load(response)['state']['active_job']
                if job and job['goal_id'] == uid and re.fullmatch('[0-9a-f]{12}', job['id']):
                    alias = self.directory / (job['id'] + '.jsonl')
                    if not alias.exists():
                        os.link(str(path), str(alias))
                    return
            except (OSError, ValueError, KeyError) as exc:
                if _ == 11:
                    self.get_logger().warning('SDK job lookup failed: ' + type(exc).__name__)
            time.sleep(0.15)

    def status(self, msg):
        entries = [(bytes(s.goal_info.goal_id.uuid).hex(), s) for s in msg.status_list]
        for uid, s in entries:
            if uid == self.uid and s.status in (4, 5, 6):
                self.sample()
                self.write('terminal', ros_status=s.status, last_sample=self.last_sample)
                self.file.close()
                self.uid = self.file = None
                self.feedback_indices.pop(uid, None)
        for uid, s in entries:
            if s.status in (1, 2, 3) and self.uid is None:
                path = self.directory / (uid + '.jsonl')
                self.file = path.open('a', encoding='utf-8')
                self.uid, self.start_ns = uid, nanos(s.goal_info.stamp)
                self.anchor = self.last_sample = None
                self.index = self.feedback_indices.get(uid)
                self.write(
                    'start',
                    ros_goal_id=uid,
                    accepted_ns=self.start_ns,
                    radius_m=self.radius,
                    settle_required_s=1.0,
                    max_drift_m=0.02,
                    max_turn_deg=2.0,
                    waypoint_index=self.index,
                )
                if self.target and self.target[0] >= self.start_ns:
                    self.write('target', stamp_ns=self.target[0], xy=self.target[1:])
                if self.token:
                    threading.Thread(target=self.link_job, args=(uid, path), daemon=True).start()

    def feedback(self, msg):
        uid = bytes(msg.goal_id.uuid).hex()
        index = int(msg.feedback.current_waypoint)
        self.feedback_indices[uid] = index
        if self.uid == uid and index != self.index:
            self.anchor = None
            self.index = index
            self.write('waypoint', waypoint_index=index)

    def goal(self, msg):
        if msg.header.frame_id != 'map' or not all(map(math.isfinite, (msg.point.x, msg.point.y))):
            return
        target = (nanos(msg.header.stamp), msg.point.x, msg.point.y)
        if self.target != target:
            self.anchor = None
        self.target = target
        if self.file and target[0] >= self.start_ns:
            self.write('target', stamp_ns=target[0], xy=target[1:])

    def odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        if msg.header.frame_id not in ('odom', 'map') or not all(
            map(math.isfinite, (p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        ):
            self.pose = None
            return
        stamp = nanos(msg.header.stamp)
        if self.pose and self.pose[0] == stamp:
            return
        angle = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = stamp, time.monotonic(), p.x, p.y, angle

    def sample(self):
        if not self.file or not self.target or self.target[0] < self.start_ns or not self.pose:
            return
        stamp, received, x, y, angle = self.pose
        if self.last_sample and self.last_sample['odom_ns'] == stamp:
            return
        if time.monotonic() - received >= 0.5:
            self.anchor = None
            return
        if self.anchor and received - self.anchor[-1] >= 0.5:
            self.anchor = None
        distance = math.hypot(self.target[1] - x, self.target[2] - y)
        inside = distance <= self.radius
        elapsed, drift, turn = 0.0, None, None
        reset = None
        if inside:
            if self.anchor:
                ax, ay, base, since, _ = self.anchor
                drift = math.hypot(x - ax, y - ay)
                turn = abs(math.degrees(math.atan2(math.sin(angle - base), math.cos(angle - base))))
                if drift > 0.02 or turn > 2.0:
                    reset = 'position_or_yaw_drift'
                    self.anchor = None
                else:
                    elapsed = received - since
                    self.anchor = ax, ay, base, since, received
            if self.anchor is None:
                self.anchor = x, y, angle, received, received
        else:
            if self.anchor:
                reset = 'left_radius'
            self.anchor = None
        self.last_sample = dict(
            odom_ns=stamp,
            waypoint_index=self.index,
            xy=[x, y],
            target_xy=self.target[1:],
            remaining_m=distance,
            yaw_rad=angle,
            inside_radius=inside,
            observed_settle_s=elapsed,
            drift_m=drift,
            turn_deg=turn,
            reset=reset,
        )
        self.write('sample', **self.last_sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--radius', type=float, required=True)
    parser.add_argument('--namespace', default='/go2_nav_preview')
    parser.add_argument('--odometry', default='/utlidar/robot_odom')
    parser.add_argument('--token-file', type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.radius) or args.radius <= 0:
        parser.error('radius must be finite and positive')
    token = args.token_file.read_text().strip() if args.token_file else None
    rclpy.init(args=[])
    recorder = Recorder(args.directory, args.radius, args.namespace, args.odometry, token)
    try:
        rclpy.spin(recorder)
    finally:
        if recorder.file:
            recorder.file.close()
        recorder.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
