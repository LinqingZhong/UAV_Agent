#!/usr/bin/python3
"""Submit planar offsets in the frame of the robot at mission start."""

import argparse
import math
import signal
import sys

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import FollowWaypoints
from rclpy.action import ActionClient


def offset(value):
    try:
        x, y = map(float, value.split(','))
        if math.isfinite(x) and math.isfinite(y):
            return x, y
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('Expected two finite numbers: forward,left (metres)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--namespace', default='go2_nav_preview')
    parser.add_argument('points', nargs='+', type=offset, metavar='forward,left')
    args = parser.parse_args()
    rclpy.init(args=[])
    node = rclpy.create_node('send_route', namespace=args.namespace)
    client = ActionClient(node, FollowWaypoints, 'follow_waypoints')
    interrupted = False

    def interrupt(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, interrupt)
    try:
        if not client.wait_for_server(timeout_sec=5):
            sys.exit('Waypoint action server unavailable')
        if interrupted:
            return 130
        goal = FollowWaypoints.Goal()
        for x, y in args.points:
            pose = PoseStamped()
            pose.header.frame_id = 'base_link'
            pose.pose.position.x, pose.pose.position.y = x, y
            pose.pose.orientation.w = 1.0
            goal.poses.append(pose)

        def feedback(msg):
            print(f'Tracking waypoint {msg.feedback.current_waypoint + 1}/{len(args.points)}', flush=True)

        accepted = client.send_goal_async(goal, feedback_callback=feedback)
        rclpy.spin_until_future_complete(node, accepted)
        handle = accepted.result()
        if not handle.accepted:
            sys.exit('Route rejected: check planner readiness, frames and active route')
        result = handle.get_result_async()
        cancel_sent = False
        while not result.done():
            if interrupted and not cancel_sent:
                handle.cancel_goal_async()
                cancel_sent = True
            rclpy.spin_once(node, timeout_sec=0.1)
        response = result.result()
        if response.status == GoalStatus.STATUS_SUCCEEDED:
            print('Final waypoint reached and settled')
            return 0
        print(
            'Route ended with status',
            response.status,
            'missed indices',
            list(response.result.missed_waypoints),
        )
        return 130 if interrupted else 1
    finally:
        client.destroy()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
