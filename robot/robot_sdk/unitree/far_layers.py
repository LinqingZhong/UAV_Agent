"""Read-only ROS 2 FAR layers for the Go2 fleet monitor, JSON lines on stdout."""

import base64
import copy
import json
import math
import time

import numpy as np


def pack(msg, limit=40000):
    # Preserve XYZ at 1 cm resolution relative to the scan centre. Respect row padding.
    fields = {f.name: f for f in msg.fields}
    if any(fields[k].datatype != 7 for k in 'xyz'):
        raise ValueError('expected float32 coordinates')
    dt = np.dtype(
        dict(
            names=list('xyz'),
            formats=['>f4' if msg.is_bigendian else '<f4'] * 3,
            offsets=[fields[k].offset for k in 'xyz'],
            itemsize=msg.point_step,
        )
    )
    arr = np.ndarray((msg.height, msg.width), dt, msg.data, strides=(msg.row_step, msg.point_step))
    xyz = np.stack([arr[k].ravel() for k in 'xyz'], axis=1)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    origin = np.rint(xyz[0]) if len(xyz) else np.zeros(3)
    cm = np.rint((xyz - origin) * 100)
    cm = cm[(np.abs(cm) <= 32767).all(axis=1)]
    cm = cm[:: max(1, math.ceil(len(cm) / limit))]
    return dict(origin=origin.tolist(), data=base64.b64encode(cm.astype('<i2')).decode())


def main():
    import rclpy
    from geometry_msgs.msg import PointStamped
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from visualization_msgs.msg import Marker, MarkerArray

    rclpy.init()
    node = rclpy.create_node('go2_far_monitor', enable_rosout=False)
    latest = {}
    # The overlay renders at 1 Hz. Keep only the latest serialized sample per
    # topic so high-rate contours and clouds need decoding just once per tick.
    qos = copy.copy(qos_profile_sensor_data)
    qos.depth = 1

    def sub(kind, topic, key):
        def receive(data):
            latest[key] = (time.monotonic(), kind, data)

        node.create_subscription(kind, topic, receive, qos, raw=True)

    ns = '/go2_nav_preview/'
    for key, topic in [('terrain', 'terrain_map_ext'), ('free', 'FAR_free_debug'), ('obs', 'FAR_obs_debug')]:
        sub(PointCloud2, ns + topic, key)
    sub(MarkerArray, ns + 'viz_contour_topic', 'lines')
    sub(PointStamped, ns + 'planner_goal', 'goal')
    sub(Marker, ns + 'viz_path_topic', 'path')
    sub(Odometry, '/utlidar/robot_odom', 'pose')

    def emit():
        now = time.monotonic()
        packet = dict(ts=time.time(), frame='odom', age={})
        for key, (t, kind, data) in latest.items():
            if now - t > (180 if key == 'goal' else 2.5):
                continue
            msg = deserialize_message(data, kind)
            packet['age'][key] = round(now - t, 3)
            if key == 'lines':
                packet[key] = [
                    [round(p.x, 3), round(p.y, 3)]
                    for m in msg.markers
                    if m.ns == 'contour'
                    and m.type == 5
                    and m.action == 0
                    and m.header.frame_id.strip('/') in ('map', 'odom')
                    for p in m.points
                ]
            elif msg.header.frame_id.strip('/') not in ('map', 'odom'):
                continue
            elif key == 'pose':
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                packet[key] = [
                    p.x,
                    p.y,
                    math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.z * q.z + q.y * q.y)),
                ]
            elif key == 'goal':
                packet[key] = [msg.point.x, msg.point.y]
                packet['goal_ts'] = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            elif key == 'path':
                if msg.ns == 'global_path' and msg.action == 0 and msg.type == 4 and len(msg.points) > 1:
                    packet[key] = [[p.x, p.y] for p in msg.points]
            else:
                # Thin the display stream before SSH transfer, never planner inputs.
                packet[key] = pack(msg, {'free': 4000, 'obs': 6500, 'terrain': 4000}[key])
        print(json.dumps(packet, allow_nan=False, separators=(',', ':')), flush=True)

    node.create_timer(1.5, emit)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
