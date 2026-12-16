"""Read-only Go2 sensor discovery and calibration/sync preflight. No action client."""

import argparse
import json
import time
from pathlib import Path

from .fusion_feed import FusionFeed
from .map_feed import LidarMap
from .waypoints import OdometryFeed


def main():
    import rclpy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('robot.json'))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    rclpy.init()
    node = rclpy.create_node('unitree_fusion_probe')
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        for name, types in sorted(node.get_topic_names_and_types()):
            if any(
                t.split('/')[-1]
                in ('Image', 'CompressedImage', 'CameraInfo', 'PointCloud2', 'Odometry', 'TFMessage')
                for t in types
            ):
                print(name, types, 'publishers', node.count_publishers(name))
        spec = cfg.get('fusion', {})
        if not all(spec.get(k) for k in ('optical_frame', 'image_topic', 'info_topic')):
            raise SystemExit('discovery only: specify optical_frame, image_topic and info_topic')
        odom = OdometryFeed(node, cfg['odom_topic'])
        lidar = LidarMap(node, odom, cfg['mapping'])
        feed = FusionFeed(node, odom, lidar, spec)
        deadline = time.monotonic() + 10.0
        last = 'no paired frames'
        stamps = set()
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            try:
                _, _, sample = feed.sample()
                if sample[1] in stamps:
                    continue
                packet = feed.read()
            except (ConnectionError, ValueError) as exc:
                last = str(exc)
                continue
            stamps.add(packet['camera_s'])
            if len(stamps) == 1:
                print('normalized rectified calibration', packet['calibration'])
            print(
                'camera_s',
                packet['camera_s'],
                'skew_ms',
                round(1000 * (packet['camera_s'] - packet['lidar_s']), 2),
            )
            if len(stamps) >= 10:
                return
        raise SystemExit('insufficient synchronized frames: ' + last)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
