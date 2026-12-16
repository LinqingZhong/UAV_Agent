"""Start the standalone Go2 gateway with python3 -m unitree."""

import argparse
import json
import os
from pathlib import Path

from .gateway import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('robot.json'))
    parser.add_argument('component', choices=('gateway', 'planner', 'chassis'), nargs='?', default='gateway')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    if cfg['kind'] != 'unitree':
        parser.error('expected kind=unitree')
    if args.component == 'planner':
        os.execvp(
            'ros2',
            [
                'ros2',
                'launch',
                'go2_waypoint_executor',
                'waypoint_preview.launch.py',
                'robot_namespace:=' + cfg['namespace'],
                'odom_topic:=' + cfg['odom_topic'],
                'cloud_topic:=' + cfg['mapping']['topic'],
            ],
        )
    if args.component == 'chassis':
        chassis = cfg['chassis']
        os.execvp(
            'ros2',
            [
                'ros2',
                'run',
                'go2_waypoint_executor',
                'velocity_bridge',
                '--ros-args',
                '-r',
                '__ns:=' + chassis['bridge_namespace'],
                '-p',
                'enable_sport:=true',
                '-p',
                'require_sport_lease:=true',
                '-p',
                'max_lateral_mps:=0.30',
                '-p',
                'stop_on_obstacle:=false',
                '-r',
                'api/sport/request:=' + chassis['sport_topic'],
            ],
        )
    server = cfg['server']
    token = server['token']
    if token.startswith('env:'):
        token = os.environ.get(token[4:], '')
    if not token:
        parser.error('a Unitree config and bearer token are required')
    run(cfg, server['host'], int(server['port']), token)


if __name__ == '__main__':
    main()
