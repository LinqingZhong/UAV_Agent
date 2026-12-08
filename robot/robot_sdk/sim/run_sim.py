"""Run the real ``robot_sdk.server`` on top of the fake drone, for bench work without a drone.

    python -m robot_sdk.sim.run_sim --port 8801 --token sim
    -> open http://127.0.0.1:8801/#token=sim   (keyboard console; see web/teleop.html)

Nothing here touches ROS or a real drone: fake_ros replaces rospy, fake_drone replaces Captain/PX4.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Optional, Tuple

from ..owl import OwlRobot
from ..server import ThreadingHTTPServer, serve
from . import fake_ros
from .fake_drone import FakeDrone


def build(
    *,
    port: int = 8801,
    token: str = 'sim',
    host: str = '127.0.0.1',
    teleop_cfg: Optional[Dict[str, Any]] = None,
    drone_kw: Optional[Dict[str, Any]] = None,
    robot_kw: Optional[Dict[str, Any]] = None,
) -> Tuple[ThreadingHTTPServer, OwlRobot, FakeDrone, fake_ros.Spy]:
    spy = fake_ros.Spy()
    fake_ros.install(spy)
    robot = OwlRobot(**(robot_kw or {})).start(wait_odom_s=0)
    drone = FakeDrone(spy, **(drone_kw or {})).start()
    drone.tick(1.0 / drone.hz)  # first odom/state before anything asks for them
    srv = serve(robot, host=host, port=port, token=token, teleop_cfg=teleop_cfg)
    return srv, robot, drone, spy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8801)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--token', default='sim')
    ap.add_argument('--speed', type=float, default=1.0, help='fake drone speed, m/s')
    args = ap.parse_args()
    srv, robot, drone, spy = build(
        port=args.port, token=args.token, host=args.host, drone_kw={'speed_mps': args.speed}
    )
    print(
        json.dumps(
            {
                'url': f'http://{args.host}:{args.port}/' + (f'#token={args.token}' if args.token else ''),
                'fake_drone': drone.state(),
            }
        ),
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
        drone.stop()
        robot.close()


if __name__ == '__main__':
    main()
