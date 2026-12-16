"""Loopback-only Go2 room with a real SDK gateway, fleet console and instruction model."""

import argparse
import asyncio
import math
import secrets
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path

from robot_sdk.fleet import LOOPBACK, ConsoleServer, Fleet
from robot_sdk.unitree.gateway import serve
from robot_sdk.unitree.waypoints import Routes

from uav_agent.fleet_tasks import FleetTasks
from uav_agent.mission import InstructionMission
from uav_agent.models import InternVL
from uav_agent.robot import RobotProfile
from uav_agent.simulation import Obstacle, RoomRobot, RoomScene
from uav_agent.unitree.instruction_agent import Go2InstructionAgent
from uav_agent.unitree.robot import Go2Skills, UnitreeRobot

DEVICE = 'go2_sim'
SCENE = RoomScene(
    (-2, -2, -0.3),
    (3, 2, 1.4),
    (Obstacle(0.65, 0.76, 1.25, 1.28, 1.3), Obstacle(1.3, -1.6, 1.7, -0.65, 1.1)),
    (1.75, 0.05, 0.4),
    visibility_m=1.1,
)


class GroundRoom:
    name = '/sim/follow_waypoints'
    manual_until = 0
    lease_epoch = 'simulation'

    def __init__(self):
        self.reset('观察当前画面')

    def reset(self, instruction):
        mission = InstructionMission.parse(
            dict(
                instruction=instruction,
                timeout_s=100,
                bounds=dict(min_m=SCENE.lower, max_m=SCENE.upper),
                exploration=dict(max_leg_m=3, max_actions=12),
            )
        )
        self.room = RoomRobot(mission, scene=SCENE, start=(0.0, 0.0, 0.3), step_s=0.16)
        return mission

    def ready(self):
        return True

    def reason(self):
        return ''

    def stop(self):
        pass  # The gateway sets the route cancellation event.

    def turn(self, rate):
        self.room.heading = math.remainder(self.room.heading + 0.05 * rate, 2 * math.pi)

    def manual(self, *args, **kwargs):
        raise ValueError('仿真只接受 Agent 航点')

    def state(self):
        return dict(ready=True, lease_confirmed=True, battery=dict(soc_pct=85, age_s=0))

    def odometry(self):
        return dict(
            position=self.room.position,
            frame='odom',
            child_frame='base_link',
            orientation_xyzw=[0.0, 0.0, math.sin(self.room.heading / 2), math.cos(self.room.heading / 2)],
            stamp_s=time.time(),
            received_age_s=0.0,
        )

    def capture(self):
        jpeg, metadata = asyncio.run(self.room.camera())
        return metadata['stamp'], jpeg

    def read(self):
        room = self.room
        frame = asyncio.run(room.local_map())
        frame.update(
            format='occupancy3d-v1',
            frame_id='odom',
            epoch='sim',
            stamp_s=time.time(),
            position=room.position,
            heading=room.heading,
            voxel_m=0.1,
        )
        return frame

    def follow(self, params, cancel, update):
        async def move(room):
            for index, point in enumerate(params['points']):
                update(phase='tracking', current_waypoint=index)
                await room.goal(tuple(point), room.heading)
                while not room.active.done():
                    if cancel.is_set():
                        await room.hold()
                        return 5, [index]
                    await asyncio.wait([room.active], timeout=0.04)
                await room.active
                if room.navigation['state'] != 'arrived':
                    return 6, [index]
            return 4, []

        return asyncio.run(move(self.room))


class SimTasks(FleetTasks):
    skills_type = Go2Skills
    instruction_type = Go2InstructionAgent

    def snapshot(self):
        with self.lock:
            room = self.ground.room
            return {
                **super().snapshot(),
                'simulation': True,
                'path': list(room.history),
                'heading': room.heading,
                'obstacles': [asdict(o) for o in room.scene.obstacles],
                'bounds': [room.scene.lower, room.scene.upper],
                'metrics': room.metrics(),
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tree-fusion', action='store_true', help='Go2 tree approach simulation')
    parser.add_argument('--edge-model')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--port', type=int, default=8773)
    parser.add_argument('--output', type=Path, default=Path('outputs/go2-fleet'))
    args = parser.parse_args()
    if not args.edge_model and not args.tree_fusion:
        parser.error('--edge-model is required for the default room')
    ground = GroundRoom()
    if args.tree_fusion:
        if __package__:
            from .tree_sim import FixtureModel, TreeAgent, TreeRoom
        else:
            from tree_sim import FixtureModel, TreeAgent, TreeRoom
        ground.room = TreeRoom(realtime=True)
    routes = Routes(ground)
    routes.drive = ground
    token = secrets.token_urlsafe()
    with (
        tempfile.TemporaryDirectory() as directory,
        serve(routes, DEVICE, LOOPBACK, 0, token, ground, ground) as sdk,
    ):
        threading.Thread(target=sdk.serve_forever, daemon=True).start()
        token_file = Path(directory) / 'token'
        token_file.write_text(token, encoding='utf-8')
        spec = dict(
            id=DEVICE,
            robot_id=DEVICE,
            provider='unitree',
            kind='dog',
            host=LOOPBACK,
            name='Go2 · 本地仿真',
            sdk_port=sdk.server_port,
            token_file=str(token_file),
        )
        fleet = Fleet([spec])
        try:
            fleet.devices[DEVICE].connect(True)

            def prepare(text):
                # Only the ephemeral in-process simulator can receive these jobs.
                robot = UnitreeRobot(LOOPBACK, sdk.server_port, token, robot_id=DEVICE, execution='live')
                if args.tree_fusion:
                    robot.tree_room = ground.room = TreeRoom(text, realtime=True)
                    return robot, ground.room.mission
                return robot, ground.reset(text)

            profile = RobotProfile(DEVICE, frozenset({'camera', 'waypoint', 'map3d'}), frozenset({'unitree'}))
            model = InternVL(args.edge_model, args.device) if args.edge_model else FixtureModel()
            tasks = SimTasks(profile, model, prepare, args.output)
            if args.tree_fusion:
                tasks.instruction_type = TreeAgent
            tasks.ground = ground
            with ConsoleServer(args.port, fleet, None, {}, agent=tasks) as server:
                server.agent_only = True
                print(f'http://{LOOPBACK}:{server.server_port}/multi.html', flush=True)
                server.serve_forever()
        finally:
            fleet.close()
            sdk.shutdown()


if __name__ == '__main__':
    main()
