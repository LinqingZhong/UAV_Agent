"""Real Go2 interface contracts with timestamped ROS message doubles and a loopback planner."""

import asyncio
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from robot_sdk.unitree.approach_limit import ApproachLimit, sensor_guard
from robot_sdk.unitree.fusion_feed import FusionFeed, camera_model, matched_pose, pair
from robot_sdk.unitree.gateway import serve
from robot_sdk.unitree.waypoints import Routes, route_params

from uav_agent.instructions import Step
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, PlanInbox
from uav_agent.robot import RobotProfile
from uav_agent.unitree.open_search import TREE_STANDOFF_M, search_mission
from uav_agent.unitree.planner_approach import Go2ApproachAgent, approach_offset, decode
from uav_agent.unitree.robot import Go2Skills, UnitreeRobot

if __package__:
    from .fleet_sim import GroundRoom
    from .tree_sim import CAL, FixtureModel, TreeRoom
else:
    from fleet_sim import GroundRoom
    from tree_sim import CAL, FixtureModel, TreeRoom


def info():
    k = [312.0, 0.0, 240.0, 0.0, 312.0, 160.0, 0.0, 0.0, 1.0]
    return NS(
        width=480,
        height=320,
        k=k,
        p=[312.0, 0.0, 240.0, 0.0, 0.0, 312.0, 160.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        r=np.eye(3).ravel(),
        d=[0.0] * 5,
        distortion_model='plumb_bob',
        binning_x=0,
        binning_y=0,
        roi=NS(x_offset=0, y_offset=0, width=0, height=0),
    )


class Samples(FusionFeed):
    def __init__(self, sim):
        self.backend = sim
        self.static = CAL.optical_from_lidar
        self.rectified = False
        self.lidar = NS(epoch='replay')
        self.count = 0

    def sample(self):
        room = self.backend.room
        c, s = math.cos(room.heading), math.sin(room.heading)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        xyz = (room.scan(self.count) @ rot.T + room.position).astype('<f4')
        cloud = NS(
            width=len(xyz),
            height=1,
            point_step=12,
            row_step=12 * len(xyz),
            is_bigendian=False,
            data=xyz.tobytes(),
            fields=[NS(name=a, datatype=7, count=1, offset=i * 4) for i, a in enumerate('xyz')],
        )
        image = NS(encoding='rgb8', height=320, width=480, step=1440, data=room.image().tobytes())
        self.count += 1
        ts = time.time()
        return self.lidar.epoch, info(), (image, ts, cloud, ts - 0.02, room.position, rot, ts)


class Contracts(unittest.TestCase):
    def test_calibration(self):
        self.assertEqual(camera_model(info(), CAL.optical_from_lidar)['fx'], 0.65)
        broken = info()
        broken.k[0] = 0
        with self.assertRaises(ValueError):
            camera_model(broken, CAL.optical_from_lidar)
        with self.assertRaises(ValueError):
            camera_model(info(), np.zeros((3, 4)))

    def test_sync_and_odom(self):
        poses = [
            dict(
                stamp_s=4 + t,
                frame='odom',
                child_frame='base_link',
                position=[t, 0.0, 0.3],
                orientation_xyzw=[0, 0, 0, sign],
            )
            for t, sign in [(0, 1), (0.08, -1)]
        ]
        pos, rot = matched_pose(poses, 4.04)
        self.assertAlmostEqual(pos[0], 0.04)
        np.testing.assert_allclose(rot, np.eye(3))
        images = [(99.95, 4.01, 'rgb')]
        self.assertEqual(pair(images, [(99.99, 4.02, 'cloud')], poses, 100)[2], 'cloud')
        for scans in (
            [(99.99, 4.08, 'skew')],
            [(99.99, 1744700331.0, 'wrong clock')],
            [(98.0, 4.02, 'stale')],
        ):
            with self.assertRaises(ConnectionError):
                pair(images, scans, poses, 100)
        with self.assertRaises(ConnectionError):
            matched_pose(poses, 4.3)

    def test_planner_only(self):
        limit = ApproachLimit(0.0)
        self.assertEqual(limit.scale(0.05, 0.0, 2.0), 0.0)
        self.assertAlmostEqual(limit.scale(0.10, 0.5, 2.0) * 0.5, 0.0275)
        for i in range(1, 40):
            self.assertLessEqual(limit.scale(0.1 + i * 0.05, 0.2, 2.0), 1.0)
        self.assertEqual(limit.scale(2.2, 0.2, 0.07), 0.0)
        self.assertTrue(sensor_guard(None, 'old'))
        self.assertTrue(sensor_guard(NS(sample=lambda: ('new',)), 'old'))
        params = dict(frame='map', points=[[0.0, 0.0, 0.3]], task_id='t', approach_epoch='session')
        for extra in ({}, dict(execution='live', observe_yaw_rad=0.1)):
            with self.assertRaises(ValueError):
                route_params({**params, **extra})

    def test_three_legs_reach_tree_standoff(self):
        mission = search_mission('find tree and return')
        pos = (0.0, 0.0, 0.28)
        target = (5.676, 0.0)
        for expected in (1.97, 1.97, 0.486):
            dest = approach_offset(pos, target, mission.max_leg_m, TREE_STANDOFF_M)
            self.assertAlmostEqual(math.dist(pos, dest), expected)
            self.assertLessEqual(math.dist(pos, dest) + 0.03, mission.max_leg_m + 1e-9)
            pos = dest
        self.assertAlmostEqual(math.dist(pos[:2], target), TREE_STANDOFF_M)
        self.assertIsNone(approach_offset(pos, target, mission.max_leg_m, TREE_STANDOFF_M))

    def test_agent_to_gateway(self):
        sim = GroundRoom()
        sim.room = TreeRoom(target=(1.75, -0.25))
        sim.room.heading = 0.0
        feed = Samples(sim)
        self.assertGreater(len(decode(feed.read())[2]), 50)
        routes = Routes(sim)
        routes.drive = sim
        with (
            serve(routes, 'go2_sim', '127.0.0.1', 0, 'local', sim, sim, feed) as sdk,
            tempfile.TemporaryDirectory() as tmp,
        ):
            threading.Thread(target=sdk.serve_forever, daemon=True).start()
            memory = MissionMemory(Path(tmp))
            try:
                robot = UnitreeRobot(
                    '127.0.0.1', sdk.server_port, 'local', robot_id='go2_sim', execution='live'
                )
                profile = RobotProfile(
                    'go2_sim', frozenset({'waypoint', 'camera', 'map3d'}), frozenset({'unitree'})
                )
                agent = Go2ApproachAgent(
                    Go2Skills(robot, profile, sim.room.mission),
                    FixtureModel(),
                    PlanInbox(Assignment(1, 'execute')),
                    memory,
                )
                agent.steps = (Step('find', text='green tree'), Step('approach_target'), Step('return_home'))
                result = asyncio.run(agent.run())
                self.assertEqual(
                    [r['status'] for r in result['results']],
                    ['found', 'completed', 'completed'],
                    (result.get('error'), result['results'][-1:]),
                )
                # One valid fix to dispatch and one fresh fix after arrival.
                fixes = [
                    e
                    for e in memory.context(agent.device, 100)['recent']
                    if e['event'] == 'approach_fix' and e['data']['reason'] == 'fused'
                ]
                self.assertEqual(len(fixes), 2)
                self.assertGreater(fixes[1]['data']['camera_s'], fixes[0]['data']['camera_s'])
                self.assertLess(abs(result['results'][1]['distance_m'] - 0.8), 0.04)
                self.assertEqual(
                    [j.params.get('approach_epoch') for j in routes.jobs.values()], ['replay', None]
                )
                self.assertLess(math.dist(sim.room.position, sim.room.home), 0.01)
            finally:
                sdk.shutdown()
                memory.close()
