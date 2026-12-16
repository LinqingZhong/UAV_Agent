"""Simulated camera/lidar, loopback SDK, no external endpoint or token."""

import asyncio
import math
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path

from robot_sdk.unitree.gateway import serve
from robot_sdk.unitree.waypoints import Routes

from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, PlanInbox
from uav_agent.robot import RobotProfile
from uav_agent.unitree.approach import ProgressiveApproach
from uav_agent.unitree.fusion import TargetFusion
from uav_agent.unitree.robot import Go2Skills, UnitreeRobot

if __package__:
    from .fleet_sim import GroundRoom
    from .tree_sim import CAL, DT, FixtureModel, TreeAgent, TreeRoom, matches_detection
else:
    from fleet_sim import GroundRoom
    from tree_sim import CAL, DT, FixtureModel, TreeAgent, TreeRoom, matches_detection


def mission(directory, room, model=None):
    sim = GroundRoom()
    sim.room = room
    routes = Routes(sim)
    routes.drive = sim
    with serve(routes, 'go2_sim', '127.0.0.1', 0, 'fixture', sim, sim) as sdk:
        threading.Thread(target=sdk.serve_forever, daemon=True).start()
        memory = MissionMemory(directory)
        try:
            robot = UnitreeRobot(
                '127.0.0.1', sdk.server_port, 'fixture', robot_id='go2_sim', execution='live'
            )
            robot.tree_room = room
            profile = RobotProfile(
                'go2_sim', frozenset({'waypoint', 'map3d', 'camera'}), frozenset({'unitree'})
            )
            agent = TreeAgent(
                Go2Skills(robot, profile, room.mission),
                model or FixtureModel(),
                PlanInbox(Assignment(1, 'execute')),
                memory,
            )
            return asyncio.run(agent.run())
        finally:
            sdk.shutdown()
            memory.close()


def metrics(room):
    trace = room.trace
    speeds = [row['speed'] for row in trace]
    moving = [i for i, v in enumerate(speeds) if v > 0.015]
    errors = [
        abs(row['distance'] - math.dist(row['pose'][:2], room.TARGET[:2]))
        for row in trace
        if row['distance'] is not None and row['reason'] == 'fused'
    ]
    stops = sum(a <= 0.015 < b for a, b in zip(speeds[moving[0] :], speeds[moving[0] + 1 :])) if moving else 0
    return dict(
        duration_s=trace[-1]['t'],
        stops=stops,
        peak_mps=max(speeds),
        acceleration=max(abs(a - b) / DT for a, b in zip([0.0] + speeds, speeds)),
        distance=math.dist(trace[-1]['pose'][:2], room.TARGET[:2]),
        mean_range_error=sum(errors) / len(errors) if errors else None,
        phase=trace[-1]['phase'],
        reason=trace[-1]['reason'],
    )


class FusionTests(unittest.TestCase):
    def test_off_axis_and_extrinsics(self):
        f = TreeRoom().sense(0)
        fix = TargetFusion(CAL).measure(f)
        self.assertLess(math.dist(fix.xy, (2.45, -0.75)), 0.025)
        self.assertLess(fix.bearing, 0.0)
        rotated = TargetFusion(CAL).measure(replace(f, pose=(2.0, 1.0, math.pi / 2)))
        self.assertLess(math.dist(rotated.xy, (2.75, 3.45)), 0.025)
        with self.assertRaises(ValueError):
            replace(CAL, fx=0.0)

    def test_visual_identity(self):
        evidence = [{'box_1000': (660, 250, 745, 550)}] * 2
        self.assertTrue(matches_detection((670, 260, 750, 565), evidence))
        self.assertFalse(matches_detection((120, 260, 220, 565), evidence))
        self.assertFalse(matches_detection(None, evidence))

    def test_invalid_or_repeated_sensor_frames(self):
        f = TreeRoom().sense(0)
        for bad in (
            replace(f, box=None),
            replace(f, box=(10, 20, 8, 90)),
            replace(f, points=f.points[:0]),
            replace(f, camera_s=-0.04),
            replace(f, corridor_m=float('nan')),
        ):
            self.assertEqual(ProgressiveApproach(TargetFusion(CAL)).update(bad).phase, 'blocked')
        for bad in (f, replace(f, now=0.10, epoch='reset', camera_s=0.10, lidar_s=0.09)):
            policy = ProgressiveApproach(TargetFusion(CAL))
            policy.update(f)
            self.assertEqual(policy.update(bad).phase, 'blocked')
            self.assertEqual(policy.update(f).speed, 0.0)

    def test_smooth_approach(self):
        for fault in ('', 'recover', 'dropout'):
            with self.subTest(fault=fault):
                room = TreeRoom(fault=fault)
                result = asyncio.run(room.approach(lambda _: None))
                self.assertEqual(result['status'], 'completed')
                m = metrics(room)
                self.assertEqual(m['stops'], 0)
                self.assertLessEqual(m['acceleration'], 0.651)
                self.assertLess(abs(m['distance'] - 0.80), 0.035)
                self.assertLess(m['mean_range_error'], 0.025)
                self.assertLessEqual(m['peak_mps'], 0.50)

    def test_failure_is_not_arrival(self):
        for fault in ('layers', 'sparse', 'lost', 'blocked', 'stale'):
            with self.subTest(fault=fault):
                room = TreeRoom(fault=fault)
                result = asyncio.run(room.approach(lambda _: None))
                self.assertEqual(result['status'], 'inconclusive')
                self.assertEqual(room.speed, 0.0)
                self.assertLessEqual(math.dist(room.position, room.home), 0.75)
                if fault in ('layers', 'stale'):
                    self.assertEqual(room.position, room.home)

    def test_agent_and_sdk_return(self):
        for fault in ('recover', 'sparse'):
            with tempfile.TemporaryDirectory() as folder:
                room = TreeRoom(fault=fault)
                report = mission(Path(folder), room)
                expected = 'completed' if fault == 'recover' else 'inconclusive'
                self.assertEqual(
                    [r['status'] for r in report['results']], ['found', expected, 'completed'], report
                )
                self.assertLess(math.dist(room.position, room.home), 0.01)
                self.assertEqual(room.metrics()['clearance_violations'], 0)
