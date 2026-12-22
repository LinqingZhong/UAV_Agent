"""Regression for stale FAST-LIO poses arriving while PX4 odometry continues."""

import math
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot_sdk.owl.robot import OwlRobot
from robot_sdk.owl.telemetry import Telemetry


def header(stamp, frame):
    return Obj(frame_id=frame, stamp=None if stamp is None else Obj(to_sec=lambda: stamp))


def pose(x=0.0, z=0.0, yaw=0.0):
    return Obj(
        position=Obj(x=x, y=0.0, z=z), orientation=Obj(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
    )


class VisionContinuityTest(unittest.TestCase):
    def setUp(self):
        self.wall = 300.0
        self.ros = 10.0
        wall = patch('robot_sdk.owl.telemetry.time.time', side_effect=lambda: self.wall)
        wall.start()
        self.addCleanup(wall.stop)
        self.tele = Telemetry(track_observations=True)
        self.tele._ros = Obj(Time=Obj(now=lambda: Obj(to_sec=lambda: self.ros)))
        self.odom()
        self.vision(9.98)

    def odom(self):
        self.tele._cb_odom(
            Obj(
                header=header(self.ros, 'world'),
                pose=Obj(pose=pose()),
                twist=Obj(twist=Obj(linear=Obj(x=0.0, y=0.0, z=0.0))),
            )
        )

    def vision(self, stamp, frame='world', **kwargs):
        self.tele._cb_vision(Obj(header=header(stamp, frame), pose=pose(**kwargs)))

    def tick(self, dt):
        self.wall += dt
        self.ros += dt
        self.odom()

    def test_agent_frame_waits_for_both_sensor_streams_without_extrapolating(self):
        robot = OwlRobot(backend='ego_planner', flight_height_reference='vision')
        robot.tele = self.tele
        stamp = 10.03
        waiting = threading.Event()
        wait = self.tele._pose_updated.wait

        def signal_wait(timeout):
            waiting.set()
            return wait(timeout)

        def deliver():
            if waiting.wait(1):
                self.tick(0.08)
                self.vision(10.08, z=0.10)

        with (
            patch.object(robot.cam, 'grab', side_effect=lambda **kw: (None, None, {'stamp_s': stamp})),
            patch.object(robot, '_gimbal_status', return_value={}),
            patch.object(self.tele._pose_updated, 'wait', side_effect=signal_wait),
        ):
            self.assertNotIn('capture_pose', robot.camera()[2])
            self.assertFalse(waiting.is_set())
            worker = threading.Thread(target=deliver)
            worker.start()
            meta = robot.camera(sync_pose=True)[2]
            worker.join(1)
            self.assertTrue(waiting.is_set())
            self.assertAlmostEqual(meta['capture_pose']['navigation_z_m'], 0.05)
            self.assertEqual(meta['capture_pose']['position'][2], 0.0)
            self.assertIn('pose_wait_ms', meta)

    def test_pose_wait_timeout_does_not_substitute_live_height_or_cross_epochs(self):
        self.tick(0.08)
        self.tele.wait_for_capture(10.03, 0, vision=True, timeout_s=0.001)
        self.assertIsNone(self.tele.mapping_pose(10.03, 0))
        with patch.object(self.tele._pose_updated, 'wait', side_effect=AssertionError):
            self.tele.wait_for_capture(10.03, 0, vision=False)
            self.tele.wait_for_capture(10.03, 1, vision=True)
        self.assertIsNone(self.tele.observation_pose(10.03, 1))

    def test_invalid_delayed_and_reordered_messages_do_not_change_heading_or_refresh_age(self):
        self.tick(0.4)
        for stamp in (None, 0.0, math.inf, math.nan, 10.5, 9.98, 9.95, 6.0):
            self.vision(stamp, yaw=0.4, z=1.0)
        self.vision(10.3, yaw=math.nan)
        self.vision(10.3, x=math.nan)
        self.vision(10.3, frame='')
        self.assertEqual(self.tele.snapshot()['vision_yaw'], 0.0)
        self.assertEqual(len(self.tele._vision_heights), 1)
        self.tick(0.09)
        snap = self.tele.snapshot()
        self.assertTrue(snap['odom_fresh'])
        self.assertFalse(snap['vision_fresh'])
        self.assertFalse(snap['localisation_ok'])
        self.assertIsNone(snap['vision_height'])

    def test_delayed_first_recovery_does_not_bridge_continuous_odom(self):
        self.assertIsNotNone(self.tele.observation_pose(10.0, 0))
        for _ in range(150):
            self.tick(0.1)
        self.vision(self.ros - 12.968, yaw=0.3)
        self.assertFalse(self.tele.snapshot()['vision_fresh'])
        self.assertEqual(self.tele.localization_frame(), ('world', 0))
        self.vision(self.ros - 0.04, x=-1.7)
        snap = self.tele.snapshot()
        self.assertTrue(snap['vision_fresh'])
        self.assertFalse(snap['localisation_ok'])
        self.assertTrue(snap['jump_recent'])
        self.assertEqual(snap['odom_epoch'], 1)
        self.assertEqual(self.tele.localization_frame(), ('world', 1))
        self.assertIsNone(self.tele.latest_stamped_pose())
        self.assertIsNone(self.tele.observation_pose(10.0, 0))
        self.assertIsNone(self.tele.observation_pose(10.0, 1))
        self.assertIsNone(snap['vision_height'])
        self.tick(0.1)
        self.vision(self.ros - 0.04, x=-1.7)
        height = self.tele.snapshot()['vision_height']
        self.assertEqual(height['epoch'], 1)
        self.assertIsNone(height['stable_z'])
        self.assertIsNone(height['vz_mps'])
        for _ in range(21):
            self.tick(0.1)
            self.vision(self.ros - 0.04, x=-1.7)
        self.assertEqual(self.tele.snapshot()['jumps'], 1)
        self.assertEqual(self.tele.snapshot()['odom_epoch'], 1)
        self.assertTrue(self.tele.snapshot()['localisation_ok'])
        self.assertIsNone(self.tele.mapping_pose(10.0, 0))

    def test_source_gap_alone_breaks_continuity(self):
        self.tick(0.1)
        self.vision(self.ros - 0.35)  # reordered
        self.tick(0.2)
        self.tick(0.19)
        self.vision(self.ros - 0.001)  # .509 source gap, only .49 receipt gap
        self.assertEqual(self.tele.localization_frame()[1], 1)

    def test_receipt_gap_alone_breaks_continuity(self):
        self.tick(0.25)
        self.tick(0.27)
        self.vision(self.ros - 0.2)
        self.assertEqual(self.tele.localization_frame()[1], 1)

    def test_odom_gap_already_fenced_the_epoch(self):
        self.tick(0.65)
        self.assertEqual(self.tele.localization_frame()[1], 1)
        self.vision(self.ros - 0.01)
        self.assertEqual(self.tele.localization_frame()[1], 1)
        self.assertIsNone(self.tele.snapshot()['vision_height']['stable_z'])

    def test_ros_time_and_wall_time_need_not_share_origin(self):
        self.tick(0.2)
        self.vision(self.ros - 0.03, yaw=0.1)
        self.assertTrue(self.tele.snapshot()['vision_fresh'])
        self.assertAlmostEqual(self.tele.snapshot()['heading'], 0.1)
        self.tick(0.1)
        self.vision(self.ros - 0.02, frame='/reset')
        self.assertEqual(self.tele.localization_frame()[1], 1)
        self.assertFalse(self.tele.snapshot()['vision_fresh'])
        self.assertIsNone(self.tele.snapshot()['vision_height'])


if __name__ == '__main__':
    unittest.main()
