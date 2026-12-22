"""SDK contract tests on a fake ROS graph (no drone, no rospy), plus end-to-end tests of the HTTP service,
keyboard teleop and landings on the kinematic fake drone (robot_sdk.sim).

What is asserted comes from the vendor sources (see robot_sdk/owl/topics.py):
  /control cmd = Captain task id (built-in table probed from cmd/*.msg): 20 takeoff, 102 setpoint, 100 stop, 21 landing
  goals are geometry_msgs/PoseStamped on /move_base_simple/goal, frame 'world', published once per target
"""

import math
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_sdk import client as client_mod
from robot_sdk.owl import CameraError, ControlError, OwlRobot, SafetyError, native, topics
from robot_sdk.owl.telemetry import Telemetry
from robot_sdk.server import Service
from robot_sdk.sim import fake_ros, run_sim
from robot_sdk.sim.fake_drone import FakeDrone

GOAL = topics.t('goal')


class Base(unittest.TestCase):
    def setUp(self):
        self.spy = fake_ros.Spy()
        fake_ros.install(self.spy)
        self.robot = OwlRobot(drone_id=0, camera='gimbal', backend='captain').start(wait_odom_s=0)
        self.robot.tele._max_jump_m = (
            1e9  # these fixtures teleport the odom; SimHttpTest keeps the real detector
        )
        self.robot.tele._max_yaw_jump_rad = 1e9
        self.airborne()  # armed, 1 m up, OFFBOARD

    def airborne(self, armed: bool = True, z: float = 1.0, mode: str = 'OFFBOARD'):
        self.spy.px4(mode, armed=armed)
        self.spy.battery(0.9, 15.8)
        self.spy.odom(0.0, 0.0, z, yaw=0.0)
        self.spy.rc()

    def later(self, delay_s: float, fn) -> None:
        threading.Thread(target=lambda: (time.sleep(delay_s), fn()), daemon=True).start()

    def tearDown(self):
        self.robot.close()


class TelemetryTest(Base):
    def test_vision_position_is_independent_of_px4_and_requires_fresh_matching_epoch(self):
        def vision(x, y, z):
            self.robot.tele._cb_vision(
                SimpleNamespace(
                    header=SimpleNamespace(frame_id='world', stamp=self.robot.tele._ros.Time.now()),
                    pose=SimpleNamespace(
                        position=SimpleNamespace(x=x, y=y, z=z),
                        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                    ),
                )
            )

        self.spy.odom(1.0, 2.0, 3.0)
        vision(1.2, 2.3, 3.4)
        s = self.robot.tele.snapshot()
        self.assertEqual(s['position'], [1.0, 2.0, 3.0])
        self.assertEqual(s['vision_height']['position'], (1.2, 2.3, 3.4))
        self.robot.tele._odom_epoch += 1
        self.robot.tele._odom['epoch'] += 1
        self.assertIsNone(self.robot.tele.snapshot()['vision_height'])
        vision(1.4, 2.5, 3.6)
        self.assertEqual(self.robot.tele.snapshot()['vision_height']['position'], (1.4, 2.5, 3.6))
        with patch('robot_sdk.owl.telemetry.time.time', return_value=time.time() + 10):
            self.assertIsNone(self.robot.tele.snapshot()['vision_height'])

    def test_default_ros_node_name_is_per_process(self):
        # a fixed name would let a second OwlRobot process shut this one's node down (ROS master rule)
        import os

        self.assertEqual(self.robot._ros_node_name, f'robot_sdk_owl_0_{os.getpid()}')
        self.assertEqual(OwlRobot(drone_id=1, ros_node_name='fixed')._ros_node_name, 'fixed')

    def test_snapshot_and_units(self):
        self.spy.odom(1.5, -2.0, 3.0, yaw=math.pi / 2, vx=0.5)
        s = self.robot.state()
        self.assertEqual(s['position'], [1.5, -2.0, 3.0])
        self.assertAlmostEqual(s['yaw'], math.pi / 2)
        self.assertAlmostEqual(s['battery_fraction'], 0.9)
        self.assertTrue(s['localisation_ok'])
        self.assertTrue(s['airborne'])
        self.assertEqual(s['kind'], 'owl_quadrotor')
        self.assertTrue(s['captain'])

    def test_stale_odom_is_unhealthy(self):
        self.robot.tele._stale_s = 0.05
        time.sleep(0.1)
        self.assertFalse(self.robot.state()['localisation_ok'])
        with self.assertRaises(SafetyError):
            self.robot.takeoff()
        self.assertEqual(self.spy.control_cmds(), [])  # nothing was sent to the drone

    def test_dead_vision_pose_is_unhealthy_even_with_fresh_odom(self):
        """The MID360 stalled twice in one day: FAST-LIO stops, the EKF keeps dead-reckoning and still
        looks fresh. Without the vision pose every motion must be refused."""
        self.assertTrue(self.robot.state()['localisation_ok'])
        self.robot.tele._stale_s = 0.05
        self.spy.vision_enabled = False
        time.sleep(0.1)
        self.spy.odom(0.1, 0.0, 0.0)  # fresh EKF odom, no vision pose behind it
        s = self.robot.state()
        self.assertTrue(s['odom_fresh'])
        self.assertFalse(s['vision_fresh'])
        self.assertFalse(s['localisation_ok'])
        self.assertIn('vision', Telemetry.why_not_localised(s))
        self.assertEqual(s['heading'], s['yaw'])  # heading falls back to the EKF yaw
        with self.assertRaises(SafetyError):
            self.robot.takeoff()
        self.assertEqual(self.spy.control_cmds(), [])

    def test_extended_state_drives_airborne_and_grounded(self):
        """On the real drone z says nothing about being airborne (the estimate drifts); PX4's land detector does."""
        self.robot.tele._max_jump_m = topics.MAX_JUMP_M
        self.spy.landed(1)
        self.spy.odom(0.0, 0.0, 1.0)
        s = self.robot.state()
        self.assertEqual(
            (s['landed_state'], s['grounded'], s['in_air'], s['airborne']), (1, True, False, False)
        )
        self.spy.landed(2)
        self.spy.odom(0.0, 0.0, 0.0)  # z says "floor", FCU says "flying"
        s = self.robot.state()
        self.assertEqual(
            (s['landed_state'], s['grounded'], s['in_air'], s['airborne']), (2, False, True, True)
        )
        self.assertTrue(self.robot.health()['position_ok'])
        self.spy.landed(0)
        self.assertFalse(
            self.robot.state()['grounded']
        )  # undefined != on ground; only a stale message gives None

    def test_diverged_estimate_refuses_every_motion_and_sends_nothing(self):
        """Bench incident: the vendor estimate ran away to the -1e6 clamp while still publishing at full rate."""
        self.robot.tele._max_jump_m = topics.MAX_JUMP_M
        self.robot.tele._jump_settle_s = 0.05
        self.spy.odom(-275799.0, -97332.0, -1000000.0)
        time.sleep(0.1)  # past the jump settle window: this is a steady lie
        s = self.robot.state()
        self.assertTrue(s['odom_fresh'])
        self.assertFalse(s['localisation_ok'])
        self.assertFalse(s['position_ok'])
        self.assertIn('diverged', Telemetry.why_not_localised(s))
        for call in (
            self.robot.takeoff,
            lambda: self.robot.goto(0.0, 0.0, 1.0),
            lambda: self.robot.rotate(1.0),
        ):
            with self.assertRaises(SafetyError) as cm:
                call()
            self.assertIn('diverged', str(cm.exception))
        with self.assertRaises(ControlError):  # land_smooth: descent skipped, AUTO.LAND sent, then times out
            self.robot.land_smooth(timeout_s=0.3)
        self.assertEqual(
            self.spy.control_cmds()[-1], 21
        )  # landing is never refused: straight to AUTO.LAND even when diverged
        self.assertNotIn(
            topics.ControlCmd.SETPOINT, self.spy.control_cmds()
        )  # ... but nothing that flies a goal was sent

    def test_odom_jump_invalidates_for_the_settle_window_then_holds_mid_motion(self):
        self.robot.tele._max_jump_m = topics.MAX_JUMP_M
        self.robot.tele._jump_settle_s = 0.3
        self.robot.tele._max_yaw_jump_rad = topics.MAX_YAW_JUMP_RAD
        self.spy.odom(0.0, 0.0, 1.0)

        def jump_mid_flight():
            time.sleep(0.15)
            self.spy.odom(12.0, 0.0, 1.0)  # 12 m in one 150 ms sample: the estimate jumped

        threading.Thread(target=jump_mid_flight, daemon=True).start()
        with self.assertRaises(SafetyError) as cm:
            self.robot.goto(2.0, 0.0, 1.0, yaw=0.0, timeout_s=2)
        self.assertIn('jump', str(cm.exception))
        self.assertIn('holding', str(cm.exception))
        self.assertEqual(self.spy.control_cmds()[-1], 100)  # hover() = STOP_TASK
        self.assertTrue(self.robot.state()['jump_recent'])
        self.assertFalse(self.robot.state()['localisation_ok'])
        time.sleep(0.35)
        self.assertFalse(self.robot.state()['jump_recent'])  # settled: usable again
        self.assertTrue(self.robot.state()['localisation_ok'])

    def test_land_smooth_goes_straight_to_autoland_after_a_jump_since_takeoff(self):
        self.robot.tele._max_jump_m = topics.MAX_JUMP_M
        self.robot.ctrl._jumps_at_takeoff = 0
        self.robot.ctrl._ground_z = 0.0
        self.spy.odom(0.0, 0.0, 1.4)
        self.spy.odom(1.5, 0.0, 1.4)  # jump (0 -> 1.5 m in one sample)
        self.assertEqual(self.robot.state()['jumps'], 1)
        self.later(0.15, lambda: self.spy.px4('POSCTL', armed=False))
        r = self.robot.land_smooth(descend_to_m=0.4, timeout_s=3)
        self.assertTrue(r['landed'])
        self.assertEqual(self.spy.control_cmds()[-1], 21)  # AUTO.LAND directly, no descent goal
        self.assertEqual(self.spy.count(GOAL), 0)

    def test_takeoff_progress_watchdog_aborts_when_z_never_rises(self):
        """TJK rule: a takeoff that the estimate cannot see climbing must not keep running."""
        self.robot.tele._max_jump_m = topics.MAX_JUMP_M
        self.spy.px4('POSCTL', armed=False)
        self.spy.odom(0.0, 0.0, 0.0)
        self.robot.tele._jump_settle_s = 0.05
        time.sleep(0.1)  # the fixture drop from 1.0 to 0.0 was a "jump": let it settle
        self.robot.ctrl.takeoff_progress_timeout_s = 0.3
        with self.assertRaises(ControlError) as cm:
            self.robot.takeoff(1.0, timeout_s=3)
        self.assertIn('progress', str(cm.exception))
        self.assertEqual(self.spy.control_cmds()[-1], 100)  # STOP_TASK

    def test_goal_outside_world_limit_is_refused(self):
        self.robot.tele._max_jump_m = topics.MAX_JUMP_M
        with self.assertRaises(SafetyError) as cm:
            self.robot.goto(45.0, 0.0, 1.0, timeout_s=1)
        self.assertIn('world limit', str(cm.exception))
        self.assertEqual(self.spy.count(GOAL), 0)

    def test_health_reports_landed_state_and_divergence(self):
        self.spy.landed(2)
        h = self.robot.health()
        self.assertEqual(
            (h['landed_state'], h['position_ok'], h['jump_recent'], h['localisation_ok']),
            (2, True, False, True),
        )

    def test_diverged_first_odom_is_not_taken_as_floor_reference(self):
        """Service started while the estimate was at the -1e6 clamp: that must not become ground_z forever."""
        spy = fake_ros.Spy()
        fake_ros.install(spy)
        robot = OwlRobot(camera='gimbal').start(wait_odom_s=0)
        try:
            spy.odom(-275799.0, -97332.0, -1000000.0)
            self.assertIsNone(robot.tele.home_z())
            spy.odom(0.1, -0.02, -0.07)
            self.assertAlmostEqual(robot.tele.home_z(), -0.07)
        finally:
            robot.close()
            fake_ros.install(self.spy)  # restore this test's spy for tearDown


class ControlTest(Base):
    def test_takeoff_from_auto_loiter_switches_to_posctl_first(self):
        """Real drone boots into AUTO.LOITER: mavros_controller streams no setpoint there, so Captain's
        ExtTakeOffTask (POSCTL->OFFBOARD loop) never gets past the mode switch. We must put it in POSCTL."""
        self.spy.px4('AUTO.LOITER', armed=False)
        self.spy.odom(0.0, 0.0, 0.0)
        self.robot.tele._stale_s = 5.0  # the real odom streams at 30+ Hz; this fixture does not

        def climb():
            time.sleep(1.3)  # after the 1 s settle inside ensure_posctl
            self.spy.px4('OFFBOARD', armed=True)
            self.spy.odom(0.0, 0.0, 1.0, vz=0.0)

        threading.Thread(target=climb, daemon=True).start()
        r = self.robot.takeoff(1.0, timeout_s=4)
        self.assertEqual(r['ok'], True)
        calls = [c for c in self.spy.service_calls if c[0] == '/mavros/set_mode']
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]['custom_mode'], 'POSCTL')
        self.assertEqual(
            self.spy.control_cmds()[0], topics.ControlCmd.TAKEOFF
        )  # TAKEOFF only after the mode switch

    def test_takeoff_in_posctl_does_not_touch_set_mode(self):
        self.spy.px4('POSCTL', armed=False)
        self.spy.odom(0.0, 0.0, 0.0)
        self.later(0.1, lambda: (self.spy.px4('OFFBOARD', armed=True), self.spy.odom(0.0, 0.0, 1.0, vz=0.0)))
        self.robot.takeoff(1.0, timeout_s=3)
        self.assertEqual([c for c in self.spy.service_calls if c[0] == '/mavros/set_mode'], [])

    def test_takeoff_cmd_132_then_trims_height_with_one_goal(self):
        self.airborne(armed=False, z=0.0, mode='POSCTL')
        self.later(0.05, lambda: self.airborne(True, 1.0))  # Captain: OFFBOARD, armed, hover height
        self.later(0.3, lambda: self.airborne(True, 1.5))  # goal at 1.5 m reached
        r = self.robot.takeoff(1.5)
        self.assertEqual(r['ok'], True)
        self.assertEqual(r['height_m'], 1.5)
        self.assertEqual(self.spy.control_cmds()[0], topics.ControlCmd.TAKEOFF)
        self.assertIn(topics.ControlCmd.SETPOINT, self.spy.control_cmds())
        goal = self.spy.last(GOAL)
        self.assertAlmostEqual(goal.pose.position.z, 1.5)
        self.assertEqual(goal.header.frame_id, 'world')
        self.assertEqual(self.spy.count(GOAL), 1)  # one goal, not a stream

    def test_goto_publishes_goal_then_135_once_and_arrives(self):
        self.later(0.3, lambda: self.airborne(True, 1.0) or self.spy.odom(3.0, 2.0, 1.0))
        r = self.robot.goto(3.0, 2.0, 1.0, yaw=0.0, timeout_s=5)
        self.assertEqual(r['target'], [3.0, 2.0, 1.0])
        self.assertEqual(self.spy.count(GOAL), 1)
        order = self.spy.order()
        self.assertLess(order.index(GOAL), len(order) - 1)  # goal first ...
        self.assertEqual(order[-1], '/control')  # ... then the task cmd
        self.assertEqual(self.spy.control_cmds()[-1], topics.ControlCmd.SETPOINT)
        goal = self.spy.last(GOAL)
        self.assertEqual(goal.header.frame_id, 'world')
        self.assertEqual((goal.pose.position.x, goal.pose.position.y, goal.pose.position.z), (3.0, 2.0, 1.0))
        self.assertAlmostEqual(goal.pose.orientation.w, 1.0)
        self.assertEqual(goal.header.seq, 0)

    def test_goal_without_yaw_holds_heading_and_seq_increments(self):
        self.spy.odom(0.0, 0.0, 1.0, yaw=math.pi / 2)
        self.robot.set_goal(1.0, 1.0, 1.0)
        g = self.robot.ctrl.current_goal()
        self.assertAlmostEqual(g['yaw'], math.pi / 2)  # not snapped to 0
        self.assertAlmostEqual(self.spy.last(GOAL).pose.orientation.z, math.sin(math.pi / 4))
        self.robot.set_goal(2.0, 2.0, 1.0, yaw=0.0, restart=False)
        self.assertEqual(self.spy.last(GOAL).header.seq, 1)
        self.assertEqual(self.spy.control_cmds(), [topics.ControlCmd.SETPOINT])  # restart=False: goal only

    def test_goto_refuses_when_not_airborne_or_low_battery(self):
        self.airborne(armed=False, z=0.0, mode='POSCTL')
        with self.assertRaises(SafetyError):
            self.robot.goto(1, 1)
        self.airborne(True, 1.0)
        self.spy.battery(0.1, 14.0)
        with self.assertRaises(SafetyError):
            self.robot.goto(1, 1)
        self.assertEqual(self.spy.count(GOAL), 0)

    def test_goto_timeout_holds_and_raises(self):
        with self.assertRaises(ControlError):
            self.robot.goto(5.0, 5.0, 1.0, timeout_s=0.3)
        self.assertEqual(self.spy.control_cmds()[-1], 100)  # STOP_TASK sent
        self.assertIsNone(self.robot.ctrl.current_goal())

    def test_rotate_and_move_by_body_frame(self):
        seen = {}

        def answer():
            g = self.robot.ctrl.current_goal()
            seen['goal'] = dict(g)
            self.spy.odom(g['x'], g['y'], g['z'], yaw=g['yaw'] or 0.0)

        self.later(0.3, answer)
        self.robot.move_by(3.0, 2.0)  # body: forward 3, left 2, yaw 0 -> world (3, 2)
        self.assertAlmostEqual(seen['goal']['x'], 3.0)
        self.assertAlmostEqual(seen['goal']['y'], 2.0)
        self.spy.odom(3.0, 2.0, 1.0, yaw=math.pi / 2)
        self.later(
            0.3, lambda: self.spy.odom(3.0, 3.0, 1.0, yaw=math.pi / 2)
        )  # forward 1 at yaw 90 -> world y + 1
        self.robot.move_by(1.0, 0.0)
        self.assertAlmostEqual(self.robot.ctrl.current_goal()['y'], 3.0)

    def test_hover_publishes_stop_task_and_returns_immediately(self):
        self.robot.set_goal(2.0, 2.0)
        t0 = time.monotonic()
        r = self.robot.hover()
        self.assertLess(time.monotonic() - t0, 0.2)
        self.assertEqual(self.spy.control_cmds()[-1], 100)
        self.assertIsNone(self.robot.ctrl.current_goal())
        self.assertEqual(r['ok'], True)
        self.robot.set_goal(3.0, 3.0)  # a new goal restarts the task
        self.assertEqual(self.spy.control_cmds()[-1], topics.ControlCmd.SETPOINT)

    def test_land_waits_for_disarm(self):
        self.later(0.1, lambda: self.spy.px4('POSCTL', armed=False))
        r = self.robot.land(timeout_s=3)
        self.assertEqual(self.spy.control_cmds()[-1], 21)
        self.assertTrue(r['landed'])
        self.assertEqual(r['mode'], 'POSCTL')

    def test_land_timeout_is_an_error_not_silence(self):
        with self.assertRaises(ControlError):
            self.robot.land(timeout_s=0.2)
        self.assertEqual(self.spy.control_cmds()[-1], 21)

    def test_land_smooth_descends_under_position_control_then_lands(self):
        self.robot.ctrl._ground_z = 0.0  # fixture floor is world z = 0
        self.spy.odom(0.0, 0.0, 1.4)

        def answer():
            time.sleep(0.2)
            g = self.robot.ctrl.current_goal()
            self.assertAlmostEqual(g['z'], 0.4)
            self.spy.odom(0.0, 0.0, 0.4)
            time.sleep(0.2)
            self.spy.px4('POSCTL', armed=False)

        threading.Thread(target=answer, daemon=True).start()
        r = self.robot.land_smooth(descend_to_m=0.4, timeout_s=5)
        cmds = self.spy.control_cmds()
        self.assertEqual(cmds[-2:], [topics.ControlCmd.SETPOINT, topics.ControlCmd.LAND])
        self.assertTrue(r['landed'])

    def test_gimbal_delta_from_launch_default(self):
        self.robot.set_gimbal(math.radians(30))  # init_pitch is 20 deg, positive = down
        self.assertAlmostEqual(math.degrees(self.spy.last('/captain/delta_pitch').data), 10.0, places=6)
        self.robot.set_gimbal(math.radians(-10))
        self.assertAlmostEqual(math.degrees(self.spy.last('/captain/delta_pitch').data), -40.0, places=6)
        with self.assertRaises(ControlError):
            self.robot.set_gimbal(math.radians(120))  # outside [-20, 90] deg


class GroundReferenceTest(Base):
    """The vendor z estimate drifts (bench: 1.7 m in 50 min, drone untouched). Heights that mean
    "above the ground" must be relative to the take-off z, not to world z = 0."""

    def test_takeoff_records_ground_z_and_airborne_follows_it(self):
        self.spy.px4('POSCTL', armed=False)
        self.spy.odom(0.0, 0.0, 1.68)  # drifted world z while sitting on the floor
        self.robot.tele._home_z = 1.0  # process started earlier, lower drift
        self.assertTrue(self.robot.state()['airborne'])  # Telemetry alone still thinks "1.0 -> 1.68 = up"

        def climb():
            time.sleep(0.1)
            self.spy.px4('OFFBOARD', armed=True)
            self.spy.odom(0.0, 0.0, 2.68, vz=0.0)

        threading.Thread(target=climb, daemon=True).start()
        self.robot.takeoff(1.0, timeout_s=3)
        self.assertAlmostEqual(self.robot.ctrl.ground_z, 1.68)
        self.assertTrue(self.robot.state()['airborne'])
        self.spy.px4('POSCTL', armed=False)
        self.spy.odom(0.0, 0.0, 1.68)
        self.assertFalse(self.robot.state()['airborne'])  # back on the (drifted) floor: not airborne

    def test_land_smooth_targets_ground_plus_offset_not_world_zero(self):
        self.robot.ctrl._ground_z = 1.7
        self.spy.odom(0.0, 0.0, 2.7)
        seen = []

        def answer():
            time.sleep(0.2)
            seen.append(self.robot.ctrl.current_goal())
            self.spy.odom(0.0, 0.0, 2.1)
            time.sleep(0.2)
            self.spy.px4('POSCTL', armed=False)

        threading.Thread(target=answer, daemon=True).start()
        self.robot.land_smooth(descend_to_m=0.4, timeout_s=5)
        self.assertAlmostEqual(seen[0]['z'], 2.1)  # 1.7 + 0.4, never 0.4 (1.3 m below the floor)

    def test_teleop_height_limits_follow_ground_reference(self):
        from robot_sdk.teleop import Teleop

        self.robot.ctrl._ground_z = 1.7
        self.spy.odom(0.0, 0.0, 2.7)
        alive = threading.Event()

        def refresh():  # keep odom fresh like the real drone does
            while not alive.wait(0.1):
                self.spy.odom(0.0, 0.0, 2.7)

        threading.Thread(target=refresh, daemon=True).start()
        teleop = Teleop(
            self.robot,
            threading.Lock(),
            rate_hz=50.0,
            speed_mps=1.0,
            max_lead_m=0.5,
            max_height_m=3.0,
            min_height_m=0.3,
        )
        t_end = time.monotonic() + 1.5
        while time.monotonic() < t_end:
            teleop.update(['f'])  # hold "down" long enough to hit the floor limit
            time.sleep(0.02)
        self.assertAlmostEqual(teleop.status()['target']['z'], 2.0, places=1)  # 1.7 + 0.3
        t_end = time.monotonic() + 10.0
        while (
            time.monotonic() < t_end and teleop.status()['target']['z'] < 4.69
        ):  # ticks are slower than rate on Windows
            teleop.update(['r'])  # hold "up" long enough to hit the ceiling
            time.sleep(0.02)
        self.assertAlmostEqual(teleop.status()['target']['z'], 4.7, places=1)  # 1.7 + 3.0
        teleop.stop()
        alive.set()


class CameraTest(Base):
    def test_grab_rgb_and_stale(self):
        self.spy.image()
        rgb, depth, meta = self.robot.camera()
        self.assertEqual(rgb.shape[2], 3)  # FakeDrone streams 320x180 at 5 Hz; the 8x6 injection races it
        self.assertGreater(rgb.shape[0], 0)
        self.assertIsNone(depth)
        self.assertEqual(meta['topic'], topics.t('camera_gimbal'))
        self.robot.cam.stale_s = 0.05
        time.sleep(0.1)
        with self.assertRaises(CameraError):
            self.robot.camera()


class SimHttpTest(unittest.TestCase):
    """Real HTTP service + real SDK on the kinematic fake drone (robot_sdk.sim)."""

    @classmethod
    def setUpClass(cls):
        cls.srv, cls.robot, cls.drone, cls.spy = run_sim.build(
            port=0,
            token='secret',
            teleop_cfg={'rate_hz': 10.0, 'speed_mps': 1.0, 'deadman_s': 0.5, 'max_lead_m': 0.5},
        )
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.drone.stop()
        cls.robot.close()

    def setUp(self):
        self.spy.image()
        c = self.client()
        if not c.state()['armed']:
            done = c.takeoff(1.0, wait=15)
            self.assertEqual(done['status'], 'done', done)

    def client(self, token='secret'):
        return client_mod.RobotClient('127.0.0.1', self.port, token=token)

    def test_auth(self):
        with self.assertRaises(client_mod.RobotClientError) as cm:
            self.client('nope').health()
        self.assertEqual(cm.exception.status, 401)

    def test_page_served_without_auth(self):
        html = urllib.request.urlopen(f'http://127.0.0.1:{self.port}/', timeout=3).read().decode('utf-8')
        self.assertIn('/teleop', html)
        self.assertIn('land_smooth', html)

    def test_gimbal_fault_blocks_agent_images_but_keeps_operator_preview(self):
        agent = self.client()
        agent.agent_run = 'camera-test'
        fault = dict(fault='pitch_out_of_range', measured_pitch=math.radians(126.5), feedback_fresh=True)
        with patch.object(self.robot.ctrl, 'gimbal_status', return_value=fault):
            jpeg, meta = self.client().camera_jpeg()
            self.assertTrue(jpeg)
            self.assertEqual(meta['gimbal'], fault)
            with self.assertRaisesRegex(client_mod.RobotClientError, '126.5°'):
                agent.camera_jpeg()
            fault.update(fault='feedback_stale', measured_pitch=None, feedback_fresh=False)
            with self.assertRaisesRegex(client_mod.RobotClientError, '云台反馈失效'):
                agent.camera_jpeg()
        self.assertTrue(agent.camera_jpeg()[0])

    def test_pose_wait_is_requested_by_the_agent_only(self):
        with patch.object(self.robot, 'camera', wraps=self.robot.camera) as camera:
            self.client().camera_jpeg()
            self.assertNotIn('sync_pose', camera.call_args.kwargs)
            self.client().camera_jpeg(sync_pose=True)
            self.assertTrue(camera.call_args.kwargs['sync_pose'])

    def test_health_state_camera_takeoff(self):
        c = self.client()
        h = c.health()
        self.assertTrue(h['ok'])
        self.assertEqual(h['kind'], 'owl_quadrotor')
        self.assertTrue(h['captain'])
        s = c.state()
        self.assertTrue(s['armed'])
        self.assertAlmostEqual(s['position'][2], 1.0, places=1)
        self.assertAlmostEqual(s['battery_voltage'], 15.8)
        self.assertAlmostEqual(s['battery_fraction'], 0.9)
        rgb, depth, meta = c.camera()
        self.assertEqual(rgb.shape[2], 3)  # FakeDrone streams 320x180 at 5 Hz; the 8x6 injection races it
        self.assertGreater(rgb.shape[0], 0)
        self.assertIsNone(depth)
        self.assertEqual(meta['topic'], topics.t('camera_gimbal'))
        self.assertEqual(
            [c[1].get('custom_mode') for c in self.spy.service_calls if c[0] == '/mavros/set_mode'][0],
            'OFFBOARD',
        )  # native: OFFBOARD then arm
        self.assertTrue(
            self.spy.service_calls[[c[0] for c in self.spy.service_calls].index('/mavros/cmd/arming')][1][
                'value'
            ]
        )

    def test_goto_over_http_moves_fake_drone(self):
        c = self.client()
        r = c.goto(0.8, 0.0, 1.0, yaw=0.0, wait=10)
        self.assertEqual(r['status'], 'done', r)
        x, y, z = c.state()['position']  # arrival radius is 0.3 m
        self.assertAlmostEqual(x, 0.8, delta=0.35)
        self.assertAlmostEqual(y, 0.0, delta=0.1)
        self.assertAlmostEqual(z, 1.0, delta=0.1)
        self.assertGreaterEqual(x, 0.45)

    def test_keyboard_hold_moves_release_stops(self):
        c = self.client()
        x0 = c.state()['position'][0]
        t0 = time.monotonic()
        st = {}
        while time.monotonic() - t0 < 1.0:  # hold 'w' for 1 s at 10 Hz
            st = c.teleop(['w'])
            time.sleep(0.1)
        self.assertTrue(st['active'])
        self.assertEqual(st['keys'], ['forward'])
        x1 = c.state()['position'][0]
        self.assertGreater(x1 - x0, 0.6)  # ~1 m/s
        self.assertLess(x1 - x0, 1.6)
        st = c.teleop([])  # release -> hold at once
        self.assertFalse(st['active'])
        self.assertEqual(st['last_stop'], 'keys released')
        self.assertFalse(self.robot.ctrl.current_goal())  # released -> goal cleared, reference holds
        x2 = c.state()['position'][0]
        time.sleep(0.4)
        self.assertAlmostEqual(c.state()['position'][0], x2, delta=0.05)
        self.assertEqual(len(self.drone.goal), 4)

    def test_keyboard_up_and_down_and_yaw(self):
        c = self.client()
        for _ in range(6):
            c.teleop(['r'])
            time.sleep(0.1)
        c.teleop([])
        z1 = c.state()['position'][2]
        self.assertGreater(z1, 1.3)
        self.assertLessEqual(z1, 3.0 + 1e-6)
        yaw0 = c.state()['yaw']
        # The HTTP client and teleop stream have independent tick phases. Keep the
        # input active until the measured turn, with a bounded failure deadline.
        deadline = time.monotonic() + 1.5
        while c.state()['yaw'] - yaw0 > -0.25 and time.monotonic() < deadline:
            c.teleop(['e'])
            time.sleep(0.1)
        c.teleop([])
        self.assertLess(c.state()['yaw'] - yaw0, -0.2)  # turned right = clockwise = yaw decreases
        for _ in range(4):
            c.teleop(['f'])
            time.sleep(0.1)
        c.teleop([])
        self.assertLess(c.state()['position'][2], z1)

    def test_keyboard_deadman_holds_without_updates(self):
        c = self.client()
        c.teleop(['d'])
        time.sleep(1.2)  # no updates -> deadman after 0.5 s
        st = self.srv.RequestHandlerClass.svc.teleop.status()
        self.assertFalse(st['active'])
        self.assertTrue(st['last_stop'].startswith('deadman'), st)
        x = c.state()['position'][0]
        time.sleep(0.3)
        self.assertAlmostEqual(c.state()['position'][0], x, delta=0.05)

    def test_teleop_and_goto_are_mutually_exclusive(self):
        c = self.client()
        c.teleop(['w'])
        with self.assertRaises(client_mod.RobotClientError) as cm:
            c.command('goto', x=0.0, y=0.0, z=1.0)
        self.assertIn('another motion', str(cm.exception))
        self.assertEqual(c.hover()['status'], 'done')  # hover interrupts teleop
        st = c.teleop(['w'])
        self.assertTrue(st['active'])
        with self.assertRaises(client_mod.RobotClientError):
            c.command('takeoff', height_m=1.0)

    def test_land_smooth_api(self):
        c = self.client()
        r = c.land_smooth(descend_to_m=0.4, wait=30)
        self.assertEqual(r['status'], 'done', r)
        self.assertTrue(r['result']['landed'])
        s = c.state()
        self.assertFalse(s['armed'])
        self.assertAlmostEqual(s['position'][2], 0.0, delta=0.05)
        modes = [c[1].get('custom_mode') for c in self.spy.service_calls if c[0] == '/mavros/set_mode']
        self.assertEqual(modes[-1], 'AUTO.LAND')  # descent under position control, then AUTO.LAND
        self.assertEqual(self.drone.state()['mode'], 'POSCTL')


class ServiceUnitTest(Base):
    def test_teleop_refuses_on_ground(self):
        self.airborne(armed=False, z=0.0, mode='POSCTL')
        svc = Service(self.robot, 't')
        with self.assertRaises(SafetyError):
            svc.teleop.update(['w'])
        self.assertFalse(svc.teleop.active)
        self.assertFalse(svc.motion_lock.locked())  # lock released on failure
        self.assertEqual(self.spy.count(GOAL), 0)

    def test_unknown_op(self):
        svc = Service(self.robot, 't')
        with self.assertRaises(ControlError):
            svc.submit('dance', {})

    def test_agent_can_confirm_px4_autoland_but_cannot_start_a_smooth_descent(self):
        self.airborne(mode='AUTO.LAND')
        svc = Service(self.robot, 't')
        owner = 'b' * 32
        svc.operator.owner, svc.operator.phase = owner, 'running'
        with self.assertRaisesRegex(SafetyError, 'left OFFBOARD'):
            svc.submit('land_smooth', {}, owner=owner)
        with patch.object(self.robot, 'land', return_value={'landed': True}) as land:
            job = svc.submit('land', {}, owner=owner)
            svc.wait(job, 2)
        self.assertEqual(job.status, 'done')
        self.assertIs(svc.operator.landing_job, job)
        land.assert_called_once()


class PhysicalVelocityTest(unittest.TestCase):
    def state(self, z=0.75, vz=0, bias=-0.17):
        return dict(
            position=(0, 0, z - 0.10),
            velocity=(0, 0, vz + bias),
            armed=True,
            mode='OFFBOARD',
            odom_fresh=True,
            localisation_ok=True,
            vision_height=dict(frame='world', epoch=1, z=z, vz_mps=vz, stable_z=0.0),
        )

    def control(self):
        control = native.NativeControl(SimpleNamespace(), flight_height_reference='vision')
        control._vision_ground = ('world', 1, 0.0)
        control._ground_z = 0.0
        return control

    def test_velocity_bias_cannot_saturate_the_physical_height_loop(self):
        # ULog556: position offset -0.10 m, EKF velocity offset -0.17 m/s,
        # MPC_Z_P=1. The velocity loop follows a biased estimate, not dz/dt.
        peaks = []
        for adapted in (False, True):
            control = self.control()
            z, vz, peak, now = 0.75, 0.0, 0.75, 0.0
            with patch.object(native.time, 'monotonic', side_effect=lambda: now):
                for _ in range(600):
                    state = self.state(z, vz)
                    # Include a planner handover with a small upward reference/feed-forward.
                    ref, ff = (0.81, 0.07) if 2 <= now < 3 else (0.75, 0.0)
                    command = control._physical_altitude_command(
                        ref,
                        state['vision_height'],
                        0.05,
                        controller_z=state['position'][2] if adapted else None,
                    )
                    correction = control._height_velocity_correction(state) if adapted else 0.0
                    desired = command - state['position'][2] + ff + correction + 0.17
                    vz += (desired - vz) * 0.05 / 0.25
                    z += vz * 0.05
                    peak = max(peak, z)
                    now += 0.05
            peaks.append(peak)
            if adapted:
                self.assertLess(abs(z - 0.75), 0.01)
                self.assertLess(abs(control._z_trim), native.PHYSICAL_ALT_TRIM_M)
            else:
                self.assertGreater(z - 0.75, 0.08)
        self.assertGreater(peaks[0], 0.90)
        self.assertLess(peaks[1], 0.90)

    def test_height_datum_change_does_not_consume_control_trim(self):
        control = self.control()
        now, z, vz = 0.0, 0.75, 0.0
        with patch.object(native.time, 'monotonic', side_effect=lambda: now):
            for _ in range(600):
                state = self.state(z, vz)
                # Global record mode can legitimately see a datum difference > 0.18 m.
                offset = -0.10 if now < 10 else 0.33
                state['position'] = (0, 0, z + offset)
                command = control._physical_altitude_command(
                    0.75, state['vision_height'], 0.05, controller_z=state['position'][2]
                )
                correction = control._height_velocity_correction(state)
                desired = command - state['position'][2] + correction + 0.17
                vz += (desired - vz) * 0.05 / 0.25
                z += vz * 0.05
                now += 0.05
                self.assertLess(abs(z - 0.75), 0.10)
        self.assertLess(abs(z - 0.75), 0.005)
        self.assertLess(abs(control._z_trim), 0.01)

    def test_correction_is_bounded_slew_limited_and_cleared_on_invalid_state(self):
        control = self.control()
        now = 0.0
        with patch.object(native.time, 'monotonic', side_effect=lambda: now):
            for bias in (-2.0, 2.0):
                previous = control._height_velocity_bias
                for _ in range(240):
                    now += 0.05
                    value = control._height_velocity_correction(self.state(bias=bias))
                    self.assertLessEqual(abs(value), 0.25)
                    self.assertLessEqual(abs(value - previous), 0.012501)
                    previous = value
                self.assertAlmostEqual(value, math.copysign(0.25, bias), delta=0.0003)
            for change in (
                {'armed': False},
                {'mode': 'AUTO.LAND'},
                {'odom_fresh': False},
                {'vision_height': None},
                {'localisation_ok': False},
            ):
                state = self.state()
                state.update(change)
                control._height_velocity_bias = 0.2
                self.assertEqual(control._height_velocity_correction(state), 0.0)
            state = self.state()
            state['vision_height']['epoch'] = 2
            self.assertEqual(control._height_velocity_correction(state), 0.0)
            self.assertEqual(control._height_velocity_correction(self.state(), position_control=False), 0.0)
            control.flight_height_reference = 'odometry'
            self.assertEqual(control._height_velocity_correction(self.state()), 0.0)

    def test_real_vertical_motion_is_not_treated_as_a_changing_velocity_bias(self):
        # Flight 04: ~3 cm oscillation at 0.6-0.7 Hz. The LiDAR velocity is a
        # trailing finite difference, so it lags the same physical motion in
        # the instantaneous EKF velocity. Only the steady -0.17 m/s bias should
        # reach the feed-forward; the old slew limiter passed this oscillation.
        control = self.control()
        now, corrections = 0.0, []
        omega = 2 * math.pi * 0.65

        def height(t):
            return 0.75 + 0.03 * math.sin(omega * t)

        with patch.object(native.time, 'monotonic', side_effect=lambda: now):
            for _ in range(800):
                state = self.state(height(now), 0.03 * omega * math.cos(omega * now))
                state['vision_height']['z'] = height(now - 0.1)
                state['vision_height']['vz_mps'] = (height(now - 0.1) - height(now - 0.5)) / 0.4
                correction = control._height_velocity_correction(state)
                if now > 20:
                    corrections.append(correction)
                now += 0.05
        self.assertAlmostEqual(sum(corrections) / len(corrections), -0.17, delta=0.01)
        self.assertLess(math.sqrt(sum((v + 0.17) ** 2 for v in corrections) / len(corrections)), 0.018)

    def test_height_hold_settles_with_delayed_vision_and_motor_response(self):
        # A bounded sensitivity model, not a real-aircraft acceptance test.
        # Logged PX4 gains: position P=1, velocity P=5/I=2/D=0. Include the
        # 10 Hz observations and trailing derivative absent from the ideal
        # plant tests above; the old adapter sustains an oscillation here.
        for vision_delay, motor_tau in ((0.05, 0.05), (0.15, 0.15)):
            with self.subTest(vision_delay=vision_delay, motor_tau=motor_tau):
                control = self.control()
                z, vz, acc, integral, now = 0.75, 0.0, 0.0, 0.0, 0.0
                history, dt = [], 0.005
                with patch.object(native.time, 'monotonic', side_effect=lambda: now):
                    for i in range(6000):
                        now = i * dt
                        history.append(z)
                        if i % 20 == 0:
                            measured = history[max(0, i - round(vision_delay / dt))]
                            earlier = history[max(0, i - round((vision_delay + 0.4) / dt))]
                            state = self.state(z, vz)
                            state['vision_height'].update(z=measured, vz_mps=(measured - earlier) / 0.4)
                        if i % 10 == 0:
                            command = control._physical_altitude_command(
                                0.75, state['vision_height'], 0.05, controller_z=state['position'][2]
                            )
                            correction = control._height_velocity_correction(state)
                        error = command - (z - 0.1) + correction - (vz - 0.17)
                        integral = max(-1.0, min(1.0, integral + 2.0 * error * dt))
                        acc += (5.0 * error + integral - acc) * dt / motor_tau
                        vz += acc * dt
                        z += vz * dt
                settled = history[-2000:]
                self.assertLess(max(history), 0.9)
                self.assertLess(max(settled) - min(settled), 0.02)
                self.assertAlmostEqual(sum(settled) / len(settled), 0.75, delta=0.01)


class TakeoffStabilityTest(unittest.TestCase):
    def replay(
        self,
        motion,
        *,
        timeout_s=16,
        frozen_odometry=False,
        vision=False,
        target=0.9,
        control_options=None,
        vision_bias=0.0,
        controller_velocity_bias=None,
        horizontal=None,
    ):
        clock = SimpleNamespace(now=0.0, armed_at=None, mode='POSCTL')
        self.takeoff_commands = []

        def sleep(seconds):
            if control._hold is not None:
                self.takeoff_commands.append((clock.now, control._hold['z'], snapshot()['position'][2]))
            clock.now += seconds

        def snapshot():
            armed = clock.armed_at is not None
            altitude, vertical_speed = motion(clock.now - clock.armed_at) if armed else (0.0, 0.0)
            state = {
                'position': (0.0, 0.0, altitude if not vision else max(0.09, altitude - 0.07 + vision_bias)),
                'velocity': (
                    0.0,
                    0.0,
                    vertical_speed
                    + (
                        controller_velocity_bias(clock.now - clock.armed_at)
                        if armed and controller_velocity_bias
                        else 0.0
                    ),
                ),
                'mode': clock.mode,
                'armed': armed,
                't': 1.0 if frozen_odometry else clock.now,
                'heading': 0.0,
                'localisation_ok': True,
                'in_air': altitude > 0.3,
            }
            if vision:
                state['vision_height'] = {
                    'z': altitude - 0.07,
                    'frame': 'world',
                    'epoch': 1,
                    'stamp_s': 1.0 + clock.now,
                    'stable_z': -0.07,
                    'vz_mps': vertical_speed,
                }
            if horizontal:
                x, vx = horizontal(clock.now - clock.armed_at) if armed else (0.0, 0.0)
                state.update(
                    position=(x, 0.0, state['position'][2]),
                    odom_stamp_s=1.0 + clock.now,
                    odom_frame='world',
                    odom_epoch=1,
                    grounded=not armed,
                )
                state['vision_height']['position'] = (vx, 0.0, altitude - 0.07)
            return state

        control = native.NativeControl(
            SimpleNamespace(snapshot=snapshot),
            flight_height_reference='vision' if vision else 'odometry',
            **(control_options or {}),
        )
        self.control, self.clock = control, clock

        def set_mode(mode, **_):
            clock.mode = mode

        def arm(value):
            clock.armed_at = clock.now if value else None

        with (
            patch.object(native, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep)),
            patch.object(control, '_guard'),
            patch.object(control, '_warm', return_value=True),
            patch.object(control, '_foreign_stream_during', return_value=0),
            patch.object(control, '_scan_conflicts'),
            patch.object(control, '_set_mode', side_effect=set_mode),
            patch.object(control, '_arm', side_effect=arm),
        ):
            return control.takeoff(target, timeout_s=timeout_s)

    def test_horizontal_settle_requires_both_positions_even_when_reported_speed_is_zero(self):
        opts = dict(vision=True, control_options={'horizontal_velocity_compensation': True})

        def climb(t):
            return min(0.9, 0.3 * t), 0.3 if t < 3.0 else 0.0

        result = self.replay(climb, horizontal=lambda t: (0.0, 0.05 if 3.3 < t < 4.1 else 0.0), **opts)
        self.assertGreater(self.clock.now - self.clock.armed_at, 5.0)
        self.assertEqual(result['xy_spread_m'], 0.0)
        with self.assertRaisesRegex(SafetyError, 'horizontal hold did not settle.*AUTO.LAND'):
            self.replay(climb, horizontal=lambda t: (0.07, 0.07), **opts)
        self.assertEqual(self.clock.mode, 'AUTO.LAND')

    def test_takeoff_drift_trips_on_either_source_before_settle_timeout(self):
        for breach in ((0.043, 0.121), (0.12, 0.04)):
            with self.assertRaisesRegex(SafetyError, 'horizontal drift limit.*AUTO.LAND engaged'):
                self.replay(
                    lambda t: (min(0.9, 0.3 * t), 0.3 if t < 3.0 else 0.0),
                    horizontal=lambda t: (0.04, 0.11) if t < 3.6 else breach,
                    vision=True,
                    control_options={'horizontal_velocity_compensation': True},
                )
            self.assertLess(self.clock.now - self.clock.armed_at, 3.7)
            self.assertEqual(self.clock.mode, 'AUTO.LAND')

    def test_horizontal_warn_continues_after_height_settles_and_retains_hard_guards(self):
        opts = dict(
            vision=True,
            control_options={
                'horizontal_velocity_compensation': True,
                'takeoff_horizontal_stability_action': 'warn',
            },
        )

        def climb(t):
            return min(0.9, 0.3 * t), 0.3 if t < 3.0 else 0.0

        # Flight 066a92cc ended with 1.8 cm / 9.8 cm offsets at 0.898 m.
        with self.assertLogs(native.LOGGER, level='WARNING'):
            result = self.replay(climb, horizontal=lambda t: (0.018, 0.098), **opts)
        self.assertTrue(result['ok'])
        self.assertEqual(result['xy_stability_action'], 'warn')
        self.assertFalse(result['xy_stability_ready'])
        self.assertIn('continuing', result['xy_warning'])
        self.assertLess(self.clock.now - self.clock.armed_at, 4.0)
        self.assertEqual(self.clock.mode, 'OFFBOARD')
        self.assertEqual((self.control._hold['x'], self.control._hold['y']), (0.0, 0.0))

        # Horizontal warning must not trigger LAND while height is still settling.
        with self.assertLogs(native.LOGGER, level='WARNING'):
            result = self.replay(
                lambda t: (min(0.9, 0.3 * t), 0.3 if t < 3.0 else (0.11 if t < 9.0 else 0.0)),
                horizontal=lambda t: (0.04, 0.09 + 0.015 * math.sin(8 * t)),
                **opts,
            )
        self.assertGreater(self.clock.now - self.clock.armed_at, 9.0)
        self.assertIn('xy_warning', result)
        for xy in ((0.121, 0.04), (0.04, 0.121)):
            with self.assertRaisesRegex(SafetyError, 'horizontal drift limit.*AUTO.LAND engaged'):
                self.replay(climb, horizontal=lambda t: xy, **opts)
        with self.assertRaisesRegex(SafetyError, 'altitude overshoot.*AUTO.LAND engaged'):
            self.replay(lambda t: (min(1.42, 0.4 * t), 0.0), horizontal=lambda t: (0.02, 0.09), **opts)
        with self.assertRaisesRegex(SafetyError, 'invalid takeoff horizontal position.*AUTO.LAND'):
            self.replay(climb, horizontal=lambda t: (float('nan'), 0.09), **opts)

    def test_horizontal_warning_only_after_recent_dual_recovery(self):
        opts = dict(vision=True, control_options={'horizontal_velocity_compensation': True})

        def climb(t):
            return min(0.9, 0.3 * t), 0.3 if t < 3.0 else 0.0

        def observed():
            status = original(self.control._horizontal_compensation)
            return dict(
                status,
                status='observed',
                aligned_stamp_s=1.0 + self.clock.now,
                aligned_lio_minus_px4_m=(0.0, 0.0),
            )

        original = native.HoverCompensation.status
        with patch.object(native.HoverCompensation, 'status', side_effect=observed):
            with self.assertLogs(native.LOGGER, level='WARNING'):
                result = self.replay(
                    climb, horizontal=lambda t: (0.065, 0.065) if t < 7.2 else (0.025, 0.025), **opts
                )
            self.assertIn('xy_warning', result)
            self.assertEqual(self.clock.mode, 'OFFBOARD')
            for xy in (lambda t: (0.043, 0.111), lambda t: (0.07, 0.07) if t < 7.5 else (0.02, 0.02)):
                with self.assertRaisesRegex(SafetyError, 'horizontal hold did not settle.*AUTO.LAND'):
                    self.replay(climb, horizontal=xy, **opts)

    def test_measured_overshoot_hands_control_to_px4_landing(self):
        with self.assertRaisesRegex(SafetyError, r'altitude overshoot: .*0\.90 m target.*AUTO\.LAND engaged'):
            self.replay(lambda t: (min(1.42, 0.4 * t), 0.0))
        self.assertEqual(self.clock.mode, 'AUTO.LAND')
        self.assertTrue(self.control._landing)
        self.assertLessEqual(self.control._hold['z'], 0.9)

    def test_target_must_be_stable_before_takeoff_succeeds(self):
        def motion(t):
            if t < 3.0:
                return min(0.9, 0.3 * t), 0.3
            if 3.2 <= t < 3.5:
                return 0.96, 0.0
            return 0.90, 0.0

        self.assertEqual(self.replay(motion)['height_m'], 0.9)
        self.assertGreaterEqual(self.clock.now - self.clock.armed_at, 3.8)

    def test_reaching_target_with_nonzero_vertical_speed_times_out_while_settling(self):
        with self.assertRaisesRegex(ControlError, 'settling at takeoff altitude.*vz -0.12 m/s'):
            self.replay(lambda t: (min(0.9, 0.3 * t), -0.12))

    def test_one_odometry_sample_cannot_confirm_a_stable_hover(self):
        with self.assertRaisesRegex(ControlError, 'settling at takeoff altitude'):
            self.replay(lambda t: (min(0.9, 0.3 * t), 0.0), timeout_s=5, frozen_odometry=True)

    def test_no_progress_before_reaching_target_still_fails(self):
        with self.assertRaisesRegex(ControlError, 'no measured upward progress'):
            self.replay(lambda _: (0.0, 0.0))

    def test_vision_takeoff_uses_the_same_ground_datum_despite_odometry_bias(self):
        result = self.replay(lambda t: (min(0.75, 0.3 * t), 0.0), vision=True, target=0.75)
        self.assertEqual(result['height_m'], 0.75)
        self.assertEqual(result['height_reference']['ground_z_m'], -0.07)
        self.assertAlmostEqual(self.control._z_lock, 0.68)

    def test_vision_overshoot_lands_even_when_the_legacy_height_is_below_its_limit(self):
        with self.assertRaisesRegex(SafetyError, r'altitude overshoot: .*0\.75 m target.*AUTO\.LAND engaged'):
            self.replay(lambda t: (min(0.92, 0.4 * t), 0.4), vision=True, target=0.75)
        self.assertEqual(self.clock.mode, 'AUTO.LAND')

    def test_persistent_vertical_velocity_disagreement_aborts_before_height_overshoot(self):
        with self.assertRaisesRegex(
            SafetyError, 'vertical velocity disagreement persists.*AUTO.LAND engaged'
        ):
            self.replay(
                lambda t: (min(0.75, 0.3 * t), 0.3 if t < 2.5 else 0.0),
                vision=True,
                target=0.75,
                controller_velocity_bias=lambda t: -0.45,
            )
        self.assertEqual(self.clock.mode, 'AUTO.LAND')
        self.assertLess(self.clock.now - self.clock.armed_at, 1.5)

    def test_transient_velocity_disagreement_does_not_abort_normal_takeoff(self):
        result = self.replay(
            lambda t: (min(0.75, 0.3 * t), 0.3 if t < 2.5 else 0.0),
            vision=True,
            target=0.75,
            controller_velocity_bias=lambda t: -0.45 if 0.8 < t < 1.1 else 0.0,
        )
        self.assertEqual(result['height_m'], 0.75)

    def test_separate_velocity_disagreement_spikes_do_not_accumulate(self):
        result = self.replay(
            lambda t: (min(0.75, 0.3 * t), 0.3 if t < 2.5 else 0.0),
            vision=True,
            target=0.75,
            controller_velocity_bias=lambda t: -0.45 if 0.8 < t < 1.1 or 1.4 < t < 1.7 else 0.0,
        )
        self.assertEqual(result['height_m'], 0.75)

    def test_vision_takeoff_closes_the_loop_with_a_positive_controller_bias(self):
        plant = SimpleNamespace(t=0.0, height=0.0, vz=0.0)

        def motion(t):
            if t > plant.t:
                controller_z = max(0.09, plant.height - 0.07 + 0.09)
                plant.vz = max(-0.3, min(0.3, 2 * (self.control._hold['z'] - controller_z)))
                plant.height = max(0.0, plant.height + plant.vz * (t - plant.t))
                plant.t = t
            return plant.height, plant.vz

        result = self.replay(motion, vision=True, vision_bias=0.09, target=0.75, timeout_s=30)
        self.assertLessEqual(abs(result['height_m'] - 0.75), native.TAKEOFF_SETTLE_M)
        self.assertAlmostEqual(self.control._flight_height_offset, 0.09)
        commands = [command for _, command, _ in self.takeoff_commands]
        self.assertGreater(max(commands), 0.73)
        self.assertLessEqual(max(commands), 0.68 + native.PHYSICAL_ALT_TRIM_M)

    def test_no_progress_error_includes_the_height_reference_and_last_command(self):
        with self.assertRaisesRegex(ControlError, 'command_z_m=.*progress_height_m=.*progress_age_s='):
            self.replay(lambda t: (min(0.67, 0.3 * t), 0.0), vision=True, vision_bias=0.09, target=0.75)

    def test_vision_climb_does_not_add_positive_correction_while_rising(self):
        self.replay(
            lambda t: (min(0.75, 0.3 * t), 0.3 if t < 2.5 else 0.0),
            vision=True,
            vision_bias=0.09,
            target=0.75,
        )
        rising = [
            z - (controller - (0.3 * (t - self.clock.armed_at) - 0.07))
            for t, z, controller in self.takeoff_commands
            if 0 <= t - self.clock.armed_at < 2.5
        ]
        self.assertTrue(rising)
        self.assertLessEqual(max(rising), 0.68 + 1e-6)

    def test_reduced_takeoff_speed_and_lead_bound_the_reference(self):
        result = self.replay(
            lambda t: (min(0.9, 0.12 * t), 0.12 if t < 7.5 else 0.0),
            control_options={'takeoff_speed_mps': 0.15, 'takeoff_lead_m': 0.08},
        )
        self.assertEqual(result['height_m'], 0.9)
        samples = self.takeoff_commands
        self.assertTrue(samples)
        self.assertLessEqual(max(reference - measured for _, reference, measured in samples), 0.080001)
        for previous, current in zip(samples, samples[1:]):
            dt = current[0] - previous[0]
            if dt > 0:
                self.assertLessEqual(current[1] - previous[1], 0.15 * dt + 1e-6)

    def test_custom_takeoff_profile_preserves_overshoot_landing(self):
        with self.assertRaisesRegex(SafetyError, 'altitude overshoot'):
            self.replay(
                lambda t: (min(0.92, 0.4 * t), 0.4),
                vision=True,
                target=0.75,
                control_options={'takeoff_speed_mps': 0.15, 'takeoff_lead_m': 0.08},
            )
        self.assertEqual(self.clock.mode, 'AUTO.LAND')

    def test_takeoff_profile_rejects_invalid_or_more_aggressive_limits(self):
        for name, maximum in [('takeoff_speed_mps', 0.3), ('takeoff_lead_m', 0.2)]:
            for value in (0, -0.1, float('nan'), float('inf'), maximum + 0.01):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    native.NativeControl(SimpleNamespace(), **{name: value})

    def test_both_sdk_backends_receive_custom_takeoff_limits(self):
        for backend in ('native', 'ego_planner'):
            with self.subTest(backend=backend):
                robot = OwlRobot(backend=backend, takeoff_speed_mps=0.15, takeoff_lead_m=0.08)
                self.assertEqual(robot.ctrl.takeoff_speed_mps, 0.15)
                self.assertEqual(robot.ctrl.takeoff_lead_m, 0.08)
        with self.assertRaisesRegex(ValueError, 'captain does not support'):
            OwlRobot(backend='captain', takeoff_speed_mps=0.15)


class NativeBackendTest(unittest.TestCase):
    """The native (mavros-direct) backend against the kinematic fake drone: warm -> OFFBOARD -> arm -> fly,
    waypoint control and velocity control, landing through AUTO.LAND. No Captain task ids involved."""

    def setUp(self):
        self.spy = fake_ros.Spy()
        fake_ros.install(self.spy)
        self.robot = OwlRobot(camera='gimbal', max_vel_mps=1.0).start(wait_odom_s=0)
        self.drone = FakeDrone(self.spy).start()
        self.drone.tick(0.05)
        time.sleep(0.3)

    def tearDown(self):
        self.robot.close()
        self.drone.stop()

    def setpoint_msgs(self):
        return [m for t, m, _ in self.spy.published if t == '/mavros/setpoint_raw/local']

    def test_takeoff_warms_streams_offboards_arms_then_climbs(self):
        self.assertEqual(self.robot.backend, 'native')
        self.assertEqual(self.robot.health()['backend'], 'native')
        r = self.robot.takeoff(1.0, timeout_s=15)
        self.assertTrue(r['ok'])
        self.assertAlmostEqual(r['height_m'], 1.0, delta=0.1)
        calls = [c[1].get('custom_mode') for c in self.spy.service_calls if c[0] == '/mavros/set_mode']
        arms = [c[1].get('value') for c in self.spy.service_calls if c[0] == '/mavros/cmd/arming']
        self.assertEqual(calls[0], 'OFFBOARD')
        self.assertEqual(arms, [True])
        self.assertEqual(self.spy.control_cmds(), [])  # no Captain command at all
        s = self.robot.state()
        self.assertEqual(s['mode'], 'OFFBOARD')
        self.assertTrue(s['airborne'])

    def test_operator_cancel_before_arming_leaves_the_aircraft_on_the_ground(self):
        cancelled = threading.Event()

        def finish_warmup(_duration):
            cancelled.set()
            return 0

        with (
            patch.object(self.robot.ctrl, '_warm', return_value=True),
            patch.object(self.robot.ctrl, '_foreign_stream_during', side_effect=finish_warmup),
            self.assertRaisesRegex(ControlError, 'interrupted'),
        ):
            self.robot.takeoff(1.0, timeout_s=15, cancelled=cancelled)
        self.assertFalse(self.robot.state()['armed'])
        self.assertFalse(any(name.endswith('/arming') for name, _ in self.spy.service_calls))

    def test_operator_cancel_during_climb_does_not_continue_to_the_original_height(self):
        cancelled = threading.Event()
        self.addCleanup(cancelled.set)
        errors = []

        def takeoff():
            try:
                self.robot.takeoff(1.5, timeout_s=15, cancelled=cancelled)
            except ControlError as exc:
                errors.append(str(exc))

        worker = threading.Thread(target=takeoff, daemon=True)
        worker.start()
        deadline = time.monotonic() + 10
        while self.robot.state()['position'][2] < 0.45 and time.monotonic() < deadline:
            time.sleep(0.05)
        height = self.robot.state()['position'][2]
        cancelled.set()
        self.robot.hover()
        worker.join(2)
        self.assertGreaterEqual(height, 0.45)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, ['takeoff interrupted by operator'])
        self.assertTrue(self.robot.state()['armed'])
        time.sleep(0.3)
        self.assertLess(self.robot.state()['position'][2], 0.85)

    def test_stream_ran_before_offboard_and_is_world_to_map(self):
        self.robot.takeoff(1.0, timeout_s=15)
        # the stream must be running well before OFFBOARD is requested (PX4 needs a live setpoint stream)
        stream_at = next(ts for t, _, ts in self.spy.published if t == '/mavros/setpoint_raw/local')
        mode_at = self.spy.service_times[0]
        self.assertGreaterEqual(mode_at - stream_at, 1.2 - 0.05)  # TJK warm-up: >= 1.2 s of stream first
        # every setpoint is in the mavros 'map' frame: world (x,y,z) -> (-y, x, z)
        m = self.setpoint_msgs()[-1]
        px, py, pz = self.drone.pos
        self.assertAlmostEqual(m.position.x, -py, places=3)
        self.assertAlmostEqual(m.position.y, px, places=3)
        self.assertAlmostEqual(m.position.z, pz, delta=0.25)
        self.assertEqual(m.header.frame_id, 'map')
        self.assertEqual(m.coordinate_frame, 1)  # FRAME_LOCAL_NED

    def test_hold_setpoint_yaw_is_the_vendor_map_yaw_of_the_current_heading(self):
        """Owl 2026-12-03: the yaw transform carried an extra pi (copied from TJK) and every hold became a 180 deg
        turn - 7 turns in one flight. A hold must send exactly mavros_controller's world2Map yaw (heading + 90 deg)
        with the yaw rate ignored, and the fake FCU must invert it with the same vendor transform."""
        self.robot.takeoff(1.0, timeout_s=15)
        time.sleep(1.0)
        m = self.setpoint_msgs()[-1]
        s = self.robot.state()
        self.assertAlmostEqual(m.yaw, topics.world_yaw_to_map(s['heading']), delta=math.radians(3))
        self.assertAlmostEqual(topics.map_yaw_to_world(m.yaw), s['heading'], delta=math.radians(3))
        self.assertEqual(int(m.type_mask) & 2048, 2048)  # IGNORE_YAW_RATE (mavros 1.17): hold, not a rate
        self.assertEqual(
            topics.world_yaw_to_map(0.3), math.remainder(0.3 + math.pi / 2, 2 * math.pi)
        )  # vendor world2Map, not +3pi/2
        self.assertAlmostEqual(topics.map_yaw_to_world(topics.world_yaw_to_map(2.9)), 2.9, places=9)
        self.assertLess(
            abs(math.remainder(self.drone.yaw, 2 * math.pi)), 0.05
        )  # holding never turned the airframe
        self.robot.set_velocity(
            0.0, 0.0, 0.0, yaw_rate=0.4, timeout_s=1.0
        )  # a rate command ignores yaw instead
        time.sleep(0.3)
        self.assertEqual(int(self.setpoint_msgs()[-1].type_mask) & 1024, 1024)  # IGNORE_YAW (mavros 1.17)

    def test_unsolicited_yaw_spin_engages_autoland(self):
        """Owl 2026-12-03: the airframe spun 7 turns and nothing in the SDK reacted. Now an unsolicited heading
        rate far above anything the SDK commands (> 120 deg/s for 0.6 s) clears the goal, engages AUTO.LAND and
        makes the waiting API call raise SafetyError."""
        self.robot.takeoff(1.0, timeout_s=15)
        t0, err = time.time(), None

        def spin():
            while time.time() - t0 < 5.0 and self.drone.armed:
                self.drone.yaw += math.radians(6.0)  # ~600 deg/s injected; the SDK itself asks <= 45 deg/s
                time.sleep(0.01)

        threading.Thread(target=spin, daemon=True).start()
        s = self.robot.state()
        try:
            self.robot.goto(
                s['position'][0] + 1.0, s['position'][1], timeout_s=10
            )  # a goal that takes ~1 s: the guard fires first
        except SafetyError as exc:
            err = exc
        self.assertIsNotNone(err)
        self.assertIn('yaw runaway', str(err))
        self.assertIsNotNone(self.robot.ctrl.yaw_runaway)
        deadline = time.time() + 15
        while self.drone.armed and time.time() < deadline:
            time.sleep(0.1)
        self.assertFalse(
            self.drone.armed,
            'mode=%s task=%s z=%.2f tick_errors=%r'
            % (self.drone.mode, self.drone.task, self.drone.pos[2], self.robot.ctrl.tick_errors),
        )  # AUTO.LAND ran to touchdown + disarm

    def test_velocity_mode_holds_altitude_against_an_estimator_vz_bias(self):
        """Owl 2026-12-03: in velocity mode PX4 only holds the *estimated* vz = 0; under tilt/prop wash that estimate
        was biased and the airframe climbed 0.2-0.35 m per 1.5 s leg. The SDK now closes the altitude loop on the
        measured z while vz = 0, and leaves a commanded vz alone."""
        self.robot.takeoff(1.0, timeout_s=15)
        z0 = self.robot.state()['position'][2]
        self.drone.vel_bias_z = 0.15  # the FCU does not see this
        self.robot.set_velocity(0.3, 0.0, 0.0, timeout_s=2.0)
        time.sleep(2.2)
        s = self.robot.state()
        self.assertGreater(s['position'][0], 0.4)  # still flies forward
        self.assertLess(abs(s['position'][2] - z0), 0.10)  # ...without climbing (P loop: bias/K = 0.075 m)
        self.drone.vel_bias_z = 0.0
        z1 = s['position'][2]
        self.robot.set_velocity(0.0, 0.0, 0.2, timeout_s=1.0)  # a commanded climb is not fought by the hold
        time.sleep(1.2)
        self.assertGreater(self.robot.state()['position'][2] - z1, 0.12)

    def test_velocity_yaw_rate_is_counterclockwise_positive(self):
        """Owl 2026-12-03: +0.4 rad/s flew clockwise - the backend negated the rate for the FCU. mavros already
        does the ENU->NED flip, so the SDK passes the CCW-positive rate through and the airframe turns CCW."""
        self.robot.takeoff(1.0, timeout_s=15)
        y0 = self.drone.yaw
        self.robot.set_velocity(0.0, 0.0, 0.0, yaw_rate=0.4, timeout_s=1.0)
        time.sleep(0.5)
        self.assertEqual(
            int(self.setpoint_msgs()[-1].type_mask) & 2048, 0
        )  # yaw rate not ignored while it is commanded
        time.sleep(0.6)
        self.robot.stop_velocity()
        self.assertAlmostEqual(self.drone.yaw - y0, 0.4, delta=0.1)  # CCW (world yaw increases)

    def test_hold_mode_trims_out_a_height_loop_bias(self):
        """Owl 2026-12-03: once the airframe had moved horizontally, PX4's height loop carried a steady bias and
        every position hold climbed 0.05-0.1 m/s against a fixed reference. The SDK now trims the published z
        reference until the measured altitude stops rising."""
        self.robot.takeoff(1.0, timeout_s=15)
        z0 = self.robot.state()['position'][2]
        self.drone.hold_z_offset = 0.12  # the FCU settles 12 cm above whatever it is asked
        self.robot.set_velocity(0.25, 0.0, 0.0, timeout_s=1.0)  # one leg, then the deadman holds
        time.sleep(6.0)
        s = self.robot.state()
        self.assertLess(abs(s['position'][2] - z0), 0.05)  # back at the pre-leg altitude
        self.assertLess(self.robot.ctrl._z_trim, -0.08)  # ...because the reference was trimmed down
        self.assertGreater(s['position'][0], 0.15)

    def test_takeoff_reference_is_not_trimmed_while_climbing(self):
        """Owl 2026-12-03, 2nd maneuver flight: during the take-off climb the reference leads the measurement by
        TAKEOFF_LEAD_M on purpose, and the hold-mode trim integrated that as 'too low' -> +0.3 m of reference by
        the time the first hold came, so the airframe climbed 0.2 m after the first leg. No trim while climbing."""
        self.robot.takeoff(1.0, timeout_s=15)
        self.assertAlmostEqual(self.robot.ctrl._z_trim, 0.0, places=6)
        z0 = self.robot.state()['position'][2]
        time.sleep(1.5)
        self.assertLess(abs(self.robot.state()['position'][2] - z0), 0.08)

    def test_level_legs_return_to_the_altitude_they_started_from(self):
        """Owl 2026-12-03: PX4's height loop lets the airframe creep up ~0.05 m/s once it has moved horizontally.
        hover()/deadman used to adopt the *measured* z, so every leg forgave its own climb and one manoeuvre set
        ratcheted +0.9 m. A level leg now locks the altitude it started from; a leg that asked for vz does not."""
        self.robot.takeoff(1.0, timeout_s=15)
        for _ in range(3):
            self.robot.set_velocity(0.25, 0.0, 0.0, timeout_s=0.3)
            z_ref = self.robot.ctrl._z_lock
            self.assertIsNotNone(z_ref)
            time.sleep(0.9)  # deadman fired, hold published
            self.assertAlmostEqual(self.robot.ctrl._hold['z'], z_ref, places=6)
            self.robot.hover()
            self.assertAlmostEqual(self.robot.ctrl._hold['z'], z_ref, places=6)
        self.robot.set_velocity(
            0.0, 0.0, 0.3, timeout_s=0.5
        )  # an up leg: the altitude it reached is the reference
        self.assertIsNone(self.robot.ctrl._z_lock)
        time.sleep(1.2)
        self.assertAlmostEqual(self.robot.ctrl._hold['z'], self.robot.state()['position'][2], delta=0.1)

    def test_goto_is_waypoint_control_and_holds_after_arrival(self):
        self.robot.takeoff(1.0, timeout_s=15)
        r = self.robot.goto(2.0, 1.0, 1.5, yaw=math.pi / 2, timeout_s=20)
        self.assertTrue(r['ok'])
        s = self.robot.state()
        self.assertAlmostEqual(s['position'][0], 2.0, delta=0.3)
        self.assertAlmostEqual(s['position'][1], 1.0, delta=0.3)
        self.assertAlmostEqual(s['position'][2], 1.5, delta=0.3)
        self.assertAlmostEqual(s['yaw'], math.pi / 2, delta=math.radians(6))
        self.robot.hover()  # freeze the reference where it is, then it must not drift
        pos = list(s['position'])
        time.sleep(2.0)  # settles on the goal, then the reference holds: no drift
        self.assertLess(math.dist(self.robot.state()['position'], pos), 0.1)

    def test_set_goal_is_non_blocking_and_rate_limited(self):
        self.robot.takeoff(1.0, timeout_s=15)
        self.robot.set_goal(3.0, 0.0, 1.0, yaw=0.0)
        time.sleep(0.5)
        s = self.robot.state()
        self.assertGreater(s['position'][0], 0.05)  # moving
        self.assertLess(s['position'][0], 1.0)  # ... but not teleported: <= 1 m/s
        self.assertAlmostEqual(self.robot.ctrl.current_goal()['x'], 3.0)

    def test_velocity_mode_body_frame_moves_then_stop_holds(self):
        self.robot.takeoff(1.0, timeout_s=15)
        self.robot.rotate(math.radians(90), timeout_s=10)  # face +y
        r = self.robot.set_velocity(0.5, 0.0, 0.0, timeout_s=None)  # body forward 0.5 m/s = world +y
        self.assertAlmostEqual(r['v_world'][1], 0.5, places=2)
        self.assertAlmostEqual(r['v_world'][0], 0.0, places=1)  # heading residual after rotate: small x leak
        time.sleep(1.0)
        s = self.robot.state()
        self.assertGreater(s['position'][1], 0.3)
        self.assertTrue(self.robot.velocity_status()['active'])
        m = self.setpoint_msgs()[-1]
        self.assertEqual(m.type_mask & 0x7, 0x7)  # position ignored -> pure velocity
        self.robot.stop_velocity()
        time.sleep(0.6)
        self.assertFalse(self.robot.velocity_status()['active'])
        p1 = self.robot.state()['position']
        time.sleep(0.8)
        self.assertLess(math.dist(self.robot.state()['position'], p1), 0.15)  # holds where it stopped
        m = self.setpoint_msgs()[-1]
        self.assertEqual(m.type_mask & 0x7, 0)  # back to position control

    def test_velocity_timeout_is_a_deadman(self):
        self.robot.takeoff(1.0, timeout_s=15)
        self.robot.set_velocity(0.5, 0.0, 0.0, frame='world', timeout_s=0.6)
        time.sleep(1.5)
        self.assertFalse(self.robot.velocity_status()['active'])
        p1 = self.robot.state()['position']
        time.sleep(0.6)
        self.assertLess(math.dist(self.robot.state()['position'], p1), 0.15)

    def test_body_frame_follows_vision_heading_when_ekf_yaw_is_flipped(self):
        """The Owl's EKF sides with the magnetometer at arming: its yaw sits 180 deg off the FAST-LIO frame
        the positions are in. Body 'forward' must still fly towards the nose (vision heading), not back."""
        self.robot.takeoff(1.0, timeout_s=15)
        self.drone.ekf_yaw_offset = math.pi
        time.sleep(0.5)
        s = self.robot.state()
        self.assertTrue(s['vision_fresh'])
        self.assertAlmostEqual(abs(math.remainder(s['yaw'] - s['heading'], 2 * math.pi)), math.pi, delta=0.05)
        p0 = list(s['position'])
        r = self.robot.set_velocity(0.5, 0.0, 0.0, timeout_s=None)  # body forward = world +x (true yaw 0)
        self.assertAlmostEqual(r['v_world'][0], 0.5, places=2)
        self.assertAlmostEqual(r['v_world'][1], 0.0, places=2)
        time.sleep(1.0)
        self.robot.stop_velocity()
        s1 = self.robot.state()
        self.assertGreater(s1['position'][0] - p0[0], 0.3)  # moved +x: the nose direction
        self.assertLess(abs(s1['position'][1] - p0[1]), 0.1)
        self.assertLess(
            abs(math.remainder(self.drone.yaw, 2 * math.pi)), 0.05
        )  # never spun to the flipped yaw
        r = self.robot.move_by(0.8, 0.0, frame='body', timeout_s=5)  # move_by / set_yaw: same heading
        self.assertGreater(r['position'][0], s1['position'][0] + 0.3)  # (goto arrives within 0.3 m)
        self.robot.set_yaw(0.5, timeout_s=5)
        self.assertAlmostEqual(self.drone.yaw, 0.5, delta=0.1)  # goto's yaw tolerance is 5 deg
        self.assertAlmostEqual(self.robot.state()['heading'], 0.5, delta=0.1)

    def test_velocity_clamped_to_max_vel_and_refused_on_ground(self):
        with self.assertRaises(SafetyError):
            self.robot.set_velocity(1.0, 0.0, 0.0)
        self.robot.takeoff(1.0, timeout_s=15)
        r = self.robot.set_velocity(5.0, 5.0, 0.0, frame='world', timeout_s=0.2)
        n = math.sqrt(sum(v * v for v in r['v_world']))
        self.assertAlmostEqual(n, 1.0, delta=0.01)

    def test_land_smooth_descends_then_autoland_disarms(self):
        self.robot.takeoff(1.5, timeout_s=15)
        r = self.robot.land_smooth(descend_to_m=0.4, timeout_s=20)
        self.assertTrue(r['landed'])
        s = self.robot.state()
        self.assertFalse(s['armed'])
        self.assertAlmostEqual(s['position'][2], 0.0, delta=0.05)
        modes = [c[1].get('custom_mode') for c in self.spy.service_calls if c[0] == '/mavros/set_mode']
        self.assertEqual(modes[-1], 'AUTO.LAND')

    def test_arm_refused_without_live_stream(self):
        self.spy.armed_allowed = False  # PX4 refuses (e.g. no RC, SD card check): must not fly
        with self.assertRaises(ControlError):
            self.robot.takeoff(1.0, timeout_s=10)
        self.assertFalse(self.robot.state()['armed'])
        modes = [c[1].get('custom_mode') for c in self.spy.service_calls if c[0] == '/mavros/set_mode']
        self.assertEqual(modes[-1], 'POSCTL')  # put back where it was

    def test_late_vendor_publisher_blocks_takeoff_even_if_initially_silent(self):
        ctrl = self.robot.ctrl
        topic = topics.t('setpoint_raw')
        with (
            patch.object(ctrl, '_warm', return_value=True),
            patch.object(ctrl, '_foreign_stream_during', return_value=0),
            patch('rosgraph.Master') as master,
            patch.object(ctrl, '_set_mode') as mode,
            patch.object(ctrl, '_arm') as arm,
        ):
            graph = master.return_value.getSystemState
            graph.return_value = ([(topic, ['/mavros_controller'])], [(topic, ['/mavros'])], [])
            with self.assertRaisesRegex(SafetyError, '/mavros_controller'):
                self.robot.takeoff(1.0, timeout_s=5)
            mode.assert_not_called()
            arm.assert_not_called()
            graph.return_value = ([(topic, ['/robot_sdk'])], [(topic, ['/mavros_controller'])], [])
            ctrl._check_takeoff_publishers()
            self.assertFalse(ctrl._conflicts)
            graph.side_effect = OSError('no ROS master')
            with self.assertRaisesRegex(SafetyError, 'cannot verify'):
                ctrl._check_takeoff_publishers()

    def test_foreign_stream_starting_in_offboard_prevents_arming(self):
        ctrl = self.robot.ctrl
        with (
            patch.object(ctrl, '_warm', return_value=True),
            patch.object(ctrl, '_foreign_stream_during', side_effect=[0, 29]),
            patch.object(ctrl, '_set_mode') as mode,
            patch.object(ctrl, '_arm') as arm,
        ):
            with self.assertRaisesRegex(SafetyError, 'after OFFBOARD'):
                self.robot.takeoff(1.0, timeout_s=5)
            mode.assert_any_call('OFFBOARD')
            arm.assert_not_called()

    def test_conflicting_setpoint_publisher_refuses_takeoff(self):
        """Detect an active foreign stream before OFFBOARD independently of the ROS graph."""
        self.robot.ctrl._conflicts = {'/mavros_controller'}
        self.spy.extra_stream = True  # fake: someone else publishes 30 Hz on the topic
        with self.assertRaises(SafetyError) as cm:
            self.robot.takeoff(1.0, timeout_s=5)
        self.assertIn('foreign setpoints', str(cm.exception))
        self.assertFalse(self.robot.state()['armed'])
        modes = [c[1].get('custom_mode') for c in self.spy.service_calls if c[0] == '/mavros/set_mode']
        self.assertEqual(modes, [])  # refused before touching the FCU


if __name__ == '__main__':
    unittest.main()
