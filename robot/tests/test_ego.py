"""Regression coverage for the OWL planner boundary, using the local fake ROS graph."""
import math
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as Msg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_sdk.owl import OwlRobot, SafetyError
from robot_sdk.owl.ego import Polynomial
from robot_sdk.client import RobotClient
from robot_sdk.server import serve
from robot_sdk.sim import fake_ros


def trajectory(identity, stamp, x, vx=0.0, ax=0.0, duration=2.0):
    return Msg(traj_id=identity, start_time=Msg(to_sec=lambda: stamp), order=5, duration=[duration],
               coef_x=[0, 0, 0, ax / 2, vx, x], coef_y=[0] * 6, coef_z=[0, 0, 0, 0, 0, 1])


class EgoTest(unittest.TestCase):
    def setUp(self):
        self.spy = fake_ros.Spy()
        fake_ros.install(self.spy)
        self.robot = OwlRobot(backend='ego_planner').start(wait_odom_s=0)
        self.ctrl = self.robot.ctrl
        self.ctrl._stop.set()
        self.ctrl._thread.join()
        self.spy.px4('OFFBOARD', armed=True)
        self.spy.battery(0.9, 15.8)
        self.ctrl._ground_z = 0.0
        self.pose(0.0, 0.0)

    def tearDown(self):
        self.robot.close()

    def pose(self, x, y, yaw=0.0, vx=0.0, z=1.0):
        self.spy.odom(x, y, z, yaw=yaw, vx=vx)
        self.spy.subs['/traj_server/heartbeat'](Msg())
        self.spy.subs['/ego_planner_node/grid_map/cloud'](Msg(
            width=1, height=1, data=b'pc', fields=[Msg(name=axis) for axis in 'xyz'],
            header=Msg(frame_id='world', stamp=self.ctrl._ros.Time.now())))

    def send(self, msg):
        self.spy.subs['/planning/trajectory'](msg)

    def new_trajectory_time(self):
        while (stamp := time.time()) <= self.ctrl._request.issued:
            time.sleep(0.001)
        return stamp

    def test_quintic_sampling(self):
        p, v, a = Polynomial(trajectory(1, 10, 1, 0.2, 0.3)).sample(11)
        self.assertAlmostEqual(p[0], 1.35)
        self.assertAlmostEqual(v[0], 0.5)
        self.assertAlmostEqual(a[0], 0.3)

    def test_rebase_relative_goal_using_pose_seen_by_model(self):
        self.pose(0.1, 0.1, yaw=0.1)
        observed = self.robot.state()
        self.pose(0.25, 0.1, yaw=0.2)
        kwargs = dict(frame='observation_body', observation_stamp_s=observed['odom_stamp_s'],
                      odom_epoch=observed['odom_epoch'])
        goal = self.robot.set_goal(0.5, 0.0, **kwargs)
        self.assertAlmostEqual(goal['x'], 0.1 + 0.5 * math.cos(0.1))
        self.assertAlmostEqual(goal['y'], 0.1 + 0.5 * math.sin(0.1))
        self.assertAlmostEqual(goal['delta_from_current_world'][0], goal['x'] - 0.25)
        message = next(msg for topic, msg, _ in reversed(self.spy.published) if topic == '/planning/goal')
        self.assertAlmostEqual(message.pose.position.x, goal['x'])
        self.assertAlmostEqual(message.pose.position.y, goal['y'])
        with self.assertRaises(SafetyError):
            self.robot.set_goal(0.5, 0.0, **kwargs)

    def test_goal_replacement_preserves_stream_and_filters_older_plan(self):
        self.robot.set_goal(0.75, 0.0, 1.0)
        self.pose(0.0, 0.0, vx=0.15)
        stamp = self.new_trajectory_time()
        self.send(trajectory(1, stamp, 0.0, 0.15, 0.1))
        self.ctrl._tick()
        self.assertEqual(self.ctrl._active.id, 1)
        first = self.ctrl._request
        pending_goal = self.robot.set_goal(0.55, 0.15, 1.0)
        self.assertEqual(first.state, 'superseded')
        self.send(trajectory(2, stamp, 0.0, 0.15, 0.1))
        self.ctrl._tick()
        self.assertEqual(self.ctrl._active.id, 1)
        self.assertEqual(self.robot.state()['goal']['state'], 'planning')

        start = self.new_trajectory_time()
        p, v, a = self.ctrl._active.sample(start)
        self.send(trajectory(1, start, p[0], v[0], a[0]))
        self.ctrl._tick()
        self.assertEqual(self.robot.state()['goal']['id'], pending_goal['id'])
        self.assertEqual(self.ctrl._active.start, start)
        msg = next(msg for topic, msg, _ in reversed(self.spy.published) if topic == '/mavros/setpoint_raw/local')
        self.assertEqual(msg.type_mask, msg.IGNORE_YAW_RATE)
        self.assertGreater(msg.velocity.y, 0.14)
        self.assertAlmostEqual(msg.acceleration_or_force.y, 0.1)

        self.robot.set_velocity(0.1, 0.0, timeout_s=0.5)
        self.assertIsNone(self.ctrl._active)
        self.assertTrue(self.robot.velocity_status()['active'])

    def test_reject_discontinuous_handover_and_hold_current_plan(self):
        self.robot.set_goal(0.8, 0.0, 1.0)
        self.send(trajectory(1, self.new_trajectory_time(), 0.0, 0.1))
        self.ctrl._tick()
        self.robot.set_goal(-0.5, 0.0, 1.0)
        self.send(trajectory(2, self.new_trajectory_time(), 0.4, -0.4))
        self.ctrl._tick()
        self.assertEqual(self.ctrl._active.id, 1)
        self.assertIn('continuous', self.robot.state()['goal']['trajectory_rejection'])

    def test_reject_delayed_cloud_with_fresh_odometry(self):
        self.ctrl._cloud_stamp -= 30.0
        self.assertFalse(self.robot.state()['planner']['ready'])
        with self.assertRaises(SafetyError):
            self.robot.set_goal(0.5, 0.0, 1.0)

    def test_terminal_hover_trims_height_and_checks_the_original_goal(self):
        self.robot.set_goal(0.3, 0.0, 1.0)
        self.ctrl._active = Polynomial(trajectory(1, time.time() - 1.0, 0.3, duration=0.5))
        self.ctrl._request.state = 'executing'
        self.pose(0.3, 0.0, z=1.115)
        self.ctrl._tick()
        msg = next(msg for topic, msg, _ in reversed(self.spy.published) if topic == '/mavros/setpoint_raw/local')
        self.assertLess(msg.position.z, 1.0)
        self.assertEqual(self.ctrl._hold['z'], 1.0)
        self.assertEqual(self.robot.state()['navigation']['state'], 'executing')

    def test_goal_from_previous_odom_epoch_is_rejected(self):
        observed = self.robot.state()
        self.pose(5.0, 0.0)
        self.robot.tele._last_jump_t = None
        with self.assertRaisesRegex(SafetyError, 'localization epoch'):
            self.robot.set_goal(0.5, 0.0, frame='observation_world',
                                observation_stamp_s=observed['odom_stamp_s'], odom_epoch=observed['odom_epoch'])

    def test_http_goal_endpoint_uses_observation_stamp_and_replaces_goal(self):
        server = serve(self.robot, host='127.0.0.1', port=0, token='test')
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        try:
            client = RobotClient('127.0.0.1', server.server_port, token='test')
            client.goal(1.0, 0.0, 1.0)
            old = self.ctrl._request
            observed = client.state()
            self.pose(0.15, 0.0)
            new = client.goal(0.5, 0.0, frame='observation_world', observation_stamp_s=observed['odom_stamp_s'],
                              odom_epoch=observed['odom_epoch'])['goal']
            self.assertEqual(old.state, 'superseded')
            self.assertAlmostEqual(new['x'], 0.5)
            self.assertAlmostEqual(new['delta_from_current_world'][0], 0.35)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
