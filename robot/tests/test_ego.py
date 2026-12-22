"""Regression coverage for the OWL planner boundary, using the local fake ROS graph."""

import math
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as Msg
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_sdk.client import RobotClient
from robot_sdk.owl import OwlRobot, SafetyError
from robot_sdk.owl.ego import EgoControl, Polynomial, SurveyHeightGuard, TrajectoryBounds
from robot_sdk.server import serve
from robot_sdk.sim import fake_ros


def trajectory(identity, stamp, x, vx=0.0, ax=0.0, duration=2.0):
    return Msg(
        traj_id=identity,
        start_time=Msg(to_sec=lambda: stamp),
        order=5,
        duration=[duration],
        coef_x=[0, 0, 0, ax / 2, vx, x],
        coef_y=[0] * 6,
        coef_z=[0, 0, 0, 0, 0, 1],
    )


class SurveyHeightTest(unittest.TestCase):
    def test_only_opposing_corrections_fade_and_inward_recovery_is_preserved(self):
        for sign in (-1, 1):
            guard = SurveyHeightGuard(0.75, 1.05, sign * 0.375)
            self.assertAlmostEqual(guard.position(0.9, 0.9 - sign * 0.1), 0.9 - sign * 0.05)
            self.assertAlmostEqual(guard.position(0.9, 0.9 + sign * 0.1), 0.9 + sign * 0.1)
            self.assertAlmostEqual(guard.position(0.9 + sign * 0.13, 0.9), 0.9 + sign * 0.026)
            self.assertAlmostEqual(guard.position(0.9 + sign * 0.15, 0.9), 0.9)
            self.assertAlmostEqual(guard.attenuate(-sign * 0.12), -sign * 0.06)
            self.assertAlmostEqual(guard.attenuate(sign * 0.12), sign * 0.12)

    def test_bias_uses_remaining_room_without_changing_planned_motion(self):
        for sign in (-1, 1):
            for residual in (None, 0.0, 0.1, -0.1):
                guard = SurveyHeightGuard(0.75, 1.05, residual)
                command = 0.9 + sign * 0.09
                self.assertEqual(guard.position(0.9, command), command)
                self.assertAlmostEqual(guard.velocity(command, sign * 0.02, sign * 0.12), sign * 0.04)
                self.assertAlmostEqual(guard.velocity(command, sign * 0.08, sign * 0.12), 0.0)
                self.assertAlmostEqual(guard.velocity(command, sign * 0.08, -sign * 0.12), -sign * 0.12)
                self.assertAlmostEqual(guard.velocity(0.9, 0, sign * 0.17), sign * 0.15)
                edge = guard.upper if sign > 0 else guard.lower
                self.assertEqual(guard.velocity(edge, 0, sign * 0.25), 0.0)
                self.assertAlmostEqual(
                    guard.velocity(edge - sign * 0.03, sign * 0.02, sign * 0.25), sign * 0.01
                )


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
        self.spy.point_cloud('/ego_planner_node/grid_map/cloud', [(10, 10, 10)])

    def send(self, msg):
        self.spy.subs['/planning/trajectory'](msg)

    def new_trajectory_time(self):
        minimum = max(self.ctrl._request.issued, self.ctrl._last_trajectory_start)
        while (stamp := time.time()) <= minimum:
            time.sleep(0.001)
        return stamp

    def test_camera_keeps_raw_px4_z_and_adds_only_time_matched_navigation_z(self):
        self.ctrl.flight_height_reference = 'vision'
        pose = dict(position=(1, 2, 0.97), heading=1.5, epoch=0, frame='world')
        camera = Mock(return_value=(None, None, {'stamp_s': 25.0}))
        with (
            patch.object(self.robot.cam, 'grab', camera),
            patch.object(self.robot.tele, 'observation_pose', return_value=pose),
            patch.object(
                self.robot.tele, 'mapping_pose', return_value=dict(pose, position=(1, 2, 0.89))
            ) as mapped,
        ):
            _, _, meta = self.robot.camera()
            mapped.assert_called_once_with(25.0, 0)
            self.assertEqual(meta['capture_pose']['position'], pose['position'])
            self.assertEqual(meta['capture_pose']['navigation_z_m'], 0.89)
            mapped.return_value = None
            self.assertNotIn('navigation_z_m', self.robot.camera()[2]['capture_pose'])
            mapped.return_value = dict(pose, epoch=1)
            self.assertNotIn('navigation_z_m', self.robot.camera()[2]['capture_pose'])

    def test_quintic_sampling(self):
        p, v, a = Polynomial(trajectory(1, 10, 1, 0.2, 0.3)).sample(11)
        self.assertAlmostEqual(p[0], 1.35)
        self.assertAlmostEqual(v[0], 0.5)
        self.assertAlmostEqual(a[0], 0.3)

    def test_planner_height_odometry_is_fresh_and_does_not_modify_px4_input(self):
        state = self.robot.tele.snapshot()
        stamp = state['odom_stamp_s']
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
        state['vision_height'] = {
            'frame': state['odom_frame'],
            'epoch': state['odom_epoch'],
            'z': 0.9,
            'vz_mps': 0.02,
            'stamp_s': stamp,
        }
        message = Msg(
            header=Msg(frame_id=state['odom_frame'], stamp=Msg(to_sec=lambda: stamp)),
            pose=Msg(pose=Msg(position=Msg(x=1, y=2, z=1.1))),
            twist=Msg(twist=Msg(linear=Msg(x=0.3, y=0.4, z=0.5))),
        )
        self.ctrl._height_odom_topic = '/robot_sdk/ego_height_odometry'
        self.ctrl._height_odom_pub = Mock()
        self.ctrl._height_odom_pub.get_num_connections.return_value = 1
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            self.ctrl._on_height_odometry(message)
            adapted = self.ctrl._height_odom_pub.publish.call_args.args[0]
            self.assertEqual((adapted.pose.pose.position.x, adapted.pose.pose.position.y), (1, 2))
            self.assertEqual(adapted.pose.pose.position.z, 0.9)
            self.assertEqual(adapted.twist.twist.linear.z, 0.02)
            self.assertEqual(adapted.twist.twist.linear.x, 0.3)
            self.assertEqual(message.pose.pose.position.z, 1.1)
            self.assertTrue(self.ctrl._planner_ready(state, time.time(), time.monotonic()))
            self.ctrl._height_odom_updated -= 0.26
            self.assertFalse(self.ctrl._planner_ready(state, time.time(), time.monotonic()))
            state['vision_height']['stamp_s'] -= 0.26
            self.ctrl._on_height_odometry(message)
            state['vision_height'] = None
            self.ctrl._on_height_odometry(message)
        self.ctrl._height_odom_pub.publish.assert_called_once()

    def test_goal_inside_box_rejects_curve_that_leaves_box_and_accepts_safe_replan(self):
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[-0.2, -0.2, 0], max_m=[1.0, 0.2, 1.4])
        self.robot.set_goal(0.5, 0.0, 1.0, trajectory_bounds=bounds)
        outside = trajectory(1, self.new_trajectory_time(), 0.0, vx=0.25)
        outside.coef_y = [0, 0, 0, -0.4, 0.8, 0]  # Both endpoints y=0; midpoint y=0.4.
        self.send(outside)
        self.assertIsNone(self.ctrl._pending)
        self.assertIn('leaves the mission bounds', self.ctrl._request.rejection)
        detail = self.ctrl.navigation_status()['rejected_bounds']
        self.assertEqual((detail['trajectory_id'], detail['piece']), (1, 0))
        self.assertEqual((detail['axis_name'], detail['side']), ('y', 'upper'))
        self.assertAlmostEqual(detail['maximum_m'], 0.4)
        self.assertAlmostEqual(detail['excess_m'], 0.2)
        self.send(trajectory(2, self.new_trajectory_time(), 0.0, vx=0.25))
        self.assertIsNotNone(self.ctrl._pending)
        self.assertNotIn('rejected_bounds', self.ctrl.navigation_status())

    def test_only_an_unstarted_bounds_rejection_with_live_planner_allows_replanning(self):
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[-0.2, -0.2, 0], max_m=[1.0, 0.2, 1.4])
        for case in ('planning', 'stale_cloud', 'executing', 'outside', 'invalid', 'timeout'):
            with self.subTest(case=case):
                self.pose(0, 0)
                self.robot.set_goal(0.5, 0, 1, trajectory_bounds=bounds)
                candidate = trajectory(1, self.new_trajectory_time(), 0, vx=0.25)
                candidate.coef_y = [0, 0, 0, 0.4, -0.8, 0]
                self.send(candidate)
                self.assertIsNone(self.ctrl._pending)
                request = self.ctrl._request
                request.plan_by = 0
                if case == 'stale_cloud':
                    self.ctrl._cloud_stamp = 0
                elif case == 'executing':
                    request.state, request.finish_by = 'executing', 0
                elif case == 'outside':
                    self.pose(0, 0.25)
                elif case == 'invalid':
                    candidate.order = 4
                    self.send(candidate)
                elif case == 'timeout':
                    request.finish_by = 0
                self.ctrl._navigation_tick(self.robot.tele.snapshot(), time.monotonic())
                status = self.ctrl.navigation_status()
                self.assertEqual(status['state'], 'failed')
                if case == 'planning':
                    self.assertEqual(status['rejected_bounds']['side'], 'lower')
                    self.assertAlmostEqual(status['rejected_bounds']['excess_m'], 0.2)
                if case == 'invalid':
                    self.assertNotIn('rejected_bounds', status)
                self.assertEqual(
                    status['failure_reason'] == 'mission_bounds_plan_rejected', case == 'planning'
                )

    def test_global_survey_rejects_a_climbing_curve_with_level_endpoints(self):
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[None, None, 0.85], max_m=[None, None, 1.15])
        self.robot.set_goal(0.5, 0.0, 1.0, trajectory_bounds=bounds)
        climb = trajectory(1, self.new_trajectory_time(), 0.0, vx=0.25)
        climb.coef_z = [0, 0, 0, -0.65, 1.3, 1.0]  # Endpoints at 1 m, midpoint at 1.65 m.
        self.send(climb)
        self.assertIsNone(self.ctrl._pending)
        self.assertIn('global survey height band', self.ctrl._request.rejection)

        level = trajectory(2, self.new_trajectory_time(), 0.0, vx=0.25)
        level.coef_y = [0, 0, 0, -0.4, 0.8, 0]
        self.send(level)
        self.assertIsNotNone(self.ctrl._pending)

    def test_global_curve_reserves_tracking_room_inside_both_hard_height_limits(self):
        # Flight regression: world reference .798 m was legal in [.50, .80],
        # but a small tracking overshoot then crossed the hard .80 m limit.
        bounds = dict(origin=[0, 0, -0.1], heading=0, min_m=[None, None, 0.60], max_m=[None, None, 0.90])
        for excursion in (0.148, -0.148):
            with self.subTest(excursion=excursion):
                self.pose(0, 0, z=0.65)
                self.robot.set_goal(0.5, 0, 0.65, trajectory_bounds=bounds)
                accepted = trajectory(1, time.time() - 0.01, 0, vx=0.25)
                accepted.coef_z[-1] = 0.65
                active = self.ctrl._active = Polynomial(accepted)
                self.ctrl._request.state = 'executing'
                candidate = trajectory(2, self.new_trajectory_time(), 0, vx=0.25)
                candidate.coef_z = [0, 0, 0, -excursion, 2 * excursion, 0.65]
                self.assertTrue(TrajectoryBounds.parse(bounds).contains_polynomial(Polynomial(candidate)))
                self.send(candidate)
                self.assertIsNone(self.ctrl._pending)
                self.assertIs(self.ctrl._active, active)
                self.assertEqual(self.ctrl._request.state, 'executing')
                self.assertIn('tracking reserve', self.ctrl._request.rejection)

                # A genuinely inset replan remains eligible; do not flatten its Z curve.
                safe = trajectory(3, self.new_trajectory_time(), 0, vx=0.25)
                safe.coef_z = [0, 0, 0, -0.09, 0.18, 0.65]
                self.send(safe)
                self.assertIsNotNone(self.ctrl._pending)
                self.assertAlmostEqual(self.ctrl._pending.sample(safe.start_time.to_sec() + 1)[0][2], 0.74)

    def test_only_initial_height_rejection_with_healthy_planner_is_retryable(self):
        bounds = dict(origin=[0, 0, -0.10747], heading=0, min_m=[None, None, 0.75], max_m=[None, None, 1.05])
        for case in ('planning', 'stale_cloud', 'executing', 'outside', 'timeout', 'invalid'):
            with self.subTest(case=case):
                self.pose(0, 0, z=0.79)
                self.robot.set_goal(1.3, 0, 0.80442, trajectory_bounds=bounds)
                candidate = trajectory(7, self.new_trajectory_time(), 0, vx=0.25)
                candidate.coef_z = [0, 0, 0, -0.12, 0.24, 0.79]
                self.send(candidate)
                self.assertIsNone(self.ctrl._pending)
                request = self.ctrl._request
                self.assertAlmostEqual(request.rejected_height['maximum_m'], 1.01747)
                self.assertAlmostEqual(request.rejected_height['upper_m'], 1.0)
                self.assertEqual(request.rejected_height['trajectory_id'], 7)
                request.plan_by = 0
                if case == 'stale_cloud':
                    self.ctrl._cloud_stamp = 0
                elif case == 'executing':
                    request.state, request.finish_by = 'executing', 0
                elif case == 'outside':
                    self.pose(0, 0, z=0.96)
                elif case == 'timeout':
                    request.finish_by = 0
                elif case == 'invalid':
                    candidate.order = 4
                    self.send(candidate)
                self.ctrl._navigation_tick(self.robot.tele.snapshot(), time.monotonic())
                status = self.ctrl.navigation_status()
                self.assertEqual(status['state'], 'failed')
                self.assertEqual(
                    status['failure_reason'] == 'survey_height_plan_rejected', case == 'planning'
                )

    def test_motion_failure_names_the_exceeded_limit_and_logs_sample_values(self):
        self.ctrl.max_vel = 0.6
        cases = (
            ('tracking_error', 0.6, 0.0, 0.0),
            ('trajectory_speed', 0.0, 0.6002, 0.0),
            ('trajectory_acceleration', 0.0, 0.0, 3.5),
        )
        for violation, x, vx, ax in cases:
            with self.subTest(violation=violation):
                self.pose(0.0, 0.0, vx=0.12)
                goal = self.robot.set_goal(1.0, 0.0, 1.0)
                self.ctrl._request.state = 'executing'
                self.ctrl._active = Polynomial(trajectory(1, time.time() - 0.01, x, vx, ax))

                with self.assertLogs('rosout.robot_sdk.ego', level='WARNING') as logs:
                    self.ctrl._navigation_tick(self.robot.tele.snapshot(), time.monotonic())

                result = self.ctrl.navigation_status()
                self.assertEqual(result['state'], 'failed')
                self.assertIn(f'[{violation}]', result['error'])
                self.assertIn('tracking_error=', result['error'])
                self.assertIn('trajectory_speed=', result['error'])
                self.assertIn('trajectory_acceleration=', result['error'])
                self.assertIn('odom_speed=0.120000 m/s', result['error'])
                self.assertIn('odom_acceleration_estimate=', result['error'])
                self.assertIn(f'EGO goal {goal["id"]} at ROS time', logs.output[0])
                self.assertIn(result['error'], logs.output[0])

    def test_odometry_frame_alias_keeps_world_planner_ready(self):
        epoch = self.robot.state()['odom_epoch']
        self.spy.odom(0, 0, 1, frame='/world')
        self.spy.point_cloud('/ego_planner_node/grid_map/cloud', [(10, 10, 10)], frame='world')
        state = self.robot.state()
        self.assertEqual(state['odom_frame'], 'world')
        self.assertEqual(state['odom_epoch'], epoch)
        self.assertTrue(state['planner']['ready'])
        self.assertEqual(self.robot.set_goal(0.75, 0, 1.0)['state'], 'planning')

    def test_rebase_relative_goal_using_pose_seen_by_model(self):
        self.pose(0.1, 0.1, yaw=0.1)
        observed = self.robot.state()
        self.pose(0.25, 0.1, yaw=0.2)
        kwargs = dict(
            frame='observation_body',
            observation_stamp_s=observed['odom_stamp_s'],
            odom_epoch=observed['odom_epoch'],
        )
        goal = self.robot.set_goal(0.5, 0.0, **kwargs)
        self.assertAlmostEqual(goal['x'], 0.1 + 0.5 * math.cos(0.1))
        self.assertAlmostEqual(goal['y'], 0.1 + 0.5 * math.sin(0.1))
        self.assertAlmostEqual(goal['delta_from_current_world'][0], goal['x'] - 0.25)
        message = next(msg for topic, msg, _ in reversed(self.spy.published) if topic == '/planning/goal')
        self.assertAlmostEqual(message.pose.position.x, goal['x'])
        self.assertAlmostEqual(message.pose.position.y, goal['y'])
        with self.assertRaises(SafetyError):
            self.robot.set_goal(0.5, 0.0, **kwargs)

    def test_map_goal_rejects_an_old_sdk_session_or_odometry_epoch(self):
        state = self.robot.state()
        context = dict(
            session=state['localization_session'], frame=state['odom_frame'], epoch=state['odom_epoch']
        )
        for stale in (dict(session='a' * 32), dict(epoch=state['odom_epoch'] + 1), dict(frame='other')):
            with self.assertRaisesRegex(SafetyError, 'map goal'):
                self.robot.set_goal(0.75, 0, 1.0, map_context={**context, **stale})
        self.assertFalse(any(topic == '/planning/goal' for topic, _, _ in self.spy.published))
        self.assertEqual(self.robot.set_goal(0.75, 0, 1.0, map_context=context)['state'], 'planning')
        self.spy.px4('POSCTL', armed=True)
        self.ctrl._navigation_tick(self.robot.tele.snapshot(), time.monotonic())
        self.assertEqual(self.ctrl.navigation_status()['state'], 'cancelled')

    def test_interpolated_capture_and_late_stop_leave_the_replacement_active(self):
        self.pose(0.1, 0, yaw=0.1)
        first = self.robot.state()
        time.sleep(0.012)
        self.pose(0.2, 0, yaw=0.3)
        last = self.robot.state()
        stamp = (first['odom_stamp_s'] + last['odom_stamp_s']) / 2
        epoch = first['odom_epoch']
        capture = self.robot.tele.observation_pose(stamp, epoch)
        self.assertAlmostEqual(capture['position'][0], 0.15, places=4)
        self.assertAlmostEqual(capture['heading'], 0.2, places=4)
        old = self.robot.set_goal(0.75, 0, 1.0)
        new = self.robot.set_goal(
            0.95, 0, 1.0, observation_stamp_s=stamp, odom_epoch=epoch, expected_goal_id=old['id']
        )
        self.assertFalse(self.robot.stop_navigation(old['id'])['stopped'])
        self.assertEqual(self.ctrl.current_goal()['id'], new['id'])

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
        msg = next(
            msg for topic, msg, _ in reversed(self.spy.published) if topic == '/mavros/setpoint_raw/local'
        )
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

    def test_precise_arrival_requires_a_stable_half_second_within_six_cm(self):
        self.robot.set_goal(0.5, 0, 1.0)
        request = self.ctrl._request
        request.state = 'executing'
        for i, x in enumerate([0.439] * 6 + [0.499] + [0.441] * 6):
            state = dict(
                position=(x, 0.0, 1.0), heading=0.0, velocity=(0.0, 0.0, 0.0), odom_stamp_s=1.0 + i / 10.0
            )
            self.ctrl._check_arrival(request, state)
            self.assertEqual(request.state, 'arrived' if i == 12 else 'executing')

    def test_transit_arrival_completes_with_shorter_window_without_changing_precise_goals(self):
        for mode in ('precise', 'transit'):
            with self.subTest(mode=mode):
                self.robot.set_goal(0.5, 0, 1.0, arrival_mode=mode)
                request = self.ctrl._request
                request.state = 'executing'
                for stamp in (1.0, 1.08, 1.22):
                    state = {
                        'position': (0.42, 0, 1),
                        'heading': 0,
                        'velocity': (0, 0, 0),
                        'odom_stamp_s': stamp,
                    }
                    self.ctrl._check_arrival(request, state)
                self.assertEqual(request.state, 'arrived' if mode == 'transit' else 'executing')

    def test_discontinuous_replan_keeps_valid_active_samples_but_cannot_extend_an_incomplete_plan(self):
        self.robot.set_goal(0.8, 0, 1.0)
        self.send(trajectory(1, self.new_trajectory_time(), 0.0, 0.1))
        self.ctrl._tick()
        self.send(trajectory(2, self.new_trajectory_time(), 0.4, -0.4))
        self.ctrl._tick()
        self.assertEqual(self.ctrl._active.id, 1)
        self.assertEqual(self.ctrl._request.state, 'executing')
        self.assertLess(self.spy.last('/mavros/setpoint_raw/local').position.y, 0.05)
        self.assertIn('continuous', self.ctrl._request.rejection)
        self.ctrl._active = Polynomial(trajectory(1, time.time() - 3.0, 0.0, 0.1))
        self.ctrl._tick()
        self.assertEqual(self.ctrl.navigation_status()['state'], 'failed')

    def test_queued_successor_keeps_current_goal_until_a_continuous_plan_is_ready(self):
        self.pose(0.2, 0.0, vx=0.15)
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[-0.2, -0.2, 0], max_m=[1.0, 0.2, 1.4])
        first = self.robot.set_goal(0.5, 0.0, 1.0, arrival_mode='transit', trajectory_bounds=bounds)
        self.send(trajectory(1, self.new_trajectory_time(), 0.2, vx=0.15))
        self.ctrl._tick()
        active = self.ctrl._request
        state = self.robot.state()
        context = dict(
            session=state['localization_session'], frame=state['odom_frame'], epoch=state['odom_epoch']
        )
        queued = self.robot.set_goal(
            0.5 + 0.25,
            0.0,
            1.0,
            arrival_mode='transit',
            queue_successor=True,
            expected_goal_id=first['id'],
            map_context=context,
            trajectory_bounds=bounds,
        )
        self.assertEqual(self.ctrl.current_goal()['id'], first['id'])

        stamp = max(self.new_trajectory_time(), self.ctrl._successor.issued + 0.00001)
        self.send(trajectory(2, stamp, 0.45, vx=0.15))
        self.ctrl._tick()
        self.assertEqual(self.ctrl.current_goal()['id'], first['id'])
        self.assertEqual(active.state, 'executing')
        self.assertIsNotNone(self.ctrl._successor)

        stamp = max(self.new_trajectory_time(), self.ctrl._successor.issued + 0.00001)
        position, velocity, acceleration = self.ctrl._active.sample(stamp)
        length = (0.75 - position[0]) / velocity[0]
        self.send(trajectory(3, stamp, position[0], velocity[0], acceleration[0], duration=length))
        self.ctrl._tick()
        self.assertEqual(self.ctrl.current_goal()['id'], queued['id'])
        self.assertEqual(self.ctrl.current_goal()['previous_goal_id'], first['id'])
        self.assertEqual(active.state, 'passed')
        self.assertTrue(self.robot.stop_navigation(first['id'])['stopped'])

    def test_timed_out_successor_leaves_the_current_reference_active(self):
        self.pose(0.2, 0.0, vx=0.15)
        first = self.robot.set_goal(0.5, 0.0, 1.0, arrival_mode='transit')
        self.send(trajectory(1, self.new_trajectory_time(), 0.2, vx=0.15))
        self.ctrl._tick()
        state = self.robot.state()
        context = dict(
            session=state['localization_session'], frame=state['odom_frame'], epoch=state['odom_epoch']
        )
        self.robot.set_goal(
            0.75,
            0.0,
            1.0,
            arrival_mode='transit',
            queue_successor=True,
            expected_goal_id=first['id'],
            map_context=context,
        )
        self.ctrl._successor.plan_by = time.monotonic() - 0.01
        self.ctrl._tick()
        self.assertEqual(self.ctrl.current_goal()['id'], first['id'])
        self.assertEqual(self.ctrl.current_goal()['state'], 'executing')
        self.assertIsNone(self.ctrl._successor)
        self.send(trajectory(2, self.new_trajectory_time(), 0.45, vx=0.15))
        self.assertIsNone(self.ctrl._pending)

    def test_successor_checks_lidar_datum_for_handover_tracking_and_sweep(self):
        self.pose(0.2, 0.0, z=1.6, vx=0.15)
        self.robot.tele._last_jump_t = None
        state = self.robot.tele.snapshot()
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
        self.ctrl._flight_height_offset = 0.6
        state['vision_height'] = dict(frame=state['odom_frame'], epoch=state['odom_epoch'], z=1.0, vz_mps=0.0)
        with patch.object(self.robot.tele, 'snapshot', side_effect=lambda: dict(state)):
            first = self.robot.set_goal(0.5, 0, 1.0, arrival_mode='transit')
            self.send(trajectory(1, self.new_trajectory_time(), 0.2, vx=0.15))
            self.ctrl._tick()
            live = self.robot.state()
            context = dict(
                session=live['localization_session'], frame=state['odom_frame'], epoch=state['odom_epoch']
            )
            successor = self.robot.set_goal(
                0.75,
                0,
                1.0,
                arrival_mode='transit',
                queue_successor=True,
                expected_goal_id=first['id'],
                map_context=context,
            )
            stamp = max(self.new_trajectory_time(), self.ctrl._successor.issued + 0.00001)
            p, v, a = self.ctrl._active.sample(stamp)
            self.send(trajectory(2, stamp, p[0], v[0], a[0], duration=(0.75 - p[0]) / v[0]))
            with (
                patch.object(self.ctrl, '_sweep_issue', return_value=None) as sweep,
                patch.object(self.ctrl._ros.Time, 'now', return_value=Msg(to_sec=lambda: stamp + 0.001)),
            ):
                self.ctrl._tick()
            self.assertEqual(self.ctrl.current_goal()['id'], successor['id'])
            self.assertTrue(sweep.called)
            for call in sweep.call_args_list:
                self.assertAlmostEqual(call.args[0][0][2], 1.0)

    def test_successor_rejection_names_failed_guards_without_replacing_active_goal(self):
        self.pose(0.2, 0.0, vx=0.15)
        first = self.robot.set_goal(0.5, 0.0, 1.0, arrival_mode='transit')
        self.send(trajectory(1, self.new_trajectory_time(), 0.2, vx=0.15))
        self.ctrl._tick()
        active_request, active_trajectory = self.ctrl._request, self.ctrl._active
        state = self.robot.tele.snapshot()
        context = (state['odom_frame'], state['odom_epoch'])
        cases = (
            ('insufficient_speed', {'velocity': (0.0, 0.0, 0.0)}, {}),
            ('outside_handover_area', {'position': (-0.1, 0.0, 1.0)}, {}),
            ('not_executing', {}, {'state': 'planning'}),
            ('not_transit', {}, {'arrival_mode': 'precise'}),
        )
        for reason, snapshot_changes, request_changes in cases:
            with self.subTest(reason=reason):
                for key, value in request_changes.items():
                    setattr(active_request, key, value)
                try:
                    with patch.object(
                        self.robot.tele, 'snapshot', return_value={**state, **snapshot_changes}
                    ):
                        with self.assertRaisesRegex(RuntimeError, rf'\[{reason}\]') as caught:
                            self.ctrl._submit(
                                0.75,
                                0.0,
                                1.0,
                                0.0,
                                'world',
                                None,
                                None,
                                30.0,
                                arrival_mode='transit',
                                queue_successor=True,
                                expected_goal_id=first['id'],
                                expected_localization=context,
                            )
                    self.assertTrue(
                        str(caught.exception).startswith(
                            'successor requires the active moving transit goal, current map context and matching bounds'
                        )
                    )
                    self.assertIn('handover_distance_m=', str(caught.exception))
                    self.assertIn('horizontal_speed_mps=', str(caught.exception))
                    self.assertIs(self.ctrl._request, active_request)
                    self.assertIs(self.ctrl._active, active_trajectory)
                    self.assertIsNone(self.ctrl._successor)
                finally:
                    active_request.state, active_request.arrival_mode = 'executing', 'transit'

    def test_one_global_goal_accepts_multiple_local_trajectories(self):
        goal = self.robot.set_goal(8.0, 0.0, 1.0)
        self.pose(0.0, 0.0, vx=0.25)
        self.send(trajectory(1, self.new_trajectory_time(), 0.0, 0.25))
        self.ctrl._tick()
        first = self.ctrl._active
        self.assertIsNotNone(first)
        self.assertLess(first.sample(first.end)[0][0], goal['x'])

        start = self.new_trajectory_time()
        p, v, a = first.sample(start)
        self.pose(p[0], 0.0, vx=v[0])
        self.send(trajectory(2, start, p[0], v[0], a[0]))
        self.ctrl._tick()
        self.assertEqual(self.ctrl._active.id, 2)
        self.assertEqual(self.robot.state()['navigation']['id'], goal['id'])
        self.assertEqual(sum(topic == '/planning/goal' for topic, _, _ in self.spy.published), 1)

    def test_absolute_gimbal_command_confirms_measured_pitch(self):
        control = self.ctrl
        messages = []

        class Angle(Msg):
            SET_ANGLE = 0

        class GimbalPublisher:
            def get_num_connections(self):
                return 1

            def publish(self, message):
                messages.append(message)
                half_angle = math.radians(message.pitch) / 2
                control._on_gimbal_imu(
                    Msg(orientation=Msg(x=0, y=math.sin(half_angle), z=0, w=math.cos(half_angle)))
                )

            def unregister(self):
                pass

        control._GimbalAngle = Angle
        control._pub_gimbal_angle = GimbalPublisher()
        requested = math.radians(10)
        result = self.robot.set_gimbal(requested)
        self.assertEqual(messages[0].cmd, Angle.SET_ANGLE)
        self.assertAlmostEqual(messages[0].pitch, 10.0)
        self.assertAlmostEqual(result['measured_pitch'], requested)
        self.assertAlmostEqual(self.robot.state()['gimbal_pitch'], requested)

    def test_fixed_camera_blocks_motor_commands_and_does_not_require_imu(self):
        self.robot.cam.fixed_mount = True
        self.ctrl._pub_gimbal_angle = Mock()
        state = self.robot.state()
        self.assertTrue(state['gimbal']['fixed_mount'])
        self.assertIsNone(state['gimbal']['fault'])
        self.assertIsNone(state['gimbal_pitch'])
        with self.assertRaisesRegex(RuntimeError, 'mechanically fixed'):
            self.robot.set_gimbal(0.1)
        self.ctrl._pub_gimbal_angle.publish.assert_not_called()

    def test_gimbal_disconnection_does_not_fall_back_to_unacknowledged_delta(self):
        self.ctrl._pub_gimbal_angle = Mock()
        self.ctrl._pub_gimbal_angle.get_num_connections.return_value = 0
        with self.assertRaisesRegex(RuntimeError, 'controller is disconnected'):
            self.robot.set_gimbal(0)
        self.assertFalse(any(t == '/captain/delta_pitch' for t, _, _ in self.spy.published))

    def test_gimbal_stale_feedback_is_not_replaced_by_commanded_angle(self):
        self.ctrl._pub_gimbal_angle = Mock()
        self.ctrl._gimbal_pitch = 0
        self.ctrl._gimbal_feedback = time.monotonic() - 1, math.radians(72)
        state = self.robot.state()
        self.assertIsNone(state['gimbal_pitch'])
        self.assertFalse(state['gimbal']['feedback_fresh'])
        self.assertAlmostEqual(state['gimbal']['measured_pitch'], math.radians(72))

    def test_gimbal_retries_lost_absolute_command_and_requires_new_feedback(self):
        control = self.ctrl
        control._GimbalAngle = type('Angle', (Msg,), {'SET_ANGLE': 0})
        control._pub_gimbal_angle = Mock()
        control._pub_gimbal_angle.get_num_connections.return_value = 1
        control._gimbal_feedback = time.monotonic() - 1, 0

        def send(_message):
            if control._pub_gimbal_angle.publish.call_count == 2:
                control._on_gimbal_imu(Msg(orientation=Msg(x=0, y=0, z=0, w=1)))

        control._pub_gimbal_angle.publish.side_effect = send
        result = self.robot.set_gimbal(0)
        self.assertEqual(result['attempts'], 2)
        self.assertTrue(result['feedback_confirmed'])

    def test_gimbal_reports_measured_error_after_bounded_retries(self):
        control = self.ctrl
        control._GimbalAngle = type('Angle', (Msg,), {'SET_ANGLE': 0})
        control._pub_gimbal_angle = Mock()
        control._pub_gimbal_angle.get_num_connections.return_value = 1
        control._gimbal_feedback = time.monotonic(), math.radians(72)
        with self.assertRaisesRegex(RuntimeError, 'attempts=3'):
            self.robot.set_gimbal(0)
        self.assertEqual(control._pub_gimbal_angle.publish.call_count, 3)

    def test_reject_delayed_cloud_with_fresh_odometry(self):
        self.ctrl._cloud_stamp -= 30.0
        self.assertFalse(self.robot.state()['planner']['ready'])
        with self.assertRaises(SafetyError):
            self.robot.set_goal(0.5, 0.0, 1.0)

    def test_swept_curve_rejects_column_outside_the_straight_leg(self):
        self.pose(0, 0, vx=0.3)
        self.robot.set_goal(0.9, 0, 1)
        self.spy.point_cloud(
            '/ego_planner_node/grid_map/occupancy', [(0.45, 0.58, 1.0)], stamp=Msg(to_sec=lambda: 0.0)
        )
        msg = trajectory(1, self.new_trajectory_time(), 0, vx=0.3)
        msg.coef_y = [0, 0, 0, 0.12, 0, 0]
        self.send(msg)
        self.ctrl._tick()
        result = self.robot.state()['navigation']
        self.assertEqual(result['state'], 'failed')
        self.assertIn('blocked by occupancy', result['error'])
        self.assertIsNone(self.ctrl._active)

    def test_running_trajectory_rechecks_recent_lidar_even_after_new_clear_scan(self):
        self.pose(0, 0, vx=0.3)
        self.robot.set_goal(0.9, 0, 1)
        self.send(trajectory(1, self.new_trajectory_time(), 0, vx=0.3))
        self.ctrl._tick()
        self.assertEqual(self.robot.state()['navigation']['state'], 'executing')
        topic = '/ego_planner_node/grid_map/cloud'
        self.spy.point_cloud(topic, [(0.05, 0, 0), (0.55, 0.25, 1.0)])
        self.pose(0.01, 0, vx=0.3)
        self.ctrl._tick()
        result = self.robot.state()['navigation']
        self.assertEqual(result['state'], 'failed')
        self.assertIn('blocked by LiDAR', result['error'])

    def test_in_place_turn_near_column_includes_room_for_drift(self):
        # 40 cm sweep radius plus the full 15 cm turn drift allowance.
        self.spy.point_cloud('/ego_planner_node/grid_map/cloud', [(0.54, 0, 1)])
        with self.assertRaisesRegex(SafetyError, 'in-place turn clearance blocked'):
            self.robot.set_goal(0, 0, 1, yaw=math.pi / 2, turn_only=True)

    def test_vision_turns_preserve_locked_height_despite_changing_px4_bias(self):
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._ground_z = -0.2
        self.ctrl._z_lock = 0.8
        state = self.robot.tele.snapshot()
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], -0.2)
        state['vision_height'] = {
            'z': 0.82,
            'frame': state['odom_frame'],
            'epoch': state['odom_epoch'],
            'stamp_s': state['odom_stamp_s'],
            'vz_mps': 0.0,
        }
        for z in (0.90, 0.94):
            state['position'] = (0.0, 0.0, z)
            with patch.object(self.robot.tele, 'snapshot', return_value=state):
                self.robot.set_goal(0, 0, z, yaw=math.pi / 6, turn_only=True)
            self.assertAlmostEqual(self.ctrl._request.xyz[2], 0.8)
            self.assertAlmostEqual(self.ctrl._hold['z'], 0.8)
            self.assertFalse(self.ctrl._request.plan_required)
            self.ctrl._finish('arrived')

        state['vision_height'] = None
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            with self.assertRaisesRegex(SafetyError, 'FAST-LIO height reference'):
                self.robot.set_goal(0, 0, 0.94, yaw=math.pi / 6, turn_only=True)
        self.assertIsNone(self.ctrl.current_goal())

    def test_turn_keeps_settled_origin_pauses_and_retains_start_drift_limit(self):
        c = self.ctrl
        c.flight_height_reference = 'vision'
        c._horizontal_compensation.enabled = True
        state = self.robot.tele.snapshot()
        frame, epoch = state['odom_frame'], state['odom_epoch']
        c._vision_ground = (frame, epoch, 0.0)
        c._z_lock = 1.0
        ref = c._hold = dict(x=0.0, y=0.0, z=1.0, yaw=0.0)
        c._settled_hold = (ref, epoch, frame)
        state.update(
            vision_fresh=True,
            position=(0.054, 0.0, 1.0),
            vision_height=dict(
                z=1.0,
                frame=frame,
                epoch=epoch,
                stamp_s=state['odom_stamp_s'],
                vz_mps=0.0,
                position=(0.054, 0.0, 1.0),
            ),
        )
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            self.robot.set_goal(0.054, 0, 1, yaw=math.pi / 4, turn_only=True)
            self.assertIs(c._hold, ref)
            self.assertEqual(c._request.xyz, (0.0, 0.0, 1.0))
            for x, paused in ((0.12, True), (0.105, True), (0.08, False)):
                state['position'] = (x, 0.0, 1.0)
                c._last_out = time.monotonic() - 0.05
                c._tick()
                self.assertEqual(c._request.turn_paused, paused)
                self.assertEqual(c._hold['yaw'] == 0.0, paused)
                self.assertEqual(c._hold['x'], 0.0)
            # Only 9.6 cm from the hold, but 15 cm from the actual turn start.
            state['position'] = (-0.096, 0.0, 1.0)
            c._tick()
            self.assertIn('horizontal drift limit', c.navigation_status()['error'])

    def test_turn_pauses_and_recovers_on_vision_before_px4_drifts(self):
        c = self.ctrl
        c.flight_height_reference = 'vision'
        c._horizontal_compensation.enabled = True
        c.turn_settle_action = 'warn'
        state = self.robot.tele.snapshot()
        frame, epoch = state['odom_frame'], state['odom_epoch']
        c._vision_ground = (frame, epoch, 0.0)
        c._z_lock = 1.0
        ref = c._hold = dict(x=0.0, y=0.0, z=1.0, yaw=0.0)
        c._settled_hold = (ref, epoch, frame)
        state.update(
            vision_fresh=True,
            vision_height=dict(
                z=1.0,
                frame=frame,
                epoch=epoch,
                stamp_s=state['odom_stamp_s'],
                vz_mps=0.0,
                position=(2.0, 0.0, 1.0),
            ),
        )
        c._horizontal_compensation.begin(dict(state, armed=False, grounded=True), ref)
        state['position'] = (0.03, 0.0, 1.0)
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            self.robot.set_goal(0.03, 0, 1, yaw=math.pi / 4, turn_only=True)
            start = time.monotonic()
            finish_by = c._request.finish_by
            for elapsed, offset, paused in (
                (0.05, 0.097, False),
                (0.10, 0.1171, False),
                (0.15, 0.12, True),
                (1.15, 0.149, True),
                (22.15, 0.081, True),
                (23.61, 0.08, False),
                (23.66, 0.12, True),
                (23.86, 0.079, False),
            ):
                state['vision_height']['position'] = (2.0 + offset, 0.0, 1.0)
                c._navigation_tick(state, start + elapsed)
                self.assertEqual(c._request.turn_paused, paused)
                self.assertEqual(c._hold['yaw'] == 0.0, paused)
                self.assertIs(c._hold, ref)
                self.assertIsNone(c._horizontal_compensation.status()['drift_trip_m'])
            self.assertAlmostEqual(c.navigation_status()['turn_paused_s'], 23.46 + 0.20)
            self.assertEqual(c._request.finish_by, finish_by)
            self.assertAlmostEqual(c.navigation_status()['turn_peak_m'], 0.149)
            state['vision_height']['position'] = (2.15, 0.0, 1.0)
            c._navigation_tick(state, start + 24.0)
            self.assertIn('horizontal drift limit', c.navigation_status()['error'])

    def test_paused_turn_still_checks_obstacles_and_sdk_deadline(self):
        for trigger in ('deadline', 'obstacle'):
            with self.subTest(trigger=trigger):
                self.pose(0.0, 0.0)
                self.robot.set_goal(0, 0, 1, yaw=math.pi / 2, turn_only=True)
                self.ctrl._request.turn_paused = True
                if trigger == 'deadline':
                    self.ctrl._request.finish_by = time.monotonic()
                else:
                    self.spy.point_cloud('/ego_planner_node/grid_map/cloud', [(0.54, 0, 1)])
                self.ctrl._tick()
                result = self.ctrl.navigation_status()
                self.assertEqual(result['state'], 'failed')
                self.assertIn('blocked' if trigger == 'obstacle' else 'deadline', result['error'])

    def test_demo_turn_warns_for_biased_speed_only_with_fresh_bounded_poses(self):
        c = self.ctrl
        c.flight_height_reference = 'vision'
        s = self.robot.tele.snapshot()
        frame, epoch = s['odom_frame'], s['odom_epoch']
        c._vision_ground = (frame, epoch, 0.0)
        c._z_lock = 1.0
        c._hold = dict(x=0.0, y=0.0, z=1.0, yaw=0.0)
        s.update(
            vision_fresh=True,
            velocity=(0.18, 0.0, -0.22),
            vision_height=dict(
                z=1.0,
                frame=frame,
                epoch=epoch,
                stamp_s=s['odom_stamp_s'],
                vz_mps=0.0,
                position=(0, 0, 1),
            ),
        )
        with patch.object(self.robot.tele, 'snapshot', return_value=s):
            with self.assertRaisesRegex(SafetyError, 'settled aircraft'):
                self.robot.set_goal(0, 0, 1, yaw=math.pi / 4, turn_only=True)
            c.turn_settle_action = 'warn'
            for i in range(8):
                dt = (7 - i) * 0.1
                c._turn_stability.observe(
                    dict(
                        s,
                        t=s['t'] - dt,
                        odom_stamp_s=s['odom_stamp_s'] - dt,
                        vision_height=dict(s['vision_height'], stamp_s=s['odom_stamp_s'] - dt),
                    ),
                    time.monotonic() - dt,
                )
            self.robot.set_goal(0, 0, 1, yaw=math.pi / 4, turn_only=True)
            self.assertTrue(c._request.turn_only)
            self.assertFalse(c._request.plan_required)

    def test_in_place_turn_stops_when_the_airframe_drifts(self):
        self.robot.set_goal(0, 0, 1, yaw=math.pi / 2, turn_only=True)
        self.ctrl._tick()
        self.assertEqual(self.robot.state()['navigation']['state'], 'executing')
        self.pose(0.15, 0)
        self.ctrl._tick()
        result = self.robot.state()['navigation']
        self.assertEqual(result['state'], 'failed')
        self.assertIn('horizontal drift limit', result['error'])

    def test_consecutive_turns_keep_first_anchor_and_check_accumulated_drift(self):
        self.robot.set_goal(0, 0, 1, yaw=math.pi / 2, turn_only=True)
        self.ctrl._finish('arrived')
        self.pose(0.04, 0)
        self.robot.set_goal(0.04, 0, 1, yaw=math.pi, turn_only=True)
        self.assertEqual(self.ctrl._request.xyz, (0, 0, 1))
        self.assertEqual(self.ctrl._hold['x'], 0)
        self.ctrl._finish('arrived')
        self.pose(0.151, 0)
        with self.assertRaisesRegex(SafetyError, 'horizontal drift limit'):
            self.robot.set_goal(0.151, 0, 1, yaw=-math.pi / 2, turn_only=True)

    def test_explicit_hover_starts_a_new_turn_anchor(self):
        self.robot.set_goal(0, 0, 1, yaw=math.pi / 2, turn_only=True)
        self.ctrl._finish('arrived')
        self.pose(0.07, 0)
        self.robot.hover()
        self.robot.set_goal(0.07, 0, 1, yaw=math.pi, turn_only=True)
        self.assertAlmostEqual(self.ctrl._request.xyz[0], 0.07)

    def test_in_place_turn_runs_altitude_compensation_without_moving_hold_anchor(self):
        self.robot.set_goal(0, 0, 1, yaw=math.pi / 2, turn_only=True)
        self.pose(0, 0, z=1.10)
        self.ctrl._tick()
        command = self.spy.last('/mavros/setpoint_raw/local')
        self.assertLess(command.position.z, 1.0)
        self.assertEqual(self.ctrl._hold['z'], 1.0)
        self.assertEqual(self.robot.state()['navigation']['state'], 'executing')

    def test_terminal_hover_trims_height_and_checks_the_original_goal(self):
        self.robot.set_goal(0.3, 0.0, 1.0)
        self.ctrl._active = Polynomial(trajectory(1, time.time() - 1.0, 0.3, duration=0.5))
        self.ctrl._request.state = 'executing'
        self.pose(0.3, 0.0, z=1.115)
        self.ctrl._tick()
        msg = next(
            msg for topic, msg, _ in reversed(self.spy.published) if topic == '/mavros/setpoint_raw/local'
        )
        self.assertLess(msg.position.z, 1.0)
        self.assertEqual(self.ctrl._hold['z'], 1.0)
        self.assertEqual(self.robot.state()['navigation']['state'], 'executing')

    def test_active_trajectory_trims_against_physical_height_before_arrival(self):
        self.robot.set_goal(0.6, 0.0, 1.0)
        self.ctrl._active = Polynomial(trajectory(1, time.time() - 0.25, 0.0, vx=0.3))
        self.ctrl._request.state = 'executing'
        state = self.robot.tele.snapshot()
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
        state['vision_height'] = {
            'frame': state['odom_frame'],
            'epoch': state['odom_epoch'],
            'z': 1.12,
            'vz_mps': 0.13,
        }
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            self.ctrl._tick()
        command = self.spy.last('/mavros/setpoint_raw/local')
        self.assertLess(command.position.z, 0.90)
        self.assertEqual(self.ctrl._hold['z'], 1.0)
        self.assertEqual(self.ctrl._request.state, 'executing')

    def test_navigation_compares_height_with_the_verified_takeoff_offset(self):
        self.robot.set_goal(0.6, 0.0, 1.0)
        self.ctrl._active = Polynomial(trajectory(1, time.time() - 0.25, 0.0, vx=0.3))
        self.ctrl._request.state = 'executing'
        state = self.robot.tele.snapshot()
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
        self.ctrl._flight_height_offset = 0.09
        state['position'] = (0, 0, 1.18)
        state['vision_height'] = {
            'frame': state['odom_frame'],
            'epoch': state['odom_epoch'],
            'z': 1.0,
            'vz_mps': 0.0,
        }
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            self.ctrl._tick()
            self.assertEqual(self.ctrl._request.state, 'executing')
            state['position'] = (0, 0, 1.25)
            self.ctrl._tick()
        status = self.ctrl.navigation_status()
        self.assertEqual(status['failure_reason'], 'localization_unavailable')
        self.assertIn('takeoff_offset_z=0.090', status['error'])

    def test_physical_velocity_adapter_preserves_position_mode_and_planner_feedforward(self):
        state = self.robot.tele.snapshot()
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
        state['velocity'] = (0, 0, -0.10)
        state['vision_height'] = dict(
            frame=state['odom_frame'], epoch=state['odom_epoch'], z=1.0, vz_mps=0.07
        )
        hold = dict(x=0.3, y=0.2, z=1.0, yaw=0.0)
        now = 0.0
        with patch('robot_sdk.owl.native.time.monotonic', side_effect=lambda: now):
            # Allow the slow bias estimator to settle; planner feed-forward
            # and the acceleration command must survive the adapter unchanged.
            for _ in range(240):
                self.ctrl._publish(hold, velocity=(0.2, 0.1, 0.07), acceleration=(0.01, 0.02, -0.03), s=state)
                now += 0.05
            command = self.spy.last('/mavros/setpoint_raw/local')
            self.assertEqual(command.type_mask, command.IGNORE_YAW_RATE)
            self.assertAlmostEqual(command.velocity.z, -0.10, delta=0.0001)
            self.assertAlmostEqual(command.velocity.x, -0.1)
            self.assertAlmostEqual(command.velocity.y, 0.2)
            self.assertAlmostEqual(command.acceleration_or_force.z, -0.03)
            self.ctrl._publish(hold, s=state)
            self.assertAlmostEqual(
                self.spy.last('/mavros/setpoint_raw/local').velocity.z, -0.17, delta=0.0001
            )
            self.ctrl._publish(hold, velocity=(0.2, 0.1, 0.07), s=state)
            self.assertAlmostEqual(self.spy.last('/mavros/setpoint_raw/local').velocity.z, 0.07)

    def test_height_bounds_use_map_datum_for_compensated_commands(self):
        self.pose(0, 0, z=1.10)
        state = self.robot.tele.snapshot()
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
        state['vision_height'] = {
            'frame': state['odom_frame'],
            'epoch': state['odom_epoch'],
            'z': 1.0,
            'vz_mps': 0.0,
        }
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[None, None, 0.85], max_m=[None, None, 1.15])
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            self.robot.set_goal(0.6, 0, 1, trajectory_bounds=bounds)
            self.ctrl._active = Polynomial(trajectory(1, time.time() - 0.25, 0, vx=0.3))
            self.ctrl._request.state = 'executing'
            self.ctrl._z_trim = 0.17
            self.ctrl._tick()
            self.assertEqual(self.ctrl._request.state, 'executing')
            self.assertGreater(self.spy.last('/mavros/setpoint_raw/local').position.z, 1.15)

            # A real measured excursion still fails, even if the command is inside.
            state['position'] = (0, 0, 1.26)
            state['vision_height']['z'] = 1.16
            self.ctrl._tick()
        status = self.ctrl.navigation_status()
        self.assertEqual(status['failure_reason'], 'trajectory_bounds_violation')
        self.assertIn('measured_z=1.160', status['error'])
        self.assertIn('map_command_z=', status['error'])
        self.assertIn('offset_z=0.100', status['error'])

    def test_flight_613_survey_reversal_does_not_stack_a_stale_descent_bias(self):
        # At 24.64 s local Z rose about 4.5 cm in 100 ms while PX4 vz was
        # negative. FAST-LIO was still inside the band. Check the published
        # MAVROS target, including the formerly unguarded velocity term.
        c = self.ctrl
        s = self.robot.tele.snapshot()
        c.flight_height_reference = 'vision'
        c._vision_ground = (s['odom_frame'], s['odom_epoch'], -0.072)
        c._global_height_difference_action = 'record'
        c._flight_height_offset = 0.059
        s['position'] = (0, 0, 0.69)
        s['velocity'] = (0, 0, -0.208)
        s['vision_height'] = dict(frame=s['odom_frame'], epoch=s['odom_epoch'], z=0.905, vz_mps=0.119)
        prev = dict(position=(0, 0, 0.645), velocity=(0, 0, -0.132))
        bounds = dict(origin=[0, 0, -0.072], heading=0, min_m=[None, None, 0.75], max_m=[None, None, 1.05])
        with (
            patch.object(self.robot.tele, 'snapshot', return_value=s),
            patch.object(self.robot.tele, 'observation_pose', return_value=prev) as history,
            patch.object(c, '_height_velocity_correction', return_value=-0.171) as learn,
        ):
            self.robot.set_goal(0.6, 0, 0.828, trajectory_bounds=bounds)
            plan = trajectory(1, time.time() - 0.25, 0, vx=0.3)
            plan.coef_z[-1] = 0.828
            c._active, c._request.state = Polynomial(plan), 'executing'
            c._z_trim, c._height_velocity_bias = -0.01, -0.171
            c._tick()
            command = self.spy.last('/mavros/setpoint_raw/local')
            self.assertAlmostEqual(command.position.z, 0.69)
            self.assertAlmostEqual(command.velocity.z, 0.0)
            self.assertAlmostEqual(command.velocity.y, 0.3)
            self.assertEqual(c._height_velocity_bias, 0.0)
            self.assertEqual(c._z_trim, -0.01)
            self.assertEqual(c._request.state, 'executing')
            history.assert_called_once_with(s['odom_stamp_s'] - 0.1, s['odom_epoch'])
            learn.assert_not_called()
            diag = c.navigation_status()['height_difference']
            self.assertAlmostEqual(diag['z_residual_mps'], 0.62)
            self.assertTrue(diag['correction_suspended'])
            self.assertEqual(diag['applied_vz_mps'], 0.0)
            self.assertEqual(diag['learned_vz_mps'], 0.0)
            # The logged out-of-band sample must still terminate the leg.
            s['vision_height']['z'] = 0.674
            c._tick()
            self.assertEqual(c.navigation_status()['failure_reason'], 'trajectory_bounds_violation')
            self.assertEqual(c._z_trim, -0.01)
            learn.assert_not_called()

    def test_survey_slow_height_drift_freezes_corrections_until_recovery(self):
        c = self.ctrl
        s = self.robot.tele.snapshot()
        c.flight_height_reference = 'vision'
        c._vision_ground = (s['odom_frame'], s['odom_epoch'], 0.0)
        c._global_height_difference_action = 'record'
        c._flight_height_offset = 0.05
        s['vision_height'] = dict(frame=s['odom_frame'], epoch=s['odom_epoch'], z=0.96, vz_mps=0.0)
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[None, None, 0.85], max_m=[None, None, 1.15])
        with (
            patch.object(self.robot.tele, 'snapshot', return_value=s),
            patch.object(c, '_vertical_residual', return_value=0.0),
            patch.object(c, '_height_velocity_correction', return_value=-0.08) as learn,
        ):
            self.robot.set_goal(0.6, 0, 1, trajectory_bounds=bounds)
            c._active = Polynomial(trajectory(1, time.time() - 0.25, 0, vx=0.3))
            c._request.state = 'executing'
            c._z_trim, c._height_velocity_bias = 0.02, -0.21
            for deviation in (-0.16, -0.12):
                s['position'] = (0, 0, 0.96 + 0.05 + deviation)
                c._tick()
                command = self.spy.last('/mavros/setpoint_raw/local')
                self.assertAlmostEqual(command.position.z, 1 + 0.05 + deviation)
                self.assertEqual(command.velocity.z, 0.0)
                self.assertEqual(c._z_trim, 0.02)
                self.assertEqual(c._height_velocity_bias, 0.0)
                self.assertTrue(c.navigation_status()['height_difference']['correction_suspended'])
            learn.assert_not_called()
            s['position'] = (0, 0, 0.96 + 0.05 - 0.09)
            c._tick()
            learn.assert_called_once()
            self.assertFalse(c.navigation_status()['height_difference']['correction_suspended'])
            self.assertAlmostEqual(self.spy.last('/mavros/setpoint_raw/local').velocity.z, -0.08)

    def test_global_height_difference_recording_keeps_map_and_freshness_guards(self):
        for failure in ('stale', 'bounds'):
            with self.subTest(failure=failure):
                state = self.robot.tele.snapshot()
                self.ctrl.flight_height_reference = 'vision'
                self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
                self.ctrl._global_height_difference_action = 'record'
                state['position'] = (0, 0, 1.2)
                state['vision_height'] = {
                    'frame': state['odom_frame'],
                    'epoch': state['odom_epoch'],
                    'z': 1.0,
                    'vz_mps': 0.0,
                }
                bounds = dict(origin=[0, 0, 0], heading=0, min_m=[None, None, 0.85], max_m=[None, None, 1.15])
                with patch.object(self.robot.tele, 'snapshot', return_value=state):
                    self.robot.set_goal(0.6, 0, 1, trajectory_bounds=bounds)
                    self.ctrl._active = Polynomial(trajectory(1, time.time() - 0.25, 0, vx=0.3))
                    self.ctrl._request.state = 'executing'
                    with self.assertLogs('rosout.robot_sdk.ego', level='WARNING') as logs:
                        self.ctrl._tick()
                    self.assertIn('action=record', logs.output[0])
                    status = self.ctrl.navigation_status()
                    self.assertEqual(status['state'], 'executing')
                    self.assertTrue(status['height_difference']['exceeded'])
                    self.assertAlmostEqual(status['height_difference']['max_abs_deviation_m'], 0.2)
                    if failure == 'stale':
                        state['vision_height'] = None
                    else:
                        state['vision_height']['z'] = 1.16
                    self.ctrl._tick()
                expected = 'localization_unavailable' if failure == 'stale' else 'trajectory_bounds_violation'
                self.assertEqual(self.ctrl.navigation_status()['failure_reason'], expected)

    def test_global_record_policy_does_not_change_local_or_unbounded_navigation(self):
        for bounds in (None, dict(origin=[0, 0, 0], heading=0, min_m=[-1, -1, 0.5], max_m=[2, 2, 1.5])):
            with self.subTest(bounds=bounds):
                state = self.robot.tele.snapshot()
                self.ctrl.flight_height_reference = 'vision'
                self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
                self.ctrl._global_height_difference_action = 'record'
                state['position'] = (0, 0, 1.2)
                state['vision_height'] = {
                    'frame': state['odom_frame'],
                    'epoch': state['odom_epoch'],
                    'z': 1.0,
                    'vz_mps': 0.0,
                }
                with patch.object(self.robot.tele, 'snapshot', return_value=state):
                    self.robot.set_goal(0.6, 0, 1, trajectory_bounds=bounds)
                    self.ctrl._tick()
                status = self.ctrl.navigation_status()
                self.assertEqual(status['failure_reason'], 'localization_unavailable')
                self.assertEqual(status['height_difference']['action'], 'abort')

    def test_global_height_difference_policy_is_explicit_and_validated(self):
        self.assertEqual(self.ctrl._global_height_difference_action, 'abort')
        configured = EgoControl(self.robot.tele, ego={'global_height_difference_action': 'record'})
        self.assertEqual(configured._global_height_difference_action, 'record')
        with self.assertRaisesRegex(ValueError, 'global_height_difference_action'):
            EgoControl(self.robot.tele, ego={'global_height_difference_action': 'ignore'})

    def test_record_mode_converts_large_height_datum_offset_before_floor_check(self):
        state = self.robot.tele.snapshot()
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
        self.ctrl._global_height_difference_action = 'record'
        state['position'] = (0, 0, 0.25)
        state['vision_height'] = dict(frame=state['odom_frame'], epoch=state['odom_epoch'], z=1.0, vz_mps=0.0)
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[None, None, 0.85], max_m=[None, None, 1.15])
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            self.robot.set_goal(0.6, 0, 1.0, trajectory_bounds=bounds)
            self.ctrl._active = Polynomial(trajectory(1, time.time() - 0.25, 0, vx=0.3))
            self.ctrl._request.state = 'executing'
            self.ctrl._tick()
            self.assertEqual(self.ctrl._request.state, 'executing')
            self.assertAlmostEqual(self.spy.last('/mavros/setpoint_raw/local').position.z, 0.25)
            self.assertAlmostEqual(self.ctrl._z_trim, 0.0)
            state['vision_height']['z'] = 0.84
            self.ctrl._tick()
        self.assertEqual(self.ctrl.navigation_status()['failure_reason'], 'trajectory_bounds_violation')

    def test_height_bounds_reject_legacy_compensated_command_outside_band(self):
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[None, None, 0.85], max_m=[None, None, 1.15])
        self.robot.set_goal(0.3, 0, 1, trajectory_bounds=bounds)
        self.ctrl._active = Polynomial(trajectory(1, time.time() - 1, 0.3, duration=0.5))
        self.ctrl._request.state = 'executing'
        self.pose(0.3, 0)
        self.ctrl._z_trim = 0.17
        self.ctrl._tick()
        self.assertEqual(self.ctrl.navigation_status()['failure_reason'], 'trajectory_bounds_violation')

    def test_height_bounds_limit_compensation_and_unwind_integral(self):
        self.pose(0, 0, z=0.90)
        state = self.robot.tele.snapshot()
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
        state['vision_height'] = {
            'frame': state['odom_frame'],
            'epoch': state['odom_epoch'],
            'z': 1.0,
            'vz_mps': 0.0,
        }
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[None, None, 0.85], max_m=[None, None, 1.15])
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            self.robot.set_goal(0.6, 0, 1, trajectory_bounds=bounds)
            self.ctrl._active = Polynomial(trajectory(1, time.time() - 0.25, 0, vx=0.3))
            self.ctrl._request.state = 'executing'
            self.ctrl._z_trim = 0.17
            self.ctrl._tick()
            self.assertEqual(self.ctrl._request.state, 'executing')
            self.assertAlmostEqual(self.spy.last('/mavros/setpoint_raw/local').position.z, 1.05)
            self.assertAlmostEqual(self.ctrl._z_trim, 0.15)

            # Reproduce a negative takeoff trim carried into the first global survey leg.
            state['position'] = (0, 0, 0.97)
            self.ctrl._z_trim = -0.18
            self.ctrl._tick()
            self.assertEqual(self.ctrl._request.state, 'executing')
            self.assertAlmostEqual(self.spy.last('/mavros/setpoint_raw/local').position.z, 0.82)

            # The next cycle must recover instead of retaining a saturated integral.
            state['vision_height']['z'] = 0.95
            state['position'] = (0, 0, 0.92)
            self.ctrl._tick()
            self.assertGreater(self.spy.last('/mavros/setpoint_raw/local').position.z, 0.82)

            # Never clip an out-of-bounds trajectory into an apparently valid command.
            self.ctrl._active = None
            self.ctrl._hold['z'] = 1.16
            self.ctrl._tick()
        self.assertEqual(self.ctrl.navigation_status()['failure_reason'], 'trajectory_bounds_violation')

    def test_vision_goal_and_hover_use_map_height_despite_px4_offset(self):
        self.pose(0, 0, z=1.20)
        state = self.robot.tele.snapshot()
        self.ctrl.flight_height_reference = 'vision'
        self.ctrl._vision_ground = (state['odom_frame'], state['odom_epoch'], 0.0)
        state['vision_height'] = {
            'frame': state['odom_frame'],
            'epoch': state['odom_epoch'],
            'z': 1.10,
            'vz_mps': 0.0,
        }
        bounds = dict(origin=[0, 0, 0], heading=0, min_m=[None, None, 0.85], max_m=[None, None, 1.15])
        with patch.object(self.robot.tele, 'snapshot', return_value=state):
            self.robot.set_goal(0.6, 0, 1.10, trajectory_bounds=bounds)
            self.ctrl._z_lock = None
            self.ctrl.hover()
        self.assertAlmostEqual(self.ctrl._hold['z'], 1.10)

    def test_goal_from_previous_odom_epoch_is_rejected(self):
        observed = self.robot.state()
        self.pose(5.0, 0.0)
        self.robot.tele._last_jump_t = None
        with self.assertRaisesRegex(SafetyError, 'localization epoch'):
            self.robot.set_goal(
                0.5,
                0.0,
                frame='observation_world',
                observation_stamp_s=observed['odom_stamp_s'],
                odom_epoch=observed['odom_epoch'],
            )

    def test_http_goal_endpoint_uses_observation_stamp_and_replaces_goal(self):
        server = serve(self.robot, host='127.0.0.1', port=0, token='test')
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        try:
            client = RobotClient('127.0.0.1', server.server_port, token='test')
            self.assertEqual(client.health()['trajectory_bounds_api'], 1)
            client.goal(1.0, 0.0, 1.0)
            old = self.ctrl._request
            observed = client.state()
            self.pose(0.15, 0.0)
            new = client.goal(
                0.5,
                0.0,
                frame='observation_world',
                observation_stamp_s=observed['odom_stamp_s'],
                odom_epoch=observed['odom_epoch'],
                trajectory_bounds=dict(
                    origin=[0, 0, 0],
                    heading=0,
                    min_m=[-0.2, -0.2, 0],
                    max_m=[1.0, 0.2, 1.4],
                    epoch=observed['odom_epoch'],
                ),
            )['goal']
            self.assertEqual(old.state, 'superseded')
            self.assertAlmostEqual(new['x'], 0.5)
            self.assertAlmostEqual(new['delta_from_current_world'][0], 0.35)
            self.assertEqual(self.ctrl._request.trajectory_bounds.epoch, observed['odom_epoch'])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
