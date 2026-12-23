"""Offline Go2 SDK contract. No Unitree library, Wi-Fi, SSH or hardware needed."""

import math
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace as NS
from unittest.mock import patch as mock_patch

import numpy as np
from robot_sdk import RobotClient, RobotClientError
from robot_sdk.go2.entry_arc import EntryArc
from robot_sdk.go2.hardware import HandoverError, SwitchReader, Telemetry, Unitree, local_returns, xyz
from robot_sdk.go2.motion import (
    Controller,
    aligning,
    context,
    differential_drive,
    drive,
    limit_delayed_scan,
    motion_limits,
    ramp,
    target,
)
from robot_sdk.go2.navigation import GroundGrid, NoTurnSpace, ray_cells, visible_free_voxels
from robot_sdk.go2.service import Handler
from robot_sdk.mapping import parse_frame
from robot_sdk.survey_map import Capture, Scan, context_key
from robot_sdk.survey_registration import Registrar

OWNER = 'a' * 32


class FakeGo2:
    def __init__(self):
        self.data = dict(
            kind='dog',
            backend='go2',
            position=[0, 0, 0.32],
            heading=0,
            mode='mcf',
            localisation_ok=True,
            odom_frame='odom',
            odom_epoch=1,
            localization_session='b' * 32,
            motor_temperatures_c=[30] * 12,
            body_height_m=0.32,
            avoidance_enabled=True,
            motor_modes=[1] * 12,
            joint_torques_nm=[2] * 12,
            roll_pitch_deg=[1, 1],
            sport_code=100,
            lidar_ok=True,
            battery_fraction=0.91,
        )
        self.commands = []
        self.moving = threading.Event()

    def state(self):
        return dict(self.data)

    def route(self, on):
        self.commands.append(('route', on))

    def move(self, *v):
        self.commands.append(v)
        if any(v):
            self.moving.set()

    def close(self):
        pass

    def camera(self):
        return b'\xff\xd8fixture\xff\xd9'


class TestGo2Service(unittest.TestCase):
    def test_short_odometry_gap_is_diagnostic_only_and_never_masks_other_guards(self):
        self.hw.data.update(localisation_ok=False, odom_receive_age_s=0.42)
        self.assertTrue(self.c.state()['odom_gap_only'])
        self.assertFalse(self.c.state()['motion_ready'])
        with self.assertRaises(ValueError):
            self.c.submit(None, 'velocity', dict(vx=0.1, vy=0))
        self.assertFalse(self.hw.commands)
        for changes in (
            dict(odom_receive_age_s=0.61),
            dict(odom_receive_age_s=0.10),
            dict(lidar_ok=False),
            dict(sensor_error='invalid scan'),
            dict(avoidance_enabled=False),
            dict(roll_pitch_deg=[30, 0]),
            dict(battery_fraction=0.1),
            dict(motor_temperatures_c=[60] * 12),
        ):
            with self.subTest(changes=changes):
                before = self.hw.data.copy()
                self.hw.data.update(changes)
                self.assertFalse(self.c.state()['odom_gap_only'])
                self.hw.data = before

    def setUp(self):
        self.hw = FakeGo2()
        self.c = Controller(self.hw, allow_motion=True)
        self.addCleanup(self.c.close)

    def test_only_registered_onboard_owner_is_independent_of_ssh_heartbeat(self):
        self.c.link_at = time.monotonic() - 5
        with self.assertRaisesRegex(ValueError, 'control link'):
            self.c._check(None)
        self.c.set_autonomy_owner(OWNER)
        self.c.operator(OWNER, 'acquire')
        self.c.operator(OWNER, 'link_watch')
        self.c.operator(OWNER, 'link_beat', 1)
        self.assertTrue(self.c._check(OWNER)['motion_ready'])
        self.hw.data['avoidance_enabled'] = False
        with self.assertRaises(ValueError):
            self.c._check(OWNER)
        self.hw.data['avoidance_enabled'] = True
        self.c.watch['time'] = time.monotonic() - 2
        with self.assertRaisesRegex(ValueError, 'control link'):
            self.c._check(OWNER)

    def test_task_queries_mode_once_across_waypoints_and_again_for_next_owner(self):
        calls = []
        self.hw.data['mode'] = None

        def query():
            calls.append(True)
            self.hw.data['mode'] = 'mcf'

        self.hw.check_task_mode = query
        self.assertTrue(self.c.state()['mode_check_pending'])
        self.assertEqual(calls, [])
        for owner in (OWNER, 'c' * 32):
            self.c.operator(owner, 'acquire')
            self.c.operator(owner, 'acquire')
            self.c.operator(owner, 'link_watch')
            self.c.operator(owner, 'link_beat', 1)
            self.assertFalse(self.c.state()['mode_check_pending'])
            for _ in range(2):
                job = self.c.submit(owner, 'velocity', dict(vx=0.1, vy=0, timeout_s=0.1))
                self.c.worker.join(1)
                self.assertEqual(self.c.jobs[job['id']]['status'], 'done')
            self.c.operator(owner, 'release')
        self.assertEqual(len(calls), 2)

    def test_timeout_rejects_new_owner_and_manual_motion_before_actuation(self):
        def timeout():
            raise ValueError('3104')

        self.hw.check_task_mode = timeout
        with self.assertRaisesRegex(ValueError, '3104'):
            self.c.operator(OWNER, 'acquire')
        self.assertIsNone(self.c.owner)
        with self.assertRaisesRegex(ValueError, '3104'):
            self.c.submit(None, 'velocity', dict(vx=0.1, vy=0))
        self.assertEqual(self.hw.commands, [])

    def test_map_continuation_uses_first_check_but_cannot_replay_a_finished_job(self):
        calls = []
        self.hw.check_task_mode = lambda: calls.append(True)
        p = dict(x=0, y=0, map_context=context(self.hw.data))
        first = self.c.submit(None, 'goto', p, more_legs=True)
        self.c.worker.join(1.2)
        self.assertEqual(self.c.jobs[first['id']]['status'], 'done')
        second = self.c.submit(None, 'goto', p, previous_goal_id=first['id'])
        self.c.worker.join(1.2)
        self.assertEqual(self.c.jobs[second['id']]['status'], 'done')
        self.assertEqual(len(calls), 1)
        with self.assertRaisesRegex(ValueError, 'no longer current'):
            self.c.submit(None, 'goto', p, previous_goal_id=first['id'])
        self.c.submit(None, 'goto', p)
        self.c.worker.join(1)
        self.assertEqual(len(calls), 2)

    def test_lidar_gap_does_not_authorize_motion_or_mask_another_fault(self):
        self.hw.data.update(lidar_ok=False, lidar_receive_age_s=1.02)
        self.assertTrue(self.c.state()['lidar_gap_only'])
        self.assertFalse(self.c.state()['motion_ready'])
        for changes in (
            dict(localisation_ok=False),
            dict(sensor_error='bad scan'),
            dict(avoidance_enabled=False),
            dict(battery_fraction=0.1),
            dict(roll_pitch_deg=[30, 0]),
            dict(lidar_receive_age_s=0.1),
        ):
            before = self.hw.data.copy()
            self.hw.data.update(changes)
            self.assertFalse(self.c.state()['lidar_gap_only'])
            self.assertFalse(self.c.state()['motion_ready'])
            self.hw.data = before

    def client(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.token = 'fixture'
        server.control = self.c
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return RobotClient('127.0.0.1', server.server_port, token=server.token)

    def test_reads_and_read_only_are_passive(self):
        self.c.allow_motion = False
        client = self.client()
        self.assertFalse(client.health()['allow_motion'])
        self.assertEqual(client.state()['battery_fraction'], 0.91)
        self.assertEqual(client.camera_jpeg()[0], self.hw.camera())
        with self.assertRaises(RobotClientError):
            client.move_by(0.2, 0)
        self.assertEqual(self.hw.commands, [])
        client.token = 'wrong'
        with self.assertRaises(RobotClientError) as exc:
            client.state()
        self.assertEqual(exc.exception.status, 401)

    def test_motion_deadline_crosses_http_without_becoming_the_http_timeout(self):
        client = self.client()
        job = client.command('goto', x=1.0, y=0.0, motion_timeout_s=240.0)
        self.assertEqual(job['motion_timeout_s'], 240.0)
        with self.c.lock:
            self.assertGreater(self.c.current['deadline'] - time.monotonic(), 235.0)
            self.assertEqual(self.c.navigation['motion_timeout_s'], 240.0)
        self.c.stop(None)
        self.c.worker.join(1.0)
        with self.assertRaises(RobotClientError):
            client.command('goto', x=1.0, y=0.0, motion_timeout_s=301.0)

    def test_heartbeat_and_operator_stop_do_not_wait_for_planning_lock(self):
        c = self.c
        c.operator(OWNER, 'acquire')
        c.operator(OWNER, 'link_watch')
        c.operator(OWNER, 'link_beat', 1)
        replies = []
        with c.lock:
            thread = threading.Thread(target=lambda: replies.append(c.operator(OWNER, 'link_beat', 2)))
            thread.start()
            thread.join(0.5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(replies[-1]['link_watch']['sequence'], 2)
            thread = threading.Thread(target=lambda: replies.append(c.operator(OWNER, 'stop')))
            thread.start()
            thread.join(0.5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(replies[-1]['phase'], 'stopped')

    def test_validated_motion_window_stops_hardware_while_planning_lock_is_held(self):
        c = self.c
        job = c.submit(None, 'goto', dict(x=1.0, y=0.0))
        self.assertTrue(self.hw.moving.wait(1))
        with c.lock:
            deadline = time.monotonic() + 1.2
            while time.monotonic() < deadline and not c.intent:
                c.link_at = time.monotonic()
                time.sleep(0.02)
            self.assertEqual(c.current.get('guard_stop_reason'), 'validated motion command window expired')
            self.assertEqual(self.hw.commands[-1], (0.0, 0.0, 0.0))
        c.worker.join(1.0)
        self.assertEqual(c.jobs[job['id']]['status'], 'error')

    def test_true_heartbeat_expiry_stops_during_planning_and_cannot_be_revived(self):
        c = self.c
        c.operator(OWNER, 'acquire')
        c.operator(OWNER, 'link_watch')
        c.operator(OWNER, 'link_beat', 1)
        job = c.submit(OWNER, 'goto', dict(x=1.0, y=0.0))
        self.assertTrue(self.hw.moving.wait(1))
        with c.lock:
            with c.watch_lock:
                c.watch['time'] -= 2.0
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and not c.intent:
                time.sleep(0.01)
            self.assertEqual(self.hw.commands[-1], (0.0, 0.0, 0.0))
            with self.assertRaisesRegex(ValueError, 'expired'):
                c.operator(OWNER, 'link_beat', 2)
        c.worker.join(1.0)
        self.assertEqual(c.jobs[job['id']]['status'], 'error')
        self.assertIn('control heartbeat expired', c.jobs[job['id']]['error']['message'])

    def test_flight_commands_invalid_axes_and_wrong_session_rejected(self):
        client = self.client()
        for command in (
            client.takeoff,
            client.land,
            lambda: client.goto(1, 0, 0.5),
            lambda: client.velocity(0, 0, 0.1),
            lambda: client.velocity(0.7, 0),
            lambda: client.rotate(math.nan),
            lambda: client.goal(1, 0, map_context={}),
            lambda: client.move_by(6, 0),
        ):
            with self.subTest(command=command), self.assertRaises(RobotClientError):
                command()
        self.assertEqual(self.hw.commands, [])

    def test_signs_and_arrival(self):
        s = self.hw.state()
        s['heading'] = math.pi / 2
        goal = target(s, 'move_by', dict(dx=-0.5, dy=0.3))
        self.assertTrue(np.allclose(goal, (-0.3, -0.5, math.pi / 2)))
        v, _ = drive(s, goal)
        self.assertLess(v[0], 0)
        self.assertGreater(v[1], 0)
        self.assertLessEqual(math.hypot(*v[:2]), 0.300001)
        for sign in (-1, 1):
            turn = target(s, 'rotate', dict(dyaw=0.5 * sign))
            self.assertGreater(drive(s, turn)[0][2] * sign, 0)
        # Include the wrap across +pi and -pi.
        s['heading'] = math.pi - 0.05
        self.assertGreater(drive(s, (0, 0, -math.pi + 0.05))[0][2], 0)
        self.assertEqual(drive(s, (0, 0, s['heading']))[0], (0.0, 0.0, 0.0))

    def test_waypoints_steer_while_advancing_in_both_directions(self):
        self.c.limits = motion_limits(dict(max_speed_m_s=1, max_yaw_rate_rad_s=math.pi / 3))
        for sign in (-1, 1):
            s = self.hw.state()
            task = dict(op='goto', goal=(1, 1.8 * sign, sign * math.pi / 3))
            previous, phase = (0, 0, 0), None
            peak = 0
            for tick in range(220):
                v, residual, phase = self.c._waypoint_command(s, task, [], 0, phase, previous)
                vx, vy, w = previous = ramp(previous, v, 0.05, self.c.limits)
                if tick == 0:
                    self.assertEqual(phase[0], 'steer')
                    self.assertGreater(vx, 0)
                    self.assertGreater(w * sign, 0)
                if not residual:
                    break
                peak = max(peak, abs(w))
                a = s['heading'] + w * 0.025
                x, y, z = s['position']
                s['position'] = [
                    x + 0.05 * (vx * math.cos(a) - vy * math.sin(a)),
                    y + 0.05 * (vy * math.cos(a) + vx * math.sin(a)),
                    z,
                ]
                s['heading'] += 0.05 * w
            self.assertAlmostEqual(peak, math.pi / 3)
            self.assertEqual(residual, 0)
            self.assertLess(math.dist(s['position'][:2], task['goal'][:2]), 0.065)
            self.assertLess(abs(s['heading'] - task['goal'][2]), 0.045)
        for op, name in [('goto', 'path_turn'), ('move_by', 'translate')]:
            v, _, phase = self.c._waypoint_command(
                self.hw.state(), dict(op=op, goal=(-1, 0, 0)), [], 0, None, (0, 0, 0)
            )
            self.assertEqual(phase[0], name)
            self.assertEqual(v[2] == 0, op == 'move_by')

    def test_heading_rebound_and_small_xy_corrections(self):
        v, _, phase = self.c._waypoint_command(
            self.hw.state(), dict(op='goto', goal=(-0.149, 0, 0)), [], 0, None, (0, 0, 0)
        )
        self.assertEqual(phase[0], 'translate')
        self.assertLess(v[0], 0)
        self.assertGreater(drive(self.hw.state(), (0, 0, 0.04), correcting_yaw=True)[0][2], 0)
        self.assertEqual(drive(self.hw.state(), (0, 0, 0.04))[0][2], 0)

    def test_pivot_shift_finishes_heading_then_requires_xy_correction(self):
        goal = (0.0, 0.0, 0.0)
        s = dict(position=(0.07, 0, 0.31), heading=2.5)
        self.assertTrue(aligning(s, goal, 'rotate', False))
        self.assertTrue(aligning(s, goal, 'goto', True))
        self.assertFalse(aligning(s, goal, 'goto', False))
        s['heading'] = 0.01
        self.assertFalse(aligning(s, goal, 'goto', True))
        self.assertLess(drive(s, goal)[0][0], 0)

    def test_goal_job_settles_then_releases(self):
        client = self.client()
        nav = client.goal(0.2, 0, map_context=context(self.hw.data))['goal']
        self.assertTrue(self.hw.moving.wait(1))
        self.assertFalse(client.stop_goal(expected_goal_id='old')['stopped'])
        self.hw.data['position'] = [0.19, 0, 0.32]
        self.assertEqual(client.wait_job(nav['id'], 1)['status'], 'done')
        self.assertEqual(client.state()['navigation']['state'], 'arrived')
        self.assertEqual(self.hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])

    def test_goal_does_not_finish_while_coasting_or_rebounding(self):
        self.hw.data.update(position=[0.20, 0, 0.32], measured_velocity_world=[0.1, 0, 0])
        job = self.c.submit(None, 'goto', dict(x=0.2, y=0))
        self.c.worker.join(0.65)
        self.assertIsNotNone(self.c.current)
        self.hw.data.update(position=[0.11, 0, 0.32], measured_velocity_world=[0, 0, 0])
        self.assertTrue(self.hw.moving.wait(0.25))
        self.c.link_at = time.monotonic()
        self.hw.data.update(position=[0.19, 0, 0.32])
        self.c.worker.join(1)
        self.assertEqual(self.c.jobs[job['id']]['status'], 'done')

    def test_rear_rolling_goal_turns_only_then_steers_and_does_not_change_target(self):
        hw = FakeGo2()
        c = Controller(
            hw,
            True,
            limits={'max_yaw_rate_rad_s': math.pi / 3},
            navigation=dict(enabled=True, side_clearance_m=0.05),
        )
        self.addCleanup(c.close)
        angles = np.linspace(0, math.tau, 800)
        rays = np.column_stack((3 * np.cos(angles), 3 * np.sin(angles), np.full_like(angles, -0.32)))
        hw.frame = lambda: dict(
            status='ready',
            origin=[0, 0, 0.32],
            position=hw.data['position'],
            stamp_s=time.monotonic(),
            context=context(hw.data),
            points=rays + [0, 0, 0.32],
        )
        c.submit(None, 'goto', dict(x=-4.8, y=0, yaw=math.pi, rolling=True))
        self.assertTrue(hw.moving.wait(1))
        self.assertEqual(c.navigation['phase'], 'turn_to_goal')
        self.assertEqual(hw.commands[-1][:2], (0.0, 0.0))
        self.assertGreater(hw.commands[-1][2], 0)
        hw.data['heading'] = math.radians(163)
        limit = time.monotonic() + 0.8
        while c.current and not any(hw.commands[-1][:2]) and time.monotonic() < limit:
            time.sleep(0.01)
        self.assertEqual(c.navigation['phase'], 'steer')
        self.assertGreater(hw.commands[-1][0], 0)
        self.assertGreater(hw.commands[-1][2], 0)
        self.assertEqual(c.navigation['target'], [-4.8, 0, math.pi])
        self.assertLess(c.navigation['route'][0][0], 0)
        c.close()

    def test_two_leg_entry_steers_only_when_visible_and_keeps_the_true_goal(self):
        hw = FakeGo2()
        c = Controller(hw, True, navigation=dict(enabled=True, side_clearance_m=0.05))
        self.addCleanup(c.close)
        c.ground_supported = True
        grid = c.grid
        grid.free = {(x, y) for x in range(-4, 32) for y in range(-15, 16)}
        hw.frame = lambda: {}
        grid.update = lambda scan: setattr(grid, 'accepted_at', time.monotonic())

        def blocked_entry(*args, **kwargs):
            raise NoTurnSpace('blocked')

        grid.turn_entry = blocked_entry
        via, pocket = (0.18, 0.15), (0.35, 0.48)
        grid.corner_path = lambda *args: [via, pocket]
        c.submit(None, 'goto', dict(x=2, y=0, rolling=True))
        self.assertTrue(hw.moving.wait(1))
        self.assertEqual(c.navigation['route'], [via])
        self.assertEqual(hw.commands[-1][2], 0)
        hw.data['position'] = [0.13, 0.08, 0.32]
        limit = time.monotonic() + 0.8
        while c.current and c.navigation.get('phase') != 'corner_steer' and time.monotonic() < limit:
            time.sleep(0.01)
        # The phase and the hardware command are written in the same tick.
        # Observe them together, after the sweep check completes.
        with c.lock:
            self.assertEqual(c.navigation['phase'], 'corner_steer')
            self.assertEqual(c.navigation['target'], [2, 0, 0])
            self.assertEqual(c.navigation['route'], [pocket])
            self.assertTrue(all(v > 0 for v in hw.commands[-1]))
            grid.occupied.add(grid.cell(pocket))
        c.worker.join(3)
        self.assertEqual(hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])
        self.assertEqual(c.navigation['state'], 'failed')

    def test_differential_rotate_never_corrects_position_drift(self):
        hw = FakeGo2()
        c = Controller(hw, True, drive_model='differential')
        self.addCleanup(c.close)
        job = c.submit(None, 'rotate', dict(dyaw=math.pi / 2))
        self.assertTrue(hw.moving.wait(1))
        hw.data.update(position=[0.10, -0.08, 0.32], heading=math.pi / 2)
        c.worker.join(1.2)
        self.assertEqual(c.jobs[job['id']]['status'], 'done')
        self.assertTrue(all(v[:2] == (0.0, 0.0) for v in hw.commands if len(v) == 3))
        for op in ('rotate', 'set_yaw'):
            v, error, phase = c._waypoint_command(
                dict(hw.state(), heading=0), dict(op=op, goal=(0, 0, math.pi / 2)), [], 0, None, (0, 0, 0)
            )
            self.assertEqual(v[:2], (0.0, 0.0))
            self.assertGreater(v[2], 0)

    def test_terminal_heading_stays_latched_through_small_position_rebound(self):
        c = Controller(FakeGo2(), True, drive_model='differential')
        self.addCleanup(c.close)
        s = dict(c.hw.state(), position=[1.062, 0.029, 0.32], heading=-0.303)
        v, error, phase = c._waypoint_command(
            s, dict(op='goto', goal=(1.0, 0.0, -0.303)), [(1.0, 0.0)], 0, ('final_turn', 0), (0.0, 0.0, 0.52)
        )
        self.assertEqual(v, (0.0, 0.0, 0.0))
        self.assertEqual(error, 0.0)
        self.assertEqual(phase, ('final_turn', 0))
        s.update(position=[0.0, 0.0, 0.32], heading=0.0)
        v, _, _ = differential_drive(s, (-0.05, -0.05, 0.0), motion_limits(dict(min_speed_m_s=0.22)))
        self.assertLess(v[0], 0.0)

    def test_position_goal_ignores_yaw_but_pose_goal_and_return_require_it(self):
        hw = FakeGo2()
        hw.data.update(position=[1.02, 0.0, 0.32], heading=1.8)
        c = Controller(hw, True, drive_model='differential')
        self.addCleanup(c.close)
        task = dict(op='goto', goal=(1.0, 0.0, 0.0), position_only=True)
        self.assertTrue(c._at_goal(hw.state(), task))
        v, residual, _ = c._waypoint_command(hw.state(), task, [(1.0, 0.0)], 0, None, (0, 0, 0))
        self.assertEqual((v, residual), ((0.0, 0.0, 0.0), 0.0))
        self.assertFalse(c._at_goal(hw.state(), dict(task, position_only=False)))
        self.assertFalse(c._at_goal(dict(hw.state(), position=[1.07, 0.0, 0.32]), task))
        self.assertFalse(c._at_goal(dict(hw.state(), measured_velocity_world=[0.1, 0, 0]), task))
        job = c.submit(None, 'goto', dict(x=1.0, y=0.0))
        c.worker.join(1.2)
        self.assertEqual(c.jobs[job['id']]['status'], 'done')
        self.assertEqual(c.navigation['arrival_mode'], 'position')
        self.assertFalse(any(any(v) for v in hw.commands if len(v) == 3))

    def test_terminal_rebound_waits_then_corrects_xy_without_false_arrival(self):
        hw = FakeGo2()
        hw.data.update(position=[1.0, 0.0, 0.32], heading=0.8)
        c = Controller(hw, True, drive_model='differential')
        self.addCleanup(c.close)
        job = c.submit(None, 'goto', dict(x=1.0, y=0.0, yaw=0.0))
        self.assertTrue(hw.moving.wait(1.0))
        with c.lock:
            hw.data.update(position=[1.07, 0.02, 0.32], heading=0.0)
        time.sleep(0.15)
        self.assertIsNotNone(c.current)
        self.assertEqual(c.navigation['phase'], 'final_turn')
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            c.link_at = time.monotonic()
            if c.navigation.get('terminal_retries') == 1 and hw.commands[-1][0] < 0:
                break
            time.sleep(0.01)
        self.assertEqual(c.navigation.get('terminal_retries'), 1)
        self.assertLess(hw.commands[-1][0], 0.0)
        with c.lock:
            hw.data.update(position=[1.01, 0.0, 0.32], heading=0.0)
        deadline = time.monotonic() + 1.0
        while c.current and time.monotonic() < deadline:
            c.link_at = time.monotonic()
            time.sleep(0.02)
        self.assertEqual(c.jobs[job['id']]['status'], 'done')

    def mapped_hardware(self):
        hw = FakeGo2()
        angles = np.linspace(0, math.tau, 600)
        points = np.column_stack((3 * np.cos(angles), 3 * np.sin(angles), np.full(600, 0.32)))
        hw.frame = lambda: dict(
            status='ready',
            position=hw.data['position'],
            origin=[0, 0, 0.32],
            points=points,
            stamp_s=time.monotonic(),
            context=context(hw.data),
        )
        return hw

    def test_background_map_does_not_block_motion_updates(self):
        hw = self.mapped_hardware()
        c = Controller(hw, True, navigation=dict(enabled=True), background_mapping=True)
        self.addCleanup(c.close)
        deadline = time.monotonic() + 1.0
        while c.mapping.latest()[0] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        update = c.mapping.grid.update

        def slow(frame):
            entered.set()
            release.wait(1.0)
            return update(frame)

        c.mapping.grid.update = slow
        self.assertTrue(entered.wait(1.0))
        c.submit(None, 'goto', dict(x=1.0, y=0.0))
        self.assertTrue(hw.moving.wait(0.3))
        before = len(hw.commands)
        time.sleep(0.25)
        self.assertGreaterEqual(len(hw.commands) - before, 3)
        c.stop(None)
        release.set()
        c.worker.join(1.0)

    def test_delayed_map_publication_does_not_refresh_old_sensor_time(self):
        hw = self.mapped_hardware()
        c = Controller(hw, False, navigation=dict(enabled=True), background_mapping=True)
        self.addCleanup(c.close)
        deadline = time.monotonic() + 1.0
        while c.mapping.latest()[0] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        entered, release, second, finish = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        self.addCleanup(release.set)
        self.addCleanup(finish.set)
        update = c.mapping.grid.update
        calls = [0]

        def slow(frame):
            calls[0] += 1
            if calls[0] == 1:
                entered.set()
                release.wait(4.0)
            else:
                second.set()
                finish.wait(1.0)
            return update(frame)

        c.mapping.grid.update = slow
        self.assertTrue(entered.wait(1.0))
        time.sleep(3.05)
        release.set()
        self.assertTrue(second.wait(0.5))
        state = c.state()
        self.assertIn('stale', state['ground_grid']['error'])
        self.assertTrue(state['background_mapping'])
        finish.set()

    def test_ground_scan_slows_after_one_second_and_stops_after_three(self):
        hw = self.mapped_hardware()
        c = Controller(hw, True, navigation=dict(enabled=True))
        self.addCleanup(c.close)
        c.state()
        c.grid_at = time.monotonic()
        c.grid.accepted_at = time.monotonic() - 0.617
        self.assertIsNone(c.state()['ground_grid']['error'])
        self.assertFalse(c.state()['lidar_degraded'])
        c.grid.accepted_at = time.monotonic() - 1.10
        self.assertTrue(c.state()['motion_ready'])
        self.assertTrue(c.state()['lidar_degraded'])
        c.grid.accepted_at = time.monotonic() - 3.01
        self.assertIn('stale', c.state()['ground_grid']['error'])
        self.assertFalse(c.state()['motion_ready'])

    def test_delayed_scan_reduces_speed_without_steering_into_another_corridor(self):
        slow = dict(lidar_degraded=True)
        for v in ((1.0, 0.0, 0.8), (-0.4, 0.3, -0.5), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.1, 0.0, 0.2)):
            self.assertEqual(limit_delayed_scan({}, v), v)
            out = limit_delayed_scan(slow, v)
            self.assertLessEqual(math.hypot(*out[:2]), min(0.22, math.hypot(*v[:2])) + 1e-12)
            self.assertLessEqual(abs(out[2]), min(math.radians(30), abs(v[2])) + 1e-12)
            np.testing.assert_allclose(np.cross(v, out), 0, atol=1e-12)
            if any(v):
                self.assertGreater(np.dot(v, out), 0)

    def test_short_car_approach_does_not_predict_past_its_checked_endpoint(self):
        hw = FakeGo2()
        c = Controller(
            hw,
            True,
            drive_model='differential',
            navigation=dict(enabled=True, cell_m=0.05, side_clearance_m=0.05),
        )
        self.addCleanup(c.close)
        c.ground_supported = True
        grid = c.grid
        grid.free = {(i, j) for i in range(-20, 81) for j in range(-80, 81)}
        grid.occupied = {(11, j) for j in range(-5, 6)}
        hw.frame = lambda: {}
        grid.update = lambda scan: setattr(grid, 'accepted_at', time.monotonic())
        grid.turn_entry = lambda *args, **kwargs: (0.1, 0)
        grid.turn_clear = lambda *args, **kwargs: False
        self.assertTrue(grid.swept_clear((0, 0), (0.1, 0), 0))
        self.assertFalse(grid.arc_clear((0, 0), 0, (0.22, 0, 0), 0.8))
        c.submit(None, 'goto', dict(x=0, y=-3, rolling=True))
        self.assertTrue(hw.moving.wait(1))
        time.sleep(0.5)
        with c.lock:
            self.assertEqual(c.navigation['phase'], 'turn_approach')
            self.assertEqual(c.navigation.get('obstacle_stops', 0), 0)
            speeds = [v[0] for v in hw.commands if len(v) == 3]
            self.assertGreater(max(speeds), 0.08)
            self.assertLessEqual(max(speeds), 0.125)

    def recovery_controller(self):
        hw = FakeGo2()
        hw.data['position'] = [0.02, 0, 0.32]
        c = Controller(
            hw,
            True,
            drive_model='differential',
            limits=dict(max_speed_m_s=0.5),
            navigation=dict(enabled=True, cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded'),
        )
        self.addCleanup(c.close)
        c.ground_supported = True
        c.grid.free = {(i, j) for i in range(-50, 51) for j in range(-50, 51)}
        c.grid.occupied = {(8, 0)}
        hw.frame = lambda: {}

        def refresh(scan):
            c.grid.accepted_at = time.monotonic()
            c.grid.generation += 1

        c.grid.update = refresh
        return hw, c

    def test_entry_arc_rejects_mismatched_requests_and_brakes_for_a_new_obstacle(self):
        hw, c = self.recovery_controller()
        c.grid.occupied.clear()
        arc = EntryArc(hw.data['position'], 0, 50)
        command = dict(
            x=arc.endpoint[0],
            y=arc.endpoint[1],
            yaw=arc.end_heading,
            rolling=True,
            observation=True,
            entry_arc_deg=50,
        )
        for bad in (dict(observation=False), dict(x=2), dict(entry_arc_deg=0), dict(entry_arc_deg=True)):
            with self.assertRaises(ValueError):
                c.submit(None, 'goto', dict(command, **bad))
        self.assertEqual(hw.commands, [])
        job = c.submit(None, 'goto', command)
        self.assertTrue(hw.moving.wait(1))
        with c.lock:
            self.assertEqual(c.navigation['phase'], 'entry_arc_left')
            c.grid.occupied.add((8, 0))
        c.worker.join(1)
        self.assertFalse(c.worker.is_alive())
        self.assertEqual(c.jobs[job['id']]['status'], 'error')
        self.assertTrue(c.jobs[job['id']]['error']['route_blocked'])
        self.assertEqual(hw.commands[-2:], [(0, 0, 0), ('route', False)])

    def test_stalled_forward_entry_aborts_without_retry(self):
        hw, c = self.recovery_controller()
        c.grid.occupied.clear()
        arc = EntryArc(hw.data['position'], 0, 50)
        job = c.submit(
            None,
            'goto',
            dict(
                x=arc.endpoint[0],
                y=arc.endpoint[1],
                yaw=arc.end_heading,
                rolling=True,
                observation=True,
                entry_arc_deg=50,
            ),
        )
        deadline = time.monotonic() + 3
        while c.worker.is_alive() and time.monotonic() < deadline:
            c.link_at = time.monotonic()
            c.worker.join(0.05)
        self.assertFalse(c.worker.is_alive())
        error = c.jobs[job['id']]['error']
        self.assertIn('without displacement', error['message'])
        self.assertTrue(error['inspection_required'])
        self.assertNotIn('route_blocked', error)
        self.assertEqual(hw.commands[-2:], [(0, 0, 0), ('route', False)])

    def test_entry_arc_stops_on_localization_change(self):
        hw, c = self.recovery_controller()
        c.grid.occupied.clear()
        arc = EntryArc(hw.data['position'], 0, -50)
        job = c.submit(
            None,
            'goto',
            dict(
                x=arc.endpoint[0],
                y=arc.endpoint[1],
                yaw=arc.end_heading,
                rolling=True,
                observation=True,
                entry_arc_deg=-50,
            ),
        )
        self.assertTrue(hw.moving.wait(1))
        hw.data['odom_epoch'] += 1
        c.worker.join(1)
        self.assertFalse(c.worker.is_alive())
        self.assertIn('odometry reset', c.jobs[job['id']]['error']['message'])
        self.assertEqual(hw.commands[-2:], [(0, 0, 0), ('route', False)])

    def test_margin_recovery_replans_to_same_goal_after_braking_and_new_scans(self):
        hw, c = self.recovery_controller()
        c.submit(None, 'goto', dict(x=1, y=0, yaw=0, rolling=True))
        self.assertTrue(hw.moving.wait(1))
        with c.lock:
            self.assertEqual(c.navigation['phase'], 'recovery_reverse')
            self.assertLess(hw.commands[-1][0], 0)
            self.assertEqual(c.navigation['target'], [1.0, 0.0, 0.0])
            hw.data['position'] = [-0.08, 0, 0.32]
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            c.link_at = time.monotonic()
            if c.navigation.get('state') == 'executing' and c.navigation.get('phase') != 'recovery_braking':
                break
            time.sleep(0.02)
        with c.lock:
            self.assertEqual(c.navigation['state'], 'executing')
            self.assertEqual(c.navigation['target'], [1.0, 0.0, 0.0])
            self.assertEqual(c.navigation['recoveries'], 1)
            self.assertIn((8, 0), c.grid.occupied)
            self.assertTrue(c.navigation['route'])
        c.stop(None)
        c.worker.join(1.0)
        self.assertEqual(hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])

    def test_measured_recovery_rejection_brakes_then_reobserves_before_a_bounded_retry(self):
        from robot_sdk.go2.recovery import recovery_safe

        hw, c = self.recovery_controller()
        calls = []

        def check(*args, **kwargs):
            calls.append(time.monotonic())
            if len(calls) == 1:
                kwargs['diagnostics'].update(reason='measured_clearance_decreased')
                return False
            return recovery_safe(*args, **kwargs)

        with mock_patch('robot_sdk.go2.motion.recovery_safe', side_effect=check):
            job = c.submit(None, 'goto', dict(x=1, y=0, yaw=0, rolling=True))
            self.assertTrue(hw.moving.wait(1.5))
            self.assertGreaterEqual(calls[1] - calls[0], 0.4)
            self.assertEqual(c.navigation['recoveries'], 2)
            self.assertNotIn('error', c.jobs[job['id']])
            c.stop(None)
            c.worker.join(1)
        self.assertEqual(hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])

    def test_new_obstacle_interrupts_recovery_and_releases_control(self):
        hw, c = self.recovery_controller()
        job = c.submit(None, 'goto', dict(x=1, y=0, yaw=0, rolling=True))
        self.assertTrue(hw.moving.wait(1))
        with c.lock:
            c.grid.occupied.add((-8, 0))
        c.worker.join(1.0)
        self.assertEqual(c.jobs[job['id']]['status'], 'error')
        self.assertIn('Go2 recovery rejected:', c.jobs[job['id']]['error']['message'])
        self.assertTrue(c.jobs[job['id']]['error']['route_blocked'])
        self.assertEqual(
            c.jobs[job['id']]['error']['recovery_rejection']['reason'], 'physical_sweep_occupied'
        )
        self.assertEqual(hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])

    def test_safe_forward_route_has_priority_over_unknown_margin_recovery(self):
        hw, c = self.recovery_controller()
        c.grid.occupied.clear()
        c.grid.free.remove((-8, -5))
        hw.data['position'] = [0.0, 0.0, 0.32]
        c.submit(None, 'goto', dict(x=1.0, y=0.0, yaw=0.0, rolling=True))
        self.assertTrue(hw.moving.wait(1.0))
        self.assertEqual(c.navigation['recoveries'], 0)
        self.assertGreater(hw.commands[-1][0], 0)

    def test_near_goal_heading_uses_only_the_required_sweep_and_never_a_turn_pocket(self):
        hw, c = self.recovery_controller()
        c.grid.occupied.clear()
        hw.data['heading'] = 1.64
        c.grid.turn_clear = lambda *args: False

        def forbidden(*args, **kwargs):
            raise AssertionError('global turn or route search reached near the goal')

        c.grid.turn_entry = c.grid.turn_toward_corridor = c.grid.rolling_route = forbidden
        job = c.submit(None, 'goto', dict(x=0.0, y=0.0, yaw=0.0, rolling=True))
        self.assertTrue(hw.moving.wait(1.0))
        self.assertEqual(c.navigation['phase'], 'terminal_heading')
        hw.data['heading'] = 0.0
        c.worker.join(1.2)
        self.assertEqual(c.jobs[job['id']]['status'], 'done', c.jobs[job['id']])
        self.assertTrue(all(v[:2] == (0.0, 0.0) for v in hw.commands if len(v) == 3))
        self.assertEqual(c.navigation['terminal']['corrections'], 0)
        self.assertEqual(hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])

    def test_entering_terminal_mode_discards_an_old_global_route_and_keeps_goal(self):
        hw, c = self.recovery_controller()
        c.grid.occupied.clear()
        job = c.submit(None, 'goto', dict(x=1.0, y=0.0, yaw=0.0, rolling=True))
        self.assertTrue(hw.moving.wait(1.0))
        with c.lock:

            def forbidden(*args, **kwargs):
                raise AssertionError('old global route resumed after terminal capture')

            c.grid.turn_entry = c.grid.turn_toward_corridor = c.grid.rolling_route = forbidden
            hw.data.update(position=[0.99, 0.0, 0.32], heading=1.64)
            start = len(hw.commands)
        deadline = time.monotonic() + 0.8
        while time.monotonic() < deadline and c.navigation.get('phase') != 'terminal_heading':
            c.link_at = time.monotonic()
            time.sleep(0.01)
        self.assertEqual(c.navigation['phase'], 'terminal_heading')
        hw.data['heading'] = 0.0
        c.worker.join(1.2)
        self.assertEqual(c.jobs[job['id']]['status'], 'done', c.jobs[job['id']])
        self.assertEqual(c.navigation['target'], [1.0, 0.0, 0.0])
        self.assertTrue(all(v[:2] == (0.0, 0.0) for v in hw.commands[start:] if len(v) == 3))

    def test_background_support_history_survives_snapshot_publication(self):
        hw = self.mapped_hardware()
        original = hw.frame
        frame = original()
        hw.frame = lambda: frame
        c = Controller(hw, False, navigation=dict(enabled=True), background_mapping=True)
        self.addCleanup(c.close)
        deadline = time.monotonic() + 1.0
        while c.mapping.latest()[0] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        initial = c.mapping.latest()[1]
        source_time = initial.accepted_at
        ctx = (hw.data['localization_session'], hw.data['odom_frame'], hw.data['odom_epoch'])
        c.mapping.note_support((4.0, 0.0), ctx)
        c.mapping.note_support((8.0, 0.0), ('wrong', 'odom', 0))
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and c.mapping.latest()[0] < 2:
            time.sleep(0.01)
        view = c.mapping.latest()[1]
        self.assertIn(view.cell((4.0, 0.0)), view.free)
        self.assertNotIn(view.cell((8.0, 0.0)), view.free)
        self.assertEqual(view.accepted_at, source_time)
        time.sleep(0.06)
        self.assertIn(c.mapping.latest()[1].cell((4.0, 0.0)), c.mapping.latest()[1].free)

    def test_rolling_final_aim_leaves_room_for_rebound_without_loosening_arrival(self):
        task = dict(op='goto', goal=(1, 0, 0), rolling=True)

        def tick(x, vx):
            s = dict(self.hw.state(), position=(x, 0, 0.32))
            return self.c._waypoint_command(s, task, [(1, 0)], 0, ('translate', 0), (vx, 0, 0))[0][0]

        self.assertGreater(tick(0.957, 0.22), 0)
        self.assertEqual(tick(0.982, 0.22), 0)
        self.assertEqual(tick(0.94, 0), 0)
        self.assertGreater(tick(0.93, 0), 0)

    def test_close_intermediate_corner_is_not_terminal_after_replanning(self):
        task = dict(op='goto', goal=(0.05, 1.0, math.pi / 2), rolling=True)
        v, residual, phase = self.c._waypoint_command(
            self.hw.state(), task, [(0.05, 0), (0.05, 1.0)], 0, None, (0, 0, 0)
        )
        self.assertEqual(phase, ('translate', 0))
        self.assertGreater(v[0], 0)
        self.assertAlmostEqual(residual, 0.05)

    def test_rolling_goal_extends_without_stopping_or_using_camera(self):
        hw = FakeGo2()
        hw.camera = lambda: self.fail('rolling navigation must use lidar')
        c = Controller(hw, True, navigation=dict(enabled=True, side_clearance_m=0.05))
        self.addCleanup(c.close)
        angles = np.linspace(0, math.tau, 800)
        # Floor returns expose a moving window of free space, without
        # inventing an occupied ring at the edge of every scan.
        rays = np.column_stack((3 * np.cos(angles), 3 * np.sin(angles), np.full_like(angles, -0.32)))

        def frame():
            p = hw.data['position']
            return dict(
                status='ready',
                origin=p,
                position=p,
                context=context(hw.data),
                stamp_s=time.monotonic(),
                points=rays + p,
            )

        hw.frame = frame
        job = c.submit(None, 'goto', dict(x=3.0, y=0, rolling=True))
        self.assertTrue(hw.moving.wait(1))
        self.assertTrue(c.navigation['partial'])
        for _ in range(6):
            with c.lock:
                c.link_at = time.monotonic()
                if not c.navigation['partial']:
                    break
                nxt = c.navigation['route'][-1]
                hw.data['position'] = [nxt[0] - 0.40, nxt[1], 0.32]
                c.grid_at = -math.inf
            time.sleep(0.31)
        self.assertFalse(c.navigation['partial'])
        self.assertEqual(c.navigation['route'][-1], (3.0, 0))
        self.assertEqual(c.navigation['target'], [3.0, 0, 0])
        self.assertNotIn((0, 0, 0), hw.commands[2:])
        c.link_at = time.monotonic()
        hw.data['position'] = [2.99, 0, 0.32]
        c.worker.join(1.2)
        self.assertEqual(c.jobs[job['id']]['status'], 'done')
        self.assertEqual(hw.commands[-2:], [(0, 0, 0), ('route', False)])

    def test_configured_path_budget_200m_and_speed_one(self):
        c = Controller(
            FakeGo2(),
            True,
            limits=dict(max_speed_m_s=1),
            navigation=dict(enabled=True, max_path_length_m=200),
        )
        self.addCleanup(c.close)
        self.assertEqual(c.path_limit_m, 200)
        self.assertEqual(c.limits['max_speed_m_s'], 1)
        with self.assertRaises(ValueError):
            Controller(FakeGo2(), True, navigation=dict(max_path_length_m=201))

    def test_missing_bms_interrupts_combined_motion_and_releases(self):
        job = self.c.submit(None, 'goto', dict(x=1, y=-0.6))
        self.assertTrue(self.hw.moving.wait(1))
        self.assertGreater(self.hw.commands[-1][0], 0)
        self.assertLess(self.hw.commands[-1][2], 0)
        self.hw.data.update(battery_fraction=None, bms_status='no_cell_voltage', supply_voltage_v=29.1)
        self.c.worker.join(1)
        self.assertEqual(self.c.jobs[job['id']]['status'], 'error')
        self.assertIn('电芯', self.c.state()['motion_blocked'])
        self.assertEqual(self.hw.commands[-2:], [(0, 0, 0), ('route', False)])

    def test_differential_drive_never_translates_sideways(self):
        state, limits = self.hw.state(), motion_limits(dict(max_speed_m_s=0.25))
        for x, y in ((3, 1), (3, -1), (-1, 2), (-1, -2), (0, 0.1), (0, -0.1), (-0.1, 0)):
            v, _, _ = differential_drive(state, (x, y, 0), limits)
            self.assertEqual(v[1], 0)
        v, _, phase = differential_drive(state, (0, 0.1, 0), limits)
        self.assertEqual(v[0], 0)
        self.assertGreater(v[2], 0)
        v, _, _ = differential_drive(state, (-0.1, 0, 0), limits)
        self.assertLess(v[0], 0)
        self.c.drive_model = 'differential'
        with self.assertRaisesRegex(ValueError, 'lateral'):
            self.c.submit(None, 'velocity', dict(vx=0, vy=0.1))

    def test_vector_grid_erosion_matches_full_footprint_definition(self):
        rng = np.random.default_rng(32)
        for resolution in (0.05, 0.1):
            grid = GroundGrid(cell_m=resolution)
            grid.free = {(i, j) for i in range(-17, 22) for j in range(-19, 21) if rng.random() > 0.02}
            grid.occupied = {(-5, 6), (10, -9), (25, 0), (-23, -19)}
            expected = {
                p
                for p in grid.free
                if all(
                    (p[0] + dx, p[1] + dy) in grid.free and (p[0] + dx, p[1] + dy) not in grid.occupied
                    for dx, dy in grid.margin
                )
            }
            self.assertEqual(grid.allowed(), expected)

    def test_differential_corridor_uses_body_width_and_keeps_obstacles(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05)
        grid.free = {(i, j) for i in range(-10, 41) for j in range(-20, 21)}
        grid.occupied = {(i, 5) for i in range(-10, 70)}
        start, goal = (0, 0), (3.5, 0)
        self.assertFalse(grid.turn_clear(start))
        self.assertIsNone(grid.turn_entry(start, 0, goal, differential=True))
        (p,) = grid.rolling_route(start, 0, goal, differential=True)
        self.assertTrue(grid.swept_clear(start, p, 0))
        self.assertFalse(grid.segment_clear(start, p))
        grid.occupied.add(grid.cell((0.3, 0)))
        with self.assertRaises(ValueError):
            grid.rolling_route(start, 0, goal, differential=True)

    def test_gentle_forward_arc_can_leave_rear_blind_corner_without_entering_it(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05)
        grid.free = {(i, j) for i in range(-20, 50) for j in range(-30, 31)}
        grid.free.remove((-8, -5))
        self.assertFalse(grid.swept_clear((0, 0), (0, 0), 0))
        self.assertTrue(grid.arc_clear((0, 0), 0, (0.24, 0, -0.52), 0.8))
        self.assertFalse(grid.arc_clear((0, 0), 0, (0.24, 0, -math.pi / 3), 0.8))
        self.assertFalse(grid.arc_clear((0, 0), 0, (-0.24, 0, -0.52), 0.8))
        grid.occupied.add((-8, -5))
        self.assertFalse(grid.arc_clear((0, 0), 0, (0.24, 0, -0.52), 0.8))

    def test_differential_settles_inside_existing_pose_tolerance(self):
        hw = FakeGo2()
        hw.data.update(position=[0.25, 0, 0.32], heading=0.035, measured_velocity_world=[0, 0, 0])
        c = Controller(hw, True, drive_model='differential')
        self.addCleanup(c.close)
        job = c.submit(None, 'goto', dict(x=0.20, y=0, yaw=0))
        c.worker.join(1)
        self.assertEqual(c.jobs[job['id']]['status'], 'done')
        self.assertFalse(any(any(v) for v in hw.commands if len(v) == 3))
        self.assertEqual(hw.commands[-2:], [(0, 0, 0), ('route', False)])

    def test_authorized_bms_override_is_bounded_and_preserves_other_guards(self):
        hw = FakeGo2()
        c = Controller(hw, True, limits=dict(max_speed_m_s=0.25), battery_telemetry_override=True)
        self.addCleanup(c.close)
        hw.data.update(battery_fraction=None, bms_status='no_cell_voltage', supply_voltage_v=30.1)
        state = c.state()
        self.assertTrue(state['motion_ready'])
        self.assertIsNone(state['battery_fraction'])
        self.assertTrue(state['battery_telemetry_override_active'])
        for change in (
            dict(supply_voltage_v=27.9),
            dict(motor_temperatures_c=[60] * 12),
            dict(avoidance_enabled=False),
            dict(bms_status='ok', battery_fraction=0.10),
        ):
            original = dict(hw.data)
            hw.data.update(change)
            self.assertFalse(c.state()['motion_ready'], change)
            hw.data = original
        hw.data['supply_voltage_v'] = 27.9
        self.assertIn('28V', c.state()['motion_blocked'])
        hw.data['supply_voltage_v'] = None
        self.assertIn('电压遥测失效', c.state()['motion_blocked'])
        hw.data['supply_voltage_v'] = 30.1
        job = c.submit(None, 'goto', dict(x=0.2, y=0))
        self.assertTrue(hw.moving.wait(1))
        c.battery_override_until = time.monotonic() - 1
        c.worker.join(1)
        self.assertEqual(c.jobs[job['id']]['status'], 'error')
        self.assertIn('已到期', c.jobs[job['id']]['error']['guard_sample']['motion_blocked'])
        self.assertEqual(hw.commands[-2:], [(0, 0, 0), ('route', False)])
        with self.assertRaisesRegex(ValueError, '0.28'):
            Controller(FakeGo2(), True, limits=dict(max_speed_m_s=1), battery_telemetry_override=True)

    def test_explicit_slow_return_battery_floor_preserves_real_telemetry_and_guards(self):
        hw = FakeGo2()
        hw.data.update(battery_fraction=0.22, bms_status='ok')
        default = Controller(hw, True)
        self.addCleanup(default.close)
        self.assertFalse(default.state()['motion_ready'])
        c = Controller(hw, True, limits=dict(max_speed_m_s=0.28), minimum_battery_fraction=0.20)
        self.addCleanup(c.close)
        self.assertTrue(c.state()['motion_ready'])
        self.assertEqual(c.state()['battery_fraction'], 0.22)
        self.assertEqual(c.state()['minimum_battery_fraction'], 0.20)
        for change in (
            dict(battery_fraction=0.19),
            dict(bms_status='no_cell_voltage', battery_fraction=None),
            dict(avoidance_enabled=False),
            dict(motor_temperatures_c=[60] * 12),
        ):
            original = dict(hw.data)
            hw.data.update(change)
            self.assertFalse(c.state()['motion_ready'])
            hw.data = original
        for value, speed in ((0.19, 0.28), (0.26, 0.28), (float('nan'), 0.28), (0.20, 0.5)):
            with self.assertRaises(ValueError):
                Controller(hw, True, limits=dict(max_speed_m_s=speed), minimum_battery_fraction=value)

    def test_transient_destination_hit_brakes_then_resumes_same_goal(self):
        hw = FakeGo2()
        hw.data['measured_velocity_world'] = [0, 0, 0]
        c = Controller(
            hw,
            True,
            drive_model='differential',
            navigation=dict(enabled=True, side_clearance_m=0.05, cell_m=0.05),
        )
        self.addCleanup(c.close)
        changed = threading.Event()
        angles = np.linspace(0, math.tau, 900)
        rays = np.column_stack((3 * np.cos(angles), 3 * np.sin(angles), np.full_like(angles, 0.32)))

        def frame():
            return dict(
                status='ready',
                position=hw.data['position'],
                origin=[0, 0, 0.32],
                stamp_s=time.monotonic(),
                context=context(hw.data),
                points=np.vstack((rays, [[0.9, 0, 0.32]])) if changed.is_set() else rays,
            )

        hw.frame = frame
        job = c.submit(None, 'goto', dict(x=0.9, y=0, yaw=0, rolling=True))
        self.assertTrue(hw.moving.wait(1))
        changed.set()
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline and c.navigation.get('phase') != 'obstacle_stop':
            c.link_at = time.monotonic()
            time.sleep(0.02)
        self.assertEqual(c.navigation['phase'], 'obstacle_stop')
        self.assertEqual(c.jobs[job['id']]['status'], 'running')
        self.assertEqual(hw.commands[-1], (0, 0, 0))
        # Waiting for a transient destination must outlive the 2.5 s braking
        # deadline once the robot is stationary with fresh scans.
        deadline = time.monotonic() + 2.7
        while time.monotonic() < deadline:
            c.link_at = time.monotonic()
            time.sleep(0.03)
        self.assertEqual(c.navigation['state'], 'waiting_for_destination')
        self.assertTrue(c.navigation['brake_verified'])
        self.assertEqual(c.jobs[job['id']]['status'], 'running')
        changed.clear()
        deadline = time.monotonic() + 1.8
        while time.monotonic() < deadline and c.navigation.get('replans', 0) == 0:
            c.link_at = time.monotonic()
            time.sleep(0.02)
        self.assertGreaterEqual(c.navigation.get('replans', 0), 1)
        self.assertEqual(c.navigation['target'], [0.9, 0, 0])
        hw.data['position'] = [0.9, 0, 0.32]
        c.link_at = time.monotonic()
        c.worker.join(1.1)
        self.assertEqual(c.jobs[job['id']]['status'], 'done')

    def test_destination_uses_requested_orientation_and_keeps_hit_source(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05)
        goal = (1, 0, 0)
        grid.occupied.add(grid.cell((1, 0.30)))
        with self.assertRaisesRegex(ValueError, 'occupied'):
            grid.check_destination((0.5, 0), goal)
        grid.check_destination((0.5, 0), goal, 0)
        grid.occupied.add(grid.cell((1, 0.1)))
        with self.assertRaisesRegex(ValueError, 'occupied'):
            grid.check_destination((0.5, 0), goal, 0)
        self.assertTrue(grid.destination_evidence(goal, 0)['occupied_cells'])

    def test_near_destination_edge_hit_allows_only_a_safe_observation_approach(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        grid.free = {(i, j) for i in range(-30, 61) for j in range(-30, 31)}
        goal = (1.0, 0.0, math.pi / 2)
        grid.occupied.add(grid.cell((1.0, 0.30)))
        self.assertNotIn(grid.cell(goal), grid.occupied)
        self.assertFalse(grid.swept_clear(goal, goal, goal[2]))
        with self.assertRaisesRegex(ValueError, 'occupied'):
            grid.check_destination((0.0, 0.0), goal, goal[2])
        route = grid.rolling_route((0.0, 0.0), 0.0, goal, differential=True)
        self.assertNotEqual(route[-1], goal[:2])
        self.assertTrue(grid.swept_clear((0.0, 0.0), route[0], 0.0))
        self.assertIn(grid.cell((1.0, 0.30)), grid.occupied)

    def test_transient_near_body_hit_waits_then_replans_same_goal(self):
        hw = FakeGo2()
        hw.data['measured_velocity_world'] = [0, 0, 0]
        c = Controller(
            hw,
            True,
            drive_model='differential',
            navigation=dict(enabled=True, side_clearance_m=0.05, cell_m=0.05),
        )
        self.addCleanup(c.close)
        changed = threading.Event()
        angles = np.linspace(0, math.tau, 900)
        rays = np.column_stack((3 * np.cos(angles), 3 * np.sin(angles), np.full_like(angles, 0.32)))

        def frame():
            return dict(
                status='ready',
                position=hw.data['position'],
                origin=[0, 0, 0.32],
                stamp_s=time.monotonic(),
                context=context(hw.data),
                points=np.vstack((rays, [[0.1, 0.1, 0.32]])) if changed.is_set() else rays,
            )

        hw.frame = frame
        job = c.submit(None, 'goto', dict(x=1.3, y=0, yaw=0, rolling=True))
        self.assertTrue(hw.moving.wait(1))
        changed.set()
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and c.navigation.get('state') != 'waiting_for_corridor':
            c.link_at = time.monotonic()
            time.sleep(0.01)
        self.assertEqual(c.navigation['state'], 'waiting_for_corridor')
        start = len(hw.commands)
        deadline = time.monotonic() + 0.7
        while time.monotonic() < deadline:
            c.link_at = time.monotonic()
            time.sleep(0.02)
        self.assertEqual(c.jobs[job['id']]['status'], 'running')
        self.assertTrue(all(v == (0, 0, 0) for v in hw.commands[start:]))
        changed.clear()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and c.navigation.get('state') != 'executing':
            c.link_at = time.monotonic()
            time.sleep(0.02)
        self.assertEqual(c.navigation['state'], 'executing')
        self.assertEqual(c.navigation['target'], [1.3, 0.0, 0.0])
        hw.data['position'] = [1.3, 0.0, 0.32]
        c.link_at = time.monotonic()
        c.worker.join(1.0)
        self.assertEqual(c.jobs[job['id']]['status'], 'done')

    def test_new_obstacle_brakes_before_replanning_or_refusing_blocked_goal(self):
        for wall in (False, True):
            with self.subTest(wall=wall):
                hw = FakeGo2()
                c = Controller(hw, allow_motion=True, navigation=dict(enabled=True, side_clearance_m=0.05))
                self.addCleanup(c.close)
                angles = np.linspace(0, math.tau, 1250)
                rays = np.column_stack((4 * np.cos(angles), 4 * np.sin(angles), np.full_like(angles, 0.32)))
                obstacle = np.array(
                    [[1.35, y, 0.32] for y in np.arange(-4 if wall else -0.2, 4.01 if wall else 0.21, 0.04)]
                )
                changed = threading.Event()

                def frame():
                    pts = np.vstack((rays, obstacle)) if changed.is_set() else rays
                    return dict(
                        status='ready',
                        position=hw.data['position'],
                        origin=hw.data['position'],
                        context=context(hw.data),
                        stamp_s=time.monotonic(),
                        points=pts,
                    )

                hw.frame = frame
                job = c.submit(None, 'goto', dict(x=2.7, y=0))
                self.assertTrue(hw.moving.wait(1))
                self.assertEqual(len(c.navigation['route']), 1)
                hw.data['measured_velocity_world'] = [0.12, 0, 0]
                changed.set()
                deadline = time.monotonic() + 1.2
                while c.navigation.get('state') != 'braking' and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(c.navigation['state'], 'braking')
                self.assertEqual(hw.commands[-1], (0.0, 0.0, 0.0))
                first = len(hw.commands) - 1
                time.sleep(0.47)
                self.assertTrue(all(v == (0.0, 0.0, 0.0) for v in hw.commands[first:]))
                self.assertEqual(c.navigation['replans'], 0)
                c.link_at = time.monotonic()
                hw.data['measured_velocity_world'] = [0, 0, 0]
                deadline = time.monotonic() + 1
                while c.current and not c.navigation['replans'] and time.monotonic() < deadline:
                    time.sleep(0.01)
                if wall:
                    self.assertEqual(c.jobs[job['id']]['status'], 'error')
                    self.assertFalse(any(any(v) for v in hw.commands[first:] if v[0] != 'route'))
                else:
                    self.assertEqual(c.navigation['replans'], 1)
                    route = c.navigation['route']
                    self.assertGreater(len(route), 1)
                    self.assertEqual(route[-1], (2.7, 0.0))
                    self.assertTrue(all(c.grid.segment_clear(x, y) for x, y in zip([(0, 0), *route], route)))
                c.close()

    def test_temperature_loss_of_support_and_invalid_modes(self):
        initial = dict(self.hw.data)
        for patch in (
            dict(motor_temperatures_c=[27] * 11 + [60]),
            dict(battery_fraction=0.1),
            dict(body_height_m=0.092),
            dict(joint_torques_nm=[0] * 12),
            dict(motor_modes=[0] * 12),
            dict(roll_pitch_deg=[17, 0]),
            dict(sport_code=1002),
            dict(avoidance_enabled=False),
            dict(localisation_ok=False),
            dict(lidar_ok=False),
            dict(mode='unknown'),
        ):
            self.hw.data = {**initial, **patch}
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.c.submit(None, 'move_by', dict(dx=0.1, dy=0))
        self.assertEqual(self.hw.commands, [])

    def test_mid_motion_faults_cannot_resume(self):
        for change in (
            dict(motor_temperatures_c=[75] * 12),
            dict(joint_torques_nm=[0.1] * 12),
            dict(avoidance_enabled=False),
            dict(lidar_ok=False),
            dict(odom_epoch=2),
            dict(battery_fraction=0.15),
        ):
            hw = FakeGo2()
            c = Controller(hw, True)
            job = c.submit(None, 'move_by', dict(dx=0.5, dy=0))
            self.assertTrue(hw.moving.wait(1))
            hw.data.update(change)
            c.worker.join(1)
            self.assertEqual(c.jobs[job['id']]['status'], 'error')
            self.assertEqual(hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])
            c.close()

    def test_velocity_deadman_and_transport_loss(self):
        for lost in (False, True):
            self.hw.moving.clear()
            self.c.link_at = time.monotonic()
            job = self.c.submit(None, 'velocity', dict(vx=-0.1, vy=0, timeout_s=0.2))
            self.assertTrue(self.hw.moving.wait(1))
            if lost:
                self.c.link_at -= 3
            self.c.worker.join(1)
            self.assertEqual(self.c.jobs[job['id']]['status'], 'error' if lost else 'done')
            self.assertEqual(self.hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])

    def test_agent_ownership_and_page_expiry(self):
        c = self.c
        c.operator(OWNER, 'acquire')
        c.operator(OWNER, 'link_watch')
        for who in (OWNER, None, 'f' * 32):
            with self.assertRaises(ValueError):
                c.submit(who, 'rotate', dict(dyaw=0.3))
        c.operator(OWNER, 'link_beat', 1)
        with self.assertRaises(ValueError):
            c.operator(OWNER, 'link_beat', 1)
        c.submit(OWNER, 'rotate', dict(dyaw=0.3))
        self.assertTrue(self.hw.moving.wait(1))
        c.watch['time'] -= 2
        c.worker.join(1)
        self.assertTrue(c.operator(OWNER, 'status')['link_watch']['expired'])
        self.assertEqual(self.hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])
        c.operator(OWNER, 'release')
        with self.assertRaises(ValueError):
            c.operator(OWNER, 'acquire')

    def test_release_failure_latches_fault(self):
        def route(on):
            if not on:
                raise ValueError('handover failure')

        self.hw.route = route
        self.c.submit(None, 'velocity', dict(vx=0.1, vy=0, timeout_s=0.1))
        self.c.worker.join(1)
        self.assertIn('handover failure', self.c.state()['motion_blocked'])

    def test_release_timeout_only_repeats_false_after_zero_and_records_acknowledgement(self):
        calls = []

        def route(enabled):
            calls.append(enabled)
            if not enabled:
                self.assertEqual(self.hw.commands[-1], (0.0, 0.0, 0.0))
                if calls.count(False) == 1:
                    raise HandoverError('release', 3104, 0.453)

        self.hw.route = route
        job = self.c.submit(None, 'velocity', dict(vx=0.1, vy=0, timeout_s=0.1))
        self.c.worker.join(2)
        result = self.c.jobs[job['id']]
        self.assertEqual(calls, [True, False, False])
        self.assertTrue(result['release_confirmed'])
        self.assertEqual(result['release_failures'][0]['code'], 3104)
        self.assertIsNone(self.c.fault)

    def test_release_retry_extends_only_the_false_setter_and_restores_normal_timeout(self):
        for code in (0, 3104):
            calls = []
            client = NS(
                SetTimeout=lambda value: calls.append(('timeout', value)),
                UseRemoteCommandFromApi=lambda on: calls.append(('set', on)) or code,
            )
            unit = NS(avoid=client, rpc_lock=threading.Lock())
            if code:
                with self.assertRaises(HandoverError):
                    Unitree.retry_release(unit)
            else:
                Unitree.retry_release(unit)
            self.assertEqual(calls, [('timeout', 1.5), ('set', False), ('timeout', 0.45)])

    def test_release_timeout_twice_blocks_motion_without_reacquiring(self):
        writes = []
        self.hw.move = lambda *velocity: writes.append(velocity)

        def route(enabled):
            writes.append(enabled)
            if not enabled:
                raise HandoverError('release', 3104, 0.453)

        self.hw.route = route
        job = self.c.submit(None, 'velocity', dict(vx=0.1, vy=0, timeout_s=0.1))
        self.c.worker.join(2)
        result = self.c.jobs[job['id']]
        self.assertEqual(writes[0], True)
        self.assertEqual(writes[-3:], [(0.0, 0.0, 0.0), False, False])
        self.assertEqual(writes.count(True), 1)
        self.assertEqual([f['code'] for f in result['release_failures']], [3104, 3104])
        self.assertFalse(result['release_confirmed'])
        self.assertEqual(result['status'], 'error')
        with self.assertRaisesRegex(ValueError, '3104'):
            self.c.submit(None, 'velocity', dict(vx=0.1, vy=0, timeout_s=0.1))

    def test_zero_write_failure_preserves_fault_and_prevents_release_retry(self):
        calls = []

        def move(*velocity):
            if not any(velocity):
                raise ValueError('zero write failed')

        def route(enabled):
            calls.append(enabled)
            if not enabled:
                raise HandoverError('release', 3104, 0.453)

        self.hw.move, self.hw.route = move, route
        job = self.c.submit(None, 'velocity', dict(vx=0.1, vy=0, timeout_s=0.1))
        self.c.worker.join(2)
        self.assertEqual(calls, [True, False])
        self.assertFalse(self.c.jobs[job['id']]['release_confirmed'])
        self.assertIn('zero write failed', self.c.state()['motion_blocked'])

    def test_rejected_release_never_retries_or_allows_new_motion(self):
        calls = []

        def route(enabled):
            calls.append(enabled)
            if not enabled:
                raise HandoverError('release', 3101, 0.02)

        self.hw.route = route
        job = self.c.submit(None, 'velocity', dict(vx=0.1, vy=0, timeout_s=0.1))
        self.c.worker.join(2)
        self.assertEqual(calls, [True, False])
        self.assertFalse(self.c.jobs[job['id']]['release_confirmed'])
        self.assertIn('3101', self.c.state()['motion_blocked'])
        with self.assertRaisesRegex(ValueError, '3101'):
            self.c.submit(None, 'velocity', dict(vx=0.1, vy=0, timeout_s=0.1))

    def test_isolated_switch_reader_rejects_late_success_and_preserves_late_denial(self):
        from unittest.mock import Mock

        for code, enabled in [(0, True), (0, False), (3101, False), (3104, False)]:
            with self.subTest(code=code, enabled=enabled):
                reader = SwitchReader.__new__(SwitchReader)
                reader.pipe, reader.pending, reader.sequence = Mock(), False, 0
                reader.pipe.poll.side_effect = [False, True, True]
                reader.pipe.recv.side_effect = [(1, code, enabled, 0.46), (2, 0, True, 0.002)]
                self.assertEqual(reader.query(), (3104, False))
                if code == 3101 or (code == 0 and not enabled):
                    self.assertEqual(reader.query(), (code, False))
                    self.assertEqual(reader.sequence, 1)
                else:
                    self.assertEqual(reader.query(), (0, True))
                    self.assertEqual(reader.sequence, 2)
                    self.assertEqual(reader.rpc_s, 0.002)
                self.assertFalse(reader.pending)

    def test_isolated_reader_fails_closed_on_wrong_sequence_or_stuck_worker(self):
        from unittest.mock import Mock

        reader = SwitchReader.__new__(SwitchReader)
        reader.pipe, reader.pending, reader.sequence = Mock(), False, 0
        reader.pipe.poll.side_effect = [True, False, False]
        reader.pipe.recv.return_value = (99, 0, True, 0.002)
        with self.assertRaisesRegex(ValueError, 'sequence mismatch'):
            reader.query()
        self.assertEqual(reader.query(), (3104, False))
        with self.assertRaises(TimeoutError):
            reader.query()
        self.assertEqual(reader.pipe.send.call_count, 2)

    def test_monitor_uses_isolated_reader_and_keeps_rpc_timing(self):
        hw = Unitree.__new__(Unitree)
        Telemetry.__init__(hw)
        hw.rpc_lock, hw.closed = threading.Lock(), threading.Event()
        hw.api_version = 'v1'
        hw.avoid = NS(GetApiVersion=lambda: 'v1')
        hw.switch_reader = NS(query=lambda: (hw.closed.set() or 0, True), rpc_s=0.0012)
        hw._monitor()
        state = hw.state()
        self.assertTrue(state['avoidance_enabled'])
        self.assertTrue(state['avoidance_check']['isolated'])
        self.assertEqual(state['avoidance_check']['sdk_s'], 0.0012)

    def test_avoidance_monitor_never_queries_mode_and_explicit_switch_invalidates_grant(self):
        hw = Unitree.__new__(Unitree)
        Telemetry.__init__(hw)
        hw.rpc_lock = threading.Lock()
        hw.api_version = 'v1'
        calls = []
        for code in (3104, 0):
            hw.closed = threading.Event()
            hw.motion = NS(CheckMode=lambda: (calls.append(code) or code, {'name': 'mcf'}))
            hw.avoid = NS(GetApiVersion=lambda: 'v1', SwitchGet=lambda: (hw.closed.set() or 0, True))
            hw._monitor()
            self.assertEqual(len(calls), 0 if code else 1)
            if code:
                with self.assertRaisesRegex(ValueError, '3104'):
                    hw.check_task_mode()
            else:
                hw.check_task_mode()
            s = hw.state()
            self.assertEqual(s['mode'], None if code else 'mcf')
            self.assertGreaterEqual(s['task_mode_check']['mode_s'], 0)
            self.assertEqual(s['last_mode_timeout']['check_id'], 1)
        for api in (1001, 1003):
            hw._switch_request(NS(header=NS(identity=NS(api_id=api))))
            self.assertEqual(hw.state()['mode'], 'mcf' if api == 1001 else None)
        self.assertEqual(calls, [3104, 0])

    def test_avoidance_read_failure_is_distinct_from_switch_off_and_stale_status(self):
        hw = Unitree.__new__(Unitree)
        Telemetry.__init__(hw)
        hw.rpc_lock = threading.Lock()
        hw.api_version = 'v1'
        hw.motion = NS(CheckMode=lambda: (0, {'name': 'mcf'}))
        hw.avoid = NS(GetApiVersion=lambda: 'v1')
        for result in ((0, True), (0, False), (3101, True), None):
            hw.closed = threading.Event()

            def read():
                hw.closed.set()
                if result is None:
                    raise TimeoutError
                return result

            hw.avoid.SwitchGet = read
            hw._monitor()
            s = hw.state()
            self.assertEqual(s['avoidance_enabled'], result == (0, True))
            if result:
                self.assertEqual(s['avoidance_check']['switch_code'], result[0])
                self.assertEqual(s['avoidance_check']['switch_enabled'], result[1])
            else:
                self.assertEqual(s['avoidance_check'], {'error': 'TimeoutError'})
            hw.avoid_at -= 3
            self.assertFalse(hw.state()['avoidance_enabled'])
            self.assertGreater(hw.state()['avoidance_age_s'], 2)

    def test_only_avoidance_client_receives_motion(self):
        calls = []
        hw = Unitree.__new__(Unitree)
        hw.rpc_lock = threading.Lock()
        hw.avoid = NS(
            SwitchGet=lambda: (0, True),
            UseRemoteCommandFromApi=lambda on: calls.append(on) or 0,
            Move=lambda *axes: calls.append(axes) or 0,
        )
        hw.route(True)
        hw.move(0.1, 0, 0)
        hw.move(0, 0, 0)
        hw.route(False)
        self.assertEqual(calls, [True, (0.1, 0, 0), (0, 0, 0), False])
        hw.avoid.SwitchGet = lambda: (0, False)
        with self.assertRaises(ValueError):
            hw.route(True)

    def test_incomplete_camera_frame_gets_one_fresh_retry(self):
        hw = Unitree.__new__(Unitree)
        hw.camera_lock = threading.Lock()
        samples = iter([b'\xff\xd8bad', self.hw.camera(), b'bad', b'bad'])
        hw.video = NS(GetImageSample=lambda: (0, next(samples)))
        self.assertEqual(hw.camera(), self.hw.camera())
        with self.assertRaisesRegex(ValueError, 'invalid Go2 JPEG'):
            hw.camera()
        samples = iter([None, self.hw.camera(), None, None])
        self.assertEqual(hw.camera(), self.hw.camera())
        with self.assertRaisesRegex(ValueError, 'camera unavailable'):
            hw.camera()

    def test_live_obstacle_stops_planned_motion(self):
        angles = np.linspace(-math.pi, math.pi, 300)
        points = np.column_stack((2 * np.cos(angles), 2 * np.sin(angles), np.full(300, 0.32))).tolist()
        scan = dict(
            status='ready',
            context=context(self.hw.data),
            stamp_s=1.0,
            origin=[0, 0, 0.32],
            position=[0, 0, 0.32],
            points=points,
        )

        def frame():
            scan['stamp_s'] += 0.05
            return dict(scan)

        self.hw.frame = frame
        controller = Controller(self.hw, True, navigation={'enabled': True})
        self.addCleanup(controller.close)
        controller.submit(None, 'goto', dict(x=1.0, y=0.0))
        self.assertTrue(self.hw.moving.wait(1))
        scan['points'] = [*points, [0.10, 0.0, 0.32]]
        scan['stamp_s'] = 2.0
        controller.worker.join(1.0)
        self.assertIsNone(controller.current)
        self.assertEqual(controller.navigation['state'], 'failed')
        self.assertEqual(self.hw.commands[-2:], [(0.0, 0.0, 0.0), ('route', False)])

    def test_prone_read_does_not_seed_a_standing_ground_map(self):
        self.hw.data['body_height_m'] = 0.07
        self.hw.frame = lambda: self.fail('prone state must not ingest navigation scans')
        controller = Controller(self.hw, False, navigation={'enabled': True})
        self.addCleanup(controller.close)
        self.assertEqual(controller.state()['ground_grid']['free'], 0)
        angles = np.linspace(-math.pi, math.pi, 300)
        points = np.column_stack((2 * np.cos(angles), 2 * np.sin(angles), np.full(300, 0.32))).tolist()
        self.hw.data['body_height_m'] = 0.32
        self.hw.frame = lambda: dict(
            status='ready',
            context=context(self.hw.data),
            stamp_s=1.0,
            origin=[0, 0, 0.32],
            position=[0, 0, 0.32],
            points=points,
        )
        controller.state()
        self.assertEqual(controller.preview(1.0, 0.0)['status'], 'ready')
        self.assertEqual(self.hw.commands, [])


class TestTelemetry(unittest.TestCase):
    def test_slow_cloud_geometry_never_blocks_odometry_and_cannot_publish_across_reset(self):
        for reset in (False, True):
            with self.subTest(reset=reset):
                hw = Telemetry()

                def odom(t, x):
                    return NS(
                        header=NS(stamp=NS(sec=10, nanosec=t), frame_id='odom'),
                        pose=NS(pose=NS(position=NS(x=x, y=0, z=0.32), orientation=NS(w=1, x=0, y=0, z=0))),
                    )

                hw.odometry(odom(0, 0))
                x, y = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 25))
                points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))).astype('<f4')
                cloud = NS(
                    header=NS(stamp=NS(sec=10, nanosec=0), frame_id='odom'),
                    height=1,
                    width=len(points),
                    point_step=12,
                    row_step=points.nbytes,
                    data=points.tobytes(),
                    is_bigendian=False,
                    fields=[NS(offset=i * 4, name=name, datatype=7, count=1) for i, name in enumerate('xyz')],
                )
                entered, release, updated = threading.Event(), threading.Event(), threading.Event()

                def slow(*unused):
                    entered.set()
                    release.wait(2)

                with mock_patch('robot_sdk.go2.hardware.flat_ground_error', side_effect=slow):
                    worker = threading.Thread(target=hw.cloud, args=(cloud,))
                    worker.start()
                    self.assertTrue(entered.wait(1))

                    def update():
                        hw.odometry(odom(100_000_000, 1.0 if reset else 0.01))
                        updated.set()

                    updater = threading.Thread(target=update)
                    updater.start()
                    try:
                        promptly_updated = updated.wait(0.20)
                    finally:
                        release.set()
                        worker.join(2)
                        updater.join(2)
                self.assertTrue(promptly_updated, 'point-cloud geometry blocked fresh odometry')
                self.assertAlmostEqual(hw.state()['odom_stamp_s'], 10.1)
                if reset:
                    self.assertIsNone(hw.scan)
                    self.assertFalse(hw.state()['lidar_ok'])
                else:
                    self.assertEqual(hw.scan['stamp_s'], 10)
                    self.assertTrue(hw.state()['lidar_ok'])

    def test_pair_offset_reports_the_selected_pose_separately_from_latest_odometry(self):
        hw = Telemetry()
        now = time.monotonic()
        hw.poses.extend(
            [
                (10.0, now, 'odom', [0, 0, 0.32], 0),
                (10.12, now, 'odom', [0, 0, 0.32], 0),
            ]
        )
        x, y = np.meshgrid(np.linspace(-1, 1, 30), np.linspace(-1, 1, 30))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))).astype('<f4')
        cloud = NS(
            header=NS(stamp=NS(sec=10, nanosec=0), frame_id='odom'),
            height=1,
            width=len(points),
            point_step=12,
            row_step=points.nbytes,
            data=points.tobytes(),
            is_bigendian=False,
            fields=[NS(offset=i * 4, name=name, datatype=7, count=1) for i, name in enumerate('xyz')],
        )
        hw.cloud(cloud)
        s = hw.state()
        self.assertTrue(s['lidar_ok'])
        self.assertEqual(s['lidar_paired_odom_offset_s'], 0)
        self.assertAlmostEqual(s['lidar_odom_offset_s'], -0.12)
        self.assertEqual(s['unpaired_lidar_frames'], 0)
        self.assertEqual(s['lidar_stream']['received_frames'], 1)

    def test_lidar_processing_grace_is_three_seconds_and_never_masks_raw_loss(self):
        hw = Telemetry()
        hw.cloud_at = 100.0
        for now, expected in ((100.617, True), (101.1, True), (103.0, True), (103.001, False)):
            hw.cloud_received_at = now - 0.0586
            with self.subTest(now=now), mock_patch('robot_sdk.go2.hardware.time.monotonic', return_value=now):
                self.assertEqual(hw.state()['lidar_ok'], expected)
        hw.cloud_received_at = 100.0
        with mock_patch('robot_sdk.go2.hardware.time.monotonic', return_value=101.001):
            self.assertFalse(hw.state()['lidar_ok'])
            hw.cloud_received_at = 101.0
            hw.sensor_error = 'invalid scan'
            self.assertFalse(hw.state()['lidar_ok'])

    def test_three_metre_filter_follows_registered_pose_and_includes_boundary(self):
        points = np.array([[7, -2, 0.3], [7.001, -2, 0.3], [4, -2, 3.31], [1, -2, 0.3]])
        np.testing.assert_array_equal(local_returns(points, (4, -2, 0.3)), points[[0, 3]])
        np.testing.assert_array_equal(local_returns(points, (5, -2, 0.3)), points[[0, 1]])

    def test_bms_missing_cells_never_infers_charge_from_supply_voltage(self):
        hw = Telemetry()
        msg = NS(
            tick=1,
            power_v=29.2,
            motor_state=[],
            imu_state=NS(rpy=[0, 0]),
            bms_state=NS(soc=59, cell_vol=[4100] * 7),
        )
        hw.low(msg)
        self.assertEqual(hw.state()['battery_fraction'], 0.59)
        self.assertEqual(hw.state()['bms_sample']['nonzero_cells'], 7)
        msg.tick, msg.bms_state.cell_vol = 2, [0] * 15
        hw.low(msg)
        self.assertIsNone(hw.state()['battery_fraction'])
        self.assertEqual(hw.state()['supply_voltage_v'], 29.2)
        self.assertEqual(hw.state()['bms_status'], 'no_cell_voltage')
        self.assertEqual(hw.state()['bms_sample']['nonzero_cells'], 0)
        self.assertEqual(hw.state()['bms_sample']['soc_raw'], 59)
        msg.tick, msg.bms_state.soc, msg.bms_state.cell_vol = 3, 0, [3300] * 7
        hw.low(msg)
        self.assertEqual(hw.state()['battery_fraction'], 0)
        msg.tick, msg.bms_state.soc = 4, 255
        hw.low(msg)
        self.assertEqual(hw.state()['bms_status'], 'invalid_soc')
        self.assertIsNone(hw.state()['battery_fraction'])
        hw.low_at -= 1
        self.assertEqual(hw.state()['bms_status'], 'stale')
        self.assertIsNone(hw.state()['bms_sample'])

    def test_raw_sport_velocity_is_available_for_independent_comparison(self):
        hw = Telemetry()
        hw.sport(
            NS(
                body_height=0.32,
                error_code=100,
                velocity=[0.1, 0.2, 0.0],
                yaw_speed=0.3,
                mode=2,
                gait_type=1,
                foot_force=[22, 24, 19, 20],
            )
        )
        state = hw.state()
        self.assertEqual(state['sport_velocity_m_s'], [0.1, 0.2, 0.0])
        self.assertAlmostEqual(state['sport_yaw_rate_rad_s'], 0.3)
        self.assertEqual(state['sport_mode'], 2)
        self.assertEqual(state['gait_type'], 1)
        self.assertEqual(state['foot_force'], [22.0, 24.0, 19.0, 20.0])
        hw.sport_at -= 1
        stale = hw.state()
        for field in ('sport_mode', 'gait_type', 'foot_force'):
            self.assertIsNone(stale[field])

    def test_measured_speed_uses_source_time_and_epoch(self):
        hw = Telemetry()

        def odom(t, x):
            return NS(
                header=NS(stamp=NS(sec=25, nanosec=int(t * 1e9)), frame_id='odom'),
                pose=NS(pose=NS(position=NS(x=x, y=0.0, z=0.32), orientation=NS(w=1.0, x=0.0, y=0.0, z=0.0))),
            )

        hw.odometry(odom(0, 0))
        hw.odometry(odom(0.2, 0.1))
        self.assertAlmostEqual(hw.state()['measured_speed_m_s'], 0.5)
        hw.odometry(odom(0.3, 1.0))
        self.assertIsNone(hw.state()['measured_speed_m_s'])

    def test_source_time_pairing_and_map_epoch(self):
        hw = Telemetry()
        header = NS(stamp=NS(sec=25, nanosec=1000), frame_id='odom')
        p = NS(x=0.1, y=0.2, z=0.32)
        pose = NS(position=p, orientation=NS(w=1, x=0, y=0, z=0))
        msg = NS(header=header, pose=NS(pose=pose))
        hw.odometry(msg)
        points = np.zeros((900, 8), dtype='>f4')
        points[:, 0] = np.arange(900) % 30 / 8
        points[:, 1] = np.arange(900) // 30 / 8
        points[0, 0] = np.nan
        cloud = NS(
            header=header,
            height=1,
            width=len(points),
            point_step=32,
            row_step=points.nbytes,
            data=list(points.tobytes()),
            is_bigendian=True,
            fields=[NS(offset=i * 4, name=name, datatype=7, count=1) for i, name in enumerate('xyz')],
        )
        self.assertEqual(len(xyz(cloud)), 899)
        hw.cloud(cloud)
        self.assertTrue(parse_frame(hw.frame(True))['occupied'])
        raw = hw.frame()
        self.assertLessEqual(np.linalg.norm(np.asarray(raw['points']) - raw['position'], axis=1).max(), 3)
        self.assertLess(len(raw['points']), len(xyz(cloud)))
        self.assertEqual(hw.state()['lidar_point_counts']['in_radius'], len(raw['points']))
        scan = Scan.parse(raw, context_key(raw['context']))
        cap = Capture('GO2-01')
        cap.ingest(scan)
        self.assertTrue(cap.finish().encode())
        header.stamp.nanosec += 1000
        cloud.data = list((points + 10).astype('>f4').tobytes())
        hw.cloud(cloud)
        self.assertFalse(hw.state()['lidar_ok'])
        self.assertEqual(hw.frame()['status'], 'stale')
        old = hw.state()['odom_epoch']
        p.x = 3
        header.stamp.nanosec += 1000
        hw.odometry(msg)
        self.assertGreater(hw.state()['odom_epoch'], old)
        self.assertEqual(hw.frame()['status'], 'stale')
        cloud.header = NS(stamp=header.stamp, frame_id='sensor')
        hw.cloud(cloud)
        self.assertFalse(hw.state()['lidar_ok'])
        cloud.row_step = 8
        with self.assertRaises(ValueError):
            xyz(cloud)


class TestGroundPaths(unittest.TestCase):
    def test_local_range_only_limits_the_new_frame_and_reobservation_updates_old_hits(self):
        grid = GroundGrid(obstacle_height_min_m=-0.20, obstacle_height_max_m=0.30)

        def observe(stamp, x, endpoint):
            pose = (x, 0.025, 0.325)
            raw = np.array([[endpoint, 0.025, 0.325]] * 40 + [[x + 3.1, 0.025, 0.325]])
            grid.update(
                dict(
                    status='ready',
                    context=dict(session='dog', frame='odom', epoch=0),
                    stamp_s=stamp,
                    origin=pose,
                    position=pose,
                    points=local_returns(raw, pose),
                )
            )

        observe(1, 0.025, 1.025)
        self.assertIn((10, 0), grid.occupied)
        self.assertNotIn((31, 0), grid.occupied)
        observe(2, 6.025, 7.025)
        self.assertIn((10, 0), grid.occupied)
        self.assertIn((5, 0), grid.free)
        observe(3, 0.025, 2.025)
        self.assertIn((10, 0), grid.occupied)
        observe(4, 0.025, 2.025)
        self.assertNotIn((10, 0), grid.occupied)
        self.assertIn((70, 0), grid.occupied)

    def test_exact_ray_clearing_reaches_adjacent_old_hit_but_not_above_low_obstacles(self):
        origin = np.array([2.689436, -1.297819, 0.302096])
        rays = np.array([[2.2385, -1.1744, 0.0721]]) - origin
        distance = np.linalg.norm(rays, axis=1)
        cell = (45, -24, 1)
        t = np.arange(30) * 0.035
        sampled = origin + rays[0] * t[t < distance[0] - 0.05, None] / distance[0]
        self.assertNotIn(cell, ray_cells(sampled, 0.05))
        self.assertIn(cell, visible_free_voxels([cell], origin, rays, distance, 0.05))
        low = (4, 0, 1)
        origin = np.array([0.025, 0.025, 0.325])
        rays = np.array([[0.5, 0, 0]])
        self.assertNotIn(low, visible_free_voxels([low], origin, rays, np.array([0.5]), 0.05))
        origin = np.array([0.025, 0.025, 0.075])
        self.assertIn(low, visible_free_voxels([low], origin, rays, np.array([0.5]), 0.05))
        # A ray touching only the corner does not clear the voxel interior.
        rays = np.array([[0.2, 0.2, 0.0]])
        self.assertFalse(visible_free_voxels([(2, 1, 1)], origin, rays, np.linalg.norm(rays, axis=1), 0.05))

    def test_current_hits_win_and_confirmed_free_rays_clear_old_hits(self):
        grid = GroundGrid()
        scan = dict(
            status='ready',
            context=dict(session='a' * 32, frame='odom', epoch=0),
            stamp_s=1.0,
            origin=[0.025, 0.025, 0.325],
            position=[0.025, 0.025, 0.325],
            points=[[1.025, 0.025, 0.325]] * 40,
        )
        grid.update(scan)
        first = (10, 0, 3)
        scan.update(stamp_s=2.0, points=[[1.025, 0.025, 0.325]] * 40 + [[2.025, 0.025, 0.325]])
        grid.update(scan)
        self.assertEqual(grid._evidence[first], 4)
        for stamp_s in (3.0, 4.0, 5.0, 6.0):
            scan.update(stamp_s=stamp_s, points=[[2.025, 0.025, 0.325]] * 40)
            grid.update(scan)
        self.assertNotIn(first, grid._evidence)
        self.assertIn((20, 0, 3), grid._evidence)

    def test_observed_complete_pivot_disk_needs_no_sampling_padding(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        p = (0.017, -0.023)
        radius = grid.turn_radius()
        grid.free = {
            (i, j)
            for i in range(-12, 12)
            for j in range(-12, 12)
            if math.hypot(
                max(0, abs((i + 0.5) * 0.05 - p[0]) - 0.025), max(0, abs((j + 0.5) * 0.05 - p[1]) - 0.025)
            )
            < radius
        }
        self.assertTrue(grid.turn_clear(p))
        self.assertTrue(grid.arc_clear(p, 0.73, (0, 0, -0.8), 0.8))
        grid.occupied.add(grid.cell(p))
        self.assertFalse(grid.arc_clear(p, 0.73, (0, 0, -0.8), 0.8))

    def test_rounded_footprint_keeps_five_cm_clearance_and_checks_unknowns(self):
        p = (0.014, 0.009)
        rounded = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        rect = GroundGrid(cell_m=0.05, side_clearance_m=0.05)
        rounded.free = rect.free = {(i, j) for i in range(-40, 41) for j in range(-40, 41)}
        rounded.occupied = rect.occupied = {(8, 4)}
        # Nearest corner is sqrt(.036**2+.036**2)>5 cm from the real body.
        self.assertTrue(rounded.swept_clear(p, p, 0))
        self.assertFalse(rect.swept_clear(p, p, 0))
        rounded.occupied = {(8, 3)}  # Side gap .036 m is below 5 cm.
        self.assertFalse(rounded.swept_clear(p, p, 0))
        rounded.occupied.clear()
        rounded.free.remove((8, 3))
        self.assertFalse(rounded.swept_clear(p, p, 0))

    def test_rounded_sweep_contains_sampled_body_and_clearance_disk(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        p, q, a = (0.014, 0.009), (0.376, -0.197), 0.537
        cells = grid.swept_cells(p, q, a)
        c, s = math.cos(a), math.sin(a)
        for t in np.linspace(0, 1, 17):
            for x in (-0.35, 0.35):
                for y in (-0.155, 0.155):
                    for theta in np.linspace(0.001, math.tau + 0.001, 65):
                        point = (
                            p[0] + t * (q[0] - p[0]) + c * x - s * y + 0.05 * math.cos(theta),
                            p[1] + t * (q[1] - p[1]) + s * x + c * y + 0.05 * math.sin(theta),
                        )
                        self.assertIn(grid.cell(point), cells)

    def test_zero_padding_cannot_fit_floor_hit_origin_or_clear_a_ray(self):
        x, y = np.meshgrid(np.linspace(-1.2, 1.2, 20), np.linspace(-1.2, 1.2, 20))
        floor = np.column_stack((x.ravel() + 1.1, y.ravel() - 0.8, np.full(x.size, -0.1)))
        cloud = np.vstack((floor, [[2.8, -0.8, 0.3]]))
        scan = dict(
            status='ready',
            context=dict(session='a' * 32, frame='odom', epoch=0),
            stamp_s=1.0,
            origin=[1.1, -0.8, 0.28],
            position=[1.1, -0.8, 0.28],
            points=cloud.tolist(),
        )
        clean = GroundGrid(cell_m=0.05, ground_clearance_m=0.04)
        clean.update(scan)
        padded = GroundGrid(cell_m=0.05, ground_clearance_m=0.04)
        scan['points'] = np.vstack((np.zeros((5000, 3)), cloud)).tolist()
        padded.update(scan)
        self.assertEqual(padded.free, clean.free)
        self.assertEqual(padded.occupied, clean.occupied)
        self.assertNotIn((0, 0), padded.occupied)
        self.assertEqual(padded.height_filter['invalid_zero_points'], 5000)
        self.assertTrue(np.allclose(padded.ground_plane, clean.ground_plane))

    def test_pointcloud_decoder_removes_only_all_zero_padding(self):
        data = np.zeros((5100, 3), dtype='<f4')
        data[5000:] = [1.0, 0.0, 0.0]
        data[5000] = [0.0, 1.0, 0.0]
        data[5001] = [0.0, 0.0, 1.0]
        message = NS(
            height=1,
            width=len(data),
            point_step=12,
            row_step=data.nbytes,
            data=data.tobytes(),
            is_bigendian=False,
            fields=[NS(name=name, offset=4 * i, datatype=7, count=1) for i, name in enumerate('xyz')],
        )
        counts = {}
        decoded = xyz(message, stats=counts)
        self.assertEqual(len(decoded), 100)
        self.assertEqual(counts, dict(raw=5100, nonfinite=0, zero_padding=5000, valid=100))
        self.assertTrue(np.array_equal(decoded[:2], [[0, 1, 0], [0, 0, 1]]))
        message.data = np.zeros_like(data).tobytes()
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            xyz(message)

    def test_car_can_reach_observed_turn_space_without_a_second_safety_margin(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05)
        grid.free = {(i, j) for i in range(-8, 11) for j in range(-80, 81)}
        self.assertFalse(grid.turn_clear((0, 0)))
        self.assertTrue(grid.turn_clear((0.1, 0)))
        self.assertFalse(grid.turn_clear((0.1, 0), 0.055))
        self.assertEqual(grid.turn_entry((0, 0), 0, (-3, 0), differential=True), (0.1, 0))
        self.assertTrue(grid.swept_clear((0, 0), (0.1, 0), 0))

    def test_bounded_right_turn_does_not_require_a_clear_full_pivot_circle(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05)
        grid.free = {(i, j) for i in range(-10, 81) for j in range(-80, 81)}
        # Left front blocks a counterclockwise turn; straight ahead is a wall.
        grid.occupied = {(5, 5)} | {(10, j) for j in range(-4, 7)}
        start, goal = (0, 0), (0, -3, 0)
        self.assertFalse(grid.turn_clear(start))
        self.assertFalse(grid.arc_clear(start, 0, (0, 0, math.pi / 2), 1))
        self.assertTrue(grid.arc_clear(start, 0, (0, 0, -math.pi / 2), 1))
        with self.assertRaises(NoTurnSpace):
            grid.turn_entry(start, 0, goal, differential=True)
        self.assertAlmostEqual(grid.turn_toward_corridor(start, 0, goal), -math.pi / 2)
        hw = FakeGo2()
        controller = Controller(hw, True, drive_model='differential')
        self.addCleanup(controller.close)
        controller.grid = grid
        route, entry, pocket, corner, pivot = controller._initial_route(
            hw.state(), dict(goal=goal, rolling=True, region=None)
        )
        self.assertEqual(route, [(0, 0)])
        self.assertEqual(pivot, (0, 0, -math.pi / 2))
        self.assertEqual(hw.commands, [])
        # An unknown or occupied cell in the actual right sweep must still block.
        grid.free.remove((-6, 6))
        self.assertFalse(grid.arc_clear(start, 0, (0, 0, -math.pi / 2), 1))
        grid.free.add((-6, 6))
        grid.occupied.add((-6, 6))
        self.assertFalse(grid.arc_clear(start, 0, (0, 0, -math.pi / 2), 1))

    def test_body_relative_height_interval_and_floor_are_separate_filters(self):
        x, y = np.meshgrid(np.linspace(-1.2, 1.2, 20), np.linspace(-1.2, 1.2, 20))
        # Ground is at world z=1; body at 1.28. Raw world z is not height above ground.
        floor = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
        objects = np.array(
            [
                [1.50, 0, 0.97],  # below body - 30 cm
                [1.60, 0, 1.03],  # in band, but within 4 cm of the fitted floor
                [1.70, 0, 1.08],  # low obstacle retained inside the requested band
                [1.80, 0, 1.28],  # body height
                [1.90, 0, 1.579],  # just below upper bound
                [2.00, 0, 1.581],  # just above upper bound
            ]
        )
        scan = dict(
            status='ready',
            context=dict(session='a' * 32, frame='odom', epoch=0),
            stamp_s=1.0,
            origin=[0, 0, 1.28],
            position=[0, 0, 1.28],
            points=np.vstack((floor, objects)).tolist(),
        )
        grid = GroundGrid(cell_m=0.05, ground_clearance_m=0.04)
        grid.update(scan)
        self.assertEqual(grid.occupied, {grid.cell(p) for p in objects[2:5]})
        self.assertAlmostEqual(grid.height_filter['min_z_m'], 0.98)
        self.assertAlmostEqual(grid.height_filter['max_z_m'], 1.58)
        self.assertEqual(grid.height_filter['outside_band_points'], 2)
        self.assertEqual(grid.height_filter['ground_points'], len(floor) + 1)
        # Lower body height during gait must not turn the floor into an obstacle.
        scan.update(stamp_s=2.0, position=[0, 0, 1.26])
        grid.update(scan)
        self.assertFalse(grid.occupied & {grid.cell(p) for p in floor})

    def test_floor_filter_requires_observed_plane_and_bounds_cache_lifetime(self):
        angles = np.linspace(-math.pi, math.pi, 300)
        points = np.column_stack((2 * np.cos(angles), 2 * np.sin(angles), np.full(300, 0.32)))
        scan = dict(
            status='ready',
            context=dict(session='a' * 32, frame='odom', epoch=0),
            stamp_s=1.0,
            origin=[0, 0, 0.32],
            position=[0, 0, 0.32],
            points=points.tolist(),
        )
        grid = GroundGrid(ground_clearance_m=0.04)
        self.assertIs(grid.update(scan), False)
        self.assertEqual(grid.generation, 0)
        self.assertIn('observed floor', grid.warning)
        x, y = np.meshgrid(np.linspace(-1.2, 1.2, 20), np.linspace(-1.2, 1.2, 20))
        floor = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        scan.update(stamp_s=2.0, points=np.vstack((floor, points)).tolist())
        grid.update(scan)
        self.assertEqual(grid.generation, 1)
        scan.update(stamp_s=3.0, points=points.tolist())
        grid.update(scan)
        self.assertEqual(grid.generation, 2)
        scan['stamp_s'] = 4.1
        self.assertIs(grid.update(scan), False)
        self.assertEqual(grid.generation, 2)
        self.assertEqual(grid.ground_plane_at, 2.0)
        for settings in (
            dict(obstacle_height_min_m=0.3, obstacle_height_max_m=-0.3),
            dict(obstacle_height_max_m=float('nan')),
            dict(ground_clearance_m=0.051),
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                GroundGrid(**settings)

    def test_floor_dominated_registration_needs_distributed_raised_matches(self):
        source = np.zeros((300, 3))
        source[240:, 2] = 0.45
        source[240:, 0] = np.linspace(0, 3, 60)
        matches = np.column_stack((np.arange(300), np.arange(300)))
        self.assertFalse(Registrar.structure_matches(source, source, matches[:250]))
        self.assertTrue(Registrar.structure_matches(source, source, matches))
        source[:, 0] *= 0.1
        self.assertFalse(Registrar.structure_matches(source, source, matches))

    def test_optimized_rays_and_clearance_match_full_grid(self):
        rng = np.random.default_rng(42)
        for dim in (2, 3):
            samples = rng.normal(size=(6000, dim)) - 2.5
            expected = set(map(tuple, np.floor(samples / 0.1).astype(int)))
            self.assertEqual(ray_cells(samples, 0.1), expected)
            self.assertEqual(ray_cells(samples[:0], 0.1), set())
        grid = self.grid()
        grid.occupied.add((17, -8))
        clear = {cell for cell in grid.free if grid._clear(cell)}
        self.assertEqual(clear, grid.allowed())
        with self.assertRaisesRegex(ValueError, 'distance budget'):
            grid.plan((0, 0), (1, 0), max_length_m=0.5)

    def test_current_support_crosses_a_cell_boundary_without_erasing_obstacles(self):
        grid = GroundGrid()
        grid.mark_support((0.099, 0.099))
        grid.mark_support((0.101, 0.101))
        self.assertEqual(grid.footprint_diagnostics((0.101, 0.101))['unknown_cells'], 0)
        grid.occupied.add(grid.cell((0.20, 0.10)))
        grid._cache = None
        grid.mark_support((0.101, 0.101))
        self.assertNotIn(grid.cell((0.101, 0.101)), grid.allowed())

    def test_inconsistent_registered_floor_does_not_pollute_map(self):
        x, y = np.meshgrid(np.linspace(-1.2, 1.2, 20), np.linspace(-1.2, 1.2, 20))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        scan = dict(
            status='ready',
            context=dict(session='a' * 32, frame='odom', epoch=0),
            stamp_s=1.0,
            origin=[0, 0, 0.32],
            position=[0, 0, 0.32],
            points=points.tolist(),
        )
        grid = GroundGrid()
        grid.update(scan)
        previous = grid.free.copy(), grid.occupied.copy()
        points[:, 2] = 0.20 * points[:, 0] + 0.15 * points[:, 1]
        scan.update(stamp_s=2.0, points=points.tolist())
        self.assertIs(grid.update(scan), False)
        self.assertEqual(grid.rejected_scans, 1)
        self.assertEqual(grid.stamp, 1.0)
        self.assertEqual((grid.free, grid.occupied), previous)

    def grid(self):
        grid = GroundGrid()
        grid.free = {(x, y) for x in range(-8, 48) for y in range(-18, 19)}
        return grid

    def test_rear_turn_requires_a_complete_observed_circle_and_region(self):
        grid = GroundGrid(side_clearance_m=0.05)
        grid.free = {(x, y) for x in range(-4, 22) for y in range(-12, 12)}
        start, goal = (0, 0), (-4.9, 0)
        entry = grid.turn_entry(start, 0, goal)
        self.assertFalse(grid.turn_clear(start))
        self.assertTrue(grid.turn_clear(entry))
        self.assertLessEqual(entry[0], 0.3)
        self.assertIsNone(grid.turn_entry(start, 0, (2, 0)))
        with self.assertRaisesRegex(ValueError, 'safely turn'):
            grid.turn_entry(start, 0, goal, [0, 0, 0, -5, -1, 0.1, 1])
        grid.occupied.add((4, 0))
        with self.assertRaisesRegex(ValueError, 'safely turn'):
            grid.turn_entry(start, 0, goal)

    def test_rolling_can_observe_distant_edge_hits_without_entering_them(self):
        grid = self.grid()
        grid.side_clearance_m = 0.05
        start, goal = (0, 0), (2.4, 0)
        edge = (grid.cell(goal)[0], 3)
        grid.occupied.add(edge)
        (p,) = grid.rolling_route(start, 0, goal)
        self.assertNotEqual(p, goal)
        self.assertTrue(grid.segment_clear(start, p))
        self.assertIn(edge, grid.occupied)
        (nearer,) = grid.rolling_route((1.5, 0), 0, goal)
        self.assertNotEqual(nearer, goal)
        self.assertTrue(grid.segment_clear((1.5, 0), nearer))
        grid.occupied.clear()
        self.assertEqual(grid.rolling_route((1.5, 0), 0, goal), [goal])

    def test_blind_rear_corner_requires_observed_diagonal_or_two_clear_legs(self):
        grid = GroundGrid(side_clearance_m=0.05)
        grid.free = {(i, j) for i in range(6, 35) for j in range(-10, 24)}
        grid.free.remove((22, 17))
        grid.occupied = {(14, 12), (13, 11), (13, 12), (13, 10), (20, 1), (21, 1), (22, 2)}
        start, yaw, goal = (1.971, 1.328), math.radians(-131), (0, 0)
        self.assertFalse(grid.turn_clear(start))
        entry = grid.turn_entry(start, yaw, goal)
        self.assertTrue(grid.turn_clear(entry, 0.06))
        self.assertTrue(grid.swept_clear(start, entry, yaw))
        via, pocket = grid.corner_path(start, yaw, goal)
        for a, b in ((start, via), (via, pocket)):
            self.assertTrue(grid.segment_clear(a, b))
            self.assertTrue(grid.swept_clear(a, b, yaw))
        self.assertTrue(grid.turn_clear(pocket, 0.06))
        narrow = [0, 0, 0, -1, 1.32, 2, 2]
        self.assertIsNone(grid.corner_path(start, yaw, (-1, 2), narrow))
        grid.occupied.add(grid.cell(start))
        self.assertIsNone(grid.corner_path(start, yaw, goal))

    def test_lateral_detour_requires_a_checked_exit_and_stays_inside_region(self):
        grid = GroundGrid(side_clearance_m=0.05)
        grid.free = {(i, j) for i in range(-14, 20) for j in range(-17, 18)}
        grid.occupied = {(5, j) for j in range(-2, 2)}
        start, goal = (0, 0), (4, 0)
        p, q = grid.rolling_route(start, 0, goal)
        self.assertGreater(math.dist(p, goal), math.dist(start, goal))
        self.assertLess(math.dist(q, goal), math.dist(start, goal))
        self.assertTrue(grid.segment_clear(start, p))
        self.assertTrue(grid.segment_clear(p, q))
        with self.assertRaisesRegex(ValueError, 'no observed'):
            grid.rolling_route(start, 0, goal, [0, 0, 0, -1, -0.3, 4, 0.3])
        grid.free = {c for c in grid.free if c[0] < 6}
        with self.assertRaisesRegex(ValueError, 'no observed'):
            grid.rolling_route(start, 0, goal)

    def test_rolling_plans_only_observed_progress_and_refuses_occupied_target(self):
        grid = self.grid()
        grid.side_clearance_m = 0.05
        start, goal = (0, 0), (5, 0)
        grid.occupied = {(13, y) for y in range(-2, 3)}
        region = [0, 0, 0, -0.1, -1.3, 5, 0.05]
        (p,) = grid.rolling_route(start, 0, goal, region)
        self.assertTrue(grid.segment_clear(start, p))
        self.assertTrue(grid.swept_clear(start, p, 0))
        self.assertLessEqual(p[1], 0.05)
        self.assertLess(math.dist(p, goal), 5)
        grid.occupied.add(grid.cell(goal))
        (nearer,) = grid.rolling_route(start, 0, goal, region)
        self.assertNotEqual(nearer, goal)
        self.assertTrue(grid.swept_clear(start, nearer, 0))
        self.assertIn(grid.cell(goal), grid.occupied)
        with self.assertRaisesRegex(ValueError, 'occupied'):
            grid.rolling_route((4.1, 0), 0, goal, region)
        grid.occupied.clear()
        grid.free.clear()
        grid.mark_support(start)
        with self.assertRaisesRegex(ValueError, 'no observed'):
            grid.rolling_route(start, 0, goal, region)

    def test_obstacle_detour_and_unknown_gap(self):
        grid = self.grid()
        grid.occupied = {(18, y) for y in range(-3, 4)}
        route = grid.plan((0.0, 0.0), (3.5, 0.0))
        self.assertGreater(len(route), 1)
        self.assertTrue(all(grid.segment_clear(a, b) for a, b in zip([(0.0, 0.0), *route], route)))
        self.assertTrue(any(abs(p[1]) > 0.7 for p in route))
        grid.free = {cell for cell in grid.free if cell[0] != 28}
        grid._cache = None
        with self.assertRaisesRegex(ValueError, 'no ground path'):
            grid.plan((0.0, 0.0), (3.5, 0.0))

    def test_new_obstacle_invalidates_prior_corridor(self):
        grid = self.grid()
        self.assertTrue(grid.segment_clear((0.0, 0.0), (2.0, 0.0)))
        grid.occupied.add((10, 0))
        grid._cache = None
        self.assertFalse(grid.segment_clear((0.0, 0.0), (2.0, 0.0)))
        with self.assertRaises(ValueError):
            grid.plan((0.0, 0.0), (1.0, 0.0))

    def test_cloud_floor_filter_and_context_reset(self):
        grid = GroundGrid()
        angles = np.linspace(-math.pi, math.pi, 300)
        points = np.column_stack((2 * np.cos(angles), 2 * np.sin(angles), np.full(300, 0.32)))
        scan = dict(
            status='ready',
            context=dict(session='a' * 32, frame='odom', epoch=0),
            stamp_s=1.0,
            origin=[0, 0, 0.32],
            position=[0, 0, 0.32],
            points=points.tolist(),
        )
        grid.update(scan)
        self.assertTrue(grid.segment_clear((0.0, 0.0), (0.8, 0.0)))
        self.assertFalse(grid.segment_clear((0.0, 0.0), (2.5, 0.0)))
        scan['stamp_s'] = 2.0
        scan['context']['epoch'] = 1
        with self.assertRaisesRegex(ValueError, 'localization changed'):
            grid.update(scan)

    def test_speed_limits_ramp_and_stop(self):
        room = motion_limits(
            dict(
                max_speed_m_s=1,
                min_speed_m_s=0.3,
                max_yaw_rate_rad_s=math.pi / 3,
                min_yaw_rate_rad_s=math.pi / 6,
            )
        )
        self.assertAlmostEqual(drive(FakeGo2().state(), (0.08, 0, 0), limits=room)[0][0], 0.3)
        quicker = motion_limits(dict(max_speed_m_s=1, min_speed_m_s=0.4))
        self.assertAlmostEqual(drive(FakeGo2().state(), (0.20, 0, 0), limits=quicker)[0][0], 0.4)
        cruise = motion_limits(dict(max_speed_m_s=1.0, min_speed_m_s=0.5))
        for distance, speed in ((0.4, 0.5), (0.7, 0.77), (2.0, 1.0)):
            desired, _, phase = differential_drive(FakeGo2().state(), (distance, 0, 0), cruise)
            self.assertEqual(phase, 'translate')
            self.assertAlmostEqual(desired[0], speed)
        self.assertLess(ramp((0, 0, 0), desired, 0.05, cruise)[0], 0.5)
        self.assertAlmostEqual(limit_delayed_scan(dict(lidar_degraded=True), desired, 1.0)[0], 0.22)
        self.assertEqual(ramp(desired, (0, 0, 0), 0.05, cruise), (0, 0, 0))
        self.assertAlmostEqual(drive(FakeGo2().state(), (0, 0, 0.1), limits=room)[0][2], math.pi / 6)
        self.assertAlmostEqual(drive(FakeGo2().state(), (0, 0, 1), limits=room)[0][2], math.pi / 3)
        fast = motion_limits(dict(max_speed_m_s=1, max_yaw_rate_rad_s=0.75))
        self.assertEqual(drive(FakeGo2().state(), (3, 0, 0), limits=fast)[0][0], 1)
        self.assertEqual(drive(FakeGo2().state(), (0, 0, 1), limits=fast)[0][2], 0.75)
        limits = motion_limits(dict(max_speed_m_s=0.75, min_speed_m_s=0.18, min_yaw_rate_rad_s=0.36))
        state = FakeGo2().state()
        v, _ = drive(state, (2.0, 0.0, 0.0), limits=limits)
        self.assertAlmostEqual(v[0], 0.75)
        near, _ = drive(state, (0.08, 0.0, 0.0), limits=limits)
        self.assertAlmostEqual(near[0], 0.18)
        yaw, _ = drive(state, (0.0, 0.0, 0.1), limits=limits)
        self.assertAlmostEqual(yaw[2], 0.36)
        initial = ramp((0.0, 0.0, 0.0), v, 0.05, limits)
        self.assertLessEqual(math.hypot(*initial[:2]), 0.030001)
        self.assertEqual(ramp(v, (0.0, 0.0, 0.0), 0.05, limits), (0.0, 0.0, 0.0))
        self.assertEqual(ramp(v, near, 0.4, limits), near)
        for invalid in (
            dict(max_speed_m_s=1.01),
            dict(min_speed_m_s=0.501, max_speed_m_s=1),
            dict(min_yaw_rate_rad_s=math.radians(30.01), max_yaw_rate_rad_s=1),
            dict(max_yaw_rate_rad_s=math.radians(60.01)),
            dict(max_speed_m_s=float('nan')),
            dict(min_speed_m_s=-0.1),
            dict(max_speed_m_s=0.1, min_speed_m_s=0.18),
        ):
            with self.subTest(limits=invalid), self.assertRaises(ValueError):
                motion_limits(invalid)

    def test_turn_sweep_checks_outside_of_arc_and_unknown_cells(self):
        grid = GroundGrid(side_clearance_m=0.05)
        grid.free = {(x, y) for x in range(-20, 25) for y in range(-20, 25)}
        start, v = (0, 0), (0.85, 0, math.pi / 3)
        self.assertTrue(grid.arc_clear(start, 0, v, 0.8))
        self.assertFalse(grid.arc_clear(start, 0, v, 0.8, (0, 0, 0, -1, -1, 1, 0.20)))
        grid.occupied.add((7, 5))
        self.assertTrue(grid.turn_clear(start))
        self.assertTrue(grid.swept_clear(start, (0.68, 0), 0))
        self.assertFalse(grid.arc_clear(start, 0, v, 0.8))
        self.assertTrue(grid.arc_clear(start, 0, (0.85, 0, -math.pi / 3), 0.8))
        grid.occupied.clear()
        grid.free.remove((7, 5))
        self.assertFalse(grid.arc_clear(start, 0, v, 0.8))

    def test_side_gap_is_measured_from_each_body_edge(self):
        grid = GroundGrid(side_clearance_m=0.05)
        grid.free = {(x, y) for x in range(-10, 30) for y in range(-12, 12)}
        grid.occupied = {(x, 3) for x in range(-6, 18)}
        # An obstacle starts at y = 0.30. Go2 half-width is 0.155.
        start, end = (0, 0.094), (1, 0.094)
        self.assertFalse(grid.segment_clear(start, end))
        self.assertEqual(grid.plan(start, end, fixed_heading=0), [end])
        self.assertFalse(grid.swept_clear((0, 0.096), (1, 0.096), 0))
        self.assertFalse(grid.turn_clear(start))
        self.assertFalse(grid.swept_clear(start, end, math.pi / 2))
        grid.occupied.add((4, -1))
        self.assertFalse(grid.swept_clear(start, end, 0))
        grid.occupied.clear()
        grid.free.remove((7, 0))
        self.assertFalse(grid.swept_clear(start, end, 0))
