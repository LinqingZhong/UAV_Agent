"""Native observation handoffs using the real Controller and synthetic floor scans."""

import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from robot_sdk.go2.autonomy import AutonomyManager
from robot_sdk.go2.exploration import GroundExplorer
from robot_sdk.go2.hardware import HandoverError
from robot_sdk.go2.motion import Controller, context
from robot_sdk.go2.navigation import GroundGrid, survey_continuation

OWNER = 'a' * 32


class StreamCandidatesTest(unittest.TestCase):
    def test_entry_checks_live_grid_and_does_not_repeat_a_rejected_straight(self):
        start, heading = (-0.004, -0.003), 0.041
        for obstacle in (None, (14, -3), (10, -3)):
            with self.subTest(obstacle=obstacle):
                planner = GroundExplorer((start, heading), None, 3, rolling=True)
                grid = planner.grid = GroundGrid(side_clearance_m=0.05, footprint_mode='rounded')
                grid.generation = 1
                grid.free = {(x, y) for x in range(-4, 30) for y in range(-20, 21)}
                grid.mark_support(start)
                live = planner.entry_grid = GroundGrid(
                    cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded'
                )
                live.free = {(x, y) for x in range(-15, 60) for y in range(-40, 41)}
                if obstacle:
                    live.occupied = {obstacle}
                if obstacle == (10, -3):
                    with self.assertRaisesRegex(ValueError, 'start blocked'):
                        planner.next_view(start, heading)
                    continue
                point, yaw = planner.next_view(start, heading)
                if not obstacle:
                    self.assertEqual(planner.entry_distance, 0.3)
                    planner.defer(point, start, yaw)
                    grid.generation += 1
                    planner.next_view(start, heading)
                self.assertIsNone(planner.entry_distance)
                self.assertIsNotNone(planner.entry_arc_deg)
                if obstacle:
                    self.assertGreater(planner.entry_arc_deg, 0)
                    self.assertEqual(live.occupied, {obstacle})

    def test_lookahead_saturates_and_recent_track_is_a_soft_penalty(self):
        planner = GroundExplorer(([0, 0], 0), None, 3, rolling=True)
        score = planner._travel_preference
        start = (0, 0)
        recent = [(i * 0.2, 0) for i in range(3, 16)]
        self.assertEqual(score(start, (3.0, 0), []), score(start, (1.6, 0), []))
        self.assertLess(score(start, (3.0, 0), recent), score(start, (0, 1.2), recent))
        self.assertTrue(math.isfinite(score(start, (3.0, 0), recent)))

    def test_fine_grid_rejects_best_frontier_and_selects_an_alternative_in_the_same_scan(self):
        def select(live):
            planner = GroundExplorer(([0, 0], 0), None, 3, rolling=True)
            planner.grid.generation = 1
            planner.grid.free = {(x, y) for x in range(-17, 30) for y in range(-24, 24)}
            planner.stream_grid = live
            return planner.next_stream_view([0, 0], 0, [1.2, 0, 0])

        first, _ = select(None)
        self.assertGreater(first[0], 2.0)
        local = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        self.assertIsNone(select(local))
        local.free = {(x, y) for x in range(-40, 65) for y in range(-52, 52)}
        local.occupied = {local.cell(first)}
        second, _ = select(local)
        self.assertNotEqual(first, second)
        self.assertTrue(local.segment_clear([0, 0], second))
        self.assertTrue(local.swept_clear([0, 0], second, 0))
        self.assertEqual(local.occupied, {local.cell(first)})


class MovingHardware:
    def __init__(self):
        self.lock = threading.RLock()
        self.position = [0.0, 0.0, 0.32]
        self.yaw = 0.0
        self.velocity = (0.0, 0.0, 0.0)
        self.at = time.monotonic()
        self.commands = []
        self.stale = False
        self.epoch = 1
        self.overrides = {}
        self.floor = np.column_stack(
            (
                2.8 * np.cos(np.linspace(0, math.tau, 600)),
                2.8 * np.sin(np.linspace(0, math.tau, 600)),
                np.zeros(600),
            )
        )

    def _advance(self):
        now = time.monotonic()
        dt = now - self.at
        self.at = now
        vx, vy, rate = self.velocity
        self.position[0] += dt * (vx * math.cos(self.yaw) - vy * math.sin(self.yaw))
        self.position[1] += dt * (vx * math.sin(self.yaw) + vy * math.cos(self.yaw))
        self.yaw = math.remainder(self.yaw + dt * rate, math.tau)

    def state(self):
        with self.lock:
            self._advance()
            vx, vy, rate = self.velocity
            state = dict(
                kind='dog',
                backend='go2',
                position=list(self.position),
                heading=self.yaw,
                mode='mcf',
                localisation_ok=True,
                lidar_ok=not self.stale,
                odom_frame='world',
                odom_epoch=self.epoch,
                localization_session='b' * 32,
                motor_temperatures_c=[30] * 12,
                body_height_m=0.32,
                avoidance_enabled=True,
                motor_modes=[1] * 12,
                joint_torques_nm=[2] * 12,
                roll_pitch_deg=[0, 0],
                sport_code=100,
                battery_fraction=0.9,
                measured_velocity_world=[
                    vx * math.cos(self.yaw) - vy * math.sin(self.yaw),
                    vx * math.sin(self.yaw) + vy * math.cos(self.yaw),
                    rate,
                ],
            )
            state.update(self.overrides)
            return state

    def frame(self):
        state = self.state()
        p = state['position']
        points = self.floor.copy()
        points[:, :2] += p[:2]
        return dict(
            status='ready',
            context=context(state),
            position=p,
            origin=p,
            heading=state['heading'],
            stamp_s=time.monotonic(),
            points=points.tolist(),
        )

    def move(self, *velocity):
        with self.lock:
            self._advance()
            self.velocity = velocity
            self.commands.append((time.monotonic(), tuple(self.position), velocity))

    def route(self, enabled):
        self.commands.append(('route', enabled))

    def close(self):
        pass

    def camera(self):
        return b'\xff\xd8fake\xff\xd9'


class ContinuousObservationsTest(unittest.TestCase):
    def setUp(self):
        self.hw = MovingHardware()
        self.c = Controller(
            self.hw,
            True,
            limits=dict(max_speed_m_s=1, min_speed_m_s=0.3, acceleration_m_s2=1),
            drive_model='differential',
            navigation=dict(enabled=True, side_clearance_m=0.05, max_path_length_m=200),
        )
        self.addCleanup(self.c.close)
        self.c.set_autonomy_owner(OWNER)
        self.c.operator(OWNER, 'acquire')
        self.c.operator(OWNER, 'link_watch')
        self.c.operator(OWNER, 'link_beat', sequence=1)
        self.done = threading.Event()
        self.addCleanup(self.done.set)

        def beat():
            seq = 1
            while not self.done.wait(0.2):
                seq += 1
                try:
                    self.c.operator(OWNER, 'link_beat', sequence=seq)
                except ValueError:
                    return

        threading.Thread(target=beat, daemon=True).start()

    def submit(self, observation=True):
        return self.c.submit(OWNER, 'goto', dict(x=0.9, y=0, yaw=0, rolling=True, observation=observation))

    def test_blocked_extension_search_never_holds_control_or_installs_a_stale_corridor(self):
        from robot_sdk.go2.navigation import GroundGrid

        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        grid.free = {(i, j) for i in range(-40, 41) for j in range(-40, 41)}
        grid.context = ('a', 'world', 1)
        self.c.grid = grid
        s = self.hw.state()
        for change in ('obstacle', 'moved', 'context', 'goal', 'expired', 'unchanged'):
            with self.subTest(change=change):
                entered, release = threading.Event(), threading.Event()
                task = dict(goal=(0.90, 0.0, 0.0), region=None)
                grid.occupied.clear()
                grid.context = ('a', 'world', 1)

                def slow(snapshot, *args, **kwargs):
                    self.assertIsNot(snapshot, grid)
                    entered.set()
                    release.wait(2)
                    return [(0.90, 0.0)]

                with patch.object(GroundGrid, 'rolling_route', slow):
                    with self.c.lock:
                        self.assertIsNone(self.c._poll_extension(s, task, (0.5, 0), 0.0))
                        self.assertTrue(entered.wait(0.4))
                        first = task['extension_search'][0]
                        self.assertIsNone(self.c._poll_extension(s, task, (0.5, 0), 0.3))
                        self.assertIs(first, task['extension_search'][0])
                    release.set()
                    first.result(timeout=1)
                current = dict(s)
                if change == 'obstacle':
                    grid.occupied.add((14, 0))
                if change == 'moved':
                    current['position'] = [0.26, 0, 0.30]
                if change == 'context':
                    grid.context = ('a', 'world', 2)
                if change == 'goal':
                    task['goal'] = (1.2, 0.0, 0.0)
                path = self.c._poll_extension(current, task, (0.5, 0), 1.1 if change == 'expired' else 0.4)
                self.assertEqual(path, [(0.90, 0.0)] if change == 'unchanged' else None)
        self.assertFalse(self.hw.commands)

    def test_acquire_timeout_is_recoverable_only_after_zero_and_confirmed_release(self):
        for code, release_failed in [(3104, False), (3101, False), (3104, True)]:
            with self.subTest(code=code, release_failed=release_failed):

                def route(enabled):
                    self.hw.commands.append(('route', enabled))
                    if enabled:
                        raise HandoverError('acquire', code, 0.45)
                    if release_failed:
                        raise HandoverError('release', 3104, 0.45)

                self.hw.route = route
                before = len(self.hw.commands)
                job = self.submit()
                self.c.worker.join(2)
                error = self.c.jobs[job['id']]['error']
                self.assertEqual(error['handover']['code'], code)
                self.assertEqual(
                    bool(error.get('handover_timeout_released')), code == 3104 and not release_failed
                )
                writes = self.hw.commands[before:]
                self.assertEqual(writes[0], ('route', True))
                self.assertEqual(writes[1][-1], (0.0, 0.0, 0.0))
                self.assertEqual(writes[2:], [('route', False)] * (2 if release_failed else 1))
                if release_failed:
                    error_job = self.c.jobs[job['id']]
                    self.assertEqual([f['code'] for f in error_job['release_failures']], [3104, 3104])
                    self.assertFalse(error_job['release_confirmed'])
                self.assertEqual(bool(self.c.fault), release_failed)

    def append(self, job, owner=OWNER, x=1.7, ctx=None):
        if not hasattr(self, 'stream_deadline'):
            self.stream_deadline = time.monotonic() + 30
        return self.c.append_observation(
            owner,
            job['id'],
            dict(x=x, y=0, yaw=0, map_context=ctx or context(self.hw.state())),
            deadline=self.stream_deadline,
        )

    def test_two_views_share_one_job_without_an_intermediate_zero_or_route_release(self):
        job = self.submit()
        self.append(job)
        self.c.worker.join(9)
        finished = self.c.jobs[job['id']]
        self.assertEqual(finished['status'], 'done', finished)
        self.assertEqual(len(finished['observations']), 1)
        self.assertEqual(finished['observations'][0]['target'], [0.9, 0, 0])
        self.assertNotEqual(finished['observations'][0]['position'][0], 0.9)
        self.assertEqual(finished['current_goal'], [1.7, 0, 0])
        self.assertEqual(self.hw.commands.count(('route', True)), 1)
        self.assertEqual(self.hw.commands.count(('route', False)), 1)
        early = [row for row in self.hw.commands if len(row) == 3 and 0.05 < row[1][0] < 1.25]
        self.assertTrue(early)
        self.assertTrue(all(any(row[2]) for row in early), early)
        self.assertLess(abs(self.hw.position[0] - 1.7), 0.25)

    def test_no_queued_view_finishes_the_original_observation_normally(self):
        job = self.submit()
        self.c.worker.join(7)
        self.assertEqual(self.c.jobs[job['id']]['status'], 'done', self.c.jobs[job['id']])
        self.assertNotIn('observations', self.c.jobs[job['id']])
        self.assertEqual(self.hw.commands[-1], ('route', False))

    def test_moving_survey_samples_actual_position_instead_of_chasing_scan_yaw(self):
        job = self.c.submit(
            OWNER, 'goto', dict(x=0.9, y=0, yaw=1.1, rolling=True, observation=True), survey_pass=True
        )
        self.c.worker.join(6)
        result = self.c.jobs[job['id']]
        self.assertEqual(result['status'], 'done', result)
        self.assertGreaterEqual(result['survey_stop'][0], 0.55)
        self.assertLess(result['survey_stop'][0], 0.70)
        self.assertAlmostEqual(self.hw.yaw, 0)
        self.assertNotIn('terminal', self.c.navigation)
        self.assertEqual(self.hw.commands[-1], ('route', False))
        with self.assertRaises(ValueError):
            self.c.submit(OWNER, 'goto', dict(x=0.9, y=0, yaw=0, rolling=True), survey_pass=True)

    def test_frontier_bend_is_revalidated_and_redirects_before_the_old_target(self):
        job = self.c.submit(
            OWNER, 'goto', dict(x=1.2, y=0, yaw=0, rolling=True, observation=True), survey_pass=True
        )
        yaw = math.atan2(0.65, 1.2)
        p = dict(x=1.2, y=0.65, yaw=yaw, map_context=context(self.hw.state()))
        self.c.append_observation(OWNER, job['id'], p, max_turn_deg=45, handoff_distance_m=0.60)
        self.c.worker.join(8)
        result = self.c.jobs[job['id']]
        self.assertEqual(result['status'], 'done', result)
        first = result['observations'][0]
        self.assertTrue(first['rerouted'])
        self.assertLess(first['position'][0], 0.60)
        self.assertEqual(self.hw.commands.count(('route', True)), 1)
        self.assertEqual(self.hw.commands.count(('route', False)), 1)
        self.assertTrue(
            all(any(row[2]) for row in self.hw.commands if len(row) == 3 and 0.1 < row[1][0] < 0.6)
        )

    def test_survey_bend_stays_forward_and_within_angle_distance_and_range_limits(self):
        def classify(x, y, leg=1.2):
            return survey_continuation([0, 0], 0, [leg, 0], [x, y], 45)

        self.assertEqual(classify(1.2, 0.65), 'bend')
        self.assertEqual(classify(2.0, 0.0), 'forward')
        for x, y in [(-1.0, 0.7), (0.6, 0.9), (0.55, 0.4), (1.2, 0.2), (3.0, 0.7)]:
            self.assertIsNone(classify(x, y))
        self.assertIsNone(classify(1.5, 0.7, leg=1.5))

    def test_configured_45_degree_continuation_tracks_a_bend_without_an_intermediate_stop(self):
        job = self.submit()
        yaw = math.atan2(0.9, 1.5)
        params = dict(x=1.5, y=0.9, yaw=yaw, map_context=context(self.hw.state()))
        with self.assertRaises(ValueError):
            self.c.append_observation(OWNER, job['id'], params)
        self.c.append_observation(
            OWNER,
            job['id'],
            params,
            deadline=time.monotonic() + 30,
            max_turn_deg=45,
            handoff_distance_m=0.60,
        )
        self.c.worker.join(12)
        result = self.c.jobs[job['id']]
        self.assertEqual(result['status'], 'done', result)
        self.assertEqual(len(result['observations']), 1)
        self.assertEqual(self.hw.commands.count(('route', True)), 1)
        self.assertEqual(self.hw.commands.count(('route', False)), 1)
        early = [r for r in self.hw.commands if len(r) == 3 and 0.10 < r[1][0] < 0.8]
        self.assertTrue(early)
        self.assertTrue(all(any(r[2]) for r in early))

    def test_three_validated_segments_can_exceed_the_single_segment_travel_cap(self):
        self.c.path_limit_m = 1.5
        job = self.submit()
        self.append(job)
        deadline = time.monotonic() + 5
        while not self.c.jobs[job['id']].get('observations') and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(len(self.c.jobs[job['id']].get('observations', [])), 1)
        self.append(job, x=2.5)
        self.c.worker.join(10)
        finished = self.c.jobs[job['id']]
        self.assertEqual(finished['status'], 'done', finished)
        self.assertEqual(len(finished['observations']), 2)
        self.assertGreater(self.c.navigation['travelled_m'], self.c.path_limit_m)
        self.assertLess(self.c.navigation['segment_travelled_m'], self.c.path_limit_m)
        self.assertEqual(self.hw.commands.count(('route', False)), 1)

    def test_without_a_validated_append_the_original_distance_cap_still_stops_motion(self):
        self.c.path_limit_m = 1.0
        job = self.c.submit(OWNER, 'goto', dict(x=2.5, y=0, yaw=0, rolling=True))
        self.c.worker.join(6)
        finished = self.c.jobs[job['id']]
        self.assertEqual(finished['status'], 'error', finished)
        self.assertIn('distance budget', finished['error']['message'])
        self.assertNotIn('observations', finished)
        self.assertEqual(self.hw.commands[-1], ('route', False))

    def test_wrong_owner_job_or_context_and_an_occupied_extension_cannot_append(self):
        job = self.submit()
        for owner, key, ctx in [
            ('c' * 32, job['id'], None),
            (OWNER, 'missing', None),
            (OWNER, job['id'], dict(context(self.hw.state()), epoch=2)),
        ]:
            with self.subTest(owner=owner, key=key, ctx=ctx), self.assertRaises(ValueError):
                self.append(dict(id=key), owner=owner, ctx=ctx)
        with self.c.lock:
            self.c.grid.occupied.add(self.c.grid.cell((1.7, 0)))
            with self.assertRaises(ValueError):
                self.append(job)
        self.c.stop(OWNER)
        self.c.worker.join(2)

    def test_scan_failure_and_precise_navigation_cannot_append(self):
        job = self.submit()
        with self.c.lock:
            self.hw.stale = True
            with self.assertRaises(ValueError):
                self.append(job)
        self.c.stop(OWNER)
        self.c.worker.join(2)
        self.hw.stale = False
        self.c.fault = None
        job = self.submit(observation=False)
        with self.assertRaises(ValueError):
            self.append(job)
        self.c.stop(OWNER)
        self.c.worker.join(2)

    def test_raw_fresh_but_validated_grid_stale_is_recoverable_without_motion_admission(self):
        self.c.state()
        with self.c.lock:
            self.c.grid.accepted_at = time.monotonic() - 3.1
            self.c.grid_at = time.monotonic()
            self.hw.overrides['lidar_receive_age_s'] = 0.60
            state = self.c.state()
            self.assertTrue(state['lidar_ok'])
            self.assertTrue(state['lidar_gap_only'])
            self.assertFalse(state['motion_ready'])
            with self.assertRaises(ValueError):
                self.c.submit(OWNER, 'goto', dict(x=0.9, y=0, yaw=0, rolling=True))
        for fault in [
            dict(motor_temperatures_c=[60] * 12),
            dict(avoidance_enabled=False),
            dict(sensor_error='ground fit rejected'),
            dict(odom_epoch=2),
            dict(localisation_ok=False),
        ]:
            with self.subTest(fault=fault), self.c.lock:
                self.hw.overrides = dict(lidar_receive_age_s=0.6, **fault)
                self.c.grid_at = time.monotonic()
                self.assertFalse(self.c.state()['lidar_gap_only'])
        self.hw.overrides = {}
        for message in ('ground fit rejected', 'ground navigation requires a fresh registered scan'):
            with self.subTest(message=message), self.c.lock:
                self.c.grid_error = message
                self.c.grid_at = time.monotonic()
                self.assertFalse(self.c.state()['lidar_gap_only'])

    def test_autonomy_plans_the_queued_view_from_measured_motion_and_records_passes(self):
        self.done.set()
        self.c.operator(OWNER, 'release')
        self.c.set_autonomy_owner(None)

        class Views:
            def __init__(self, *args, **kwargs):
                self.count = self.stable = 0
                self.last_generation = -1
                self.entry_distance = self.entry_arc_deg = None
                self.stats = {}

            def next_view(self, position, heading):
                self.count += 1
                self.last_generation = self.grid.generation
                if self.count <= 2:
                    return [0.9 if self.count == 1 else 1.7, 0], 0
                self.stable += 1
                return None

        with tempfile.TemporaryDirectory() as temp:
            manager = AutonomyManager(self.c, temp)
            try:
                with patch('robot_sdk.go2.autonomy.GroundExplorer', Views):
                    key = manager.start(dict(return_home=False))['task_id']
                    deadline = time.monotonic() + 12
                    while manager.status(key)['status'] == 'running' and time.monotonic() < deadline:
                        time.sleep(0.03)
                    status = manager.status(key)
                    self.assertEqual(status['status'], 'completed', status)
                self.assertEqual(status['waypoints'], 2)
                events = (Path(temp) / key / 'events.jsonl').read_text(encoding='utf8')
                self.assertIn('observation_queued', events)
                self.assertIn('observation_passed', events)
                self.assertIn('observation_sampled', events)
                self.assertEqual(self.hw.commands.count(('route', True)), 1)
                self.assertEqual(self.hw.commands.count(('route', False)), 1)
            finally:
                manager.close()


if __name__ == '__main__':
    unittest.main()
