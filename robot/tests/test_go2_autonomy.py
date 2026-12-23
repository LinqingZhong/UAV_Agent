"""Onboard task lifecycle with real map capture and an isolated fake motion controller."""

import ast
import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from robot_sdk.go2.autonomy import AutonomyManager, GuardStopped, JobRejected, home_turn_approach, settings
from robot_sdk.go2.navigation import GroundGrid
from robot_sdk.survey_map import SavedMap


class Hardware:
    def __init__(self, controller):
        self.controller = controller
        self.stamp = 1.0

    def frame(self):
        self.stamp += 0.1
        p = self.controller.position
        return dict(
            status='ready',
            context=dict(session='a' * 32, frame='world', epoch=1),
            stamp_s=self.stamp,
            position=list(p),
            origin=list(p),
            heading=self.controller.yaw,
            points=[[p[0] + i * 0.12, p[1] + j * 0.12, 0] for i in range(-12, 13) for j in range(-12, 13)],
        )

    def camera(self):
        return b'\xff\xd8fake\xff\xd9'


class Controller:
    def __init__(self):
        self.lock = threading.RLock()
        self.owner = self.autonomy_owner = None
        self.position = [0.0, 0.0, 0.32]
        self.yaw = 0.2
        self.hw = Hardware(self)
        self.jobs = {}
        self.commands = []
        self.beats = []
        self.next_error = None
        self.block = threading.Event()
        self.fail_mode = False
        self.active = False

    def state(self):
        return dict(
            motion_ready=True,
            rolling_navigation=True,
            motion_active=self.active,
            localisation_ok=True,
            avoidance_enabled=True,
            lidar_ok=True,
            localization_session='a' * 32,
            odom_frame='world',
            odom_epoch=1,
            position=list(self.position),
            heading=self.yaw,
            body_height_m=0.32,
            measured_velocity_world=[0, 0, 0],
            battery_fraction=0.8,
            motor_temperatures_c=[40] * 12,
        )

    def set_autonomy_owner(self, owner):
        self.autonomy_owner = owner

    def operator(self, owner, action, sequence=None):
        if action == 'acquire':
            if self.fail_mode:
                raise ValueError('mode check failed')
            assert self.owner is None
            self.owner = owner
        elif action == 'link_beat':
            assert owner == self.owner
            self.beats.append(sequence)
        elif action == 'release':
            assert not self.active
            self.owner = None
            return dict(phase='idle', error=None)
        elif action == 'stop':
            self.stop(owner)
        return {}

    def stop(self, owner):
        self.active = False
        for job in self.jobs.values():
            if job['status'] == 'running':
                job['status'] = 'cancelled'

    def submit(self, owner, op, parameters):
        assert owner == self.owner == self.autonomy_owner
        self.commands.append((op, dict(parameters)))
        key = str(len(self.commands))
        if self.block.is_set():
            job = dict(id=key, status='running')
            self.active = True
        elif self.next_error:
            job = dict(id=key, status='error', error=self.next_error)
            self.next_error = None
        else:
            job = dict(id=key, status='done')
            if op == 'move_by':
                self.position[0] += math.cos(self.yaw) * parameters['dx']
                self.position[1] += math.sin(self.yaw) * parameters['dx']
            else:
                self.position[:2] = parameters['x'], parameters['y']
                self.yaw = parameters.get('yaw', self.yaw)
        self.jobs[key] = job
        return dict(job)


class Planner:
    def __init__(self, *args, **kwargs):
        self.count = 0
        self.stable = 0
        self.stats = {}
        self.entry_arc_deg = self.entry_distance = None

    def next_view(self, position, heading):
        self.count += 1
        if self.count == 1:
            return [1, 0], 0.5
        self.stable += 1
        return None

    def defer(self, *args):
        pass


class OnboardAutonomyTest(unittest.TestCase):
    def test_margin_overlap_is_not_reported_as_an_obstacle_under_the_actual_body(self):
        run = self.motion_run()
        margin = dict(
            ground_grid=dict(support=dict(occupied_cells=1), physical_support=dict(occupied_cells=0))
        )
        with patch.object(self.manager, '_frames') as frames:
            self.assertEqual(self.manager._verify_support(run, margin), margin)
        frames.assert_not_called()
        self.assertFalse(self.controller.commands)

    def test_support_wait_resumes_only_after_new_scan_verification_clears_the_hit(self):
        run = self.motion_run()
        occupied = dict(ground_grid=dict(support=dict(occupied_cells=2)))
        clear = dict(ground_grid=dict(support=dict(occupied_cells=0)))
        with patch.object(self.manager, '_frames', side_effect=[occupied, clear]) as frames:
            with patch.object(self.manager, '_update'), patch.object(self.manager, '_event') as event:
                self.assertEqual(self.manager._verify_support(run, occupied), clear)
        self.assertEqual(frames.call_count, 2)
        self.assertEqual(event.call_args.args[1], 'support_observation_recovered')
        self.assertFalse(self.controller.commands)

    def test_persistent_support_hit_requires_inspection_without_clearing_or_moving(self):
        run = self.motion_run()
        occupied = dict(ground_grid=dict(support=dict(occupied_cells=2)))
        with patch.object(self.manager, '_frames', return_value=occupied):
            with patch.object(self.manager, '_update') as update, patch.object(self.manager, '_event'):
                with patch('robot_sdk.go2.autonomy.time.monotonic', side_effect=[0, 0, 5]):
                    with self.assertRaisesRegex(GuardStopped, 'inspection required'):
                        self.manager._verify_support(run, occupied)
        update.assert_called_with(run, inspection_required=True)
        self.assertEqual(occupied['ground_grid']['support']['occupied_cells'], 2)
        self.assertFalse(self.controller.commands)

    def test_left_rear_cell_overlap_is_not_reported_as_an_inside_endpoint(self):
        grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        pose, heading = [7.28603, -0.06054, 0.311], 0.94153
        voxel = (140, -4, 2)
        grid.occupied = {voxel[:2]}
        grid._evidence[voxel] = 2
        grid.hit_sources[voxel] = dict(point=[7.004, -0.1716, 0.1223], stamp_s=10.0)
        report = grid.support_sources(pose, heading)
        self.assertEqual(report['overlapping_cells'], [voxel[:2]])
        self.assertFalse(report['samples'][0]['endpoint_inside'])
        self.assertAlmostEqual(report['samples'][0]['body_xy_m'][1], 0.16265, places=4)
        self.assertEqual(grid.footprint_diagnostics(pose, heading, physical=True)['occupied_cells'], 1)
        self.assertFalse(grid.swept_clear(pose, pose, heading))
        self.assertEqual(grid._evidence[voxel], 2)

    def test_stale_flank_requires_real_free_evidence_not_pose_drift_or_a_new_hit(self):
        for new_hit, weight, x in ((False, 2, 7.004), (True, 2, 7.004), (False, 1, 7.030)):
            run = self.motion_run()
            grid = self.controller.grid = GroundGrid(
                cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded'
            )
            grid.context = run['context']
            voxel = (140, -4, 2)
            grid.occupied = {voxel[:2]}
            grid._evidence[voxel] = weight
            grid.hit_sources[voxel] = dict(point=[x, -0.1716, 0.1223], stamp_s=10.0)
            occupied = dict(
                position=[7.28603, -0.06054, 0.311],
                heading=0.94153,
                odom_stamp_s=15.0,
                ground_grid=dict(physical_support=dict(occupied_cells=1)),
            )
            clear = dict(occupied, ground_grid=dict(physical_support=dict(occupied_cells=0)))
            clock = [0.0]

            def frames(*a, **kw):
                clock[0] += 2.0
                if clock[0] <= 4:
                    return occupied
                if clock[0] >= 8:
                    if new_hit:
                        grid.hit_sources[voxel]['stamp_s'] = 17.0
                        return occupied
                    grid.occupied.clear()
                    grid.hit_sources.clear()
                    grid._evidence.clear()
                    grid.free.add(voxel[:2])
                return clear

            with (
                patch.object(self.manager, '_frames', side_effect=frames),
                patch('robot_sdk.go2.autonomy.time.monotonic', side_effect=lambda: clock[0]),
            ):
                if new_hit:
                    with self.assertRaisesRegex(GuardStopped, 'inspection required'):
                        self.manager._verify_support(run, occupied)
                else:
                    self.assertEqual(self.manager._verify_support(run, occupied), clear)
                self.assertEqual(clock[0], 8.0)
                self.assertFalse(self.controller.commands)

    def test_new_obstacle_replaces_the_queued_view_before_the_current_goal_is_reached(self):
        run = self.motion_run()
        run.update(manifest=dict(settings=settings({})), distance=0)
        ground = SimpleNamespace(generation=1, occupied={(1, 0)}, swept_cells=Mock(return_value={(1, 0)}))
        run['capture'] = SimpleNamespace(ground=ground)
        planner = SimpleNamespace(
            last_generation=0,
            entry_distance=None,
            entry_arc_deg=None,
            stats={},
            next_stream_view=Mock(return_value=([1.8, 0], 0)),
        )
        self.controller.append_observation = Mock()
        self.controller.discard_observation = Mock()
        job = dict(id='job', observations=[], queued_observation=[1.5, 0, 0])
        with patch('robot_sdk.go2.autonomy.time.monotonic', return_value=10):
            self.manager._append_view(run, planner, job, self.controller.state(), [0.9, 0, 0], 0)
        self.controller.discard_observation.assert_called_once_with(run['id'], 'job')
        self.controller.append_observation.assert_called_once()
        self.assertEqual(ground.occupied, {(1, 0)})

    def test_failed_stream_append_is_retried_on_new_frames_after_the_planning_period(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = Mock()
            controller.append_observation.side_effect = [ValueError('temporary route rejection'), {}]
            manager = AutonomyManager(controller, directory)
            cfg = settings({})
            run = dict(
                id='e' * 32,
                path=Path(directory),
                context=('a' * 32, 'world', 1),
                deadline=time.monotonic() + 900,
                distance=0,
                manifest=dict(settings=cfg),
                capture=SimpleNamespace(ground=SimpleNamespace(generation=1)),
            )
            planner = SimpleNamespace(
                next_stream_view=Mock(return_value=([1.8, 0], 0)),
                last_generation=0,
                entry_distance=None,
                entry_arc_deg=None,
                stats={},
            )
            job = dict(id='job', observations=[])
            state = dict(position=[0, 0, 0.32], heading=0.0, battery_fraction=0.9)
            with patch('robot_sdk.go2.autonomy.time.monotonic', return_value=10):
                attempted = manager._append_view(run, planner, job, state, [0.9, 0, 0], -1)
            self.assertEqual(controller.append_observation.call_count, 1)
            run['capture'].ground.generation += 1
            with patch('robot_sdk.go2.autonomy.time.monotonic', return_value=10.1):
                manager._append_view(run, planner, job, state, [0.9, 0, 0], attempted)
            self.assertEqual(controller.append_observation.call_count, 1)
            with patch('robot_sdk.go2.autonomy.time.monotonic', return_value=10.3):
                manager._append_view(run, planner, job, state, [0.9, 0, 0], attempted)
            self.assertEqual(controller.append_observation.call_count, 2)
            kwargs = controller.append_observation.call_args.kwargs
            self.assertEqual(kwargs['max_turn_deg'], 45)
            self.assertEqual(kwargs['handoff_distance_m'], 0.60)
            manager.close()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.controller = Controller()
        self.manager = AutonomyManager(self.controller, self.temp.name)
        self.addCleanup(self.manager.close)
        self.patch = patch('robot_sdk.go2.autonomy.GroundExplorer', Planner)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def finish(self, key, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = self.manager.status(key)
            if result['status'] != 'running':
                return result
            time.sleep(0.02)
        self.fail('onboard task did not finish')

    def test_explores_saves_and_returns_without_any_network_heartbeat(self):
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['status'], 'completed')
        self.assertTrue(result['complete'])
        self.assertTrue(result['returned_home'])
        self.assertTrue(result['stopped'])
        self.assertAlmostEqual(self.controller.yaw, 0.2)
        self.assertIsNone(self.controller.owner)
        self.assertIsNone(self.controller.autonomy_owner)
        self.assertGreater(len(self.controller.beats), 1)
        root = Path(self.temp.name) / result['task_id']
        self.assertGreater(len(SavedMap.decode((root / result['map_file']).read_bytes()).points), 150)
        self.assertTrue((root / result['images']['before']).exists())
        self.assertTrue((root / 'states.jsonl').exists())
        self.assertEqual(
            json.loads((root / 'manifest.json').read_text(encoding='utf8'))['status'], 'completed'
        )

    def test_return_replans_one_blocked_route_but_never_retries_an_inspection(self):
        run = self.motion_run()
        for inspect in (False, True):
            failure = JobRejected(dict(route_blocked=True, inspection_required=inspect, message='blocked'))
            with patch.object(self.manager, '_move', side_effect=failure) as move:
                with patch.object(self.manager, '_frames', return_value={}) as frames:
                    with self.assertRaises(JobRejected):
                        self.manager._return_step(run, [1.0, 0.0])
                self.assertEqual(move.call_count, 1 if inspect else 2)
                self.assertEqual(frames.call_count, 0 if inspect else 1)

    def alignment_case(self):
        run = self.motion_run()
        run['home'] = [-0.03116, -0.01831, 0.56927]
        state = dict(self.controller.state(), position=[0.00558, 0.03244, 0.3], heading=-2.15153)
        grid = self.controller.grid = GroundGrid(cell_m=0.05, side_clearance_m=0.05, footprint_mode='rounded')
        grid.free = {(x, y) for x in range(-32, 33) for y in range(-32, 33)}
        grid.occupied = {(7, -5), (7, -4), (8, -4)}
        grid.context, grid.stamp, grid.generation = run['context'], 12.0, 2
        fault = JobRejected(
            dict(
                route_blocked=True,
                message='turn blocked',
                terminal=dict(
                    stage='heading', local_sweep_rejection=dict(check='heading_sweep', scan_stamp_s=10.0)
                ),
            )
        )
        return run, state, grid, fault

    def test_return_realigns_outside_the_obstructed_turn_and_preserves_exact_home(self):
        run, stopped, grid, fault = self.alignment_case()
        home = list(run['home'])
        point, yaw = home_turn_approach(grid, stopped['position'], stopped['heading'], home, None)
        self.assertAlmostEqual(math.dist(point, home[:2]), 0.60)
        poses = iter(
            (stopped, dict(stopped, heading=yaw), dict(stopped, position=[*point, 0.3], heading=home[2]))
        )

        def sample(*args, **kwargs):
            grid.stamp += 1
            return next(poses)

        with (
            patch.object(self.manager, '_frames', side_effect=sample),
            patch.object(self.manager, '_move', side_effect=[fault, {}, {}, stopped]) as move,
        ):
            self.manager._return_step(run, home[:2], home[2])
            self.assertEqual(move.call_count, 4)
            self.assertEqual(move.call_args_list[1].args[1:], (stopped['position'][:2], yaw))
            self.assertEqual(move.call_args_list[2].args[1:], (point, home[2]))
            self.assertEqual(move.call_args_list[3].args[1:], (home[:2], home[2]))
            self.assertEqual(run['home'], home)
            with self.assertRaisesRegex(GuardStopped, 'no second'):
                self.manager._return_step(run, home[:2], home[2])
            self.assertEqual(move.call_count, 4)

    def test_resumed_home_checks_rotation_before_millimetre_position_correction(self):
        run, stopped, grid, _ = self.alignment_case()
        grid.occupied.add((8, -3))
        stopped.update(position=[0.01273, 0.03349, 0.30], heading=-1.79859)
        home = list(run['home'])
        self.assertAlmostEqual(math.dist(home[:2], stopped['position'][:2]), 0.068, places=3)
        with (
            patch.object(self.manager, '_frames', return_value=stopped),
            patch.object(self.manager, '_align_home', return_value=stopped) as align,
            patch.object(self.manager, '_move') as move,
        ):
            self.manager._finish_return(run, stopped)
            align.assert_called_once()
            self.assertEqual(align.call_args.args[2]['check'], 'heading_sweep')
            move.assert_not_called()
            self.assertEqual(run['home'], home)
            self.assertFalse(run['manifest'].get('returned_home'))

    def test_alignment_rejects_stale_unknown_outside_and_physical_conflicts_without_motion(self):
        for case in ('stamp', 'context', 'unknown', 'physical', 'region', 'obstacle', 'cancel'):
            with self.subTest(case=case):
                run, stopped, grid, fault = self.alignment_case()
                if case == 'stamp':
                    grid.stamp = 10.0
                elif case == 'context':
                    grid.context = None
                elif case == 'unknown':
                    grid.free -= grid.occupied
                    grid.occupied.clear()
                elif case == 'physical':
                    grid.occupied.add((5, -3))
                elif case == 'region':
                    run['manifest']['settings']['region'] = [0, 0, 0, -0.4, -0.4, 1, 1]
                elif case == 'obstacle':
                    grid.occupied.add((-11, -7))
                else:
                    run['cancel'].set()
                with (
                    patch.object(self.manager, '_frames', return_value=stopped),
                    patch.object(self.manager, '_move', side_effect=fault) as move,
                ):
                    with self.assertRaises(GuardStopped):
                        self.manager._return_step(run, run['home'][:2], run['home'][2])
                    self.assertEqual(move.call_count, 1)
                    self.assertFalse(run['manifest']['returned_home'])

    def test_alignment_rechecks_the_path_after_turning_and_before_returning(self):
        for after in (1, 2):
            run, stopped, grid, fault = self.alignment_case()
            home = run['home']
            point, yaw = home_turn_approach(grid, stopped['position'], stopped['heading'], home, None)
            poses = (
                stopped,
                dict(stopped, heading=yaw),
                dict(stopped, position=[*point, 0.3], heading=home[2]),
            )
            observations = iter(enumerate(poses))

            def sample(*args, **kwargs):
                index, pose = next(observations)
                grid.stamp += 1
                if index == after:
                    grid.occupied.add((-6, -4))
                return pose

            with (
                patch.object(self.manager, '_frames', side_effect=sample),
                patch.object(self.manager, '_move', side_effect=[fault, {}, {}]) as move,
            ):
                with self.assertRaisesRegex(GuardStopped, 'passage changed'):
                    self.manager._return_step(run, home[:2], home[2])
                self.assertEqual(move.call_count, after + 1)
                self.assertFalse(run['manifest']['returned_home'])

    def test_return_only_requires_home_and_does_not_submit_an_exploration_leg(self):
        for cfg in (
            dict(return_only=True),
            dict(return_only=1, home_pose=[1, 0, 0]),
            dict(return_only=True, return_home=False, home_pose=[1, 0, 0]),
        ):
            with self.assertRaises(ValueError):
                self.manager.start(cfg)
        self.assertIsNone(self.controller.owner)
        with patch.object(self.manager, '_explore', side_effect=AssertionError) as explore:
            result = self.finish(self.manager.start(dict(return_only=True, home_pose=[1, 0, 0.2]))['task_id'])
        explore.assert_not_called()
        self.assertEqual(result['reason'], 'return_requested')
        self.assertTrue(result['returned_home'])
        self.assertFalse(result['complete'])
        self.assertTrue(result['release_confirmed'])
        self.assertEqual(len(self.controller.commands), 1)
        self.assertFalse(self.controller.commands[0][1]['observation'])

    def test_onboard_region_is_applied_to_exploration_and_home(self):
        region = [0, 0, 0.3, -0.6, -0.6, 2, 2]
        result = self.finish(self.manager.start(dict(region=region))['task_id'])
        self.assertTrue(result['returned_home'])
        self.assertGreaterEqual(len(self.controller.commands), 2)
        self.assertTrue(all(p['region'] == region for _, p in self.controller.commands))

    def test_invalid_region_or_outside_home_prevents_acquire(self):
        region = [0, 0, 0, -1, -1, 1, 1]
        for bad in (
            dict(region=region[:-1]),
            dict(region=[0, 0, 0, 1, -1, -1, 1]),
            dict(region=[0, 0, 0, 0.2, 0, 3, 3]),
            dict(region=region, home_pose=[2, 0, 0]),
            dict(region=region, home_pose=[0, 0, 0], return_trail=[[0, 2]]),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.manager.start(bad)
        self.assertIsNone(self.controller.owner)
        self.assertFalse(self.controller.commands)

    def test_cancel_stops_and_preserves_map_without_starting_a_return(self):
        self.controller.block.set()
        key = self.manager.start({})['task_id']
        deadline = time.monotonic() + 4
        while not self.controller.commands and time.monotonic() < deadline:
            time.sleep(0.02)
        self.manager.cancel(key)
        result = self.finish(key)
        self.assertEqual(result['status'], 'cancelled')
        self.assertFalse(result['returned_home'])
        self.assertEqual(len(self.controller.commands), 1)
        self.assertIsNotNone(result['map_file'])

    def test_inspection_required_never_reapplies_force_to_return(self):
        self.controller.next_error = dict(message='possible entanglement', inspection_required=True)
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['status'], 'failed')
        self.assertIn('entanglement', result['error'])
        self.assertFalse(result['returned_home'])
        self.assertEqual(len(self.controller.commands), 1)
        self.assertTrue(result['stopped'])

    def test_route_rejection_gets_new_scans_and_selects_another_observation(self):
        class Alternate(Planner):
            def next_view(self, position, heading):
                self.count += 1
                if self.count <= 2:
                    return [self.count, 0], 0.5
                self.stable += 1
                return None

            def defer(self, *args):
                self.was_deferred = True

        self.controller.next_error = dict(message='new obstacle', route_blocked=True)
        with patch('robot_sdk.go2.autonomy.GroundExplorer', Alternate):
            result = self.finish(self.manager.start({})['task_id'])
        events = (Path(self.temp.name) / result['task_id'] / 'events.jsonl').read_text(encoding='utf8')
        self.assertIn('view_deferred', events)
        self.assertEqual(self.controller.commands[1][1]['x'], 2)
        self.assertTrue(result['returned_home'])

    def test_switch_timeout_requires_two_new_successes_and_a_clear_stopped_chassis(self):
        original = self.controller.state
        calls = []

        def state():
            s = dict(
                original(),
                mode='mcf',
                avoidance_faults=0,
                ground_grid=dict(physical_support=dict(occupied_cells=0, unknown_cells=0)),
            )
            if not self.controller.commands:
                return s
            calls.append(len(self.controller.commands))
            # Recorded Go2 checks 133 and 134 timed out, 135 onward succeeded.
            seq = min(136, 133 + len(calls) // 3)
            return dict(
                s,
                avoidance_sequence=seq,
                avoidance_streak=max(0, seq - 134),
                avoidance_check=dict(
                    switch_code=3104 if seq <= 134 else 0, version_match=True, switch_enabled=seq > 134
                ),
                motion_ready=seq > 134,
                avoidance_timeout_only=seq <= 134,
            )

        self.controller.state = state
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result.get('avoidance_recoveries'), 1, result.get('error'))
        self.assertEqual(calls[:9], [1] * 9)
        self.assertEqual(len(self.controller.commands), 2)
        self.assertTrue(result['returned_home'])

    def test_confirmed_release_after_claim_timeout_requires_new_switch_replies(self):
        original = self.controller.state
        seq = [10]

        def state():
            seq[0] += 1
            return dict(
                original(),
                mode='mcf',
                avoidance_faults=0,
                avoidance_sequence=seq[0],
                avoidance_check=dict(switch_code=0, switch_enabled=True, version_match=True),
                avoidance_streak=seq[0],
                ground_grid=dict(physical_support=dict(occupied_cells=0, unknown_cells=0)),
            )

        self.controller.state = state
        self.controller.next_error = dict(
            message='Go2 control acquire failed',
            handover_timeout_released=True,
            handover=dict(stage='acquire', code=3104, elapsed_s=0.45),
        )
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result.get('avoidance_recoveries'), 1, result.get('error'))
        self.assertTrue(result['returned_home'])

    def test_handover_retry_limit_resets_only_after_a_confirmed_leg(self):
        run = self.motion_run()
        run.update(avoidance_faults=0, capture=SimpleNamespace(count=0))
        run['manifest'].update(phase='exploring', avoidance_recoveries=3)
        failure = dict(avoidance_sequence=10, avoidance_faults=0, handover=dict(stage='acquire', code=3104))

        def sample(run):
            run['capture'].count += 1
            return dict(
                self.controller.state(),
                mode='mcf',
                avoidance_sequence=14,
                avoidance_streak=4,
                avoidance_check=dict(switch_code=0, switch_enabled=True, version_match=True),
                ground_grid=dict(physical_support=dict(occupied_cells=0, unknown_cells=0)),
            )

        with (
            patch.object(self.manager, '_sample', side_effect=sample),
            patch.object(self.manager, '_frames', side_effect=lambda *a, **kw: self.controller.state()),
        ):
            self.manager._recheck_avoidance(run, failure)
            self.assertEqual(run['manifest']['avoidance_recoveries'], 4)
            self.assertEqual(run['avoidance_retries'], 1)
            self.assertFalse(self.controller.commands)
            self.manager._move(run, [1, 0])
            self.assertEqual(run['avoidance_retries'], 0)
            for _ in range(3):
                self.manager._recheck_avoidance(run, failure)
            with self.assertRaisesRegex(GuardStopped, 'recovery limit'):
                self.manager._recheck_avoidance(run, failure)
            self.assertEqual(len(self.controller.commands), 1)

    def test_new_switch_timeouts_cannot_extend_the_pause_or_replay_motion(self):
        original = self.controller.state
        seq = [132]

        def state():
            s = dict(original(), mode='mcf', avoidance_faults=0)
            if self.controller.commands:
                seq[0] += 1
                s.update(
                    motion_ready=False,
                    avoidance_timeout_only=True,
                    avoidance_sequence=seq[0],
                    avoidance_enabled=False,
                    avoidance_check=dict(switch_code=3104),
                )
            return s

        self.controller.state = state
        result = self.finish(self.manager.start({})['task_id'])
        self.assertIn('within 5 s', result['error'])
        self.assertFalse(result['returned_home'])
        self.assertEqual(len(self.controller.commands), 1)

    def test_switch_off_even_between_samples_disallows_retry_and_return(self):
        original = self.controller.state
        self.controller.state = lambda: dict(original(), avoidance_faults=int(bool(self.controller.commands)))
        result = self.finish(self.manager.start({})['task_id'])
        self.assertFalse(result['returned_home'])
        self.assertIn('avoidance disabled', result['error'])
        self.assertEqual(len(self.controller.commands), 1)

    def test_guard_reason_survives_the_secondary_rejected_local_heartbeat(self):
        run = self.motion_run()
        run['heartbeat_error'] = 'invalid or expired heartbeat'
        self.controller.control_stop_reason = 'validated motion command window expired'
        with self.assertRaisesRegex(GuardStopped, 'validated motion command window expired'):
            self.manager._state(run)

    def test_release_timeout_recovered_is_still_in_the_onboard_event_log(self):
        submit = self.controller.submit
        sample = dict(stage='release', code=3104, elapsed_s=0.453)

        def recovered(owner, op, parameters):
            job = submit(owner, op, parameters)
            if len(self.controller.commands) == 1:
                self.controller.jobs[job['id']].update(release_failures=[sample], release_confirmed=True)
            return job

        self.controller.submit = recovered
        result = self.finish(self.manager.start({})['task_id'])
        self.assertTrue(result['release_confirmed'])
        self.assertIsNone(result['release_error'])
        log = Path(self.temp.name) / result['task_id'] / 'events.jsonl'
        events = [json.loads(line) for line in log.read_text(encoding='utf8').splitlines()]
        releases = [e for e in events if e['kind'] == 'motion_release']
        self.assertEqual(len(releases), 1)
        self.assertEqual(releases[0]['failures'], [sample])
        self.assertTrue(releases[0]['release_confirmed'])

    def test_missing_release_acknowledgement_keeps_autonomy_owner_and_unverified_status(self):
        original = self.controller.operator

        def operator(owner, action, sequence=None):
            if action == 'release':
                return {}
            return original(owner, action, sequence)

        self.controller.operator = operator
        self.controller.next_error = dict(message='avoidance recovery limit reached')
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['status'], 'unverified')
        self.assertTrue(result['stopped'])
        self.assertFalse(result['release_confirmed'])
        self.assertEqual(result['release_error'], 'control release not confirmed')
        self.assertEqual(self.controller.autonomy_owner, result['task_id'])

    def test_unconfirmed_release_is_reported_ahead_of_the_exploration_failure(self):
        original = self.controller.operator

        def operator(owner, action, sequence=None):
            if action == 'release':
                self.controller.fault = 'Go2 control release failed (code 3104, 0.453 s)'
                raise ValueError('Go2 still moving or handover unconfirmed')
            return original(owner, action, sequence)

        self.controller.operator = operator
        self.controller.next_error = dict(message='avoidance recovery limit reached')
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['status'], 'unverified')
        self.assertTrue(result['stopped'])
        self.assertFalse(result['release_confirmed'])
        self.assertEqual(result['task_error'], 'avoidance recovery limit reached')
        self.assertTrue(result['error'].startswith(self.controller.fault))
        self.assertEqual(result['release_error'], self.controller.fault)
        self.assertFalse(result['returned_home'])

    def test_six_second_stream_gap_waits_at_rest_and_only_accepts_fresh_frames(self):
        run = self.motion_run()
        run.update(capture=SimpleNamespace(count=0), deadline=30)
        run['manifest']['phase'] = 'returning'
        run['manifest']['lidar_recoveries'] = 3
        run['lidar_pauses'] = [-200.0, -140.0, -70.0]
        run['cancel'] = Mock()
        clock = [0.0]

        def wait(dt):
            clock[0] += dt
            return False

        def sample(run, allow_gap):
            self.assertTrue(allow_gap)
            self.assertEqual(run['manifest']['phase'], 'waiting_lidar')
            self.assertFalse(self.controller.commands)
            if clock[0] < 5.33:
                return dict(motion_ready=False, lidar_gap_only=True)
            run['capture'].count += 1
            return dict(self.controller.state(), lidar_degraded=clock[0] < 6.0)

        run['cancel'].wait.side_effect = wait
        with (
            patch('robot_sdk.go2.autonomy.time.monotonic', side_effect=lambda: clock[0]),
            patch.object(self.manager, '_sample', side_effect=sample),
        ):
            self.manager._recover_lidar(run)
            self.assertGreaterEqual(clock[0], 6.6)
            self.assertEqual(run['manifest']['phase'], 'returning')
            self.assertEqual(run['manifest']['lidar_recoveries'], 4)
            run['lidar_pauses'] = [1.0, 2.0, 3.0]
            run['lidar_retries'] = 3
            with self.assertRaisesRegex(GuardStopped, 'within 60 s'):
                self.manager._recover_lidar(run)

    def test_return_retry_rechecks_pose_and_never_retries_an_inspection(self):
        run = self.motion_run()
        old, fresh = dict(position=[1.0, 0.0]), dict(position=[0.8, 0.0])
        gap = dict(message='stale', guard_sample=dict(lidar_gap_only=True))
        with (
            patch.object(self.manager, '_recover_lidar', return_value=fresh) as recover,
            patch.object(self.manager, '_finish_return', side_effect=[JobRejected(gap), fresh]) as finish,
        ):
            self.manager._retry_step(run, finish, old)
            finish.assert_called_with(run, fresh)
            recover.assert_called_once_with(run)
            finish.side_effect = JobRejected(dict(gap, inspection_required=True))
            with self.assertRaises(JobRejected):
                self.manager._retry_step(run, finish, old)
            recover.assert_called_once_with(run)

    def test_lidar_only_gap_recovers_locally_without_replaying_the_old_command(self):
        original = self.controller.state
        remaining = [3]

        def state():
            result = original()
            if self.controller.commands and remaining[0]:
                remaining[0] -= 1
                result.update(motion_ready=False, lidar_gap_only=True, motion_blocked='lidar gap')
            return result

        self.controller.state = state
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['lidar_recoveries'], 1)
        self.assertTrue(result['returned_home'])
        self.assertEqual(len(self.controller.commands), 2)

    def test_isolated_floor_warning_during_a_blocked_route_rescan_checks_eight_real_frames(self):
        run = self.motion_run()
        run.update(heartbeat_error=None, capture=SimpleNamespace(count=0, stamp=0.0))
        run['manifest']['phase'] = 'returning'
        clear = dict(
            self.controller.state(),
            rejected_lidar_frames=3,
            roll_pitch_deg=[1.18, 2.14],
            ground_grid=dict(physical_support=dict(occupied_cells=0, unknown_cells=0)),
        )
        warning = dict(clear, motion_ready=False, floor_recheck_only=True)

        def sample(run, **kw):
            if not run['capture'].count:
                run['capture'].count += 1
                with patch.object(self.controller, 'state', return_value=warning):
                    return self.manager._state(run, **kw)
            run['capture'].count += 1
            return clear

        with patch.object(self.manager, '_sample', side_effect=sample):
            self.manager._frames(run, 3, recovering=True)
            self.assertGreaterEqual(run['capture'].count, 12)
            self.assertEqual(run['manifest']['phase'], 'returning')
            self.assertEqual(run['manifest']['floor_recoveries'], 1)
            with self.assertRaisesRegex(GuardStopped, 'flat-floor'):
                self.manager._recheck_floor(run, warning)
            self.assertFalse(self.controller.commands)

    def test_isolated_floor_rejection_requires_stationary_new_scans_before_planning(self):
        original = self.controller.state

        def state():
            return dict(
                original(),
                rejected_lidar_frames=1,
                roll_pitch_deg=[1, 0],
                ground_grid=dict(physical_support=dict(occupied_cells=0, unknown_cells=0)),
            )

        self.controller.state = state
        self.controller.next_error = dict(
            message='floor', guard_sample=dict(floor_recheck_only=True, rejected_lidar_frames=1)
        )
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result.get('floor_recoveries'), 1, result.get('error'))
        self.assertTrue(result['returned_home'])
        self.assertEqual(result['lidar_recoveries'], 0)

    def test_repeated_slope_rejection_cannot_restart_motion(self):
        original = self.controller.state
        self.controller.state = lambda: dict(original(), rejected_lidar_frames=2)
        self.controller.next_error = dict(
            message='floor', guard_sample=dict(floor_recheck_only=True, rejected_lidar_frames=1)
        )
        result = self.finish(self.manager.start({})['task_id'])
        self.assertIn('flat-floor', result['error'])
        self.assertFalse(result['returned_home'])
        self.assertEqual(len(self.controller.commands), 1)

    def test_short_odometry_gap_stops_and_waits_for_new_frames_in_the_same_context(self):
        original = self.controller.state
        remaining = [3]

        def state():
            result = original()
            if self.controller.commands and remaining[0]:
                remaining[0] -= 1
                result.update(motion_ready=False, odom_gap_only=True, motion_blocked='odometry gap')
            return result

        self.controller.state = state
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['odom_recoveries'], 1)
        self.assertEqual(result['lidar_recoveries'], 0)
        self.assertTrue(result['returned_home'])

    def test_recorded_odometry_gap_can_recover_after_the_latest_pose_is_fresh(self):
        self.controller.next_error = dict(message='odometry gap', guard_sample=dict(odom_gap_only=True))
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['odom_recoveries'], 1)
        self.assertTrue(result['returned_home'])

    def test_coordinate_reset_prevents_any_return_motion(self):
        original = self.controller.state

        def state():
            result = original()
            if self.controller.commands:
                result['odom_epoch'] = 2
            return result

        self.controller.state = state
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['status'], 'failed')
        self.assertIn('context changed', result['error'])
        self.assertFalse(result['returned_home'])
        self.assertEqual(len(self.controller.commands), 1)

    def test_recorded_lidar_only_stop_recovers_even_when_latest_state_is_already_fresh(self):
        self.controller.next_error = dict(
            message='validated ground scan is stale', guard_sample=dict(lidar_gap_only=True)
        )
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['lidar_recoveries'], 1)
        self.assertTrue(result['returned_home'])
        events = (Path(self.temp.name) / result['task_id'] / 'events.jsonl').read_text(encoding='utf8')
        self.assertIn('lidar_pause', events)

    def test_recorded_lidar_diagnostic_never_overrides_required_physical_inspection(self):
        self.controller.next_error = dict(
            message='inspect feet and cables',
            inspection_required=True,
            guard_sample=dict(lidar_gap_only=True),
        )
        result = self.finish(self.manager.start({})['task_id'])
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['lidar_recoveries'], 0)
        self.assertFalse(result['returned_home'])

    def motion_run(self):
        key = 'e' * 32
        self.controller.owner = self.controller.autonomy_owner = key
        return dict(
            id=key,
            manifest=dict(settings=settings({})),
            path=Path(self.temp.name),
            context=('a' * 32, 'world', 1),
            deadline=time.monotonic() + 30,
            cancel=threading.Event(),
        )

    def test_short_residual_velocity_is_observed_until_stopped_before_submission(self):
        run = self.motion_run()
        moving = self.controller.state()
        moving['measured_velocity_world'] = [0.04, 0, 0]
        ready = self.controller.state()
        with patch.object(self.manager, '_sample', side_effect=[moving, ready]) as samples:
            with patch.object(
                self.manager, '_frames', side_effect=lambda *args, **kwargs: self.controller.state()
            ):
                self.manager._move(run, [1, 0])
        self.assertEqual(samples.call_count, 2)
        self.assertEqual(len(self.controller.commands), 1)

    def test_persistent_velocity_or_active_motion_times_out_without_a_new_command(self):
        for active in (False, True):
            with self.subTest(active=active):
                run = self.motion_run()
                moving = self.controller.state()
                moving.update(motion_active=active, measured_velocity_world=[0 if active else 0.04, 0, 0])
                with patch.object(self.manager, '_sample', return_value=moving):
                    with patch('robot_sdk.go2.autonomy.time.monotonic', side_effect=[0, 0, 3.1]):
                        with self.assertRaisesRegex(GuardStopped, 'within 3 s'):
                            self.manager._move(run, [1, 0])
                self.assertEqual(self.controller.commands, [])

    def test_a_guard_fault_during_settle_wait_propagates_without_submission(self):
        run = self.motion_run()
        moving = self.controller.state()
        moving['measured_velocity_world'] = [0.04, 0, 0]
        with patch.object(
            self.manager, '_sample', Mock(side_effect=[moving, GuardStopped('tilt protection')])
        ):
            with self.assertRaisesRegex(GuardStopped, 'tilt'):
                self.manager._move(run, [1, 0])
        self.assertEqual(self.controller.commands, [])

    def test_battery_reserve_saves_map_and_returns_before_a_new_exploration_leg(self):
        original = self.controller.state

        def state():
            result = original()
            result['battery_fraction'] = 0.39
            return result

        self.controller.state = state
        result = self.finish(self.manager.start(dict(return_battery_fraction=0.4))['task_id'])
        self.assertEqual(result['settings']['return_battery_fraction'], 0.4)
        self.assertEqual(result['reason'], 'battery_reserve')
        self.assertEqual(result['status'], 'partial')
        self.assertTrue(result['returned_home'])
        self.assertIsNotNone(result['map_file'])
        self.assertEqual(len(self.controller.commands), 1)
        self.assertEqual(self.controller.commands[0][1]['x'], 0)

    def test_battery_reserve_does_not_change_a_task_with_return_home_disabled(self):
        original = self.controller.state

        def state():
            result = original()
            result['battery_fraction'] = 0.30
            return result

        self.controller.state = state
        result = self.finish(
            self.manager.start(dict(return_home=False, return_battery_fraction=0.9, max_actions=1))['task_id']
        )
        self.assertEqual(result['reason'], 'action_budget')
        self.assertEqual(len(self.controller.commands), 1)
        self.assertEqual(self.controller.commands[0][1]['x'], 1)

    def test_default_battery_reserve_includes_the_exact_thirty_percent_boundary(self):
        state = self.controller.state()
        state['battery_fraction'] = 0.30
        run = dict(manifest=dict(settings=settings({})), deadline=time.monotonic() + 900, distance=0)
        with patch.object(self.manager, '_frames', return_value=state):
            self.assertEqual(self.manager._explore(run), 'battery_reserve')
        self.assertEqual(self.controller.commands, [])

    def test_late_reply_can_be_retried_by_request_id_without_starting_twice(self):
        request = dict(request_id='b' * 32, return_home=False)
        first = self.manager.start(request)
        self.assertEqual(self.manager.start(request)['task_id'], first['task_id'])
        with self.assertRaisesRegex(ValueError, 'different'):
            self.manager.start(dict(request, spacing_m=0.5))
        result = self.finish(first['task_id'])
        self.assertEqual(self.manager.start(request)['status'], result['status'])
        self.assertEqual(len(self.controller.commands), 1)

    def test_adding_stream_defaults_preserves_prior_version_request_idempotency(self):
        request = dict(request_id='d' * 32, return_home=False)
        cfg = settings(request)
        for key in (
            'planning_distance_m',
            'planning_period_s',
            'handoff_distance_m',
            'continuation_turn_deg',
        ):
            cfg.pop(key)
        path = Path(self.temp.name) / request['request_id']
        path.mkdir()
        (path / 'manifest.json').write_text(
            json.dumps(dict(task_id=request['request_id'], settings=cfg, status='completed')), encoding='utf8'
        )
        restored = AutonomyManager(self.controller, self.temp.name)
        try:
            self.assertEqual(restored.start(request)['status'], 'completed')
            self.assertEqual(self.controller.commands, [])
        finally:
            restored.close()

    def test_failed_admission_releases_local_exemption_and_persists_error(self):
        self.controller.fail_mode = True
        with self.assertRaisesRegex(ValueError, 'mode check'):
            self.manager.start({})
        self.assertIsNone(self.manager.active)
        self.assertIsNone(self.controller.autonomy_owner)
        self.assertEqual(self.manager.list_tasks()[0]['status'], 'failed')

    def test_custom_home_requires_a_continuous_trail_and_intermediate_returns_have_no_yaw(self):
        with self.assertRaisesRegex(ValueError, 'return trail'):
            self.manager.start(dict(home_pose=[-6, 0, 0]))
        result = self.finish(
            self.manager.start(
                dict(home_pose=[-6, 0, -0.3], return_trail=[[-6, 0], [-4, 0], [-2, 0], [0, 0]], max_actions=1)
            )['task_id']
        )
        self.assertEqual(result['status'], 'partial')
        self.assertTrue(result['returned_home'])
        self.assertTrue(result['custom_home'])
        returning = self.controller.commands[1:]
        self.assertGreater(len(returning), 1)
        self.assertTrue(all('yaw' not in p for _, p in returning[:-1]))
        self.assertAlmostEqual(returning[-1][1]['yaw'], -0.3)

    def test_restart_marks_prior_running_task_interrupted_and_never_moves(self):
        path = Path(self.temp.name) / ('c' * 32)
        path.mkdir()
        (path / 'manifest.json').write_text(json.dumps(dict(task_id='c' * 32, status='running')))
        manager = AutonomyManager(self.controller, self.temp.name)
        self.addCleanup(manager.close)
        self.assertEqual(manager.status('c' * 32)['status'], 'interrupted')
        self.assertIsNone(manager.active)
        self.assertEqual(self.controller.commands, [])

    def test_settings_reject_invalid_paths_numbers_and_discontinuous_trails(self):
        for config in [
            dict(map_name='../unsafe'),
            dict(max_leg_m=float('nan')),
            dict(max_actions=True),
            dict(cruise_speed_m_s=1.01),
            dict(cruise_speed_m_s=0.1),
            dict(cruise_speed_m_s=True),
            dict(return_home=1),
            dict(return_battery_fraction=True),
            dict(return_battery_fraction=0.24),
            dict(return_battery_fraction=1.01),
            dict(request_id='../bad'),
            dict(home_pose=[0, 0, 0], return_trail=[[0, 0], [4, 0]]),
        ]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                settings(config)
        for name in ('autonomy.py', 'exploration.py', 'home.py'):
            source = (Path(__file__).parents[1] / 'robot_sdk' / 'go2' / name).read_text(encoding='utf8')
            ast.parse(source, feature_version=(3, 8))
            self.assertNotIn('from uav_agent', source)

    def test_per_mission_cruise_only_shortens_checked_arcs_and_preserves_lidar_limits(self):
        from robot_sdk.go2.motion import limit_delayed_scan

        self.assertNotIn('cruise_speed_m_s', settings({}))
        self.assertEqual(limit_delayed_scan({}, (1.0, 0.0, 0.8), 0.5), (0.5, 0.0, 0.4))
        self.assertEqual(limit_delayed_scan({}, (0.0, 0.0, 0.8), 0.5), (0.0, 0.0, 0.8))
        self.assertAlmostEqual(limit_delayed_scan({'lidar_degraded': True}, (1.0, 0.0, 0.0), 0.5)[0], 0.22)
        self.assertEqual(limit_delayed_scan({}, (0.12, 0.0, 0.4), 0.5), (0.12, 0.0, 0.4))
        task = self.manager.start(dict(max_actions=1, cruise_speed_m_s=0.5))
        result = self.finish(task['task_id'])
        self.assertTrue(result['returned_home'])
        self.assertTrue(self.controller.commands)
        self.assertTrue(all(p['cruise_speed_m_s'] == 0.5 for _, p in self.controller.commands))


if __name__ == '__main__':
    unittest.main()
