"""Go2-only live and historical click-to-go, using synthetic scans and no hardware."""

import asyncio
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from robot_sdk.fleet_transport import FleetError
from robot_sdk.ground_route import new_grid
from robot_sdk.ground_survey import GroundSurvey
from robot_sdk.survey_map import Capture, SavedMap, Scan, context_key
from robot_sdk.survey_registration import GroundViews, xy_support

from uav_agent.memory import MissionMemory
from uav_agent.mission import InstructionMission
from uav_agent.simulation import ROOM, Go2RoomRobot


def device():
    state = dict(
        position=[0, 0, 0.32],
        heading=0.0,
        body_height_m=0.32,
        odom_frame='world',
        odom_epoch=1,
        localization_session='a' * 32,
        localisation_ok=True,
        motion_ready=True,
        lidar_ok=True,
        avoidance_enabled=True,
        path_planning=True,
        rolling_navigation=True,
        motion_active=False,
    )
    link = Mock()

    def request(path, data, **kwargs):
        if path == '/goal/stop':
            return {'stopped': True}
        assert path == '/goal'
        state['navigation'] = dict(id=str(link.request.call_count), state='executing')
        return dict(goal=state['navigation'])

    link.request.side_effect = request
    return SimpleNamespace(
        id='GO2-01',
        provider='go2',
        linked=True,
        sdk=True,
        enabled=True,
        jogging=False,
        lock=threading.RLock(),
        link=link,
        _poll=Mock(),
        state=state,
        agent_run=None,
    )


def scan(stamp):
    points = [[x / 10, y / 10, 0] for x in range(-20, 21) for y in range(-20, 21)]
    return dict(
        status='ready',
        context=dict(session='a' * 32, frame='world', epoch=1),
        stamp_s=stamp,
        position=[0, 0, 0.32],
        origin=[0, 0, 0.32],
        heading=0.0,
        points=points,
    )


def pick(snapshot, action='preview', target=(0.8, 0)):
    return dict(
        action=action, target=list(target), activation=snapshot['activation'], token=snapshot['token']
    )


class TestViewHistory(unittest.TestCase):
    def test_recent_direction_changes_add_structure_but_do_not_cross_sessions(self):
        def batch(stamp, yaw, x=0, epoch=1):
            data = scan(stamp)
            data['context']['epoch'] = epoch
            data.update(position=[x, 0, 0.32], heading=yaw, points=[[stamp, 0, 0.3]])
            item = Scan.parse(data, context_key(data['context']))
            return set(views.proposal(item, item.points)[:, 0])

        views = GroundViews()
        self.assertEqual(batch(1, 3.1), {1})
        self.assertEqual(batch(2, -3.1), {2})
        self.assertEqual(batch(3, 1.75), {2, 3})
        self.assertEqual(batch(4, 1.75, 0.5), {2, 3, 4})
        self.assertEqual(batch(5, 1.75, 0.5, 2), {5})
        self.assertEqual(batch(20, 0.3, 0, 2), {20})
        self.assertEqual(batch(21, 1.5, 4, 2), {21})

    def test_flat_floor_and_one_wall_are_insufficient(self):
        normals = np.asarray([[0, 0, 1], [0, 1, 0]] * 100)
        self.assertEqual(xy_support(normals), 0)
        self.assertGreater(xy_support(np.vstack((normals, [[1, 0, 0]] * 50))), 0.045)


class NativeManualMirrorTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dog = dog = device()
        dog.state['native_mapping_api'] = 1
        self.key = 'b' * 32
        self.record = dict(
            mapping_id=self.key, status='capturing', frames=1, context=['a' * 32, 'world', 1], stamp_s=1
        )
        capture = Capture(dog.id, ground=new_grid(dog.state))
        capture.ingest(Scan.parse(scan(1), ('a' * 32, 'world', 1)))
        self.saved = capture.finish()

        def request(path, data=None, **kwargs):
            if path == '/mapping':
                dog.state['native_mapping'] = self.record
                return dict(mapping=self.record)
            if path.endswith('/snapshot'):
                return dict(
                    manifest=self.record,
                    map=json.loads(self.saved.encode()),
                    grid=json.loads(self.saved.encode())['ground'],
                )
            if path.endswith('/map'):
                return json.loads(self.saved.encode())
            if path.endswith('/finish'):
                self.record = dict(self.record, status='saved')
                return dict(mapping=self.record)
            if path.endswith('/discard'):
                self.record = dict(self.record, status='discarded')
                return dict(mapping=self.record)
            raise AssertionError(path)

        dog.link.request.side_effect = request
        self.survey = GroundSurvey(dog, registrar_factory=Mock(), map_directory=Path(directory.name))
        self.addCleanup(self.survey.close)

    def test_reconnect_restores_accumulated_map_but_requires_a_new_scan_for_clicks(self):
        self.dog.state['native_mapping'] = self.record
        self.survey.sync_native()
        self.assertEqual(self.survey.native_mapping_id, self.key)
        self.assertEqual(len(self.survey.capture.points), len(self.saved.points))
        self.assertNotIn('token', self.survey.snapshot())
        self.survey.observe(self.dog.id, scan(2))
        self.assertIn('token', self.survey.snapshot())
        self.dog.link.request.assert_called_once_with('/mapping/' + self.key + '/snapshot', timeout=3)

    def test_finish_downloads_authoritative_map_even_if_the_desktop_has_no_frames(self):
        self.survey.start(self.dog.id)
        self.assertEqual(self.survey.capture.count, 0)
        self.survey.finish('Onboard')
        self.assertIsNone(self.survey.capture)
        result = SavedMap.decode(Path(self.survey.saved_path).read_bytes())
        np.testing.assert_array_equal(result.points, self.saved.points)
        self.assertEqual(result.free, self.saved.free)

    def test_close_does_not_finish_or_discard_native_capture(self):
        self.survey.start(self.dog.id)
        self.dog.link.request.reset_mock()
        self.survey.close()
        self.dog.link.request.assert_not_called()

    def test_a_new_desktop_can_save_a_partial_checkpoint_after_worker_restart(self):
        self.record.update(status='interrupted', map_file='map_live.uavmap')
        self.dog.state['native_mapping'] = self.record
        self.survey.sync_native()
        self.assertEqual(self.survey.native_mapping_id, self.key)
        self.assertNotIn('token', self.survey.snapshot())
        self.survey.finish('Recovered')
        self.survey.sync_native()
        self.assertIsNone(self.survey.capture)
        self.assertTrue(Path(self.survey.saved_path).is_file())

    def test_context_reset_blocks_clicks_without_relabeling_the_saved_map(self):
        self.dog.state.update(native_mapping=self.record, odom_epoch=2)
        self.survey.sync_native()
        self.assertEqual(self.survey.capture.context, ('a' * 32, 'world', 1))
        self.assertNotIn('token', self.survey.snapshot())
        self.survey.finish('BeforeReset')
        self.assertTrue(Path(self.survey.saved_path).is_file())


class GroundSurveyTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dog = device()
        self.registrar = Mock()
        self.survey = GroundSurvey(
            self.dog, registrar_factory=Mock(return_value=self.registrar), map_directory=Path(directory.name)
        )
        self.addCleanup(self.survey.close)
        self.survey.start(self.dog.id)
        self.survey.observe(self.dog.id, scan(1))
        grid = self.survey.capture.ground
        grid.free.update((x, y) for x in range(-20, 100) for y in range(-25, 26))
        self.live = self.survey.snapshot()

    def test_preview_rechecks_on_send_and_cancel_stops_only_the_current_job(self):
        route = self.survey.command(pick(self.live))['route']
        self.assertEqual(route[-1], (0.8, 0))
        self.dog.link.request.assert_not_called()
        self.survey.observe(self.dog.id, scan(2))
        self.assertIn('grid', self.survey.snapshot(self.live['revision']))
        self.survey.capture.ground.occupied.add((8, 0))
        with self.assertRaises(ValueError):
            self.survey.command(pick(self.live, 'navigate'))
        self.dog.link.request.assert_not_called()
        self.survey.command(pick(self.live, 'navigate', (0, 1)))
        with self.assertRaises(ValueError):
            self.survey.finish()
        self.survey.command(pick(self.live, 'cancel'))
        self.dog.link.request.assert_called_with('/goal/stop', {'expected_goal_id': '1'}, timeout=1.2)
        self.survey._watch_goal(self.dog)
        self.assertEqual(self.survey.snapshot()['goal']['state'], 'cancelled')
        self.assertEqual(self.dog.link.request.call_count, 2)

    def test_context_discontinuity_revokes_click_and_stops_motion(self):
        self.survey.command(pick(self.live, 'navigate'))
        self.dog.state['odom_epoch'] += 1
        self.survey._watch_goal(self.dog)
        self.assertEqual(self.dog.link.request.call_args.args[0], '/goal/stop')
        self.assertNotIn('token', self.survey.snapshot())
        with self.assertRaises(ValueError):
            self.survey.command(pick(self.live, 'navigate'))

    def test_stop_transport_failure_does_not_admit_the_next_leg(self):
        self.survey.command(pick(self.live, 'navigate', (7, 0)))
        self.dog.link.request.side_effect = FleetError('lost response')
        with self.assertRaises(FleetError):
            self.survey.cancel(self.dog.id)
        self.dog.state['navigation']['state'] = 'arrived'
        self.dog.link.request.side_effect = lambda *a, **kw: dict(stopped=False)
        self.survey._watch_goal(self.dog)
        self.assertEqual(self.survey.goal['state'], 'cancelled')
        self.assertEqual(self.dog.link.request.call_args.args[0], '/goal/stop')

    def test_expired_page_cannot_rearm_a_multileg_navigation(self):
        watch = self.survey.command(pick(self.live, 'navigate', (7, 0)))['watch']
        self.survey.last_seen -= 4
        self.survey.snapshot(watch=watch)
        self.dog.state['navigation']['state'] = 'arrived'
        self.survey._watch_goal(self.dog)
        self.assertEqual(self.survey.goal['state'], 'failed')
        self.assertEqual(self.dog.link.request.call_args.args[0], '/goal/stop')

    def test_invalid_grid_rejected_and_legacy_map_still_imports(self):
        data = json.loads(self.survey.capture.finish().encode())
        data['ground']['free'].append([1.1, 3])
        with self.assertRaises(ValueError):
            SavedMap.decode(json.dumps(data).encode())
        del data['ground']
        self.survey.discard()
        self.survey.load(json.dumps(data).encode())
        self.assertTrue(self.survey.snapshot()['grid']['free'])
        self.assertNotIn('token', self.survey.snapshot())

    def test_read_only_preview_and_direct_navigation_are_separate(self):
        self.dog.enabled = False
        self.assertTrue(self.survey.command(pick(self.live))['route'])
        with self.assertRaises(ValueError):
            self.survey.command(pick(self.live, 'navigate'))
        self.dog.link.request.assert_not_called()

    def test_history_is_only_used_for_proposal_and_verification_gets_new_frames(self):
        self.survey.finish('Angles')
        self.survey.load(Path(self.survey.saved_path).read_bytes())
        self.registrar.locate.return_value = None, 'wait'
        for stamp in range(2, 5):
            self.survey.observe(self.dog.id, scan(stamp))
        item = self.survey.alignments[self.dog.id]
        item.future.result(timeout=2)
        self.registrar.locate.return_value = np.eye(4), ''
        for stamp in range(5, 8):
            self.survey.observe(self.dog.id, dict(scan(stamp), heading=1, points=[[0, 0, 0.8]] * 40))
            item.retry_at = 0
        item.future.result(timeout=2)
        self.assertGreater(len(self.registrar.locate.call_args.args[0]), 100)
        self.registrar.verify.return_value = False
        for stamp in range(8, 11):
            self.survey.observe(self.dog.id, dict(scan(stamp), heading=1, points=[[0, 0, 0.9]] * 40))
        self.assertEqual(self.registrar.verify.call_args.args[0].tolist(), [[0, 0, 0.9]] * 120)
        self.assertIsNone(item.transform)

    def test_saved_map_relocalization_and_long_route_in_rotated_frame(self):
        self.survey.finish('Hall')
        raw = Path(self.survey.saved_path).read_bytes()
        saved = SavedMap.decode(raw)
        self.assertIn((90, 0), saved.ground.free)
        self.survey.load(raw)
        with self.assertRaises(ValueError):
            self.survey.command(pick(self.live, 'navigate'))
        pose = np.eye(4)
        pose[:2, :2] = [[0, -1], [1, 0]]
        pose[0, 3] = 0.5
        self.registrar.locate.return_value = pose, ''
        self.registrar.verify.return_value = True
        for stamp in range(2, 5):
            self.survey.observe(self.dog.id, scan(stamp))
        self.survey.alignments[self.dog.id].future.result(timeout=2)
        self.assertNotIn('token', self.survey.snapshot())
        for stamp in range(5, 8):
            self.survey.observe(self.dog.id, scan(stamp))
        view = self.survey.snapshot()
        self.assertAlmostEqual(view['heading'], math.pi / 2)
        self.assertEqual(view['position'], [0.5, 0])
        self.survey.command(pick(view, 'navigate', (8, 0)))
        for distance in (3, 6, 7.5):
            leg = self.dog.link.request.call_args.args[1]
            self.assertEqual(leg['x'], 0)
            self.assertAlmostEqual(leg['y'], -distance)
            self.assertTrue(leg['rolling'])
            self.assertEqual(leg['map_context']['epoch'], 1)
            self.dog.state['navigation']['state'] = 'arrived'
            self.dog.state['position'][1] = -distance
            self.survey._watch_goal(self.dog)
        self.assertEqual(self.survey.snapshot()['goal']['state'], 'arrived')

    def test_unobserved_or_unreachable_goals_and_changed_observations(self):
        grid = self.survey.capture.ground
        with self.assertRaises(ValueError):
            self.survey.command(pick(self.live, target=(20, 0)))
        grid.occupied = {(14, y) for y in range(-4, 5)}
        self.assertGreater(len(self.survey.command(pick(self.live, target=(3, 0)))['route']), 2)
        grid.occupied = {(14, y) for y in range(-25, 26)}
        grid._cache = None
        with self.assertRaises(ValueError):
            self.survey.command(pick(self.live, 'navigate', (3, 0)))
        self.dog.link.request.assert_not_called()


class InteractiveMissionTest(unittest.IsolatedAsyncioTestCase):
    async def test_interrupt_running_exploration_and_save_partial(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        memory = MissionMemory(Path(directory.name))
        self.addCleanup(memory.close)
        mission = InstructionMission.parse(dict(instruction='全局建图，保存为 Interrupted'))
        room = Go2RoomRobot(mission, scene=ROOM, step_s=0.2)
        dog = device()
        agent = room.agent(memory, dog.id)
        dog.agent_run = 'test'
        survey = agent.survey = GroundSurvey(dog)
        self.addCleanup(survey.close)
        task = asyncio.create_task(agent.run())
        try:
            for _ in range(100):
                dog.state.update(await room.state())
                if dog.state['motion_active']:
                    break
                await asyncio.sleep(0.05)
            self.assertTrue(dog.state['motion_active'])
            survey.command(pick(survey.snapshot(), 'pause'))
            await asyncio.sleep(0.5)
            self.assertFalse((await room.state())['motion_active'])
            self.assertFalse(task.done())
            self.assertEqual(survey.control.request[0], 'paused')
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.assertFalse(survey.result['complete'])
        self.assertEqual(Path(survey.saved_path).name, 'Interrupted.uavmap')
        self.assertEqual(survey.export(survey.activation), Path(survey.saved_path).read_bytes())

    async def test_auto_pause_detour_resume_and_auto_save(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        memory = MissionMemory(Path(directory.name))
        self.addCleanup(memory.close)
        mission = InstructionMission.parse(
            dict(
                instruction='全局建图',
                bounds=dict(min_m=ROOM.lower, max_m=ROOM.upper),
                exploration=dict(max_actions=60),
            )
        )
        room = Go2RoomRobot(mission, scene=ROOM, step_s=0.001)
        dog = device()
        agent = room.agent(memory, dog.id)
        dog.agent_run = 'test'
        agent.survey = survey = GroundSurvey(dog)
        self.addCleanup(survey.close)
        task = asyncio.create_task(agent.run())

        async def wait_for(predicate):
            for _ in range(200):
                if task.done():
                    self.fail(str(task.result()))
                dog.state.update(await room.state())
                if predicate():
                    return
                await asyncio.sleep(0.05)
            self.fail('mission did not transition')

        try:
            await wait_for(lambda: survey.control and survey.capture.ground.generation >= 2)
            survey.command(pick(survey.snapshot(), 'pause'))
            await asyncio.sleep(0.5)
            count = survey.capture.count
            start = tuple(room.position[:2])
            grid = survey.capture.ground
            target = min(
                (
                    grid.center(k)
                    for k in grid.allowed()
                    if math.dist(grid.center(k), start) > 0.3 and grid.segment_clear(start, grid.center(k))
                ),
                key=lambda p: math.dist(start, p),
            )
            view = survey.snapshot()
            survey.command(pick(view, 'preview', target))
            survey.command(pick(view, 'navigate', target))
            await wait_for(lambda: not survey.moving)
            self.assertEqual(survey.goal['state'], 'arrived', survey.goal)
            self.assertLess(math.dist(room.position[:2], target), 0.065)
            self.assertEqual(survey.control.request[0], 'paused')
            # Capture runs independently. A short simulated leg may finish
            # before the next sampling period without stopping collection.
            await wait_for(lambda: survey.capture.count > count)
            self.assertGreater(survey.capture.count, count)
            survey.command(pick(survey.snapshot(), 'resume'))
            result = await asyncio.wait_for(task, 60)
            self.assertEqual(result['status'], 'completed', result)
            self.assertTrue(survey.result['complete'])
            self.assertEqual(room.metrics()['clearance_violations'], 0)
            self.assertIsNotNone(SavedMap.decode(Path(survey.saved_path).read_bytes()).ground)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
