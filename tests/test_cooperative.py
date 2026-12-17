import asyncio
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from uav_agent.cooperative import CooperativeHarness, FleetTask
from uav_agent.fleet_frames import FleetFrames, FleetRegion, localization_context
from uav_agent.fleet_simulation import SharedWorld, build_fleet, initialize_frames, run_scenario
from uav_agent.memory import MissionMemory
from uav_agent.mission import MissionFrame
from uav_agent.robot import SkillError


def state(position=(0, 0, 0), *, epoch=1, stamp=1):
    return dict(
        position=position,
        heading=0,
        odom_stamp_s=stamp,
        localization_session='session',
        odom_frame='world',
        odom_epoch=epoch,
        localisation_ok=True,
        grounded=True,
        armed=False,
    )


class FleetFramesTest(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.frames = FleetFrames(clock=lambda: self.now)
        for key in ('a', 'b'):
            self.frames.update(key, state())

    def register(self, key, pose, **kwargs):
        self.frames.register(key, pose, context=('session', 'world', 1), **kwargs)

    def test_identical_local_frame_names_are_not_registration(self):
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            self.frames.to_shared('b', (0, 0, 0))
        self.register('a', (0, 0, 0, 90))
        self.register('b', (2, 0, 0, 0))
        relative = self.frames.relative('a', 'b')
        self.assertAlmostEqual(relative['offset_body_m'][0], 0)
        self.assertAlmostEqual(relative['offset_body_m'][1], -2)
        self.assertEqual(self.frames.to_local('b', (2, 1, 0)), (0, 1, 0))

    def test_frozen_timestamp_does_not_refresh_freshness_and_reset_invalidates(self):
        self.register('a', (0, 0, 0, 0))
        self.now = 3
        self.frames.update('a', state(stamp=1))
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.frames.require('a')
        self.frames.update('a', state(epoch=2, stamp=0.1))
        with self.assertRaisesRegex(ValueError, 'registration required'):
            self.frames.require('a')
        with self.assertRaisesRegex(ValueError, 'context'):
            self.register('a', (0, 0, 0, 0))
        self.frames.register('a', (0, 0, 0, 0), context=('session', 'world', 2))
        self.frames.require('a')

    def test_relative_measurement_recovers_peer_transform_with_uncertainty(self):
        self.register('a', (1, 0, 0, 90), uncertainty_m=0.05)
        self.frames.register_relative(
            'a',
            'b',
            (2, 0, 0),
            0,
            observer_context=('session', 'world', 1),
            target_context=('session', 'world', 1),
            uncertainty_m=0.03,
        )
        point = self.frames.to_shared('b', (0, 0, 0))
        self.assertAlmostEqual(point[0], 1)
        self.assertAlmostEqual(point[1], 2)
        self.assertAlmostEqual(self.frames.require('b').uncertainty_m, 0.08)

    def test_rectangular_region_is_not_enlarged_by_rotated_bounds(self):
        region = FleetRegion.parse('room', {'min_m': [-1, -2, 0], 'max_m': [3, 2, 1.4]})
        self.register('a', (0, 0, 0, 45))
        with self.assertRaisesRegex(ValueError, 'aligned axes'):
            region.mission_bounds(self.frames, 'a', MissionFrame((0, 0, 0), 0, 1))
        self.register('a', (0, 0, 0, 90))
        bounds = region.mission_bounds(self.frames, 'a', MissionFrame((0, 0, 0), 0, 1))
        self.assertAlmostEqual(bounds['min_m'][1], -3)
        self.assertAlmostEqual(bounds['max_m'][1], 1)

    def test_shared_world_rejects_crossing_even_when_endpoint_is_clear(self):
        world = SharedWorld()
        world.origins = {'a': (0, 0, 0), 'b': (0, 0, 0)}
        world.robots = {'b': type('Peer', (), {'position': (0, 0, 1)})()}
        with self.assertRaisesRegex(SkillError, 'peer separation'):
            world.guard('a', (-2, 0, 1), (2, 0, 1))


class Worker:
    def __init__(self, position):
        self.current = state(position)
        self.started = False
        self.cleaned = False
        self.wait = False
        self.prepare_error = False

    async def state(self):
        return {**self.current, 'odom_stamp_s': time.monotonic()}

    async def prepare(self, task, revision):
        if self.prepare_error:
            raise ValueError('preflight rejected')
        return task

    async def execute(self, task, emit):
        self.started = True
        self.current.update(grounded=False, armed=True)
        try:
            if self.wait:
                await asyncio.sleep(60)
            return {'status': 'completed', 'cleanup': 'grounded'}
        finally:
            self.cleaned = True
            self.current.update(grounded=True, armed=False)

    async def discard(self, prepared):
        pass


class CooperativeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.memory = MissionMemory(Path(self.temp.name))
        self.addCleanup(self.memory.close)
        self.frames = FleetFrames()
        self.workers = {'a': Worker((0, 0, 0)), 'b': Worker((3, 0, 0))}
        for key, worker in self.workers.items():
            current = await worker.state()
            self.frames.update(key, current)
            self.frames.register(key, (0, 0, 0, 0), context=localization_context(current))
        self.regions = {
            'west': FleetRegion.parse('west', {'min_m': [-1, -1, 0], 'max_m': [1, 1, 1.5]}),
            'east': FleetRegion.parse('east', {'min_m': [2, -1, 0], 'max_m': [4, 1, 1.5]}),
        }
        self.harness = CooperativeHarness(self.workers, self.frames, self.regions, self.memory)

    async def test_parallel_execution_and_replayed_plan_rejected(self):
        plan = await self.harness.plan('map')
        result = await self.harness.execute(plan)
        self.assertEqual(result['status'], 'completed')
        self.assertTrue(all(worker.started and worker.cleaned for worker in self.workers.values()))
        with self.assertRaisesRegex(ValueError, 'stale'):
            await self.harness.execute(plan)

    async def test_all_preflights_finish_before_any_takeoff(self):
        self.workers['b'].prepare_error = True
        result = await self.harness.execute(await self.harness.plan('map'))
        self.assertEqual(result['status'], 'blocked')
        self.assertFalse(any(worker.started for worker in self.workers.values()))

    async def test_cloud_cannot_invent_coordinates_devices_or_detected_targets(self):
        for assignments in (
            {'a': {'goal': [1, 2, 3]}, 'b': 'b:map:east'},
            {'a': 'a:map:west', 'unknown': 'b:map:east'},
            {'a': 'a:map:east', 'b': 'b:map:east'},
        ):
            self.harness.model = type(
                'Cloud', (), {'complete': AsyncMock(return_value={'revision': 0, 'assignments': assignments})}
            )()
            with self.assertRaises(ValueError):
                await self.harness.plan('map')
        self.assertFalse(any(worker.started for worker in self.workers.values()))

    async def test_late_cloud_response_after_localization_reset_is_rejected(self):
        async def complete(*_args, **_kwargs):
            self.workers['b'].current['odom_epoch'] = 2
            return {'revision': 0, 'assignments': {'a': 'a:map:west', 'b': 'b:map:east'}}

        self.harness.model = type('Cloud', (), {'complete': staticmethod(complete)})()
        with self.assertRaisesRegex(ValueError, 'registration required'):
            await self.harness.plan('map')

    async def test_cloud_timeout_does_not_start_any_worker(self):
        async def complete(*_args, **_kwargs):
            await asyncio.sleep(60)

        self.harness.model = type('Cloud', (), {'complete': staticmethod(complete)})()
        self.harness.cloud_timeout_s = 0.01
        with self.assertRaisesRegex(ValueError, 'no new assignment'):
            await self.harness.plan('map')
        self.assertFalse(any(worker.started for worker in self.workers.values()))

    async def test_failed_owner_acquisition_recovers_every_prepared_worker_without_flight(self):
        self.workers['a'].acquire = AsyncMock()
        self.workers['b'].acquire = AsyncMock(side_effect=ValueError('owner busy'))
        for worker in self.workers.values():
            worker.discard = AsyncMock()
        result = await self.harness.execute(await self.harness.plan('map'))
        self.assertEqual(result['status'], 'blocked')
        self.assertFalse(any(worker.started for worker in self.workers.values()))
        for worker in self.workers.values():
            worker.discard.assert_awaited_once()

    async def test_localization_loss_stops_peers_and_waits_for_cleanup(self):
        for worker in self.workers.values():
            worker.wait = True
        task = asyncio.create_task(self.harness.execute(await self.harness.plan('map')))
        while not self.workers['a'].started:
            await asyncio.sleep(0.005)
        self.workers['b'].current['localisation_ok'] = False
        result = await asyncio.wait_for(task, 2)
        self.assertEqual(result['status'], 'blocked')
        self.assertTrue(all(result['grounded'].values()))
        self.assertTrue(all(worker.cleaned for worker in self.workers.values()))

    async def test_external_cancel_cleans_all_workers(self):
        for worker in self.workers.values():
            worker.wait = True
        task = asyncio.create_task(self.harness.execute(await self.harness.plan('map')))
        while not self.workers['a'].started:
            await asyncio.sleep(0.005)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.harness.busy)
        self.assertTrue(all(worker.cleaned for worker in self.workers.values()))

    async def test_overlapping_regions_and_identical_rendezvous_positions_rejected(self):
        self.regions['east'] = FleetRegion.parse('east', {'min_m': [0.5, -1, 0], 'max_m': [4, 1, 1.5]})
        plan = {'a': FleetTask('x', 'a', 'map_area', 'west'), 'b': FleetTask('y', 'b', 'map_area', 'east')}
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.harness.validate(plan)
        for key in plan:
            plan[key] = FleetTask(key, key, 'navigate', destination=(1, 1, 1))
        with self.assertRaisesRegex(ValueError, 'separation'):
            self.harness.validate(plan)


class SharedRoomIntegrationTest(unittest.IsolatedAsyncioTestCase):
    async def test_grounded_hold_checks_position_but_does_not_need_an_aligned_heading(self):
        with tempfile.TemporaryDirectory() as temp:
            memory = MissionMemory(Path(temp))
            try:
                harness, world = build_fleet(Path(temp), memory)
                robot = world.robots['OWL-01']
                robot.heading = math.radians(3)
                await initialize_frames(harness, world)
                worker = harness.workers['OWL-01']
                hold = FleetTask('wait', 'OWL-01', 'hold')
                prepared = await worker.prepare(hold, 1)
                try:
                    self.assertEqual([step.skill for step in prepared.steps], ['status'])
                    self.assertFalse(prepared.skills.motion_attempted)
                finally:
                    await worker.discard(prepared)
                with self.assertRaisesRegex(ValueError, 'aligned axes'):
                    await worker.prepare(FleetTask('map', 'OWL-01', 'map_area', region='west'), 2)
                robot.position = (7, 0, 0)
                with self.assertRaisesRegex(ValueError, 'excludes launch position'):
                    await worker.prepare(hold, 3)
            finally:
                memory.close()

    async def test_same_and_different_velocity_commands_move_distinct_robots(self):
        with tempfile.TemporaryDirectory() as temp:
            memory = MissionMemory(Path(temp))
            try:
                harness, world = build_fleet(Path(temp), memory)
                robots = list(world.robots.values())
                await asyncio.gather(*(robot.command('takeoff', height_m=0.95) for robot in robots))
                await asyncio.gather(*(robot.velocity(0.1, 0, 0, 0, 0.5) for robot in robots))
                for robot in robots:
                    self.assertAlmostEqual(robot.position[0], 0.05)
                await asyncio.gather(
                    robots[0].velocity(0.1, 0, 0, 0, 0.5), robots[1].velocity(-0.1, 0, 0, 0, 0.5)
                )
                self.assertAlmostEqual(robots[0].position[0], 0.1)
                self.assertAlmostEqual(robots[1].position[0], 0)
                self.assertGreaterEqual(world.minimum_distance_m, 0.8)
            finally:
                for robot in world.robots.values():
                    await robot.command('land')
                memory.close()

    async def test_next_assignment_uses_current_heading_for_bounds_and_navigation(self):
        with tempfile.TemporaryDirectory() as temp:
            memory = MissionMemory(Path(temp))
            try:
                harness, world = build_fleet(Path(temp), memory)
                world.robots['OWL-01'].heading = math.pi / 2
                await initialize_frames(harness, world)
                worker = harness.workers['OWL-01']
                self.assertTrue(await worker.can_navigate((2.2, 0, 0.95)))
                prepared = await worker.prepare(
                    FleetTask('meet', 'OWL-01', 'navigate', destination=(2.2, 0, 0.95)), 1
                )
                result = await worker.execute(prepared, lambda *_: None)
                await worker.discard(prepared)
                self.assertEqual(result['status'], 'completed', result['error'])
                self.assertLess(math.dist(world.robots['OWL-01'].position, (0, 0, 0)), 0.01)
            finally:
                memory.close()

    async def test_mapping_detection_peer_cancellation_rendezvous_and_return(self):
        from robot_sdk.survey_map import SavedMap

        with tempfile.TemporaryDirectory() as temp:
            result = await run_scenario(Path(temp), scenario='all')
            self.assertEqual(result['status'], 'completed', json.dumps(result, ensure_ascii=False))
            self.assertEqual(len(result['phases']), 3)
            self.assertTrue(all(result['grounded'].values()))
            self.assertGreaterEqual(result['minimum_peer_distance_m'], 0.8)
            self.assertTrue(result['phases'][1]['detections'])
            merged = SavedMap.decode(Path(result['shared_map']['path']).read_bytes())
            self.assertEqual(merged.frame, 'fleet')
            self.assertGreater(len(merged.free), 100)
            for report in result['phases'][0]['reports'].values():
                self.assertGreater(report['exploration_actions'], 0)
                self.assertIsNotNone(report['saved_map']['path'])


if __name__ == '__main__':
    unittest.main()
