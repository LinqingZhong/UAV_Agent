import asyncio
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from uav_agent.cloud import FleetCoordinator, run_fleet
from uav_agent.edge import EdgeAgent
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, PlanInbox, SearchMission
from uav_agent.robot import RobotProfile, RobotSkills, SdkRobot, SkillError
from uav_agent.simulation import FixtureModel, RoomRobot, sample_mission


class CameraPairingTests(unittest.TestCase):
    def test_aligned_depth_requires_the_same_camera_stamp(self):
        from robot_sdk.owl.camera import Camera, CameraError

        camera = Camera('gimbal', aligned_range=True)
        camera._cv = SimpleNamespace(imgmsg_to_cv2=lambda message, **_: message.pixels)

        def message(stamp, encoding, pixels):
            return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(to_nsec=lambda: stamp),
                                                         frame_id='camera_link'),
                                   encoding=encoding, pixels=pixels)

        camera._cb_rgb(message(10, 'rgb8', np.zeros((72, 128, 3), dtype=np.uint8)))
        depth = np.full((72, 128), 1.5, dtype=np.float32)
        camera._cb_aligned_depth(message(11, '32FC1', depth))
        with self.assertRaisesRegex(CameraError, 'matched'):
            camera.grab(include_range=True)
        camera._cb_aligned_depth(message(10, '32FC1', depth))
        _, _, metadata = camera.grab(include_range=True)
        self.assertEqual(metadata['image_stamp_ns'], 10)
        self.assertTrue(np.all(np.asarray(metadata['aligned_depth_mm']) == 1500))


class RecordedRoom(RoomRobot):
    def __init__(self, mission, **kwargs):
        super().__init__(mission, **kwargs)
        self.submissions = []
        self.cancelled = []

    async def goal(self, position, yaw):
        self.submissions.append(position)
        return await super().goal(position, yaw)

    async def hold(self):
        if self.active and not self.active.done():
            self.cancelled.append(self.navigation['id'])
        await super().hold()


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.memory = MissionMemory(Path(self.temp.name))
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.memory.close)
        self.mission = sample_mission()

    def agent(self, name='robot', *, room=None, plan=None, model=None, flight=True):
        robot = room or RecordedRoom(self.mission)
        capabilities = {'waypoint', 'camera', 'map3d'} | ({'flight'} if flight else set())
        profile = RobotProfile(name, frozenset(capabilities), frozenset({'room_sim'}))
        plan = plan or Assignment(1, 'search', tuple(p.id for p in self.mission.waypoints))
        return EdgeAgent(RobotSkills(robot, profile, self.mission), model or FixtureModel(),
                         PlanInbox(plan), self.memory), robot

    async def test_room_search_avoids_obstacle_and_saves_evidence(self):
        agent, room = self.agent()
        result = await asyncio.wait_for(agent.run(), 12)
        self.assertEqual(result['status'], 'found')
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(len(result['evidence']), 2)
        self.assertNotEqual(result['evidence'][0]['image'], result['evidence'][1]['image'])
        for evidence in result['evidence']:
            self.assertTrue((self.memory.directory/'observations'/(evidence['image']+'.jpg')).is_file())
        self.assertTrue(all(room.clear(*pose) for pose in room.history))
        self.assertTrue(any(abs(p[1]) >= 0.58 for p in room.history))
        self.assertGreater(result['through_seq'], len(result['recent']))

    async def test_revision_interrupts_an_active_waypoint_and_uses_new_plan(self):
        room = RecordedRoom(self.mission, step_s=0.05)
        agent, _ = self.agent(room=room, plan=Assignment(1, 'search', ('side_aisle',)))
        task = asyncio.create_task(agent.run())
        while not room.submissions:
            await asyncio.sleep(0.01)
        self.assertFalse(agent.inbox.publish(Assignment(1, 'cancel', ())))
        self.assertTrue(agent.inbox.publish(Assignment(2, 'search', ('far_table',))))
        result = await asyncio.wait_for(task, 12)
        self.assertEqual(result['status'], 'found')
        self.assertEqual(result['revision'], 2)
        self.assertEqual(len(room.cancelled), 1)
        self.assertEqual(room.submissions[-1], self.mission.waypoint('far_table').offset)

    async def test_late_edge_selection_never_submits_a_stale_waypoint(self):
        started = asyncio.Event()

        class DelayedSelection(FixtureModel):
            async def select(self, target, choices, context):
                if choices[0]['id'] == 'entrance':
                    started.set()
                    await asyncio.sleep(30)
                return choices[0]['id']

        agent, room = self.agent(model=DelayedSelection(), plan=Assignment(1, 'search', ('entrance',)))
        task = asyncio.create_task(agent.run())
        await asyncio.wait_for(started.wait(), 4)
        agent.inbox.publish(Assignment(2, 'search', ('far_table',)))
        self.assertEqual((await asyncio.wait_for(task, 12))['status'], 'found')
        self.assertEqual(room.submissions, [self.mission.waypoint('far_table').offset])

    async def test_preflight_has_no_motion_side_effects(self):
        agent, robot = self.agent()
        await agent.skills.initialize()
        with self.assertRaises(SkillError):
            await agent.skills.preview(self.mission.waypoint('far_table'))
        self.assertFalse(robot.armed)
        self.assertEqual(robot.submissions, [])

    async def test_slow_sim_clock_does_not_charge_wall_wait_to_mission(self):
        agent, _ = self.agent()
        agent._clock = lambda: 10.0
        agent.deadline = 10.01
        result = await agent._current(asyncio.sleep(0.06, result='ready'), agent.inbox.current)
        self.assertEqual(result, 'ready')

    async def test_sim_deadline_interrupts_pending_work_and_cancels_it(self):
        agent, _ = self.agent()
        now = 10.0
        agent._clock = lambda: now
        agent.deadline = now + 100.0
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def pending():
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        work = asyncio.create_task(agent._current(pending(), agent.inbox.current))
        await asyncio.wait_for(started.wait(), 1.0)
        now = agent.deadline
        with self.assertRaisesRegex(TimeoutError, 'mission deadline expired'):
            await asyncio.wait_for(work, 2.0)
        self.assertTrue(cancelled.is_set())

    async def test_episode_setup_counts_against_the_sim_deadline(self):
        agent, robot = self.agent()
        result = await agent.run(clock=lambda: 100.0 + agent.mission.timeout_s, started_at=100.0)
        self.assertEqual(result['error'], 'mission deadline expired')
        self.assertFalse(robot.armed)
        self.assertEqual(robot.submissions, [])

    async def test_ground_robot_uses_same_search_without_flight(self):
        self.mission = replace(self.mission, waypoints=tuple(
            replace(point, offset=(*point.offset[:2], 0.0)) for point in self.mission.waypoints))
        agent, robot = self.agent(flight=False)
        result = await asyncio.wait_for(agent.run(), 12)
        self.assertEqual(result['status'], 'found')
        self.assertEqual(result['cleanup'], 'holding')
        self.assertFalse(robot.jobs)

    async def test_duplicate_camera_frames_cannot_confirm_a_target(self):
        class FrozenCamera(RecordedRoom):
            cached = None

            async def camera(self):
                if self.cached is None:
                    self.cached = await super().camera()
                return self.cached

        room = FrozenCamera(self.mission)
        agent, _ = self.agent(room=room, plan=Assignment(1, 'search', ('far_table',)))
        result = await asyncio.wait_for(agent.run(), 12)
        self.assertEqual(result['status'], 'inconclusive')
        self.assertEqual(result['failed'], {'far_table': 2})
        self.assertEqual(result['evidence'], [])
        self.assertEqual(result['cleanup'], 'grounded')

    async def test_cloud_rejects_overlap_and_outdated_responses(self):
        first, _ = self.agent('first', plan=Assignment(1, 'hold', ()))
        second, _ = self.agent('second', plan=Assignment(1, 'hold', ()))
        coordinator = FleetCoordinator({'first': first, 'second': second}, None, self.memory)
        requested = coordinator._snapshot()
        repeated = {'assignments': {key: {'mode': 'search', 'viewpoints': ['far_table']}
                                    for key in ('first', 'second')}}
        with self.assertRaisesRegex(ValueError, 'multiple robots'):
            coordinator._apply(repeated, requested, coordinator._snapshot())
        self.assertEqual(first.inbox.current.revision, 1)
        first.inbox.publish(Assignment(2, 'cancel', ()))
        with self.assertRaisesRegex(ValueError, 'superseded'):
            coordinator._apply(repeated, requested, coordinator._snapshot())

    async def test_cloud_assigns_two_peers_and_stops_after_found(self):
        class CloudFixture:
            async def complete(self, system, data, tokens=500):
                remaining = data['eligible_viewpoints']
                plans = {}
                if 'first' in remaining and 'far_table' in remaining['first']:
                    plans['first'] = {'mode': 'search', 'viewpoints': ['far_table']}
                if 'second' in remaining and 'entrance' in remaining['second']:
                    plans['second'] = {'mode': 'search', 'viewpoints': ['entrance']}
                return {'assignments': plans}

        first, _ = self.agent('first', plan=Assignment(0, 'hold', ()))
        second, _ = self.agent('second', plan=Assignment(0, 'hold', ()))
        agents = {'first': first, 'second': second}
        cloud = FleetCoordinator(agents, CloudFixture(), self.memory, interval_s=0.1)
        reports = await asyncio.wait_for(run_fleet(agents, cloud), 12)
        self.assertEqual([report['status'] for report in reports], ['found', 'cancelled'])
        self.assertEqual([report['cleanup'] for report in reports], ['grounded', 'grounded'])

    async def test_sdk_adapter_over_existing_fake_ros_http_server(self):
        from robot_sdk.sim.run_sim import build

        server, _, drone, _ = build(port=0, token='test-token', drone_kw={'speed_mps': 3.0})
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            profile = RobotProfile('local-sdk', frozenset({'flight', 'waypoint', 'camera'}),
                                   frozenset({'native'}), require_planner=False)
            sdk = SdkRobot('127.0.0.1', server.server_port, 'test-token')
            mission = replace(self.mission, takeoff_height=0.5)
            skills = RobotSkills(sdk, profile, mission)
            for _ in range(25):
                if (await sdk.state()).get('localisation_ok'):
                    break
                await asyncio.sleep(0.1)
            await skills.initialize()
            self.assertTrue((await sdk.camera())[0].startswith(b'\xff\xd8'))
            await skills.takeoff()
            point = replace(mission.waypoint('entrance'), offset=(0.25, 0.0, 0.5))
            preview = await skills.preview(point)
            handle = await skills.start_waypoint(preview.position, preview.yaw)
            await skills.wait_waypoint(handle, preview.position, preview.yaw)
            await skills.land()
            self.assertFalse((await sdk.state())['armed'])
        finally:
            await asyncio.to_thread(server.shutdown)
            thread.join(2)
            server.server_close()
            drone.stop()
            server.RequestHandlerClass.svc.robot.close()

    async def test_sdk_ego_waypoint_tracks_the_planner_request_id(self):
        from robot_sdk.sim.run_sim import build

        server, owl, drone, spy = build(port=0, token='test-token', robot_kw={'backend': 'ego_planner'})
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        async def fake_planner():
            emitted = 0
            duration = 2.0
            while True:
                spy.subs['/traj_server/heartbeat'](SimpleNamespace())
                spy.point_cloud('/ego_planner_node/grid_map/cloud', [(10, 10, 10)])
                count = spy.count('/planning/goal')
                if count > emitted:
                    waypoint = spy.last('/planning/goal').pose.position
                    start = drone.state()['position']

                    def coefficients(axis, coordinate):
                        delta = coordinate - start[axis]
                        return [6*delta/duration**5, -15*delta/duration**4, 10*delta/duration**3, 0, 0, start[axis]]

                    issued = owl.ctrl._ros.Time.now()
                    spy.subs['/planning/trajectory'](SimpleNamespace(
                        traj_id=count, start_time=issued, order=5, duration=[duration],
                        coef_x=coefficients(0, waypoint.x), coef_y=coefficients(1, waypoint.y),
                        coef_z=coefficients(2, waypoint.z)))
                    emitted = count
                await asyncio.sleep(0.035)

        planner = asyncio.create_task(fake_planner())
        try:
            await asyncio.sleep(0.1)
            robot = SdkRobot('127.0.0.1', server.server_port, 'test-token')
            profile = RobotProfile('local-ego', frozenset({'flight', 'camera', 'waypoint'}),
                                   frozenset({'ego_planner'}))
            skills = RobotSkills(robot, profile, self.mission)
            await skills.initialize()
            await skills.takeoff()
            preview = await skills.preview(self.mission.waypoint('entrance'))
            goal = await skills.start_waypoint(preview.position, preview.yaw)
            arrival = await skills.wait_waypoint(goal, preview.position, preview.yaw)
            self.assertTrue(goal['id'])
            self.assertEqual(arrival['navigation']['id'], goal['id'])
            self.assertEqual(arrival['navigation']['state'], 'arrived')
            self.assertGreater(spy.count('/planning/goal'), 0)
            waypoint_count = spy.count('/planning/goal')
            # The turn takes longer than EGO's trajectory acquisition deadline.
            turn_yaw = arrival['heading'] + 2.7
            turn = await robot.goal((8.0, 8.0, 0.9), turn_yaw, turn_only=True)
            turned = await skills.wait_waypoint(turn, arrival['position'], turn_yaw)
            self.assertEqual(turned['navigation']['state'], 'arrived')
            self.assertTrue(turn['turn_only'])
            self.assertEqual(spy.count('/planning/goal'), waypoint_count)
            await skills.land()
            self.assertFalse((await robot.state())['armed'])
        finally:
            planner.cancel()
            await asyncio.gather(planner, return_exceptions=True)
            await asyncio.to_thread(server.shutdown)
            thread.join(2)
            server.server_close()
            drone.stop()
            owl.close()


class MissionValidationTests(unittest.TestCase):
    def test_viewpoint_outside_bounds_is_rejected(self):
        bad = {'target': 'bottle', 'bounds': {'min_m': [0, 0, 0], 'max_m': [1, 1, 1]},
               'waypoints': [{'id': 'outside', 'offset_m': [1.1, 0, 0]}]}
        with self.assertRaisesRegex(ValueError, 'outside'):
            SearchMission.parse(bad)
