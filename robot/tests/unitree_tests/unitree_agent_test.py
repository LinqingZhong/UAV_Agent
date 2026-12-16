"""Run the instruction harness through the real Go2 HTTP gateway on loopback."""

import asyncio
import contextlib
import io
import json
import math
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from robot_sdk.client import UnitreeClient
from robot_sdk.unitree.gateway import serve
from robot_sdk.unitree.waypoints import Routes

from uav_agent.cli import main
from uav_agent.robot import RobotUnavailable
from uav_agent.unitree_robot import UnitreeRobot


class SimGo2:
    name = '/mock/follow_waypoints'
    manual_until = 0.0
    lease_epoch = 'mock'
    lease = True
    age = 0.01
    soc = 65
    delay = 0.04
    outcome = 4
    lose_lease = False

    def __init__(self):
        self.position = [1.0, 2.0, 0.30]
        self.requests = []
        self.stops = 0

    def ready(self):
        return True

    def reason(self):
        return '' if self.lease else 'mock lease lost'

    def state(self):
        return dict(
            ready=self.lease,
            lease_confirmed=self.lease,
            reason=self.reason(),
            battery=dict(soc_pct=self.soc, age_s=self.age),
        )

    def odometry(self):
        return dict(
            position=self.position,
            frame='odom',
            child_frame='base_link',
            orientation_xyzw=[0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)],
            stamp_s=time.monotonic(),
            received_age_s=self.age,
        )

    def capture(self):
        return time.time(), b'\xff\xd8\xff\xd9'

    def read(self):
        return dict(status='ready', frame_id='odom', occupied=[], voxel_m=0.15)

    def follow(self, params, cancel, update):
        self.requests.append(params)
        update(phase='tracking', current_waypoint=0)
        if self.lose_lease:
            self.lease = False
        if cancel.wait(self.delay):
            return 5, [0]
        if self.outcome != 4:
            return self.outcome, [0]
        if params['execution'] == 'live':
            self.position = params['points'][0]
        return 4, []

    def stop(self):
        self.stops += 1


class UnitreeAgentTests(unittest.TestCase):
    def setUp(self):
        self.sim = SimGo2()
        self.routes = Routes(self.sim)
        self.routes.drive = self.sim
        self.server = serve(self.routes, 'go2_01', '127.0.0.1', 0, 'mock', self.sim, self.sim)
        threading.Thread(
            target=self.server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True
        ).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        example = Path(__file__).resolve().parents[3] / 'examples/harness_unitree.json'
        self.cfg = json.loads(example.read_text(encoding='utf-8'))
        self.device = self.cfg['robots'][0]
        self.device.update(host='127.0.0.1', port=self.server.server_port, execution='live')

    def run_cli(self, *args):
        path = self.root / 'mission.json'
        path.write_text(json.dumps(self.cfg), encoding='utf-8')
        output, errors = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, UNITREE_SDK_TOKEN='mock'),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(errors),
        ):
            code = main(['run', '--config', str(path), '--output', str(self.root), *args])
        if not output.getvalue():
            return code, {'error': errors.getvalue()}
        return code, json.loads(output.getvalue())['reports'][0]

    def test_preflight_and_rotated_round_trip(self):
        code, report = self.run_cli()
        self.assertEqual(code, 0, report)
        self.assertEqual(report['status'], 'ready')
        self.assertAlmostEqual(report['state']['heading'], math.pi / 2)
        self.assertEqual(report['state']['battery_fraction'], 0.65)
        self.assertFalse(self.sim.requests)
        code, report = self.run_cli('--execute')
        self.assertEqual(code, 0, report)
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(len(self.sim.requests), 2)
        self.assertEqual(len({r['task_id'] for r in self.sim.requests}), 2)
        for request, target in zip(self.sim.requests, ([1, 3, 0.3], [1, 2, 0.3])):
            self.assertEqual(request['frame'], 'map')
            self.assertEqual(request['execution'], 'live')
            self.assertLess(math.dist(request['points'][0], target), 1e-6)
        self.assertTrue(all(j.phase == 'succeeded' for j in self.routes.jobs.values()))

    def test_live_preflight_rejects_wrong_identity_stale_pose_low_battery_and_busy_chassis(self):
        for field, value in [('robot_id', 'another_dog'), ('age', 0.9), ('soc', 5), ('lease', False)]:
            with self.subTest(field=field):
                if field == 'robot_id':
                    self.device[field] = value
                else:
                    setattr(self.sim, field, value)
                code, report = self.run_cli('--execute')
                self.assertNotEqual(code, 0, report)
                self.assertFalse(self.routes.jobs)
                self.device.pop('robot_id', None)
                self.sim.age, self.sim.soc, self.sim.lease = 0.01, 65, True

    def test_unsupported_second_step_blocks_before_first_dispatch(self):
        for instruction in ('向前移动1米，然后左转90度', '向前移动1米，然后向上移动1米'):
            code, report = self.run_cli('--execute', '--instruction', instruction)
            self.assertIn('planar', report['error'])
            self.assertNotEqual(code, 0)
            self.assertFalse(self.routes.jobs)

    def test_abort_does_not_dispatch_return_leg(self):
        self.sim.outcome = 6
        code, report = self.run_cli('--execute')
        self.assertEqual(code, 2, report)
        self.assertIn('aborted', report['error'])
        self.assertEqual(len(self.sim.requests), 1)

    def test_timeout_cancels_owned_job(self):
        self.sim.delay = 5
        self.device['waypoint_timeout_s'] = 1
        code, report = self.run_cli('--execute')
        self.assertEqual(code, 2, report)
        self.assertIn('deadline', report['error'])
        self.assertEqual([j.phase for j in self.routes.jobs.values()], ['canceled'])
        self.assertIsNone(self.routes.active)

    def test_lease_loss_during_execution_stops_mission(self):
        self.sim.lose_lease = True
        self.sim.delay = 5
        code, report = self.run_cli('--execute')
        self.assertEqual(code, 2, report)
        self.assertIn('lease lost', report['error'])
        self.assertEqual([j.phase for j in self.routes.jobs.values()], ['canceled'])

    def test_lost_post_reply_recovers_by_task_id_without_replaying(self):
        submit = UnitreeClient.follow_waypoints

        def dropped_reply(client, *args, **kwargs):
            submit(client, *args, **kwargs)
            raise TimeoutError('mock lost reply')

        self.sim.delay = 5
        with patch.object(UnitreeClient, 'follow_waypoints', dropped_reply):
            code, report = self.run_cli('--execute')
        self.assertEqual(code, 2, report)
        self.assertEqual(report['cleanup'], 'holding')
        self.assertEqual([j.phase for j in self.routes.jobs.values()], ['canceled'])
        self.assertEqual(len(self.sim.requests), 1)

    def test_default_preview_and_operator_ownership(self):
        async def check():
            robot = UnitreeRobot('127.0.0.1', self.server.server_port, 'mock', robot_id='go2_01')
            self.sim.delay = 5
            self.sim.lease = False
            job = await robot.goal((1.0, 3.0, 0.3), 0.0)
            self.assertEqual(job['params']['execution'], 'preview')
            await robot.hold()
            self.assertEqual((await robot.job(job['id']))['phase'], 'canceled')
            other = self.routes.submit({'frame': 'base_link', 'points': [[1.0, 0.0]]})
            try:
                with self.assertRaises(RobotUnavailable):
                    await robot.state()
                await robot.hold()
                self.assertFalse(other.cancel.is_set())
            finally:
                self.routes.cancel(other.id)

        asyncio.run(check())
