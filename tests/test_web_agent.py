import asyncio
import json
import tempfile
import threading
import time
import unittest
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

from robot_sdk.agent_console import AgentConsole, Clarification, resolve_instruction
from robot_sdk.agent_history import AgentHistory
from robot_sdk.client import RobotClient, RobotClientError
from robot_sdk.fleet import ConsoleServer, Device
from robot_sdk.owl import ControlError, SafetyError
from robot_sdk.server import Handler, Service

from uav_agent.cli import _run_owned_flights
from uav_agent.memory import MissionMemory
from uav_agent.robot import SdkRobot
from uav_agent.web_mission import WebProfile

ROOT = Path(__file__).resolve().parents[1]


def until(predicate, timeout=6):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(0.025)
    raise AssertionError('timed out waiting for the expected state')


class ScriptedAircraft:
    backend = 'ego_planner'

    def __init__(self):
        self.airborne = False
        self.battery = 0.95
        self.planner_ready = True
        self.goal = None
        self.commands = []
        self.takeoff_pending = threading.Event()
        self.wait_on_takeoff = False
        self.block_landing = threading.Event()
        self.block_landing.set()

    def state(self):
        return {
            'grounded': not self.airborne,
            'armed': self.airborne,
            'airborne': self.airborne,
            'landed_state': 2 if self.airborne else 1,
            'mode': 'OFFBOARD' if self.airborne else 'POSCTL',
            'position': [0.0, 0.0, 0.95 if self.airborne else 0.0],
            'heading': 0.0,
            'localisation_ok': True,
            'backend': self.backend,
            'navigation': self.goal,
            'battery_fraction': self.battery,
            'planner': {'ready': self.planner_ready},
            'odom_epoch': 1,
            'odom_frame': 'world',
            'localization_session': 'fixture',
            'velocity': {},
        }

    def health(self):
        return {'ok': True, **self.state()}

    def velocity_status(self):
        return {'active': False}

    def takeoff(self, height_m=None, timeout_s=40, *, cancelled=None):
        self.commands.append('takeoff')
        self.takeoff_pending.set()
        if self.wait_on_takeoff and cancelled.wait(5):
            raise ControlError('takeoff interrupted')
        self.airborne = True
        return {'ok': True}

    def hover(self):
        self.goal = None
        self.commands.append('hover')
        return {'ok': True}

    def land(self, timeout_s=60):
        self.commands.append('land')
        self.airborne = False
        return {'ok': True}

    def land_smooth(self):
        self.commands.append('land_smooth')
        if not self.block_landing.wait(5):
            raise ControlError('landing timed out')
        self.airborne = False
        return {'ok': True}

    def set_goal(self, *_args, **_kwargs):
        self.commands.append('goal')
        self.goal = {'id': 'fixture-goal', 'state': 'executing'}
        return self.goal


class FlightConsoleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.aircraft = ScriptedAircraft()
        self.sdk = Service(self.aircraft, 'fixture')
        handler = type('TestSdkHandler', (Handler,), {'svc': self.sdk})
        sdk_server = self.server(ThreadingHTTPServer(('127.0.0.1', 0), handler))
        devices = {}
        for key in ('OWL-01', 'OWL-02'):
            device = Device({'id': key, 'kind': 'drone', 'provider': 'owl'}, '#777')
            device.linked = device.sdk = True
            device.link.port, device.link.token = sdk_server.server_port, 'fixture'
            device.link.min_takeoff_battery = 0.30
            device.link.hold_sdk = Mock()
            device.link.release_sdk = Mock()
            devices[key] = device
        self.fleet = SimpleNamespace(
            devices=devices, state=lambda: [device.view() for device in devices.values()]
        )
        self.compile_gate = threading.Event()
        self.compile_started = threading.Event()
        self.compile_gate.set()
        self.compiles = []

        async def compile_instruction(instruction):
            self.compiles.append(instruction)
            self.compile_started.set()
            await asyncio.to_thread(self.compile_gate.wait, 5)
            if instruction == '查看状态':
                return {'steps': [{'skill': 'status'}]}
            return {'steps': [{'skill': 'takeoff'}, {'skill': 'wait', 'seconds': 3}, {'skill': 'land'}]}

        class Model:
            async def warm_up(self):
                return None

        model = Model()
        model.compile_instruction = compile_instruction

        def load_profile(path, models):
            key = ('D:/models/InternVL3_5-1B-HF', 'cuda:0')
            models[key] = model
            return WebProfile(path, models)

        self.profile_paths = [
            ROOT / 'examples' / name for name in ('harness_owl01.json', 'harness_search.json')
        ]
        self.load_profile = load_profile
        self.console = AgentConsole(self.fleet, self.profile_paths, self.root, load_profile=load_profile)
        self.addCleanup(self.console.close)
        self.web = self.server(ConsoleServer(0, self.fleet, None, {}, agent=self.console))
        camera = patch.object(RobotClient, 'camera_jpeg', return_value=(b'\xff\xd8', {}))
        camera.start()
        self.addCleanup(camera.stop)
        self.session = self.request('/api/agent/sessions', {'devices': ['OWL-01', 'OWL-02']})

    def test_cli_holds_sdk_ownership_and_recovers_when_execution_raises(self):
        link = self.fleet.devices['OWL-01'].link
        robot = SdkRobot('127.0.0.1', link.port, link.token)
        agent = SimpleNamespace(
            mission=SimpleNamespace(lower=None),
            skills=SimpleNamespace(robot=robot, profile=self.console.profiles['OWL-01'].profile),
        )

        async def fail_after_takeoff(*_):
            self.assertIsNotNone(robot.client.agent_run)
            self.assertEqual(self.sdk.operator.owner, robot.client.agent_run)
            with self.assertRaisesRegex(SafetyError, 'motion is reserved'):
                self.sdk.operator.authorize(None)
            self.aircraft.airborne = True
            raise RuntimeError('simulated task failure')

        memory = MissionMemory(self.root / 'cli')
        self.addCleanup(memory.close)
        with (
            patch('uav_agent.cli._run_with_watch', side_effect=fail_after_takeoff),
            self.assertRaisesRegex(RuntimeError, 'simulated task failure'),
        ):
            asyncio.run(_run_owned_flights({'OWL-01': agent}, None, None, memory))
        self.assertIn('land_smooth', self.aircraft.commands)
        self.assertFalse(self.aircraft.airborne)
        self.assertIsNone(self.sdk.operator.owner)
        self.assertIsNone(robot.client.agent_run)

    def server(self, server):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)
        return server

    def request(self, path, body=None):
        request = Request(
            f'http://127.0.0.1:{self.web.server_port}{path}',
            data=None if body is None else json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'},
        )
        with urlopen(request, timeout=3) as response:
            if response.headers.get_content_type() == 'application/json':
                return json.load(response)
            return response.read()

    def submit(self, instruction, device='OWL-01', request_id=None):
        return self.request(
            '/api/agent/sessions/' + self.session['id'] + '/runs',
            {
                'instruction': instruction,
                'device': device,
                'request_id': request_id or uuid.uuid4().hex,
            },
        )

    def status(self, run, phase):
        def matches():
            result = self.console.session(self.session['id'])['runs']
            return next(
                (item for item in result if item['id'] == run['id'] and item['status'] == phase), None
            )

        return until(matches)

    def test_route_sessions_preflight_automatic_execution_and_idempotency(self):
        self.assertIn(b'agent.js', self.request('/agent.html'))
        self.aircraft.battery = 0.15
        blocked = self.submit('查看状态')
        self.assertIn('30%', self.status(blocked, 'blocked')['error'])
        self.assertEqual(self.aircraft.commands, [])
        self.aircraft.battery = 0.95
        request_id = uuid.uuid4().hex
        run = self.submit('查看状态', 'OWL-02', request_id)
        self.assertEqual(run['id'], self.submit('查看状态', 'OWL-02', request_id)['id'])
        self.status(run, 'completed')
        self.assertEqual(self.compiles, ['查看状态'])
        events = self.request('/api/agent/runs/' + run['id'] + '/events')['events']
        self.assertEqual({event['device'] for event in events}, {'OWL-02'})
        kinds = [event['event'] for event in events]
        self.assertLess(kinds.index('web_preflight_passed'), kinds.index('instruction_step'))
        both = self.submit('OWL-01 和 OWL-02 同时起飞')
        self.status(both, 'clarification')
        self.assertEqual(self.aircraft.commands, [])

    def test_stop_during_read_only_preflight_prevents_acquisition(self):
        self.compile_gate.clear()
        run = self.submit('起飞')
        self.assertTrue(self.compile_started.wait(2))
        self.request('/api/agent/runs/' + run['id'] + '/stop', {})
        self.compile_gate.set()
        self.status(run, 'cancelled')
        self.assertIsNone(self.sdk.operator.owner)
        self.assertEqual(self.aircraft.commands, [])

    def test_stop_during_takeoff_preparation_and_revoke_late_goal(self):
        self.aircraft.wait_on_takeoff = True
        run = self.submit('起飞')
        self.assertTrue(self.aircraft.takeoff_pending.wait(2))
        self.request('/api/agent/runs/' + run['id'] + '/stop', {})
        self.status(run, 'cancelled')
        self.assertEqual(self.aircraft.commands, ['takeoff'])
        client = self.console._client(run)
        with self.assertRaisesRegex(RobotClientError, 'interrupted'):
            client.goal(0.5, 0, 0.95)

    def test_stop_holds_until_operator_lands_and_duplicate_landing_is_safe(self):
        self.aircraft.block_landing.clear()
        run = self.submit('起飞')
        until(lambda: self.aircraft.airborne)
        path = '/api/agent/runs/' + run['id']
        self.request(path + '/stop', {})
        self.status(run, 'holding')
        self.assertTrue(self.aircraft.airborne)
        self.assertNotIn('land', self.aircraft.commands)
        self.request(path + '/land', {})
        self.request(path + '/land', {})
        self.status(run, 'landing')
        until(lambda: 'land_smooth' in self.aircraft.commands)
        self.assertTrue(self.aircraft.airborne)
        self.aircraft.block_landing.set()
        self.status(run, 'cancelled')
        self.assertEqual(self.aircraft.commands.count('land_smooth'), 1)
        self.assertFalse(self.aircraft.airborne)

    def test_landing_from_running_and_link_loss_is_reported(self):
        run = self.submit('起飞')
        until(lambda: self.aircraft.airborne)
        device = self.fleet.devices['OWL-01']
        with device.lock:
            device.linked = False
        self.request('/api/agent/runs/' + run['id'] + '/land', {})
        self.status(run, 'unverified')
        self.assertTrue(self.aircraft.airborne)
        with device.lock:
            device.linked = True
        self.status(run, 'cancelled')
        self.assertEqual(self.aircraft.commands.count('land_smooth'), 1)

    def test_sdk_revokes_an_active_navigation_before_landing(self):
        run = uuid.uuid4().hex
        client = self.console._client({'id': run, 'device': 'OWL-01'})
        client.operator('acquire')
        self.aircraft.airborne = True
        client.goal(0.5, 0, 0.95)
        client.operator('land')
        with self.assertRaises(RobotClientError):
            client.goal(1, 0, 0.95)
        until(lambda: client.operator('status')['phase'] == 'grounded')
        self.assertIsNone(self.aircraft.goal)
        self.assertEqual(self.aircraft.commands.count('land_smooth'), 1)
        client.operator('release')


class HistoryAndResolutionTest(unittest.TestCase):
    def test_restart_retains_selected_devices_and_marks_active_run_unverified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = AgentHistory(root)
            session = first.create_session(['OWL-01', 'OWL-02'])
            run = first.add_run(session['id'], uuid.uuid4().hex, 'OWL-02', '起飞')
            first.update(run['id'], acquired=1, status='running')
            with self.assertRaisesRegex(ValueError, '本机已有'):
                AgentHistory(root)
            first.close()
            second = AgentHistory(root)
            try:
                self.assertEqual(second.session(session['id'])['devices'], ['OWL-01', 'OWL-02'])
                self.assertEqual(second.active()['device'], 'OWL-02')
                self.assertEqual(second.active()['status'], 'unverified')
                self.assertEqual(second.active()['intent'], 'stop')
            finally:
                second.close()

    def test_context_rewrites_only_a_unique_target(self):
        devices = ['OWL-01', 'OWL-02']
        self.assertEqual(
            resolve_instruction('给它拍张照，然后返航', ['蓝色水瓶'], 'OWL-02', devices),
            '拍摄蓝色水瓶，然后返航',
        )
        with self.assertRaisesRegex(Clarification, '蓝色水瓶'):
            resolve_instruction('给它拍张照', ['蓝色水瓶', '红色水杯'], 'OWL-02', devices)
        with self.assertRaisesRegex(Clarification, '不一致'):
            resolve_instruction('让OWL-01查看状态', [], 'OWL-02', devices)


if __name__ == '__main__':
    unittest.main()
