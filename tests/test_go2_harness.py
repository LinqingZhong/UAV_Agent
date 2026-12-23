"""Run the ground profile through RoomRobot, the HTTP contract and a mixed fleet."""

import asyncio
import io
import json
import tempfile
import threading
import time
import unittest
import uuid
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image
from robot_sdk.agent_console import AgentConsole
from robot_sdk.fleet import Device
from robot_sdk.go2.motion import Controller
from robot_sdk.go2.service import Handler
from robot_sdk.survey_map import SavedMap

from uav_agent.go2 import Go2Profile, compile_ground, run_go2
from uav_agent.memory import MissionMemory
from uav_agent.mission import InstructionMission
from uav_agent.robot import SdkRobot
from uav_agent.simulation import ROOM, Go2RoomRobot, RoomRobot
from uav_agent.web_mission import WebProfile

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'examples/harness_go2.json'


class GroundSimulation(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.memory = MissionMemory(Path(tmp.name))
        self.addCleanup(self.memory.close)

    def room(self, instruction):
        mission = InstructionMission.parse(
            dict(instruction=instruction, bounds=dict(min_m=ROOM.lower, max_m=ROOM.upper))
        )
        return Go2RoomRobot(mission, scene=ROOM, step_s=0.001)

    async def test_existing_room_camera_detour_map_and_return(self):
        room = self.room(
            '开始建图，导航到(2,0)，左转90度，后退20厘米，右转90度，拍照，保存地图 Hall，返回起点'
        )
        report = await room.agent(self.memory).run()
        self.assertEqual(report['status'], 'completed', report)
        self.assertGreaterEqual(room.metrics()['detours'], 1)
        self.assertEqual(room.metrics()['clearance_violations'], 0)
        self.assertTrue(all(p[2] == 0.32 for p in room.history))
        self.assertAlmostEqual(room.position[0], 0)
        self.assertAlmostEqual(room.position[1], 0)
        self.assertAlmostEqual(report['results'][3]['position'][1], -0.2)
        self.assertTrue((self.memory.directory / 'photos/06_go2.jpg').is_file())
        ref = SavedMap.decode((self.memory.directory / 'maps/Hall.uavmap').read_bytes())
        self.assertTrue(ref.free)
        self.assertFalse((await room.state())['airborne'])
        # The ordinary simulator keeps its flight path.
        drone = RoomRobot(room.mission, scene=ROOM)
        self.assertEqual((await drone.state())['backend'], 'room_sim')

    async def test_total_distance_budget_counts_outbound_and_return(self):
        room = self.room('前进1米，返回起点')
        agent = room.agent(self.memory)
        agent.distance_budget_m = 200
        await agent.prepare()
        state = await room.state()
        x, y, z = state['position']
        for delta in (100, 50, 0):
            agent.check(dict(state, position=(x + delta, y, z)))
        self.assertAlmostEqual(agent.distance_travelled_m, 200)
        with self.assertRaisesRegex(Exception, 'distance budget'):
            agent.check(dict(state, position=(x + 0.1, y, z)))

    async def test_reject_plan_before_first_move(self):
        for instruction in (
            '前进1米，然后起飞',
            '后退',
            '别前进1米',
            '左转300度',
            '导航到(1,2,3)',
            '开始建图，前进0.2米',
            '地图导航到(1,0)',
            '保存地图 ../other',
            '前进6米',
        ):
            room = self.room(instruction)
            report = await room.agent(self.memory).run()
            self.assertEqual(report['status'], 'blocked', instruction)
            self.assertEqual(room.routes, [])

    async def test_rolling_round_trip_preserves_home_yaw_and_handles_small_overshoot(self):
        from robot_sdk.go2.motion import target

        for settle in (5.0, 5.04):
            with self.subTest(settle=settle):
                room = self.room('导航到(5,0,朝向0度)，返回起点')
                agent = room.agent(self.memory)
                base = await room.state()
                base.update(position=(0, 0, 0.32), heading=0.47, rolling_navigation=True)
                sent = []

                async def state():
                    return dict(base)

                async def command(op, **p):
                    self.assertEqual(op, 'goto')
                    self.assertTrue(p['rolling'])
                    x, y, yaw = target(base, op, p)
                    sent.append((x, y, yaw))
                    if len(sent) == 1:
                        base.update(position=(3.9, -0.3, 0.32), heading=0)
                        return dict(status='running', id='out')
                    base.update(position=(x, y, 0.32), heading=yaw)
                    return dict(status='done')

                async def job(key):
                    base.update(position=(settle, 0, 0.32))
                    return dict(status='done')

                room.state, room.command, room.job = state, command, job
                result = await agent.run()
                self.assertEqual(result['status'], 'completed', result)
                self.assertEqual(sent[0], (5, 0, 0))
                self.assertEqual(sent[-1], (0, 0, 0.47))
                # A return longer than the live scan radius may use observed
                # trail positions before restoring the final home heading.
                self.assertGreaterEqual(len(sent), 2)

    async def test_cancel_in_flight_goal(self):
        room = self.room('导航到(2,0)，拍照')
        room.step_s = 0.04
        task = asyncio.create_task(room.agent(self.memory).run())
        await asyncio.sleep(0.08)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(room.navigation['state'], 'cancelled')
        self.assertFalse((self.memory.directory / 'photos').exists())

    async def test_operator_stop_owns_in_flight_cleanup(self):
        room = self.room('前进0.5米，返回起点')
        agent = room.agent(self.memory)
        dispatched = asyncio.Event()

        async def command(op, **params):
            dispatched.set()
            return dict(id='moving', status='running')

        room.command = command
        room.hold = AsyncMock()
        task = asyncio.create_task(agent.run())
        await asyncio.wait_for(dispatched.wait(), timeout=2)
        agent.operator_interrupted = True
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        room.hold.assert_not_awaited()

    async def test_web_stop_before_task_cancel_skips_hold_and_recovery(self):
        room = self.room('前进0.5米，返回起点')
        agent = room.agent(self.memory)
        robot = SdkRobot('127.0.0.1', 0, 'fixture')
        agent.skills.robot = robot
        robot.state = room.state
        robot.hold = AsyncMock()
        stopping = asyncio.Event()
        robot.client.agent_interrupted = stopping.is_set

        async def interrupted_job(op, **params):
            stopping.set()
            return dict(status='cancelled')

        robot.command = AsyncMock(side_effect=interrupted_job)
        await agent.run()
        robot.command.assert_awaited_once()
        robot.hold.assert_not_awaited()

    async def test_waypoint_timeout_still_stops_motion(self):
        room = self.room('前进0.5米')
        agent = room.agent(self.memory)
        agent.skills.profile = replace(agent.skills.profile, timeout_s=0)
        room.command = AsyncMock(return_value=dict(id='moving', status='running'))
        room.hold = AsyncMock()
        report = await agent.run()
        self.assertEqual(report['error'], 'Go2 waypoint timeout')
        room.hold.assert_awaited_once()

    async def test_position_only_outbound_and_full_pose_return(self):
        room = self.room('导航到(5,0)，返回起点')
        agent = room.agent(self.memory)
        base = await room.state()
        base.update(position=(0, 0, 0.32), heading=0.47, rolling_navigation=True)
        sent = []

        async def state():
            return dict(base)

        async def command(op, **params):
            self.assertEqual(op, 'goto')
            sent.append(params)
            base.update(
                position=(params['x'], params['y'], 0.32),
                heading=1.8 if params.get('yaw') is None else params['yaw'],
            )
            return dict(status='done')

        room.state, room.command = state, command
        result = await agent.run()
        self.assertEqual(result['status'], 'completed', result)
        self.assertIsNone(sent[0].get('yaw'))
        self.assertTrue(all(p.get('yaw') is None for p in sent[1:-1]))
        self.assertEqual(sent[-1]['yaw'], 0.47)
        self.assertFalse(result['results'][0]['heading_required'])

    async def test_waypoint_completion_is_rechecked_after_release(self):
        room = self.room('前进0.3米，拍照')

        async def false_arrival(op, **params):
            return {'status': 'done'}

        room.command = false_arrival
        result = await room.agent(self.memory).run()
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('航点容差', result['error'])
        self.assertFalse((self.memory.directory / 'photos').exists())

    async def test_signs_and_case_sensitive_names(self):
        steps = compile_ground(
            '让GO2-01 前进0.3米，然后右转30度，加载地图 DemoRoom，地图导航到（1，-2）', 'GO2-01'
        )
        self.assertEqual([s.skill for s in steps], ['move', 'move', 'load_map', 'map_goto'])
        self.assertEqual(steps[1].yaw_deg, -30)
        self.assertEqual(steps[2].map_name, 'DemoRoom')
        self.assertEqual(steps[3].offset, (1, -2, 0))

    async def test_ground_search_requires_two_distinct_verified_frames(self):
        room = self.room('搜索绿色树，返回起点')
        agent = room.agent(self.memory)
        count = 0

        async def camera():
            nonlocal count
            count += 1
            buffer = io.BytesIO()
            Image.new('RGB', (80, 60), (0, 120 + count, 0)).save(buffer, 'JPEG')
            return buffer.getvalue(), {'stamp': time.time()}

        class Detector:
            async def spec(self, target):
                return None

            async def survey(self, target, jpeg):
                return [{'match': True, 'box_1000': (200, 100, 700, 900)}]

            async def verify_closeup(self, target, jpeg, box):
                return {'match': True}

        room.camera = camera
        agent.detector = Detector()
        result = await agent.run()
        self.assertEqual(result['status'], 'completed', result)
        found = result['results'][0]
        self.assertTrue(found['found'])
        self.assertEqual(len(set(found['images'])), 2)
        self.assertEqual(count, 2)
        self.assertTrue((self.memory.directory / found['path']).is_file())

    async def test_search_without_vision_stops_before_moving(self):
        room = self.room('搜索绿色树，前进1米')
        result = await room.agent(self.memory).run()
        self.assertEqual(result['status'], 'blocked')
        self.assertEqual(room.routes, [])
        self.assertIn('cloud_vision', result['error'])

    async def test_single_missed_confirmation_retries_in_place(self):
        room = self.room('搜索绿色树')
        agent = room.agent(self.memory)
        agent.mission = replace(agent.mission, max_actions=1)
        captures = []

        async def camera():
            captures.append(len(captures) + 1)
            return b'frame' + bytes(captures), {'stamp': time.time()}

        class Detector:
            async def spec(self, target):
                pass

            async def survey(self, target, jpeg):
                return [{'match': True, 'box_1000': (200, 100, 700, 900)}]

            async def verify_closeup(self, target, jpeg, box):
                return {'match': len(captures) != 2}

        agent.detector = Detector()
        room.camera = camera
        result = await agent.run()
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(len(captures), 4)
        self.assertEqual(room.routes, [])

    async def test_cancel_preserves_capture_without_automatic_return(self):
        room = self.room('开始建图，等待5秒，返回起点，保存地图 Interrupted')
        agent = room.agent(self.memory)
        task = asyncio.create_task(agent.run())
        await asyncio.sleep(0.45)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(room.routes, [])
        self.assertTrue((self.memory.directory / 'maps/Interrupted.uavmap').is_file())

    async def test_duplicate_search_pixels_cannot_confirm_target(self):
        room = self.room('搜索绿色树，拍照')
        agent = room.agent(self.memory)
        agent.mission = replace(agent.mission, max_actions=2)
        buffer = io.BytesIO()
        Image.new('RGB', (80, 60), 'green').save(buffer, 'JPEG')

        async def camera():
            return buffer.getvalue(), {'stamp': time.time()}

        class Detector:
            async def spec(self, target):
                return None

            async def survey(self, target, jpeg):
                return [{'match': True, 'box_1000': (100, 100, 900, 900)}]

            async def verify_closeup(self, target, jpeg, box):
                return {'match': True}

        room.camera = camera
        agent.detector = Detector()
        report = await agent.run()
        self.assertEqual(report['status'], 'blocked', report)
        self.assertEqual(room.routes, [])
        self.assertFalse((self.memory.directory / 'photos').exists())

    async def test_failed_leg_preserves_partial_map_and_requested_return(self):
        room = self.room('开始建图，前进0.3米，拍照，返回起点，保存地图 Partial')
        command = room.command

        async def fail_first(op, **params):
            if op == 'move_by':
                return {'status': 'error', 'error': {'message': 'fixture blocked'}}
            return await command(op, **params)

        room.command = fail_first
        report = await room.agent(self.memory).run()
        self.assertEqual(report['status'], 'blocked', report)
        self.assertTrue(any(r.get('recovery') and r['skill'] == 'return_home' for r in report['results']))
        self.assertTrue((self.memory.directory / 'maps/Partial.uavmap').is_file())
        self.assertFalse((self.memory.directory / 'photos').exists())


class MixedConsole(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = dict(
            kind='dog',
            backend='go2',
            position=[0, 0, 0.32],
            heading=0,
            mode='mcf',
            localisation_ok=True,
            odom_frame='odom',
            odom_epoch=4,
            localization_session='f' * 32,
            motor_temperatures_c=[30] * 12,
            body_height_m=0.32,
            avoidance_enabled=True,
            motor_modes=[1] * 12,
            joint_torques_nm=[2] * 12,
            roll_pitch_deg=[1, 1],
            sport_code=100,
            lidar_ok=True,
            battery_fraction=0.95,
        )
        self.moves = []
        hw = SimpleNamespace(
            state=lambda: dict(self.data),
            camera=lambda: b'\xff\xd8fixture\xff\xd9',
            move=lambda *v: self.moves.append(v),
            route=lambda on: self.moves.append(on),
            close=lambda: None,
        )
        self.c = Controller(hw, True)
        self.addCleanup(self.c.close)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.token = 'fixture'
        server.control = self.c
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.device = Device(dict(id='GO2-01', provider='go2', kind='dog'), '#333')
        self.device.linked = self.device.sdk = True
        self.device.link.transport_lost = lambda: False
        self.device.link.port = server.server_port
        self.device.link.token = server.token
        self.endpoint = ('127.0.0.1', server.server_port, server.token)
        self.owl = Device(dict(id='OWL-01', provider='owl', kind='drone'), '#444')
        fleet = SimpleNamespace(devices={'GO2-01': self.device, 'OWL-01': self.owl})
        self.console = AgentConsole(fleet, [PROFILE, ROOT / 'examples/harness_owl01.json'], self.root)
        self.addCleanup(self.console.close)
        self.sid = self.console.create(['GO2-01', 'OWL-01'])['id']

    def execute(self, instruction, interrupt=False):
        run = self.console.submit(self.sid, 'GO2-01', instruction, uuid.uuid4().hex)
        end = time.monotonic() + 5
        while time.monotonic() < end:
            self.c.link_at = time.monotonic()
            current = self.console._updated_run(run['id'])
            if current['status'] in ('cancelled', 'completed', 'blocked', 'interrupted'):
                return current
            if interrupt and self.moves:
                with self.assertRaises(ValueError):
                    self.console.interrupt(run['id'], 'land')
                self.console.interrupt(run['id'], 'stop')
                interrupt = False
            try:
                self.console._presence(run['id'])
            except ValueError:
                pass
            time.sleep(0.05)
        self.fail(str(current))

    def test_mixed_web_console_real_http_and_evidence(self):
        self.assertIsInstance(self.console.profiles['OWL-01'], WebProfile)
        self.assertIn('flight', self.owl.capabilities())
        self.assertNotIn('flight', self.device.capabilities())
        with self.assertRaises(RuntimeError):
            self.device.check_motion('takeoff')
        run = self.execute('查看状态，拍照')
        self.assertEqual(run['status'], 'completed', run)
        events = self.console.history.events(run['id'], 0)
        image = next(e['data']['image'] for e in events if e['event'] == 'photo_saved')
        self.assertTrue(self.console.history.image(run['id'], image).startswith(b'\xff\xd8'))
        self.assertIsNone(self.c.owner)
        self.assertIsNone(self.device.agent_run)
        self.assertIsNone(self.owl.agent_run)
        self.assertEqual(self.moves, [])

    def test_web_stop_releases_only_the_ground_run(self):
        with self.assertNoLogs('asyncio', level='ERROR'):
            run = self.execute('前进0.5米', interrupt=True)
        self.assertEqual(run['status'], 'cancelled', run)
        self.assertEqual(self.moves[-2:], [(0.0, 0.0, 0.0), False])
        self.assertIsNone(self.c.owner)
        self.assertIsNone(self.device.agent_run)
        self.assertIsNone(self.owl.agent_run)

    def test_cli_dry_run_and_execute(self):
        memory = MissionMemory(self.root / 'cli')
        self.addCleanup(memory.close)
        profile = Go2Profile(PROFILE, json.loads(PROFILE.read_text(encoding='utf-8')))
        preview = asyncio.run(run_go2(profile, self.endpoint, '前进1米', memory, False))
        self.assertEqual(preview[0]['status'], 'ready')
        self.assertEqual(self.moves, [])

        def advance():
            until = time.monotonic() + 1.2
            while time.monotonic() < until:
                if any(isinstance(v, tuple) and v[0] > 0 for v in self.moves):
                    self.data['position'] = [0.3, 0, 0.32]
                    return
                time.sleep(0.01)

        thread = threading.Thread(target=advance, daemon=True)
        thread.start()
        actual = asyncio.run(run_go2(profile, self.endpoint, '前进0.3米，拍照', memory, True))
        thread.join(1.5)
        self.assertEqual(actual[0]['status'], 'completed', actual)
        self.assertEqual(self.moves[-2:], [(0.0, 0.0, 0.0), False])
        self.assertIsNone(self.c.owner)
