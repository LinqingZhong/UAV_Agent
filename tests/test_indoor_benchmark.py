"""Exercise the bundled evaluator independently from WRP, RPC and model services."""

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from uav_agent.airsim_robot import AirSimWorld, GridPlanner, VoxelMap
from uav_agent.airsim_run import main
from uav_agent.indoor_benchmark import IndoorBenchmark, indoor_case, photo_matches
from uav_agent.indoor_local import LocalScene
from uav_agent.indoor_rpc import RpcScene
from uav_agent.robot import Observation


class IndoorTests(unittest.TestCase):
    def test_direct_rgbd_converts_ned_and_depth_at_the_adapter(self):
        depth = np.full((6, 8), 1.234, dtype=np.float32)
        depth[0, :3] = [np.nan, np.inf, -1]
        env = SimpleNamespace(read_rgbd=lambda name: dict(data=b'frame', depth_m=depth))
        world = AirSimWorld(env, None, ['a'])
        world.floor_ned = 2.0
        state = dict(position=(4, -3, 0.5), orientation_xyzw=(0, 0, 0.5, math.sqrt(0.75)))
        world.obs = SimpleNamespace(time_s=1, vehicles={'a': {'state': state}})
        jpeg, meta = world.rgbd('a', grid=(8, 6))
        pose = meta['capture_pose']
        self.assertEqual(pose['position'], [4, 3, 1.5])
        self.assertAlmostEqual(pose['heading'], -math.pi / 3)
        self.assertEqual(meta['aligned_depth_mm'][0][:4], [0, 0, 0, 1234])
        obs = Observation(jpeg, meta, tuple(pose['position']), pose['heading'], 0, 1.0)
        self.assertEqual(obs.subject_depth_m((0, 0, 1000, 1000)), 1.234)
        command = world._velocity('a', 0.3, 0.2, 0.1, math.radians(15))['params']
        self.assertEqual(command['velocity'], [0.3, -0.2, -0.1])
        self.assertAlmostEqual(command['yaw_rate_deg_s'], -15)

    def test_compile_error_stops_the_loop_and_closes_the_scene_without_retry(self):
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            compile_error = AsyncMock(side_effect=ValueError('invalid instruction'))
            with (
                patch('uav_agent.indoor_local.LocalVision.compile_instruction', compile_error),
                patch.object(LocalScene, 'close') as close,
                patch('uav_agent.airsim_run._wait_ready', new_callable=AsyncMock),
            ):
                code = main(['mission', '--backend', 'local', '--output', out])
            result = json.loads((Path(out) / 'round_01.json').read_text(encoding='utf-8'))
            self.assertEqual(code, 1)
            self.assertIn('invalid instruction', result['compile_error'])
            compile_error.assert_awaited_once()
            close.assert_called_once()

    def test_built_in_search_runs_the_agent_with_lidar_and_records_a_scored_photo(self):
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            args = ['mission', '--backend', 'local', '--record', '--output', out]
            with patch.dict(sys.modules, {'airsim': None, 'benchmark': None}):
                code = main(args)
            result = json.loads((Path(out) / 'round_01.json').read_text(encoding='utf-8'))
            self.assertEqual(code, 0, result.get('error') or result.get('evaluator_report'))
            self.assertEqual(result['backend'], 'local')
            self.assertTrue(result['evaluator_report']['correct_photo'])
            self.assertTrue(result['evaluator_report']['landed'])
            self.assertGreater(result['lidar_scans'], 3)
            directory = Path(result['memory'])
            summary = json.loads((directory / 'overview.json').read_text(encoding='utf-8'))
            self.assertGreaterEqual(summary['keyframes'], 8)
            self.assertTrue(list((directory / 'photos').glob('*.jpg')))
            self.assertTrue((directory / 'rec' / 'frames.jsonl').stat().st_size)

    def test_scorer_rejects_distant_wrong_and_clipped_photos(self):
        photo = dict(observer_pose_m=(0, 0, 1), heading_rad=0, box_1000=[400, 400, 600, 600])
        self.assertTrue(photo_matches(photo, (2, 0, 1), 2.5))
        self.assertFalse(photo_matches(photo, (2.6, 0, 1), 2.5))
        self.assertFalse(photo_matches(photo, (2, 1, 1), 2.5))
        self.assertFalse(photo_matches(photo, (-2, 0, 1), 2.5))
        self.assertFalse(photo_matches(dict(photo, box_1000=[0, 0, 900, 900]), (2, 0, 1), 2.5))

    def test_formation_requires_continuous_hold_inside_bounds_without_contact(self):
        case = indoor_case('indoor_encirclement', 'encircle')
        env = IndoorBenchmark(None, case, None)
        env.floor = 0
        origin = (0, 0, -0.4)
        ok = [(0, -2, -1.5), (0, 2, -1.5)]
        for t, positions in [(1, ok), (3, ok), (3.1, [(0, -2, -1.5), (0, -1.8, -1.5)]), (4, ok), (6, ok)]:
            env.elapsed = t
            env._formation(positions, origin)
        self.assertFalse(env.result()['success'])
        env.elapsed = 7
        env._formation(ok, origin)
        self.assertTrue(env.result()['success'])
        env.collided = True
        self.assertFalse(env.result()['success'])

    def test_live_lidar_changes_navigation_and_clears_removed_obstacles(self):
        scene = LocalScene('nav-test', 0)
        scene.start()
        scene.positions['sim-a'][2] = -1.2
        vmap = VoxelMap((0, 0))
        planner = GridPlanner(vmap)

        def scan():
            cloud = scene.getLidarData('Lidar', 'sim-a').point_cloud
            vmap.integrate(np.array([0, 0, 1.32]), cloud * np.array([1, -1, -1]) + np.array([0, 0, 1.32]))
            return planner.grid(1.0, 1.6)

        start, goal = (0.0, 0.0), (6.0, 0.0)
        self.assertTrue(planner.line_free(start, goal, scan()))
        scene.cube = (3, 0)
        for _ in range(4):
            blocked = scan()
        self.assertFalse(planner.line_free(start, goal, blocked))
        self.assertGreater(len(planner.plan(start, goal, blocked)), 2)
        scene.cube = None
        for _ in range(10):
            clear = scan()
        self.assertFalse(clear[planner.ij((2.7, 0))])

    def test_mismatched_case_and_missing_external_assets_return_failure(self):
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(['encircle', '--backend', 'local', '--case', 'indoor_toolbox_search', '--output', out]),
                1,
            )
            self.assertEqual(
                main(
                    [
                        'nav-test',
                        '--backend',
                        'wrp',
                        '--port',
                        '1',
                        '--case',
                        'does_not_exist',
                        '--output',
                        out,
                    ]
                ),
                1,
            )
            result = json.loads((Path(out) / 'round_01.json').read_text(encoding='utf-8'))
            self.assertIn('--backend local', result['error'])
            self.assertEqual(result['backend'], 'wrp')

    def test_external_root_restores_working_directory_and_reports_each_round(self):
        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / 'benchmark' / 'cases').mkdir(parents=True)

            async def fake(args):
                self.assertEqual(Path.cwd(), root)
                return {'success': True}

            with patch('uav_agent.airsim_run.nav_test', side_effect=fake):
                code = main(
                    ['nav-test', '--port', '1', '--benchmark-root', tmp, '--output', tmp, '--rounds', '2']
                )
            self.assertEqual(code, 0)
            self.assertEqual(Path.cwd(), old)
            self.assertEqual(len(list(root.glob('round_*.json'))), 2)

    def test_direct_rpc_uses_simulated_vehicle_spawn_offsets_and_restores_scene(self):
        module = Mock()
        client = module.MultirotorClient.return_value
        client.listVehicles.return_value = ['robot']
        client.getSettingsString.return_value = json.dumps(
            {
                'SimMode': 'Multirotor',
                'Vehicles': {
                    'robot': {
                        'VehicleType': 'SimpleFlight',
                        'X': 3,
                        'Sensors': {'Lidar': {'Enabled': True, 'DataFrame': 'SensorLocalFrame'}},
                    }
                },
            }
        )
        vec = SimpleNamespace(x_val=1, y_val=0, z_val=0, w_val=1)
        client.getMultirotorState.return_value.kinematics_estimated = SimpleNamespace(
            position=vec, linear_velocity=vec, orientation=vec
        )
        client.simGetImages.return_value = [
            SimpleNamespace(width=2, height=1, image_data_uint8=b'frame'),
            SimpleNamespace(width=2, height=1, image_data_float=[1.0, 2.0]),
        ]
        with patch.dict(sys.modules, {'airsim': module}):
            scene = RpcScene('nav-test', 41451, math.radians(-18), None)
            scene.start()
            self.assertEqual(scene.state('robot')['position'], [4, 0, 0])
            scene.act({'robot': {'type': 'Hover'}})
            client.hoverAsync.assert_called_once_with(vehicle_name='robot')
            self.assertEqual(scene.image('robot')['depth_m'].tolist(), [[1, 2]])
            scene.close()
            self.assertEqual(client.reset.call_count, 2)
            client.listVehicles.return_value = []
            with self.assertRaisesRegex(ValueError, 'dedicated AirSim'):
                scene.start()
            self.assertEqual(client.reset.call_count, 2)
