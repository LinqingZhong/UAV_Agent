import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from robot_sdk.fleet import (
    SURVEY_API_VERSION,
    ConsoleServer,
    Device,
    Fleet,
    agent_profile_paths,
    sdk_cli,
    validated_specs,
)
from robot_sdk.fleet_transport import FleetError
from robot_sdk.inventory import DEFAULT_CONFIG, configuration


class WifiAssignmentTest(unittest.TestCase):
    def setUp(self):
        self.adapters = {
            'first': {'ifIndex': 13, 'PermanentAddress': 'A047D760EECC'},
            'second': {'ifIndex': 22, 'PermanentAddress': '6C1FF7FA7458'},
            'internet': {'ifIndex': 14, 'PermanentAddress': '9C67D6E7A595'},
        }
        self.add_patch('physical_adapters').return_value = self.adapters
        self.status = self.add_patch('wifi_status')
        self.status.return_value = {
            'Wi-Fi 6': {'guid': 'FIRST', 'ssid': 'owl-first'},
            'Wi-Fi 3': {'guid': 'second', 'ssid': 'owl-second'},
            'Internet': {'guid': 'internet', 'ssid': 'internet'},
        }
        self.add_patch('os', SimpleNamespace(name='nt'))
        self.relay = self.add_patch('Relay')
        self.relay.return_value.server_address = ('127.0.0.1', 45000)
        self.associate = self.add_patch('associate_wifi')
        self.add_patch('OwlLink._remote').return_value = 'test-host\nverified-hotspot\n'
        self.specs = [
            {'id': 'OWL-01', 'ssid': 'owl-first', 'auto_interface': True},
            {'id': 'OWL-02', 'ssid': 'owl-second', 'auto_interface': True},
        ]

    def add_patch(self, name, *args):
        patcher = patch(f'robot_sdk.fleet_transport.{name}', *args)
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def fleet(self, specs=None, **kwargs):
        fleet = Fleet(specs or self.specs, **kwargs)
        self.addCleanup(fleet.close)
        return fleet

    @staticmethod
    def connect(fleet, device, on=True):
        return fleet.batch({'action': 'connect', 'ids': [device], 'on': on})[0]

    def test_reconnect_follows_renamed_replaced_and_swapped_adapters(self):
        fleet = self.fleet()
        first = self.status.return_value.pop('Wi-Fi 6')
        self.status.return_value['Wi-Fi 5'] = first
        self.assertTrue(self.connect(fleet, 'OWL-01')['ok'])
        self.assertEqual(fleet.devices['OWL-01'].view()['interface'], 'Wi-Fi 5')
        self.relay.assert_called_with('192.168.2.20', 22, 13)

        self.assertTrue(self.connect(fleet, 'OWL-01', False)['ok'])
        self.status.return_value['Wi-Fi 6'] = self.status.return_value.pop('Wi-Fi 5')
        self.assertTrue(self.connect(fleet, 'OWL-01')['ok'])
        self.assertEqual(fleet.devices['OWL-01'].view()['interface'], 'Wi-Fi 6')

        self.assertTrue(self.connect(fleet, 'OWL-01', False)['ok'])
        self.adapters.pop('first')
        self.adapters['new'] = {'ifIndex': 33, 'PermanentAddress': '123456789012'}
        self.status.return_value.pop('Wi-Fi 6')
        self.status.return_value['New Wi-Fi'] = {'guid': 'new', 'ssid': 'owl-second'}
        self.status.return_value['Wi-Fi 3']['ssid'] = 'owl-first'
        self.assertTrue(self.connect(fleet, 'OWL-01')['ok'])
        self.assertEqual(fleet.devices['OWL-01'].view()['interface'], 'Wi-Fi 3')
        self.relay.assert_called_with('192.168.2.20', 22, 22)
        result, device = sdk_cli(fleet, 'OWL-02')
        self.assertTrue(result['ok'], result)
        self.assertEqual(device['interface'], 'New Wi-Fi')
        self.relay.assert_called_with('192.168.2.20', 22, 33)
        self.associate.assert_not_called()

    def test_shortage_does_not_block_the_matched_owl(self):
        self.status.return_value.pop('Wi-Fi 3')
        fleet = self.fleet()
        self.assertTrue(self.connect(fleet, 'OWL-01')['ok'])

        result = self.connect(fleet, 'OWL-02')
        self.assertFalse(result['ok'])
        for message in ('需要 2 张，可用 1 张', '未分配设备：OWL-02', 'owl-second'):
            self.assertIn(message, result['error'])
        cli_result, _ = sdk_cli(fleet, 'OWL-02')
        self.assertEqual(cli_result, result)
        self.assertTrue(fleet.devices['OWL-01'].linked)
        self.relay.assert_called_once()
        self.associate.assert_not_called()

    def test_idle_adapter_reports_missing_hotspot_without_shortage(self):
        del self.status.return_value['Wi-Fi 3']['ssid']
        result = self.connect(self.fleet(), 'OWL-02')
        self.assertFalse(result['ok'])
        self.assertIn('请在 Windows 中连接该热点后重试', result['error'])
        self.assertNotIn('无线网卡不足', result['error'])
        self.relay.assert_not_called()
        self.associate.assert_not_called()

    def test_duplicate_hotspot_lists_the_conflicting_adapters(self):
        self.status.return_value['Wi-Fi 3']['ssid'] = 'owl-first'
        result = self.connect(self.fleet(), 'OWL-01')
        self.assertFalse(result['ok'])
        self.assertIn('Wi-Fi 3、Wi-Fi 6', result['error'])
        self.assertIn('请只保留一张网卡', result['error'])
        self.relay.assert_not_called()

    def test_reserved_adapter_alias_and_permanent_mac_are_excluded(self):
        self.status.return_value['Internet']['ssid'] = 'owl-first'
        self.status.return_value['Wi-Fi 3']['ssid'] = 'owl-first'
        fleet = self.fleet(protected_interfaces=['WI-FI 3'], protected_interface_macs=['9c:67:d6:e7:a5:95'])
        self.assertTrue(self.connect(fleet, 'OWL-01')['ok'])
        self.relay.assert_called_once_with('192.168.2.20', 22, 13)

    def test_legacy_explicit_alias_keeps_its_association_behavior(self):
        self.add_patch('interface_index').return_value = 22
        spec = {'id': 'OWL-02', 'ssid': 'owl-second', 'interface': 'Wi-Fi 3', 'profile': 'saved-profile'}
        self.assertTrue(self.connect(self.fleet([spec]), 'OWL-02')['ok'])
        self.associate.assert_called_once_with('Wi-Fi 3', 'owl-second', 'saved-profile')
        self.relay.assert_called_once_with('192.168.2.20', 22, 22)

    def test_duplicate_automatic_ssids_are_rejected(self):
        self.specs[1]['ssid'] = 'owl-first'
        with self.assertRaisesRegex(FleetError, '唯一的热点 SSID'):
            validated_specs(self.specs)


class ConsoleServerTest(unittest.TestCase):
    def test_default_inventory_enables_agent_profiles_without_extra_flags(self):
        config = configuration(DEFAULT_CONFIG)
        paths = agent_profile_paths(DEFAULT_CONFIG, config, [])
        expected = {'OWL-01', 'OWL-02'}
        self.assertEqual({configuration(path)['robots'][0]['id'] for path in paths}, expected)
        self.assertEqual(agent_profile_paths(None, config, []), [])
        self.assertEqual(
            agent_profile_paths(DEFAULT_CONFIG, config, [Path('override.json')]), [Path('override.json')]
        )
        with self.assertRaisesRegex(ValueError, 'agent_profiles'):
            agent_profile_paths(DEFAULT_CONFIG, {'agent_profiles': 'incorrect'}, [])

    def test_root_console_config_alias_and_missing_custom_config(self):
        root = Path(__file__).resolve().parents[2]
        env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONPATH': str(root / 'robot')}
        with ConsoleServer(0, Mock(), None, {}) as server:
            command = [sys.executable, '-m', 'robot_sdk.fleet', '--port', str(server.server_port), '--config']
            default = subprocess.run(
                command + ['fleet.json'],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                encoding='utf-8',
                timeout=10,
            )
            self.assertEqual(default.returncode, 1, default.stderr)
            self.assertIn(f'127.0.0.1:{server.server_port}', default.stderr)
            with tempfile.TemporaryDirectory() as temp:
                missing_path = Path(temp) / 'fleet.json'
                missing = subprocess.run(
                    command + [str(missing_path)],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    timeout=10,
                )
            self.assertEqual(missing.returncode, 2, missing.stderr)
            self.assertIn(str(missing_path), missing.stderr)
            self.assertNotIn('Traceback', missing.stderr)

    def test_a_second_console_cannot_bind_the_same_loopback_port(self):
        with ConsoleServer(0, Mock(), None, {}) as server:
            with self.assertRaises(OSError):
                ConsoleServer(server.server_port, Mock(), None, {}).server_close()
            with socket.socket() as legacy:
                legacy.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                with self.assertRaises(OSError):
                    legacy.bind(('127.0.0.1', server.server_port))
            result = subprocess.run(
                [sys.executable, '-m', 'robot_sdk.fleet', '--demo', '--port', str(server.server_port)],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                encoding='utf-8',
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
                timeout=10,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(f'127.0.0.1:{server.server_port}', result.stderr)
            self.assertNotIn('Traceback', result.stderr)

    def test_an_incompatible_survey_request_does_not_run_the_action(self):
        fleet = Mock()
        fleet.survey.view.return_value = {}
        with ConsoleServer(0, fleet, None, {}) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                with urlopen(base + '/api/survey', timeout=2) as response:
                    self.assertEqual(json.load(response)['api_version'], SURVEY_API_VERSION)
                request = Request(
                    base + '/api/survey/action',
                    data=b'{"action":"start","device":"OWL-01"}',
                    headers={'Content-Type': 'application/json', 'X-Survey-API-Version': '999'},
                )
                with self.assertRaises(HTTPError) as response:
                    urlopen(request, timeout=2)
                self.assertEqual(response.exception.code, 409)
                fleet.survey.start.assert_not_called()
                request.add_header('X-Survey-API-Version', str(SURVEY_API_VERSION))
                with urlopen(request, timeout=2) as response:
                    self.assertEqual(json.load(response)['api_version'], SURVEY_API_VERSION)
                fleet.survey.start.assert_called_once_with('OWL-01')
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_running_server_keeps_its_assets_and_reports_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            page = root / 'multi.html'
            page.write_bytes(b'page served when the process started')
            fleet = Mock()
            fleet.state.return_value = []
            with patch.multiple(
                'robot_sdk.fleet', WEB=root, FILES={'/multi.html': ('multi.html', 'text/html')}
            ):
                with ConsoleServer(0, fleet, None, {}) as server:
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    base = f'http://127.0.0.1:{server.server_port}'
                    try:
                        with urlopen(base + '/api/fleet', timeout=2) as response:
                            self.assertFalse(json.load(response)['source_changed'])
                        previous = page.stat()
                        page.write_bytes(b'page from a newer checkout')
                        os.utime(page, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000))
                        with urlopen(base + '/api/fleet', timeout=2) as response:
                            self.assertTrue(json.load(response)['source_changed'])
                        with urlopen(base + '/multi.html', timeout=2) as response:
                            self.assertEqual(response.read(), b'page served when the process started')
                    finally:
                        server.shutdown()
                        thread.join(timeout=2)


class DevicePollTest(unittest.TestCase):
    def device(self):
        device = Device({'id': 'OWL-02', 'provider': 'http'}, '#4660aa')
        device.link = Mock()
        device.link.transport_lost.return_value = False
        device.linked = device.sdk = True
        return device

    def test_timeout_clears_after_successful_telemetry_without_reenabling_control(self):
        device = self.device()
        device.enabled = device.jogging = True
        state = {'mode': 'AUTO.LOITER', 'battery_fraction': 0.68}
        device.link.request.side_effect = [FleetError('SDK 无响应 · timed out'), {'state': state}]

        device._poll(force=True)
        self.assertIsNone(device.state)
        self.assertIn('timed out', device.poll_error)
        self.assertFalse(device.enabled)
        self.assertFalse(device.jogging)

        device._poll(force=True)
        self.assertEqual(device.state, state)
        self.assertEqual(device.poll_error, '')
        self.assertEqual(device.note, '')
        self.assertFalse(device.enabled)
        self.assertFalse(device.jogging)

    def test_recovery_preserves_a_separate_action_error(self):
        device = self.device()
        device.note = '起飞需要在地面且未解锁'
        device.poll_error = 'SDK 无响应 · timed out'
        device.link.request.return_value = {'state': {'landed_state': 1}}

        device._poll(force=True)

        self.assertEqual(device.poll_error, '')
        self.assertEqual(device.note, '起飞需要在地面且未解锁')

    def test_tunnel_failure_replaces_the_previous_timeout(self):
        device = self.device()
        device.poll_error = 'SDK 无响应 · timed out'
        device.link.transport_lost.return_value = True

        device._poll(force=True)

        self.assertEqual(device.poll_error, '')
        self.assertIn('SSH 转发已断开', device.note)
        self.assertFalse(device.linked)


class FleetSdkCliTest(unittest.TestCase):
    def test_requires_configured_backend_before_starting(self):
        device = Mock(sdk=False, link=SimpleNamespace(configured_backend='native'))
        device.view.return_value = {'online': False, 'backend': None}
        fleet = Mock(devices={'OWL-02': device})
        fleet.batch.return_value = [{'id': 'OWL-02', 'ok': True}]

        result, _ = sdk_cli(fleet, 'OWL-02', start=True, require_backend='ego_planner')

        self.assertFalse(result['ok'])
        self.assertIn('native', result['error'])
        fleet.batch.assert_called_once_with({'action': 'connect', 'ids': ['OWL-02'], 'on': True})

    def test_stop_uses_the_existing_fleet_sdk_switch(self):
        device = Mock(sdk=True)
        device.view.return_value = {'online': True, 'backend': 'ego_planner'}
        fleet = Mock(devices={'OWL-02': device})
        fleet.batch.side_effect = [
            [{'id': 'OWL-02', 'ok': True}],
            [{'id': 'OWL-02', 'ok': False, 'error': 'aircraft is armed'}],
        ]

        result, _ = sdk_cli(fleet, 'OWL-02', start=False)

        self.assertFalse(result['ok'])
        fleet.batch.assert_called_with({'action': 'sdk', 'ids': ['OWL-02'], 'on': False})
