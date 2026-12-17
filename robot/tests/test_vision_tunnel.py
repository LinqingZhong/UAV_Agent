import socket
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from robot_sdk.fleet_transport import LOOPBACK, local_port
from robot_sdk.inventory import DEFAULT_CONFIG, configuration
from robot_sdk.vision_tunnel import configured_tunnel


class VisionTunnelTests(unittest.TestCase):
    def setUp(self):
        self.config = configuration(DEFAULT_CONFIG)
        self.settings = self.config['cloud_vision_tunnel']
        self.settings['local_port'] = local_port()
        cloud = dict(base_url=f'http://{LOOPBACK}:{self.settings["local_port"]}/v1', model='test')
        self.profiles = {
            'A': SimpleNamespace(vision_configs={'cloud_vision': {'cloud_vision': cloud}}),
            'B': SimpleNamespace(vision_configs={'edge': {}}),
        }
        self.tunnel = configured_tunnel(self.config, self.profiles)

    def test_only_manages_configured_loopback_profiles(self):
        self.assertIsNone(configured_tunnel({}, self.profiles))
        self.assertIsNone(configured_tunnel(self.config, {'B': self.profiles['B']}))
        self.assertIsNone(self.tunnel.status('B'))
        self.assertIn(f'{LOOPBACK}:{self.tunnel.port}:{LOOPBACK}:18000', self.tunnel.command)
        self.assertIn('StrictHostKeyChecking=yes', self.tunnel.command)
        self.settings['enabled'] = False
        self.assertIsNone(configured_tunnel(self.config, self.profiles))

    def test_windows_connect_timeout_checks_whether_port_is_free(self):
        with patch('http.client.HTTPConnection.connect', side_effect=TimeoutError):
            self.assertIsNone(self.tunnel._probe())
            with socket.socket() as listener:
                listener.bind((LOOPBACK, self.tunnel.port))
                listener.listen()
                self.assertEqual(self.tunnel._probe(), frozenset())

    def test_reuses_existing_model_without_owning_listener(self):
        with (
            patch.object(self.tunnel, '_probe', return_value={'test'}),
            patch.object(self.tunnel._stop, 'wait', side_effect=lambda _: self.tunnel._stop.set() or True),
            patch('subprocess.Popen') as launch,
        ):
            self.tunnel._run()
        self.assertEqual(self.tunnel.status('A'), 'ready')
        launch.assert_not_called()

    def test_reconnects_after_loss_and_only_stops_its_own_process(self):
        first, second = Mock(), Mock()
        first.poll.return_value = None
        second.poll.return_value = None
        results = iter([None, {'test'}, None, {'test'}])

        def wait(_):
            if self.tunnel.status('A') == 'ready':
                if first.poll.return_value is None:
                    first.poll.return_value = 255
                else:
                    self.tunnel._stop.set()
                return True
            return False

        with (
            patch.object(self.tunnel, '_probe', side_effect=results),
            patch.object(self.tunnel._stop, 'wait', side_effect=wait),
            patch('subprocess.Popen', side_effect=[first, second]) as launch,
        ):
            self.tunnel._run()
        self.assertEqual(launch.call_count, 2)
        first.terminate.assert_not_called()
        second.terminate.assert_called_once()
