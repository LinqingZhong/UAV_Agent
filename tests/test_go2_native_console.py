"""A desktop observes native Go2 tasks without becoming their watchdog."""

import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from robot_sdk.agent_console import AgentConsole
from robot_sdk.client import RobotClientError
from robot_sdk.survey_map import SavedMap


def wait_for(check, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError('native observer did not reach expected state')


class Client:
    def __init__(self):
        self.calls = []
        self.task = None
        self.online = True
        self.operator = Mock(side_effect=AssertionError('desktop must not own native task'))

    def health(self):
        return dict(autonomy_api=1)

    def _json(self, method, path, body=None):
        self.calls.append((method, path, body))
        if not self.online:
            raise RobotClientError('offline')
        if path == '/autonomy':
            if self.task is None:
                self.task = dict(
                    task_id=body['request_id'],
                    status='running',
                    phase='exploring',
                    updated_at=1,
                    stopped=False,
                )
        elif path.endswith('/cancel'):
            self.task.update(status='cancelled', stopped=True)
        return dict(task=dict(self.task))

    def _request(self, method, path):
        self.calls.append((method, path, None))
        if path.endswith('/map'):
            points = np.asarray([[i * 0.1, j * 0.1, 0.7] for i in range(15) for j in range(10)])
            return SavedMap('d' * 32, 'GO2-01', 'world', points, frozenset({(0, 0, 1)})).encode(), {}
        raise AssertionError('unexpected artifact')


class NativeConsoleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.client = Client()
        self.device = SimpleNamespace(
            id='GO2-01',
            provider='go2',
            lock=threading.RLock(),
            agent_run=None,
            linked=True,
            sdk=True,
            state={'localisation_ok': True},
            jogging=False,
            job=None,
            _poll=Mock(),
            link=SimpleNamespace(host='127.0.0.1', port=1, token='fixture', min_takeoff_battery=0.25),
        )
        self.fleet = SimpleNamespace(devices={self.device.id: self.device})
        self.profile = SimpleNamespace(device=self.device.id, ground=True, directory=self.root / 'maps')
        self.compile = patch(
            'uav_agent.go2_onboard.build_onboard_settings',
            side_effect=lambda profile, text, key: dict(
                request_id=key, map_name='room', distance_budget_m=200
            ),
        )
        self.compile.start()
        self.addCleanup(self.compile.stop)
        self.console = self.make_console()
        self.addCleanup(lambda: self.console.close())
        self.session = self.console.create([self.device.id])['id']

    def make_console(self):
        return AgentConsole(
            self.fleet,
            ['fixture'],
            self.root,
            load_profile=lambda *args: self.profile,
            client_factory=lambda *args, **kwargs: self.client,
        )

    def start(self):
        run = self.console.submit(self.session, self.device.id, '全局建图，返回起点', uuid.uuid4().hex)
        wait_for(lambda: self.client.task is not None)
        return run['id']

    def test_native_task_needs_no_browser_presence_or_desktop_operator_lease(self):
        key = self.start()
        self.assertEqual(self.console._presence(key), {'ok': True, 'native': True})
        self.client.operator.assert_not_called()
        self.client.task.update(status='completed', stopped=True)
        result = wait_for(
            lambda: (r if not r['acquired'] else None) if (r := self.console._updated_run(key)) else None
        )
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['native_task'], key)
        self.assertFalse(any(path.endswith('/cancel') for _, path, _ in self.client.calls))

    def test_network_loss_is_observer_detachment_and_reconnect_only_queries_existing_task(self):
        key = self.start()
        self.client.online = False
        wait_for(lambda: not self.console.controls[key].worker.is_alive())
        run = self.console._updated_run(key)
        self.assertIsNone(run['intent'])
        self.assertEqual(run['acquired'], 1)
        self.client.online = True
        self.client.task.update(status='completed', stopped=True, map_file='native.uavmap')
        wait_for(lambda: not self.console._updated_run(key)['acquired'])
        self.assertTrue(list(self.profile.directory.glob('*.uavmap')))
        self.assertEqual(sum(path == '/autonomy' for _, path, _ in self.client.calls), 1)
        self.client.operator.assert_not_called()

    def test_host_close_and_restart_preserve_task_and_never_manufacture_a_stop_intent(self):
        key = self.start()
        self.console.close()
        self.assertFalse(any(path.endswith('/cancel') for _, path, _ in self.client.calls))
        self.console = self.make_console()
        run = self.console._updated_run(key)
        self.assertEqual(run['native_task'], key)
        self.assertIsNone(run['intent'])
        self.assertEqual(run['acquired'], 1)
        self.console._reconcile_native(run)
        self.assertEqual(sum(path == '/autonomy' for _, path, _ in self.client.calls), 1)
        self.client.operator.assert_not_called()

    def test_explicit_stop_cancels_native_task_using_its_id(self):
        key = self.start()
        self.console.interrupt(key, 'stop')
        wait_for(lambda: not self.console._updated_run(key)['acquired'])
        self.assertTrue(any(path == '/autonomy/' + key + '/cancel' for _, path, _ in self.client.calls))
        self.client.operator.assert_not_called()


if __name__ == '__main__':
    unittest.main()
