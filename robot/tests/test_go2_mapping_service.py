"""Onboard passive capture routes, permissions and exclusive task admission."""

import http.client
import json
import threading
import unittest
from unittest.mock import Mock

from robot_sdk.go2.service import Go2HTTPServer, Handler


class MappingRoutes(unittest.TestCase):
    def setUp(self):
        self.server = server = Go2HTTPServer(('127.0.0.1', 0), Handler)
        self.master = 'master'
        self.readonly = 'r' * 32
        server.token = self.master
        server.sessions = {self.readonly: False}
        server.session_lock = threading.Lock()
        server.work_lock = threading.Lock()
        server.done = threading.Event()
        server.control = Mock(allow_motion=True, owner=None, current=None)
        server.control.state.return_value = dict(motion_ready=True)
        self.key = 'a' * 32
        self.mapping = dict(mapping_id=self.key, status='capturing', frames=5)
        server.mapping = Mock(active=None)
        server.mapping.status.return_value = self.mapping
        server.mapping.start.return_value = self.mapping
        server.mapping.snapshot.return_value = dict(manifest=self.mapping, map={'fixture': True})
        server.mapping.finish.return_value = dict(self.mapping, status='saved')
        server.mapping.discard.return_value = dict(self.mapping, status='discarded')
        server.autonomy = Mock(active=None)
        server.autonomy.status.side_effect = ValueError('no task')
        self.thread = threading.Thread(target=server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def request(self, path, body=None, *, token=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=2)
        self.addCleanup(connection.close)
        headers = {'Authorization': 'Bearer ' + (token or self.readonly)}
        if body is not None:
            headers['Content-Type'] = 'application/json'
        connection.request(
            'GET' if body is None else 'POST', path, json.dumps(body) if body is not None else None, headers
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    def test_readonly_capture_start_and_download_never_grant_movement(self):
        self.assertEqual(self.request('/mapping', {})[0], 200)
        self.assertEqual(self.request('/mapping/' + self.key + '/snapshot')[1]['map'], {'fixture': True})
        self.assertEqual(self.request('/mapping/' + self.key + '/map')[1], {'fixture': True})
        self.assertEqual(self.request('/velocity', dict(vx=1))[0], 400)
        self.server.control.submit.assert_not_called()
        self.server.control.operator.assert_not_called()
        state = self.request('/state')[1]['state']
        self.assertFalse(state['motion_ready'])
        self.assertEqual(state['motion_blocked'], '只读连接')
        self.assertEqual(state['native_mapping']['mapping_id'], self.key)

    def test_readonly_state_preserves_the_controller_release_fault(self):
        fault = 'Stop or release unconfirmed: Go2 control release failed (code 3104, 0.453 s)'
        self.server.control.state.return_value = dict(
            allow_motion=True, motion_ready=False, motion_active=False, motion_blocked=fault
        )
        state = self.request('/state')[1]['state']
        self.assertFalse(state['allow_motion'])
        self.assertFalse(state['motion_ready'])
        self.assertFalse(state['motion_active'])
        self.assertEqual(state['motion_blocked'], fault)
        self.server.control.operator.assert_not_called()

    def test_detaching_an_observer_preserves_capture_and_finish_is_explicit(self):
        self.assertEqual(self.request('/session/revoke', {})[0], 200)
        self.server.mapping.close.assert_not_called()
        self.server.mapping.finish.assert_not_called()
        code, data = self.request('/mapping/' + self.key + '/finish', {'name': 'Room'}, token=self.master)
        self.assertEqual(code, 200)
        self.assertEqual(data['mapping']['status'], 'saved')
        self.server.mapping.finish.assert_called_once_with(self.key, 'Room')

    def test_capture_and_autonomy_cannot_replace_each_other(self):
        self.server.mapping.active = {'id': self.key}
        self.assertEqual(self.request('/autonomy', {}, token=self.master)[0], 400)
        self.server.autonomy.start.assert_not_called()
        self.server.mapping.active = None
        self.server.autonomy.active = {'id': 'b' * 32}
        self.assertEqual(self.request('/mapping', {}, token=self.master)[0], 400)
        self.server.mapping.start.assert_not_called()

    def test_capturing_blocks_idle_upgrade_and_shutdown_closes_admission(self):
        self.assertTrue(self.request('/health')[1]['mapping_active'])
        self.server.mapping.active = {'id': self.key}
        self.assertEqual(self.request('/lifecycle/shutdown', {}, token=self.master)[0], 400)
        self.assertFalse(self.server.done.is_set())
        self.server.mapping.active = None
        self.assertEqual(self.request('/lifecycle/shutdown', {}, token=self.master)[0], 200)
        self.assertEqual(self.request('/mapping', {})[0], 400)
        self.server.mapping.start.assert_not_called()

    def test_artifact_ids_and_authentication_are_checked(self):
        self.assertEqual(self.request('/mapping/../snapshot')[0], 400)
        self.assertEqual(self.request('/mapping/' + self.key + '/other')[0], 400)
        self.assertEqual(self.request('/mapping', token='unknown')[0], 401)


if __name__ == '__main__':
    unittest.main()
