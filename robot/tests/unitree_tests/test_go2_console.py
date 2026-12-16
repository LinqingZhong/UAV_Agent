"""Keep the Go2 task console and mixed-fleet command formats separate from OWL."""

import json
import threading
import unittest
from http.client import HTTPConnection
from unittest.mock import Mock

from robot_sdk.fleet import ConsoleServer, Fleet, Go2Device
from robot_sdk.fleet_transport import LOOPBACK


class ConsoleIntegrationTest(unittest.TestCase):
    def test_only_go2_receives_ground_control_fields(self):
        fleet = Fleet.__new__(Fleet)
        owl = Mock()
        go2 = Mock(spec=Go2Device)
        fleet.devices = {'owl': owl, 'dog': go2}
        axes = [1, 0, 0, 0]
        ids = ['owl', 'dog']
        commands = fleet._device_commands(
            {'action': 'jog', 'ids': ids, 'seq': 11, 'axes': axes, 'gesture': 10}
        )
        self.assertEqual(commands, [(owl, 'jog', (11, axes)), (go2, 'jog', (11, axes, 10))])
        commands = fleet._device_commands(
            {'action': 'waypoint', 'ids': ids, 'offset': [0.3, 0, 0], 'task_id': 'go2-preview'}
        )
        self.assertEqual(commands[0], (owl, 'waypoint', {'dx': 0.3, 'dy': 0, 'dz': 0, 'frame': 'body'}))
        self.assertEqual(commands[1][:2], (go2, 'go2_route'))
        self.assertEqual(commands[1][2]['execution'], 'preview')
        self.assertEqual(commands[1][2]['task_id'], 'go2-preview')

    def test_go2_preview_and_owl_agent_use_separate_handlers(self):
        fleet, agent = Mock(), Mock()
        fleet.state.return_value = []
        agent.snapshot.return_value = {'live_watch': True}
        agent.submit.return_value = {'skills': ['find']}
        agent.api.return_value = {'sessions': []}
        with ConsoleServer(0, fleet, None, {}, agent=agent) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:

                def request(method, path, data=None):
                    connection = HTTPConnection(LOOPBACK, server.server_port, timeout=3)
                    try:
                        body = json.dumps(data) if data is not None else None
                        connection.request(method, path, body, {'Content-Type': 'application/json'})
                        response = connection.getresponse()
                        return response.status, json.loads(response.read())
                    finally:
                        connection.close()

                self.assertEqual(request('GET', '/api/agent'), (200, {'sessions': []}))
                self.assertNotIn('agent', request('GET', '/api/fleet')[1])
                server.agent_only = True
                self.assertTrue(request('GET', '/api/fleet')[1]['agent']['live_watch'])
                self.assertEqual(
                    request('POST', '/api/agent', {'action': 'preview'}), (200, {'skills': ['find']})
                )
                self.assertEqual(request('POST', '/api/action', {})[0], 400)
                fleet.batch.assert_not_called()
                agent.api.assert_called_once()
                agent.submit.assert_called_once_with({'action': 'preview'})
            finally:
                server.shutdown()
                thread.join()
