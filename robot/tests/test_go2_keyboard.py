"""Manual keyboard requests share the fleet's authoritative command admission."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from robot_sdk.fleet import Device, Fleet


class Go2KeyboardAdmissionTest(unittest.TestCase):
    def setUp(self):
        device = self.device = Device({'id': 'GO2-01', 'provider': 'http'}, '#087d70')
        device.provider = 'go2'
        device.link = Mock()
        device.link.axes = frozenset(('x', 'y', 'yaw'))
        device.link.capabilities = frozenset(('velocity', 'waypoint'))
        device.link.can_move.return_value = True
        device.linked = device.sdk = device.enabled = True
        device.state = {'localisation_ok': True}
        device._poll = Mock()
        self.survey = SimpleNamespace(control=None, moving=False)
        self.fleet = Fleet.__new__(Fleet)
        self.fleet.devices = {device.id: device}
        self.fleet.ground_surveys = {device.id: self.survey}
        self.fleet.pool = SimpleNamespace(map=lambda function, items: map(function, items))

    def action(self, action='jog', seq=1):
        data = dict(action=action, ids=[self.device.id], seq=seq)
        if action == 'jog':
            data['axes'] = [1, 0, 0, 0]
        return self.fleet.batch(data)[0]

    def test_agent_and_both_navigation_modes_reject_manual_jog_on_server(self):
        for mode in ('agent', 'autonomous_survey', 'map_goal'):
            with self.subTest(mode=mode):
                self.device.agent_run = 'busy' if mode == 'agent' else None
                self.survey.control = object() if mode == 'autonomous_survey' else None
                self.survey.moving = mode == 'map_goal'
                self.assertFalse(self.action()['ok'])
                self.device.link.request.assert_not_called()

    def test_release_fences_an_older_delayed_positive_request(self):
        self.assertTrue(self.action(seq=1)['ok'])
        self.assertTrue(self.device.jogging)
        self.assertTrue(self.action('release', seq=3)['ok'])
        self.assertFalse(self.device.jogging)
        self.assertEqual(self.device.link.request.call_args.args[0], '/goal/stop')
        calls = self.device.link.request.call_count
        self.assertTrue(self.action(seq=2)['ok'])
        self.assertFalse(self.device.jogging)
        self.assertEqual(self.device.link.request.call_count, calls)

    def test_unlocked_manual_capture_can_jog_with_bounded_deadline(self):
        self.survey.capture = object()
        self.assertTrue(self.action()['ok'])
        path, data = self.device.link.request.call_args.args
        self.assertEqual(path, '/velocity')
        self.assertEqual(data['timeout_s'], 0.6)
        self.assertEqual(data['vx'], 0.30)
        self.assertEqual(data['frame'], 'body')

    def test_manual_turn_respects_the_configured_go2_limit(self):
        self.device.state['motion_limits'] = {'max_yaw_rate_rad_s': 0.45}
        self.fleet.batch(dict(action='jog', ids=[self.device.id], seq=1, axes=[0, 0, 0, 1]))
        self.assertEqual(self.device.link.request.call_args.args[1]['yaw_rate'], 0.45)


if __name__ == '__main__':
    unittest.main()
