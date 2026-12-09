import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from robot_sdk.fleet import Fleet
from robot_sdk.fleet_transport import FleetError


class FleetBatchTest(unittest.TestCase):
    def setUp(self):
        self.fleet = Fleet.__new__(Fleet)
        self.fleet.devices = {}
        self.fleet.pool = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(self.fleet.pool.shutdown)
        for key in ('a', 'b'):
            self.fleet.devices[key] = Mock(id=key, lock=threading.RLock(), linked=True)

    def test_same_and_different_velocity_and_waypoint_batches(self):
        for action, fields in (
            ('jog', {'seq': 1, 'axes': [0.2, 0, 0, 0]}),
            ('waypoint', {'offset': [0.2, 0, 0]}),
        ):
            result = self.fleet.batch({'action': action, 'ids': ['a', 'b'], **fields})
            self.assertTrue(all(item['ok'] for item in result))
        barrier = threading.Barrier(2)
        for device in self.fleet.devices.values():
            device.act.side_effect = lambda *_: barrier.wait(timeout=2)
        result = self.fleet.batch(
            {
                'commands': [
                    {'action': 'jog', 'ids': ['a'], 'seq': 2, 'axes': [1, 0, 0, 0]},
                    {'action': 'jog', 'ids': ['b'], 'seq': 2, 'axes': [-1, 0, 0, 0]},
                ]
            }
        )
        self.assertTrue(all(item['ok'] for item in result))
        self.fleet.devices['b'].act.assert_called_with('jog', (2, [-1, 0, 0, 0]))
        result = self.fleet.batch(
            {
                'commands': [
                    {'action': 'waypoint', 'ids': ['a'], 'offset': [0.3, 0, 0]},
                    {'action': 'waypoint', 'ids': ['b'], 'offset': [0, -0.2, 0]},
                ]
            }
        )
        self.assertTrue(all(item['ok'] for item in result))

    def test_invalid_member_or_preflight_blocks_every_dispatch(self):
        valid = {'action': 'waypoint', 'ids': ['a'], 'offset': [0.3, 0, 0]}
        invalid = {'action': 'waypoint', 'ids': ['b'], 'offset': [99, 0, 0]}
        with self.assertRaises(FleetError):
            self.fleet.batch({'commands': [valid, invalid]})
        invalid['offset'] = [0.2, 0, 0]
        self.fleet.devices['b'].check_motion.side_effect = FleetError('reserved by Agent')
        with self.assertRaisesRegex(FleetError, 'reserved'):
            self.fleet.batch({'commands': [valid, invalid]})
        for device in self.fleet.devices.values():
            device.act.assert_not_called()

    def test_partial_transport_failure_reports_each_device_without_retrying_motion(self):
        self.fleet.devices['b'].act.side_effect = OSError('disconnected')
        result = self.fleet.batch({'action': 'waypoint', 'ids': ['a', 'b'], 'offset': [0.2, 0, 0]})
        self.assertEqual([item['ok'] for item in result], [True, False])
        for device in self.fleet.devices.values():
            device.act.assert_called_once()

    def test_duplicates_and_lifecycle_commands_rejected_in_differential_batch(self):
        for commands in (
            [{'action': 'sdk', 'ids': ['a'], 'on': True}],
            [{'action': 'hover', 'ids': ['a']}, {'action': 'land', 'ids': ['a']}],
        ):
            with self.assertRaises(FleetError):
                self.fleet.batch({'commands': commands})


if __name__ == '__main__':
    unittest.main()
