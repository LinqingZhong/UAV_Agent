"""Passive onboard capture survives observer loss and never uses motion APIs."""

import ast
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from robot_sdk.go2.manual_mapping import ManualMappingManager
from robot_sdk.survey_map import SavedMap


def wait_for(test, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = test()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError('passive mapping did not reach the expected state')


class Sensors:
    def __init__(self):
        self.state = dict(
            localisation_ok=True,
            lidar_ok=True,
            body_height_m=0.32,
            position=[0, 0, 0.32],
            heading=0.0,
            localization_session='a' * 32,
            odom_frame='world',
            odom_epoch=1,
            motion_active=True,
        )
        self.stamp = 1.0
        self.invalid = False

    def frame(self):
        self.stamp += 0.1
        s = self.state
        x, y, z = s['position']
        return dict(
            status='ready',
            context=dict(session=s['localization_session'], frame=s['odom_frame'], epoch=s['odom_epoch']),
            stamp_s=self.stamp,
            position=list(s['position']),
            origin=list(s['position']),
            heading=s['heading'],
            points=[[x + i * 0.12, y + j * 0.12, 0] for i in range(-12, 13) for j in range(-12, 13)]
            if not self.invalid
            else [[float('nan'), 0, 0]],
        )


class ManualMappingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sensors = Sensors()
        self.controller = SimpleNamespace(
            autonomy_owner=None,
            state=lambda: dict(self.sensors.state),
            hw=SimpleNamespace(frame=self.sensors.frame),
            submit=Mock(),
            operator=Mock(),
            move=Mock(),
            route=Mock(),
        )
        self.controller.hw.move = Mock()
        self.controller.hw.route = Mock()
        self.manager = ManualMappingManager(self.controller, self.root)
        self.manager.POLL_S = 0.02
        self.addCleanup(self.assert_no_motion)
        self.addCleanup(self.manager.close)

    def assert_no_motion(self):
        for method in (
            self.controller.submit,
            self.controller.operator,
            self.controller.move,
            self.controller.route,
            self.controller.hw.move,
            self.controller.hw.route,
        ):
            method.assert_not_called()

    def start(self):
        key = self.manager.start()['mapping_id']
        wait_for(lambda: self.manager.status(key)['frames'] >= 2)
        return key

    def test_capture_while_moving_needs_no_desktop_or_operator_heartbeat(self):
        key = self.start()
        before = self.manager.status(key)['frames']
        # Only sensors exist. No desktop, transport, lease or heartbeat is available.
        self.sensors.state['position'] = [0.4, 0, 0.32]
        wait_for(lambda: self.manager.status(key)['frames'] >= before + 2)
        snapshot = self.manager.snapshot(key)
        reference = SavedMap.decode(json.dumps(snapshot['map']).encode())
        self.assertGreater(len(reference.points), 150)
        self.assertTrue(snapshot['grid']['free'])
        result = self.manager.finish(key, 'Walk')
        self.assertEqual(result['status'], 'saved')
        self.assertEqual(result['map_file'], 'Walk.uavmap')
        self.assertTrue((self.root / key / result['map_file']).is_file())

    def test_low_support_and_lidar_loss_pause_then_resume_without_losing_history(self):
        key = self.start()
        self.sensors.state.update(body_height_m=0.1, lidar_ok=False)
        wait_for(lambda: self.manager.status(key)['paused'])
        count = self.manager.status(key)['frames']
        time.sleep(0.08)
        self.assertEqual(self.manager.status(key)['frames'], count)
        self.assertIsNotNone(self.manager.snapshot(key)['map'])
        self.sensors.state.update(body_height_m=0.32, lidar_ok=True)
        wait_for(lambda: self.manager.status(key)['frames'] > count)

    def test_context_reset_saves_old_partial_without_ingesting_the_new_session(self):
        key = self.start()
        count = self.manager.status(key)['frames']
        self.sensors.state.update(odom_epoch=2, position=[100, 100, 0.32])
        wait_for(lambda: self.manager.status(key)['status'] == 'partial')
        result = self.manager.status(key)
        self.assertEqual(result['context'][2], 1)
        self.assertGreaterEqual(result['frames'], count)
        reference = SavedMap.decode((self.root / key / result['map_file']).read_bytes())
        self.assertLess(reference.points[:, 0].max(), 3)

    def test_checkpoint_and_explicit_process_close_persist_but_restart_never_resumes(self):
        self.manager.CHECKPOINT_S = 0.04
        key = self.start()
        wait_for(lambda: self.manager.status(key)['map_file'] == 'map_live.uavmap')
        SavedMap.decode((self.root / key / 'map_live.uavmap').read_bytes())
        self.manager.close()
        self.assertEqual(self.manager.status(key)['status'], 'interrupted')
        restored = ManualMappingManager(self.controller, self.root)
        try:
            self.assertIsNone(restored.active)
            self.assertEqual(restored.status(key)['status'], 'interrupted')
            count = restored.status(key)['frames']
            time.sleep(0.06)
            self.assertEqual(restored.status(key)['frames'], count)
        finally:
            restored.close()

    def test_unexpected_restart_marks_capturing_interrupted_and_does_not_move(self):
        path = self.root / ('b' * 32)
        path.mkdir()
        (path / 'manifest.json').write_text(
            json.dumps(dict(mapping_id='b' * 32, status='capturing', frames=7))
        )
        restored = ManualMappingManager(self.controller, self.root)
        try:
            self.assertEqual(restored.status('b' * 32)['status'], 'interrupted')
            self.assertIsNone(restored.active)
        finally:
            restored.close()

    def test_discard_marks_result_invalid_and_never_publishes_it_as_a_map(self):
        key = self.start()
        result = self.manager.discard(key)
        self.assertEqual(result['status'], 'discarded')
        self.assertIsNone(result['map_file'])
        self.assertIsNone(self.manager.snapshot(key)['map'])

    def test_native_owner_prevents_capture_and_new_owner_interrupts_only_this_collector(self):
        self.controller.autonomy_owner = 'c' * 32
        with self.assertRaises(ValueError):
            self.manager.start()
        self.controller.autonomy_owner = None
        key = self.start()
        self.controller.autonomy_owner = 'c' * 32
        wait_for(lambda: self.manager.status(key)['status'] == 'interrupted')
        self.assertIsNotNone(self.manager.status(key)['map_file'])

    def test_invalid_scan_pauses_and_recovers_without_touching_controller(self):
        key = self.start()
        count = self.manager.status(key)['frames']
        self.sensors.invalid = True
        wait_for(lambda: self.manager.status(key)['paused'])
        self.sensors.invalid = False
        wait_for(lambda: self.manager.status(key)['frames'] > count)

    def test_source_remains_python38_and_has_no_agent_runtime_dependency(self):
        source = (Path(__file__).parents[1] / 'robot_sdk/go2/manual_mapping.py').read_text(encoding='utf8')
        ast.parse(source, feature_version=(3, 8))
        self.assertNotIn('uav_agent', source)

    def test_restart_ignores_non_hex_session_directories(self):
        path = self.root / 'invalid-session'
        path.mkdir()
        (path / 'manifest.json').write_text(json.dumps(dict(mapping_id=path.name, status='capturing')))
        restored = ManualMappingManager(self.controller, self.root)
        try:
            self.assertEqual(restored.list_tasks(), [])
        finally:
            restored.close()

    def test_progress_stays_live_while_manifest_disk_writes_are_throttled(self):
        key = self.start()
        self.manager.PERSIST_S = 10
        count = self.manager.status(key)['frames']
        with patch.object(self.manager, '_write', wraps=self.manager._write) as writes:
            wait_for(lambda: self.manager.status(key)['frames'] >= count + 3)
            self.assertEqual(writes.call_count, 0)
            self.manager.finish(key)
            self.assertEqual(writes.call_count, 1)


if __name__ == '__main__':
    unittest.main()
