"""A temporary unavailable input is a freshness pause, not invalid geometry."""

import time
import unittest

from robot_sdk.go2.motion import Controller
from test_go2_continuous import MovingHardware


class LidarRecovery(unittest.TestCase):
    def setUp(self):
        self.hw = MovingHardware()
        original = self.hw.frame
        self.invalid_context = False

        def frame():
            if self.hw.stale:
                return dict(status='stale', error='waiting for paired odom and cloud')
            value = original()
            if self.invalid_context:
                value['context'] = {}
            return value

        self.hw.frame = frame
        self.c = Controller(self.hw, True, navigation=dict(enabled=True), background_mapping=True)
        self.addCleanup(self.c.close)
        self.wait(lambda: self.c.mapping.latest()[1] is not None)

    def wait(self, predicate):
        end = time.monotonic() + 2
        while time.monotonic() < end:
            if predicate():
                return
            time.sleep(0.01)
        self.fail('background map did not reach expected state')

    def test_stale_input_pauses_then_recovers_without_losing_history_or_authorizing_motion(self):
        initial = self.c.mapping.latest()[1]
        self.hw.stale = True
        self.hw.overrides['lidar_receive_age_s'] = 1.1
        self.wait(lambda: self.c.mapping.latest()[2] == 'validated ground scan is stale')
        state = self.c.state()
        self.assertFalse(state['motion_ready'])
        self.assertTrue(state['lidar_gap_only'])
        self.assertEqual(self.c.mapping.latest()[1].free, initial.free)
        self.hw.stale = False
        self.hw.overrides['lidar_receive_age_s'] = 0.05
        self.wait(lambda: self.c.mapping.latest()[2] is None)
        self.assertTrue(self.c.state()['motion_ready'])
        self.assertFalse(self.c.state()['lidar_gap_only'])
        self.assertFalse(self.hw.commands)

    def test_invalid_registered_context_is_not_classified_as_a_recoverable_frame_gap(self):
        self.invalid_context = True
        self.wait(lambda: self.c.mapping.latest()[2] == 'ground navigation requires a fresh registered scan')
        state = self.c.state()
        self.assertFalse(state['motion_ready'])
        self.assertFalse(state['lidar_gap_only'])
        self.assertFalse(self.hw.commands)

    def test_floor_recheck_never_grants_motion_or_hides_other_faults(self):
        self.hw.stale = True
        self.hw.overrides.update(sensor_error='registered ground exceeds the flat-floor navigation envelope')
        self.assertTrue(self.c.state()['floor_recheck_only'])
        self.assertFalse(self.c.state()['lidar_gap_only'])
        self.assertFalse(self.c.state()['motion_ready'])
        self.hw.overrides.update(avoidance_enabled=False)
        self.assertFalse(self.c.state()['floor_recheck_only'])
        self.assertFalse(self.hw.commands)

    def test_switch_timeout_is_diagnostic_only_and_never_bypasses_chassis_guards(self):
        check = dict(switch_code=3104, version_match=True, switch_enabled=False, switch_s=0.451157)
        self.hw.overrides.update(avoidance_enabled=False, avoidance_check=check)
        s = self.c.state()
        self.assertTrue(s['avoidance_timeout_only'])
        self.assertIn('SwitchGet 3104', s['motion_blocked'])
        self.assertFalse(s['motion_ready'])
        for other in (
            dict(mode=None),
            dict(motor_temperatures_c=[60] * 12),
            dict(avoidance_check=dict(check, switch_code=0)),
            dict(avoidance_check=dict(check, version_match=False)),
        ):
            with self.subTest(other=other):
                self.hw.overrides.clear()
                self.hw.overrides.update(avoidance_enabled=False, avoidance_check=check)
                self.hw.overrides.update(other)
                self.assertFalse(self.c.state()['avoidance_timeout_only'])
                self.assertFalse(self.c.state()['motion_ready'])
        self.assertFalse(self.hw.commands)

    def test_fresh_transport_and_expired_registered_frame_pause_without_permitting_motion(self):
        self.hw.stale = True
        self.hw.overrides.update(lidar_receive_age_s=0.05862, lidar_age_s=3.1002)
        self.wait(lambda: self.c.mapping.latest()[2] == 'validated ground scan is stale')
        for age, status, error, expected in (
            (3.1002, 'active', None, True),
            (None, 'waiting for original self window', None, True),
            (None, 'inspection required', 'unresolved returns', False),
            (3.1002, 'active', 'bad scan', False),
            (None, 'active', None, False),
        ):
            with self.subTest(age=age, status=status, error=error):
                self.hw.overrides.update(
                    lidar_age_s=age, lidar_self_filter=dict(status=status), sensor_error=error
                )
                state = self.c.state()
                self.assertFalse(state['motion_ready'])
                self.assertEqual(state['lidar_gap_only'], expected)
        self.assertFalse(self.hw.commands)
