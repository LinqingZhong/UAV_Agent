"""Q1-B: delayed feedback must not certify a new gimbal command."""

import math
import threading
import time
import unittest
from types import SimpleNamespace as Msg
from unittest.mock import Mock, patch

from robot_sdk.fleet import gimbal_warning
from robot_sdk.owl.control import ControlError
from robot_sdk.owl.native import NativeControl


class GimbalFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.control = NativeControl(Msg())
        self.control._ros = Msg(Time=Msg(now=lambda: Msg(to_sec=time.time)))
        self.control._GimbalAngle = type('Angle', (Msg,), {'SET_ANGLE': 0})
        self.publisher = self.control._pub_gimbal_angle = Mock()
        self.publisher.get_num_connections.return_value = 1

    def sample(self, degrees=0, stamp=None):
        half = math.radians(degrees) / 2
        return Msg(
            header=Msg(stamp=Msg(to_sec=lambda: time.time() if stamp is None else stamp)),
            orientation=Msg(x=0.0, y=math.sin(half), z=0.0, w=math.cos(half)),
        )

    def test_past_vertical_is_visible_but_not_a_usable_view(self):
        # Recorded on OWL-01 at two boots. q and -q must yield the same angle.
        stamp = time.time() - 0.1
        for y, w, expected in ((0.827256512, 0.561824406, 111.636), (-0.892374918, -0.451294811, 126.346)):
            sample = self.sample(stamp=stamp)
            stamp += 0.05
            sample.orientation.y, sample.orientation.w = y, w
            self.control._on_gimbal_imu(sample)
            status = self.control.gimbal_status()
            self.assertAlmostEqual(math.degrees(status['measured_pitch']), expected, places=3)
            self.assertIsNone(status['commanded_pitch'])
            self.assertTrue(status['feedback_fresh'])
            self.assertEqual(status['fault'], 'pitch_out_of_range')
            self.assertIsNone(self.control.gimbal_pitch)
            warning = gimbal_warning(dict(gimbal=status, camera_source='gimbal'))
            self.assertIn(f'{expected:.1f}°', warning)
            self.assertFalse(gimbal_warning(dict(gimbal=status, camera_source='stereo')))
        self.publisher.publish.assert_not_called()

    def test_mirrored_angle_cannot_confirm_a_command_and_recovery_is_possible(self):
        def send(_):
            angle = 112 if self.publisher.publish.call_count == 1 else 68
            self.control._on_gimbal_imu(self.sample(angle))

        self.publisher.publish.side_effect = send
        result = self.control.set_gimbal(math.radians(68))
        self.assertEqual(result['attempts'], 2)
        self.assertIsNone(self.control.gimbal_status()['fault'])
        self.assertAlmostEqual(self.control.gimbal_pitch, math.radians(68))

    def test_real_command_limits_and_zero_are_still_usable(self):
        stamp = time.time() - 0.2
        for degrees in (-20, 0, 72, 90):
            self.control._on_gimbal_imu(self.sample(degrees, stamp))
            stamp += 0.05
            self.assertAlmostEqual(self.control.gimbal_pitch, math.radians(degrees))

    def test_queued_precommand_sample_does_not_confirm_new_command(self):
        # This sample is fresh enough for display but was produced before SET_ANGLE.
        queued = self.sample(stamp=time.time() - 0.1)

        def send(_):
            if self.publisher.publish.call_count == 1:
                self.control._on_gimbal_imu(queued)
            else:
                self.control._on_gimbal_imu(self.sample())

        self.publisher.publish.side_effect = send
        result = self.control.set_gimbal(0.0)
        self.assertEqual(result['attempts'], 2)
        self.assertTrue(result['feedback_confirmed'])

    def test_stale_source_sample_is_not_fresh_because_it_arrived_now(self):
        self.control._on_gimbal_imu(self.sample(72, time.time() - 10))
        self.assertIsNone(self.control.gimbal_pitch)
        self.assertFalse(self.control.gimbal_status()['feedback_fresh'])

    def test_duplicate_stamp_does_not_refresh_feedback(self):
        sample = self.sample(72)
        stamp = time.time()
        sample.header.stamp.to_sec = lambda: stamp
        self.control._on_gimbal_imu(sample)
        first = self.control._gimbal_feedback
        time.sleep(0.01)
        self.control._on_gimbal_imu(sample)
        self.assertEqual(self.control._gimbal_feedback, first)

    def test_timeout_keeps_actual_last_command_separate_from_measured_pitch(self):
        self.control._gimbal_pitch = math.radians(72)
        self.publisher.publish.side_effect = lambda _: self.control._on_gimbal_imu(self.sample(72))
        with self.assertRaisesRegex(ControlError, 'attempts=3'):
            self.control.set_gimbal(0.0)
        self.control._on_gimbal_imu(self.sample(72, time.time() - 0.1))
        status = self.control.gimbal_status()
        self.assertEqual(status['commanded_pitch'], 0.0)
        self.assertAlmostEqual(status['measured_pitch'], math.radians(72))
        self.assertEqual(self.publisher.publish.call_count, 3)
        self.assertEqual(status['fault'], 'target_not_reached')
        self.assertIsNone(self.control.gimbal_pitch)
        self.control._on_gimbal_imu(self.sample(0))
        self.assertIsNone(self.control.gimbal_status()['fault'])
        self.assertEqual(self.control.gimbal_pitch, 0.0)

    def test_nonfinite_and_future_source_stamps_are_rejected(self):
        for stamp in (float('nan'), float('inf'), time.time() + 10, 0.0):
            with self.subTest(stamp=stamp):
                self.control._on_gimbal_imu(self.sample(stamp=stamp))
                self.assertIsNone(self.control.gimbal_pitch)

    def test_regressing_source_stamp_does_not_replace_latest_angle(self):
        stamp = time.time()
        self.control._on_gimbal_imu(self.sample(72, stamp))
        self.control._on_gimbal_imu(self.sample(0, stamp - 0.01))
        self.assertAlmostEqual(self.control.gimbal_pitch, math.radians(72))
        self.assertEqual(self.control.gimbal_status()['feedback_source_stamp_s'], stamp)

    def test_freshness_includes_transport_age_and_time_since_receipt(self):
        self.control._on_gimbal_imu(self.sample(72, time.time() - 0.4))
        received = self.control._gimbal_feedback[0]
        with patch('robot_sdk.owl.native.time.monotonic', return_value=received + 0.2):
            self.assertIsNone(self.control.gimbal_pitch)
            self.assertFalse(self.control.gimbal_status()['feedback_fresh'])
            self.assertEqual(self.control.gimbal_status()['fault'], 'feedback_stale')
            self.assertGreaterEqual(self.control.gimbal_status()['feedback_age_s'], 0.6 - 0.01)

    def test_postcommand_feedback_from_another_thread_confirms(self):
        worker = None

        def send(_):
            nonlocal worker
            worker = threading.Thread(target=lambda: self.control._on_gimbal_imu(self.sample(45)))
            worker.start()

        self.publisher.publish.side_effect = send
        result = self.control.set_gimbal(math.radians(45))
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result['attempts'], 1)
        self.assertAlmostEqual(result['measured_pitch'], math.radians(45))


if __name__ == '__main__':
    unittest.main()
