"""Deterministic lease failure checks. No ROS, transport or flight hardware."""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from robot_sdk.agent_link import AgentLinkWatch
from robot_sdk.operator_control import OperatorControl, SafetyError
from robot_sdk.owl.native import NativeControl


class LinkTests(unittest.TestCase):
    def setUp(self):
        self.s = dict(
            grounded=True,
            armed=False,
            airborne=False,
            backend='ego_planner',
            mode='POSCTL',
            velocity={},
            navigation=None,
        )
        self.robot = Mock()
        self.robot.state.side_effect = lambda: dict(self.s)
        self.service = SimpleNamespace(robot=self.robot, motion_lock=threading.Lock())
        self.op = OperatorControl(self.service)
        self.owner = 'b' * 32
        self.op.request(self.owner, 'acquire')
        self.watch = AgentLinkWatch(self.op, self.owner)
        self.watch.beat = 0.0
        self.op.link_watch = self.watch

    def airborne(self):
        self.s.update(grounded=False, armed=True, airborne=True, mode='OFFBOARD')

    def wait_calls(self, count):
        deadline = time.monotonic() + 1.0
        while self.robot.failsafe_land.call_count < count and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(self.robot.failsafe_land.call_count, count)

    def test_duplicate_or_late_heartbeat_never_extends_or_revives_deadline(self):
        self.assertTrue(self.watch.renew(3, 0.5))
        self.assertFalse(self.watch.renew(3, 1.5))
        self.assertFalse(self.watch.renew(2, 1.6))
        self.assertEqual(self.watch.beat, 0.5)
        self.assertFalse(self.watch.renew(4, 2.5))
        self.watch.tick(2.5, self.s)
        self.assertTrue(self.watch.expired)
        self.assertTrue(self.watch.finished)
        self.assertEqual(self.op.phase, 'grounded')
        self.assertTrue(self.op.takeoff_cancel.is_set())
        self.robot.failsafe_land.assert_not_called()

    def test_loss_requests_land_even_when_motion_lock_is_held(self):
        self.airborne()
        self.service.motion_lock.acquire()
        self.addCleanup(self.service.motion_lock.release)
        self.watch.tick(2.0, self.s)
        self.wait_calls(1)
        self.assertEqual(self.op.intent, 'land')
        self.assertTrue(self.op.takeoff_cancel.is_set())
        with self.assertRaises(SafetyError):
            self.op.authorize(self.owner)
        self.s['mode'] = 'AUTO.LAND'
        self.watch.tick(4.0, self.s)
        self.robot.failsafe_land.assert_called_once()

    def test_arming_race_is_observed_until_operation_finishes(self):
        self.service.motion_lock.acquire()
        self.watch.tick(2.0, self.s)
        self.assertFalse(self.watch.finished)
        self.airborne()
        self.watch.tick(2.1, self.s)
        self.wait_calls(1)
        self.service.motion_lock.release()
        self.s.update(armed=False, grounded=True, airborne=False)
        self.watch.tick(2.2, self.s)
        self.assertTrue(self.watch.finished)

    def test_old_owner_cannot_renew_a_new_owner(self):
        with self.assertRaises(SafetyError):
            self.op.request('c' * 32, 'link_beat', sequence=1)
        self.op.owner = 'c' * 32
        self.watch.tick(4.0, self.s)
        self.assertFalse(self.watch.expired)

    def test_failed_mode_request_retries_and_keeps_owner_reserved(self):
        self.airborne()
        self.robot.failsafe_land.side_effect = RuntimeError('no acknowledgement')
        self.watch.tick(2.0, self.s)
        self.wait_calls(1)
        deadline = time.monotonic() + 1.0
        while self.watch.pending and time.monotonic() < deadline:
            time.sleep(0.005)
        self.watch.tick(2.5, self.s)
        self.assertEqual(self.robot.failsafe_land.call_count, 1)
        self.watch.tick(3.1, self.s)
        self.wait_calls(2)
        self.assertEqual(self.op.owner, self.owner)

    def test_unavailable_state_still_dispatches_backend_mode_check(self):
        self.watch.tick(2.0, {})
        self.wait_calls(1)

    def test_owner_cannot_be_released_while_a_landing_request_is_pending(self):
        self.watch.pending = True
        self.op.phase = 'grounded'
        with self.assertRaises(SafetyError):
            self.op.request(self.owner, 'release')
        self.assertEqual(self.op.owner, self.owner)
        self.watch.pending = False
        self.op.request(self.owner, 'release')
        self.assertIsNone(self.op.owner)

    def test_backend_lands_directly_without_waypoint_and_respects_other_modes(self):
        ctrl = NativeControl(SimpleNamespace(snapshot=lambda: self.s))
        ctrl._start_autoland = Mock()
        ctrl.failsafe_land()
        ctrl._start_autoland.assert_not_called()
        self.airborne()
        ctrl.failsafe_land()
        ctrl._start_autoland.assert_called_once()
        self.s['mode'] = 'AUTO.LAND'
        ctrl.failsafe_land()
        ctrl._start_autoland.assert_called_once()
        self.s['mode'] = 'POSCTL'
        with self.assertRaises(SafetyError):
            ctrl.failsafe_land()
