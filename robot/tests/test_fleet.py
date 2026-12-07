import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from robot_sdk.fleet import Device, sdk_cli
from robot_sdk.fleet_transport import FleetError


class DevicePollTest(unittest.TestCase):
    def device(self):
        device = Device({"id": "OWL-02", "provider": "http"}, "#4660aa")
        device.link = Mock()
        device.link.transport_lost.return_value = False
        device.linked = device.sdk = True
        return device

    def test_timeout_clears_after_successful_telemetry_without_reenabling_control(self):
        device = self.device()
        device.enabled = device.jogging = True
        state = {"mode": "AUTO.LOITER", "battery_fraction": 0.68}
        device.link.request.side_effect = [FleetError("SDK 无响应 · timed out"), {"state": state}]

        device._poll(force=True)
        self.assertIsNone(device.state)
        self.assertIn("timed out", device.poll_error)
        self.assertFalse(device.enabled)
        self.assertFalse(device.jogging)

        device._poll(force=True)
        self.assertEqual(device.state, state)
        self.assertEqual(device.poll_error, "")
        self.assertEqual(device.note, "")
        self.assertFalse(device.enabled)
        self.assertFalse(device.jogging)

    def test_recovery_preserves_a_separate_action_error(self):
        device = self.device()
        device.note = "起飞需要在地面且未解锁"
        device.poll_error = "SDK 无响应 · timed out"
        device.link.request.return_value = {"state": {"landed_state": 1}}

        device._poll(force=True)

        self.assertEqual(device.poll_error, "")
        self.assertEqual(device.note, "起飞需要在地面且未解锁")

    def test_tunnel_failure_replaces_the_previous_timeout(self):
        device = self.device()
        device.poll_error = "SDK 无响应 · timed out"
        device.link.transport_lost.return_value = True

        device._poll(force=True)

        self.assertEqual(device.poll_error, "")
        self.assertIn("SSH 转发已断开", device.note)
        self.assertFalse(device.linked)


class FleetSdkCliTest(unittest.TestCase):
    def test_requires_configured_backend_before_starting(self):
        device = Mock(sdk=False, link=SimpleNamespace(configured_backend="native"))
        device.view.return_value = {"online": False, "backend": None}
        fleet = Mock(devices={"OWL-02": device})
        fleet.batch.return_value = [{"id": "OWL-02", "ok": True}]

        result, _ = sdk_cli(fleet, "OWL-02", start=True, require_backend="ego_planner")

        self.assertFalse(result["ok"])
        self.assertIn("native", result["error"])
        fleet.batch.assert_called_once_with({"action": "connect", "ids": ["OWL-02"], "on": True})

    def test_stop_uses_the_existing_fleet_sdk_switch(self):
        device = Mock(sdk=True)
        device.view.return_value = {"online": True, "backend": "ego_planner"}
        fleet = Mock(devices={"OWL-02": device})
        fleet.batch.side_effect = [
            [{"id": "OWL-02", "ok": True}],
            [{"id": "OWL-02", "ok": False, "error": "aircraft is armed"}],
        ]

        result, _ = sdk_cli(fleet, "OWL-02", start=False)

        self.assertFalse(result["ok"])
        fleet.batch.assert_called_with({"action": "sdk", "ids": ["OWL-02"], "on": False})
