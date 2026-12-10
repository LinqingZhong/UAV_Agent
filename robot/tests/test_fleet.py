import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from robot_sdk.fleet import sdk_cli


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
