"""Client-side ownership operations shared by the console and command-line runner."""

import time

from .client import RobotClient, RobotClientError
from .operator_control import API_VERSION, OperatorControl


def verify_operator_api(client: RobotClient) -> dict:
    health = client.health()
    if health.get('operator_api') != API_VERSION:
        raise ValueError('机上 SDK 版本过旧，请更新到支持 Agent 控制权的版本')
    return health


def release_grounded(client: RobotClient, state: dict | None = None) -> None:
    if state is None:
        state = client.state()
    if not OperatorControl.grounded(state):
        raise ValueError('任务结束，落地及锁桨状态未确认')
    client.operator('release')


def recover_flight(client: RobotClient, *, timeout_s: float = 65.0) -> None:
    """Release an idle or grounded run, or request landing under its existing ID."""
    remote = client.operator('status')
    if remote['phase'] == 'idle':
        # Revoke this ID so a late acquire cannot leave an orphaned owner.
        client.operator('release')
        return
    deadline = time.monotonic() + timeout_s
    try:
        release_grounded(client)
        return
    except (ValueError, RobotClientError):
        # A takeoff job may still own the motion lock even if telemetry reports grounded.
        client.operator('land')
    while True:
        try:
            release_grounded(client)
            return
        except (ValueError, RobotClientError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)
