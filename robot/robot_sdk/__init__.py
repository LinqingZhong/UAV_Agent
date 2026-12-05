"""robot_sdk: thin, vendor-based SDK that runs on the robot.

    robot_sdk.owl       OWL mini3L quadrotor over the vendor Captain ROS stack
    robot_sdk.server    HTTP service wrapping one robot (run on the drone)
    robot_sdk.web       keyboard console served at GET / (hold a key = keep moving, release = hold)
    robot_sdk.teleop    key state -> goals for Captain's setpoint task (0.5 s deadman)
    robot_sdk.client    client for that service (run anywhere on the drone Wi-Fi)
    robot_sdk.sim       fake rospy + kinematic fake drone: run the whole thing on a laptop

Importing ``robot_sdk.owl`` does not import rospy; that happens in ``OwlRobot.start()``.
"""

from . import client, unitree
from .client import RobotClient, RobotClientError, UnitreeClient

# Retain the original client import path in a full workstation SDK.
unitree.UnitreeClient = UnitreeClient

__all__ = ['client', 'RobotClient', 'RobotClientError', 'UnitreeClient']
