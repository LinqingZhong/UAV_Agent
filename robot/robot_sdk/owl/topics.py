"""Vendor (OWL mini3L / VisBot Captain) ROS interface. Single source of truth for every topic we touch.

Sources (onboard snapshot 2026-12): captain/doc/captain_introduction.md, Captain编程指南 v1.5,
captain-plugin/src/task_plugin/*.cpp, captain/cmd/cmd.sh, drone_fly/src/drone_fly.cpp,
captain/mavros_controller/src/mavros_controller.cpp, gimbal-controller/launch/gimbal_controller.launch.
Do not invent topics here; if the vendor stack changes, change this file only.

Control chain (vendor design)
-----------------------------
  /control (cmd id) -> Captain core -> starts a Task (built-in = closed source, or captain-plugin = open source)
  Task::Run() 100 Hz loop -> sendSetpoint() -> /reference/flatsetpoint
  mavros_controller (independent node, 100 Hz HOVER_MODE, re-sends the last target) -> /mavros/setpoint_raw/local -> PX4
  ExtSetpointTask consumes goals from /move_base_simple/goal; with OAEnable_ it hands them to ego-planner
  via /planning/goal, otherwise it flies to them directly.

The SDK publishes only /control, /move_base_simple/goal and /captain/delta_pitch. It never publishes
/mavros/setpoint_raw/local and never calls arming/set_mode: Captain and mavros_controller own those.

/control cmd values are Captain *task ids*. THERE ARE TWO TABLES AND THE ONE IN USE DEPENDS ON WHAT THE NODE
ACTUALLY LOADED, not on the docs:
  * built-in plugin (libcaptain_plugin.so as shipped on this aircraft, registers TakeOffTask/SetpointTask):
    takeoff=20, landing=21, stoptask=100, setpoint=102  (= ~/ros_ws/src/captain/cmd/cmd/*.msg)
  * Ext plugin (captain_ext_path configured, registers ExtTakeOffTask/..., Captain编程指南 v1.5): 132/133/135
On 2026-12-03 the shipped .so had no Ext symbols although the source tree is the Ext one, and cmd 132 was
received ("Recv control cmd:132") but only stopped the running task - nothing started. ControlCmd below
holds the built-in table; probe_cmd_table() confirms it from the .msg files at start-up when they exist.

Frames
------
/mavros/local_position/odom is published in the vendor 'world' frame (z up; origin = VIO init = take-off point).
mavros_controller converts world <-> map internally (map = world rotated +90 deg about z) before talking to
PX4, and converts goals stamped frame_id='map' back to world. We stay in 'world' everywhere and stamp goals
with frame_id='world'. Units: metres, radians.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple


class ControlCmd:
    """controller_msgs/Control.cmd = Captain task id."""
    STOP_TASK = 100        # cmd.sh stoptask: end the running task; mavros_controller keeps holding the last target
    TAKEOFF = 20           # built-in TakeOffTask (cmd/takeoff.msg); 132 is the Ext table, see module docstring
    LAND = 21              # built-in landing used by both vendor demos: AUTO.LAND, disarm on touchdown
    LAND_EXT = 133         # ExtLandingTask (open source) alternative
    RETURN_HOME = 134      # ExtReturnTask: needs Captain homePositionSet_
    SETPOINT = 102         # built-in SetpointTask (cmd/setpoint.msg): consume /move_base_simple/goal
    # other built-in demo commands (cmd.sh): 0 start mission, 105 tracker, 108 fix, 21 landing


def probe_cmd_table(cmd_dir: str) -> Dict[str, int]:
    """Read cmd ids from the vendor's own ``cmd/<name>.msg`` files (``cmd: 20``). Only names we use.
    Missing directory / files -> empty dict, the caller keeps the built-in defaults."""
    import re
    from pathlib import Path
    table: Dict[str, int] = {}
    for name in ('takeoff', 'landing', 'stoptask', 'setpoint'):
        p = Path(cmd_dir) / f'{name}.msg'
        try:
            m = re.search(r'^\s*cmd:\s*(\d+)', p.read_text(encoding='utf-8', errors='replace'), re.M)
            if m:
                table[name] = int(m.group(1))
        except OSError:
            pass
    return table


@dataclass(frozen=True)
class Topic:
    name: str
    type_: str          # ROS message type as 'pkg/msg/Name'
    dir: str            # 'sub' (we subscribe) | 'pub' (we publish) | 'srv' | 'info' (never touch, for docs/diagnostics)


TOPICS = {
    # --- what the SDK publishes
    'control':       Topic('/control', 'controller_msgs/control', 'pub'),        # vendor file: msg/control.msg (lowercase)
    'goal':          Topic('/move_base_simple/goal', 'geometry_msgs/PoseStamped', 'pub'),
    'gimbal_pitch':  Topic('/captain/delta_pitch', 'std_msgs/Float32', 'pub'),
    'gimbal_angle':  Topic('/gimbal_controller/control', 'gimbal_controller/angle', 'pub'),
    'gimbal_imu':    Topic('/gimbal_controller/imu', 'sensor_msgs/Imu', 'sub'),
    # --- what the SDK subscribes to
    'odom':          Topic('/mavros/local_position/odom', 'nav_msgs/Odometry', 'sub'),
    'vision_pose':   Topic('/mavros/vision_pose/pose', 'geometry_msgs/PoseStamped', 'sub'),  # FAST-LIO pose, same world frame as odom
    'state':         Topic('/mavros/state', 'mavros_msgs/State', 'sub'),
    'extended_state': Topic('/mavros/extended_state', 'mavros_msgs/ExtendedState', 'sub'),  # PX4 land detector: landed_state 0/1/2
    'battery':       Topic('/mavros/battery', 'sensor_msgs/BatteryState', 'sub'),
    'rc':            Topic('/mavros/rc/in', 'mavros_msgs/RCIn', 'sub'),
    'imu':           Topic('/mavros/imu/data_raw', 'sensor_msgs/Imu', 'sub'),
    'statustext':    Topic('/mavros/statustext/recv', 'mavros_msgs/StatusText', 'sub'),   # PX4's own words (arming denials)
    'camera_gimbal': Topic('/visbot_media_g/gimbal_camera/image_raw', 'sensor_msgs/Image', 'sub'),
    'stereo_left':   Topic('/stereo_cam/left/image_raw', 'sensor_msgs/Image', 'sub'),
    'stereo_depth':  Topic('/stereo_cam/depth', 'sensor_msgs/Image', 'sub'),
    # --- vendor chain, read-only for us
    'planning_goal':      Topic('/planning/goal', 'geometry_msgs/PoseStamped', 'info'),      # Captain -> ego-planner (verified live)
    'reference_flatsetpoint': Topic('/reference/flatsetpoint', 'controller_msgs/FlatTarget', 'info'),  # Task -> mavros_controller
    'setpoint_raw':       Topic('/mavros/setpoint_raw/local', 'mavros_msgs/PositionTarget', 'info'),  # mavros_controller -> PX4
    'srv_set_mode':       Topic('/mavros/set_mode', 'mavros_msgs/SetMode', 'srv'),            # native backend: OFFBOARD / POSCTL / AUTO.LAND
    'srv_arming':         Topic('/mavros/cmd/arming', 'mavros_msgs/CommandBool', 'srv'),      # native backend: arm after OFFBOARD
}

PRE_FLIGHT_MODES = ('POSCTL', 'OFFBOARD')   # modes in which mavros_controller streams setpoints


def t(key: str) -> str:
    return TOPICS[key].name


def body_to_world(vx: float, vy: float, heading: float) -> Tuple[float, float]:
    """Rotate a body-frame velocity (x forward, y left) into the world frame by ``heading``. Use the
    *vision* heading (Telemetry snapshot['heading']), not the EKF yaw: the EKF fuses both the magnetic
    heading and the vision heading, and when they disagree its yaw can sit 180 deg off the world frame
    the positions are in - a body 'forward' would then fly backwards."""
    c, sn = math.cos(heading), math.sin(heading)
    return c * vx - sn * vy, sn * vx + c * vy


# --- flight-state constants used across the SDK
HOVER_HEIGHT_M = 1.0            # Captain hoverHeight_ = ExtTakeOffTask target; override per robot in robot.json
ARRIVE_M = 0.3                  # goto arrival radius (xy)
ARRIVE_Z_M = 0.3                # goto arrival tolerance (z)
YAW_TOL_RAD = 0.0873            # 5 deg
POSE_STALE_S = 0.5              # odom older than this = localisation unhealthy
EXTENDED_STATE_STALE_S = 2.0    # /mavros/extended_state comes at 1 Hz; older than this = land detector unknown
LANDED_UNDEFINED, LANDED_ON_GROUND, LANDED_IN_AIR = 0, 1, 2   # mavros_msgs/ExtendedState.landed_state
MAX_POSITION_M = 30.0           # odom farther than this from its origin = the estimate diverged (TJK world_limit_m)
MAX_JUMP_M = 0.5                # odom jump between two fresh samples beyond this + MAX_SPEED_MPS*dt invalidates it
MAX_SPEED_MPS = 2.0             # fastest motion the estimate may legitimately show
MAX_YAW_JUMP_RAD = math.radians(45.0)
JUMP_SETTLE_S = 2.0             # how long localisation stays invalid after a jump
IMAGE_STALE_S = 1.0
GIMBAL_INIT_PITCH_RAD = math.radians(20.0)     # gimbal_controller.launch init_pitch; open loop (no feedback topic)
GIMBAL_MIN_PITCH_RAD = math.radians(-20.0)     # gimbal_controller.launch min_pitch_angle
GIMBAL_MAX_PITCH_RAD = math.radians(90.0)      # gimbal_controller.launch max_pitch_angle


YAW_WORLD_TO_MAP_RAD = math.pi / 2             # mavros_controller.cpp world2Map: position (-y, x, z), yaw + 90 deg


def world_yaw_to_map(yaw: float) -> float:
    """Vendor 'world' yaw -> mavros 'map' yaw: exactly mavros_controller.cpp world2Map (yaw + pi/2)."""
    return math.remainder(yaw + YAW_WORLD_TO_MAP_RAD, 2 * math.pi)


def map_yaw_to_world(yaw: float) -> float:
    """Inverse of world_yaw_to_map (mavros_controller.cpp map2World, yaw - pi/2)."""
    return math.remainder(yaw - YAW_WORLD_TO_MAP_RAD, 2 * math.pi)


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
