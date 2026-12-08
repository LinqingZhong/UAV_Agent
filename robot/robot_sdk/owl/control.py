"""Flight control through the vendor Captain.

Every command is one /control message (Captain task id, see topics.ControlCmd) plus, for flight targets,
one geometry_msgs/PoseStamped on /move_base_simple/goal. This is exactly the vendor demo pattern
(drone_fly.cpp: publish goal, then cmd). Goals are published ONCE: Captain's ExtSetpointTask consumes
them by sequence number, so streaming would only restart the planner. The SDK never publishes mavros
setpoints; Captain's task loop and mavros_controller own /mavros/setpoint_raw/local.

API (blocking unless noted; return dict; raise ControlError / SafetyError):
    takeoff(height_m)   -> cmd TAKEOFF (climb to Captain hover height), then a goal at the exact height
    goto(x, y, z, yaw)  -> goal + cmd SETPOINT, wait until arrived; on timeout: hold (STOP_TASK) and raise
    set_goal(...)       -> non-blocking: hand one goal to the setpoint task (teleop/reactive loops call this often)
    rotate(dyaw) / set_yaw(yaw)
    hover()             -> cmd STOP_TASK; returns immediately (this is the interrupt primitive)
    land()              -> cmd LAND, wait for disarm
    land_smooth(to_m)   -> controlled vertical descent to ``to_m`` with the position controller, then LAND
    set_gimbal(pitch)   -> /captain/delta_pitch (radian delta; tracked open loop)

After a task ends, mavros_controller keeps re-sending the last target at 100 Hz, so the drone holds
where it is until the next command. ``hover()`` is therefore both "stop" and "hold".
Goals stamped yaw=None hold the current heading (the vendor task flies the goal's orientation, so an
identity quaternion would turn the drone to yaw 0).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional

from . import topics
from .telemetry import Telemetry


class ControlError(RuntimeError):
    pass


class SafetyError(ControlError):
    pass


class Control:
    ARRIVE_M = topics.ARRIVE_M
    ARRIVE_Z_M = topics.ARRIVE_Z_M
    YAW_TOL = topics.YAW_TOL_RAD
    FLIGHT_MODES = ('OFFBOARD', 'POSCTL')  # modes in which Captain will run the setpoint task

    def __init__(
        self,
        telemetry: Telemetry,
        *,
        drone_id: int = 0,
        hover_height_m: float = topics.HOVER_HEIGHT_M,
        goal_frame: str = 'world',
        use_captain: bool = True,
        min_takeoff_battery: float = 0.3,
        min_flight_battery: float = 0.2,
        takeoff_progress_timeout_s: float = 10.0,
    ):
        self.tele = telemetry
        self.drone_id = drone_id
        self.hover_height_m = hover_height_m
        self.goal_frame = goal_frame
        self.use_captain = use_captain
        self.min_takeoff_battery, self.min_flight_battery = min_takeoff_battery, min_flight_battery
        self.captain_ok = False
        self._ros = self._Control = self._PoseStamped = self._Float32 = None
        self._srv_set_mode = None
        self._pub_control = self._pub_goal = self._pub_gimbal = None
        self._goal: Optional[Dict[str, Any]] = None
        self._goal_lock = threading.Lock()
        self._goal_seq = 0
        self._task_active = False  # Captain's setpoint task is running and will pick up new goals
        self._gimbal_pitch = topics.GIMBAL_INIT_PITCH_RAD
        self._ground_z: Optional[float] = (
            None  # odom z at take-off = floor level in a world frame that drifts
        )
        self._jumps_at_takeoff: Optional[int] = (
            None  # odom jump count at take-off; a later jump moves the floor reference
        )
        self.takeoff_progress_timeout_s = float(takeoff_progress_timeout_s)

    @property
    def ground_z(self) -> Optional[float]:
        """Floor level in the odom frame: z when this process last took off, else z at the first odom message.
        The vendor estimate drifts in z (1.7 m in 50 min on the bench, drone untouched), so everything that
        means "height above the ground" (landing, teleop limits) is relative to this, never to world z=0."""
        return self._ground_z if self._ground_z is not None else self.tele.home_z()

    def airborne(self, snap: Optional[Dict[str, Any]] = None) -> bool:
        s = snap or self.tele.snapshot()
        if s.get('in_air') is not None:  # the FCU's land detector (TJK owl_nav_v22 rule)
            return s['in_air']
        gz = self.ground_z
        if gz is None:
            return s['airborne']
        return s['armed'] or (s['position'][2] - gz) > 0.3

    # ------------------------------------------------------------------ lifecycle
    def start(self, *, namespace: str = '', wait_captain_s: float = 3.0) -> None:
        import rospy

        try:
            from controller_msgs.msg import Control  # controller_msgs/msg/Control.msg
        except ImportError:  # vendor file is lowercase control.msg -> class 'control'
            from controller_msgs.msg import control as Control
        from geometry_msgs.msg import PoseStamped
        from std_msgs.msg import Float32

        self._ros, self._Control, self._PoseStamped, self._Float32 = rospy, Control, PoseStamped, Float32
        self._pub_control = rospy.Publisher(namespace + topics.t('control'), Control, queue_size=1)
        self._pub_goal = rospy.Publisher(namespace + topics.t('goal'), PoseStamped, queue_size=1)
        self._pub_gimbal = rospy.Publisher(namespace + topics.t('gimbal_pitch'), Float32, queue_size=1)
        try:
            from mavros_msgs.srv import SetMode

            self._srv_set_mode = rospy.ServiceProxy(namespace + topics.t('srv_set_mode'), SetMode)
        except ImportError:
            pass
        deadline = time.monotonic() + wait_captain_s
        while (
            self._pub_control.get_num_connections() == 0 and time.monotonic() < deadline
        ):  # rospy API (roscpp: get_num_subscribers)
            time.sleep(0.1)
        self.captain_ok = self._pub_control.get_num_connections() > 0
        if self.use_captain and not self.captain_ok:
            raise ControlError(
                'Captain is not running: no subscriber on /control. Start the vendor stack (visquad.sh) first.'
            )
        self.cmd = self._probe_cmd_table(namespace)

    def _probe_cmd_table(self, namespace: str) -> Dict[str, int]:
        """Cmd ids from the vendor's own cmd/*.msg files (see topics.py: two tables exist). Falls back to the
        built-in numbers when the files are absent (sim, dev box)."""
        import glob
        import os

        table: Dict[str, int] = {}
        for d in glob.glob(os.path.expanduser('~/ros_ws/src/captain*/cmd/cmd')) + glob.glob(
            '/opt/appNormalfs/ros_ws/src/captain*/cmd/cmd'
        ):
            table = topics.probe_cmd_table(d)
            if table:
                break
        self.cmd = {
            'takeoff': table.get('takeoff', topics.ControlCmd.TAKEOFF),
            'land': table.get('landing', topics.ControlCmd.LAND),
            'stop': table.get('stoptask', topics.ControlCmd.STOP_TASK),
            'setpoint': table.get('setpoint', topics.ControlCmd.SETPOINT),
        }
        return self.cmd

    def stop(self) -> None:
        with self._goal_lock:
            self._goal = None
        self._task_active = False

    # ------------------------------------------------------------------ low level
    def _send_control(self, cmd: int) -> None:
        msg = self._Control()
        msg.header.stamp = self._ros.Time.now()
        msg.cmd, msg.drone_id = cmd, self.drone_id
        self._pub_control.publish(msg)

    def _publish_goal(self, x: float, y: float, z: float, yaw: Optional[float]) -> None:
        msg = self._PoseStamped()
        msg.header.stamp = self._ros.Time.now()
        msg.header.seq = self._goal_seq  # Captain's task consumes goals by sequence; never leave it at 0
        self._goal_seq += 1
        msg.header.frame_id = self.goal_frame
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = float(x), float(y), float(z)
        if yaw is None:
            yaw = self.tele.snapshot()['yaw']
        qx, qy, qz, qw = topics.yaw_to_quaternion(yaw)
        msg.pose.orientation.x, msg.pose.orientation.y = qx, qy
        msg.pose.orientation.z, msg.pose.orientation.w = qz, qw
        self._pub_goal.publish(msg)

    def _guard(self, what: str, need_battery: Optional[float]) -> None:
        snap = self.tele.snapshot()
        if not snap['localisation_ok']:
            raise SafetyError(
                f'{what}: localisation not usable ({Telemetry.why_not_localised(snap)}), refusing to move'
            )
        if (
            need_battery is not None
            and snap['battery_fraction'] is not None
            and snap['battery_fraction'] < need_battery
        ):
            raise SafetyError(f'{what}: battery {snap["battery_fraction"]:.0%} below {need_battery:.0%}')

    def _wait(
        self,
        predicate,
        timeout_s: float,
        what: str,
        poll_s: float = 0.05,
        abort_if_localisation_lost: bool = True,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            snap = self.tele.snapshot()
            if predicate(snap):
                return snap
            if abort_if_localisation_lost and not snap['localisation_ok']:
                # the estimate jumped or ran away under us: the goal frame is gone, hold where we are
                self.hover()
                raise SafetyError(
                    f'{what}: localisation lost mid-motion ({Telemetry.why_not_localised(snap)}), holding'
                )
            if time.monotonic() > deadline:
                raise ControlError(f'timeout ({timeout_s:.0f}s) waiting for {what}')
            time.sleep(poll_s)

    # ------------------------------------------------------------------ goals
    def set_goal(
        self,
        x: float,
        y: float,
        z: Optional[float] = None,
        yaw: Optional[float] = None,
        restart: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Non-blocking: publish one goal; send cmd SETPOINT when ``restart`` (default: only if no task is
        running). A running ExtSetpointTask picks up each new goal by sequence, so teleop streams goals
        without re-sending the task command; one-shot ``goto`` always re-sends it (vendor demo pattern)."""
        if z is None:
            z = self.tele.snapshot()['position'][2]
        limit = self.tele.max_position_m
        if max(abs(float(x)), abs(float(y)), abs(float(z))) > limit:
            raise SafetyError(f'goal ({x:.1f}, {y:.1f}, {z:.1f}) is outside the {limit:.0f} m world limit')
        if yaw is None:
            yaw = self.tele.snapshot()['yaw']  # hold heading: the task flies the goal's orientation
        self._publish_goal(x, y, z, yaw)
        if restart is None:
            restart = not self._task_active
        if restart:
            self._send_control(self.cmd['setpoint'])
            self._task_active = True
        goal = dict(x=float(x), y=float(y), z=float(z), yaw=float(yaw))
        with self._goal_lock:
            self._goal = goal
        return dict(goal)

    def stop_goal(self) -> None:
        """Bookkeeping only: forget the goal. The task keeps flying to it; call hover() to actually hold."""
        with self._goal_lock:
            self._goal = None

    def current_goal(self) -> Optional[Dict[str, Any]]:
        with self._goal_lock:
            return dict(self._goal) if self._goal else None

    def arrived(
        self,
        snap: Optional[Dict[str, Any]] = None,
        *,
        xy_tol: Optional[float] = None,
        z_tol: Optional[float] = None,
        yaw_tol: Optional[float] = None,
    ) -> bool:
        g = self.current_goal()
        if g is None:
            return False
        s = snap or self.tele.snapshot()
        xy = math.dist(s['position'][:2], [g['x'], g['y']])
        z_ok = abs(s['position'][2] - g['z']) <= (z_tol if z_tol is not None else self.ARRIVE_Z_M)
        yaw_ok = g['yaw'] is None or abs(math.remainder(s['yaw'] - g['yaw'], 2 * math.pi)) <= (
            yaw_tol if yaw_tol is not None else self.YAW_TOL
        )
        return xy <= (xy_tol if xy_tol is not None else self.ARRIVE_M) and z_ok and yaw_ok

    # ------------------------------------------------------------------ flight commands
    def ensure_posctl(self, timeout_s: float = 3.0) -> Dict[str, Any]:
        """Put PX4 in POSCTL when it is in neither POSCTL nor OFFBOARD (it boots into AUTO.LOITER).

        mavros_controller streams /mavros/setpoint_raw/local only in POSCTL (HOVER_MODE, see its
        cmdloopCallback), and PX4 refuses OFFBOARD without a setpoint stream. Captain's ExtTakeOffTask
        loops on setMode(POSCTL)->setMode(OFFBOARD) and never gets past that loop otherwise - which is
        what happened on the real drone (cmd 132 received, no arming, watchdog STOP). This is the one
        mode change the SDK makes, and only on the ground before take-off."""
        s = self.tele.snapshot()
        if s['mode'] in topics.PRE_FLIGHT_MODES or self._srv_set_mode is None:
            return {'ok': True, 'mode': s['mode'], 'changed': False}
        self._srv_set_mode(custom_mode='POSCTL', custom_submode='')
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            s = self.tele.snapshot()
            if s['mode'] == 'POSCTL':
                time.sleep(1.0)  # let mavros_controller start its setpoint stream
                return {'ok': True, 'mode': 'POSCTL', 'changed': True}
            time.sleep(0.1)
        raise ControlError(f'PX4 did not switch to POSCTL (mode={s["mode"]})')

    def takeoff(self, height_m: Optional[float] = None, timeout_s: float = 40.0) -> Dict[str, Any]:
        """Captain TAKEOFF (ExtTakeOffTask: OFFBOARD, arm, climb to its hover height), then trim to height_m.
        Aborts with STOP_TASK when the measured z has not risen 3 cm within takeoff_progress_timeout_s (TJK
        rule: a takeoff the estimate cannot see climbing must not keep running) or when the estimate is lost."""
        height_m = self.hover_height_m if height_m is None else float(height_m)
        self._guard('takeoff', self.min_takeoff_battery)
        s0 = self.tele.snapshot()
        if not s0['armed'] and s0['mode'] not in topics.PRE_FLIGHT_MODES:
            self.ensure_posctl()
            s0 = self.tele.snapshot()
        z0 = s0['position'][2]
        self._ground_z = z0  # floor reference for land_smooth / teleop limits
        self._jumps_at_takeoff = s0['jumps']
        self._send_control(self.cmd['takeoff'])
        deadline = time.monotonic() + min(timeout_s, 30.0)
        progress_deadline = time.monotonic() + self.takeoff_progress_timeout_s
        max_rise = 0.0
        while True:
            s = self.tele.snapshot()
            if not s['localisation_ok']:
                self.hover()
                raise SafetyError(f'takeoff: localisation lost ({Telemetry.why_not_localised(s)}), holding')
            max_rise = max(max_rise, s['position'][2] - z0)
            if time.monotonic() > progress_deadline and max_rise < 0.03:
                self.hover()
                raise ControlError(
                    f'takeoff has no measured upward progress within {self.takeoff_progress_timeout_s:.0f} s '
                    f'(STOP_TASK sent)'
                )
            # done when the climb has settled (ExtTakeOffTask ended, mavros_controller holds), not merely when
            # the drone has left the ground by the arrival radius
            if (
                s['armed']
                and (s['position'][2] - z0) > 0.3
                and abs(s['velocity'][2]) < 0.1
                and (s['in_air'] is None or s['in_air'])
            ):
                break
            if time.monotonic() > deadline:
                raise ControlError(
                    f'timeout ({min(timeout_s, 30.0):.0f}s) waiting for takeoff (settled at hover height)'
                )
            time.sleep(0.05)
        reached = s['position'][2] - z0
        if abs(height_m - reached) > 0.05:
            self.set_goal(s['position'][0], s['position'][1], z0 + height_m)
            s = self._wait(lambda q: self.arrived(q), timeout_s, 'height trim')
        return {'ok': True, 'height_m': round(s['position'][2] - z0, 2), 'mode': s['mode']}

    def hover(self) -> Dict[str, Any]:
        """End the running Captain task (cmd STOP_TASK); mavros_controller holds the last target.
        Returns immediately - this is the interrupt primitive, so it must never block."""
        self.stop_goal()
        self._task_active = False
        self._send_control(self.cmd['stop'])
        return {
            'ok': True,
            'cmd': self.cmd['stop'],
            'mode': self.tele.snapshot()['mode'],
            'note': 'STOP_TASK sent; drone holds where it is',
        }

    def land(self, timeout_s: float = 60.0) -> Dict[str, Any]:
        """Captain LAND: AUTO.LAND and disarm on touchdown. Raises if still armed after timeout_s."""
        self.stop_goal()
        self._task_active = False
        self._send_control(self.cmd['land'])
        s = self._wait(
            lambda q: not q['armed'], timeout_s, 'touchdown+disarm', abort_if_localisation_lost=False
        )
        return {'ok': True, 'landed': True, 'landed_z': round(s['position'][2], 2), 'mode': s['mode']}

    def land_smooth(self, descend_to_m: float = 0.4, timeout_s: float = 60.0) -> Dict[str, Any]:
        """Gentle landing: vertical descent to ``descend_to_m`` *above the take-off ground reference* under
        position control (same speed limit as goto), then AUTO.LAND for the last stretch. World z is not used:
        the estimate drifts. If the estimate jumped since take-off the floor reference is gone, so it goes
        straight to AUTO.LAND (the FCU owns the landing, as in TJK owl_nav_v22); likewise if the descent cannot
        start or finish - landing must never be refused."""
        s = self.tele.snapshot()
        jumped = self._jumps_at_takeoff is not None and s['jumps'] != self._jumps_at_takeoff
        ref = self.ground_z if self.ground_z is not None else 0.0
        target_z = ref + descend_to_m
        if not jumped and self.airborne(s) and s['position'][2] > target_z + 0.05:
            try:
                self.goto(s['position'][0], s['position'][1], target_z, timeout_s=timeout_s)
            except (SafetyError, ControlError):
                pass  # low battery / localisation / timeout: AUTO.LAND directly
        return self.land(timeout_s)

    def goto(
        self,
        x: float,
        y: float,
        z: Optional[float] = None,
        *,
        yaw: Optional[float] = None,
        timeout_s: float = 120.0,
    ) -> Dict[str, Any]:
        """Blocking fly-to. Requires airborne (takeoff first). Captain runs obstacle avoidance when enabled."""
        self._guard('goto', self.min_flight_battery)
        snap = self.tele.snapshot()
        if not (snap['armed'] and snap['mode'] in self.FLIGHT_MODES):
            raise SafetyError(f'goto: not airborne (armed={snap["armed"]}, mode={snap["mode"]})')
        self.set_goal(x, y, z, yaw, restart=True)
        t0 = time.monotonic()
        try:
            s = self._wait(lambda q: self.arrived(q), timeout_s, f'goal ({x:.1f},{y:.1f})')
        except ControlError:
            self.hover()
            raise
        return {
            'ok': True,
            'target': [round(x, 2), round(y, 2), round(z if z is not None else s['position'][2], 2)],
            'elapsed_s': round(time.monotonic() - t0, 2),
            'position': [round(c, 2) for c in s['position']],
        }

    def rotate(self, dyaw: float, timeout_s: float = 20.0) -> Dict[str, Any]:
        self._guard('rotate', None)
        s = self.tele.snapshot()
        target = math.remainder(s['yaw'] + dyaw, 2 * math.pi)
        return self.goto(
            s['position'][0], s['position'][1], s['position'][2], yaw=target, timeout_s=timeout_s
        )

    def set_gimbal(self, pitch: float) -> Dict[str, Any]:
        """Vendor interface takes a *delta* pitch in radians; we track the commanded absolute pitch
        open loop from the launch default (init_pitch), clamped to the gimbal's mechanical range."""
        pitch = float(pitch)
        if not topics.GIMBAL_MIN_PITCH_RAD <= pitch <= topics.GIMBAL_MAX_PITCH_RAD:
            raise ControlError(
                f'gimbal pitch {math.degrees(pitch):.0f} deg outside '
                f'[{math.degrees(topics.GIMBAL_MIN_PITCH_RAD):.0f}, {math.degrees(topics.GIMBAL_MAX_PITCH_RAD):.0f}] deg'
            )
        self._pub_gimbal.publish(self._Float32(data=pitch - self._gimbal_pitch))
        self._gimbal_pitch = pitch
        return {'ok': True, 'pitch': pitch, 'pitch_deg': round(math.degrees(pitch), 1)}
