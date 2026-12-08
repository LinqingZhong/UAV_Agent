"""Kinematic stand-in for the vendor stack (Captain + mavros_controller + PX4) so the SDK, the HTTP service
and the web console can be exercised on a laptop. NOT a flight dynamics model: it moves toward whatever goal
it was last given at a bounded speed, which is what the position-controlled drone does.

Reacts to what the SDK publishes (seen through fake_ros.Spy):
    /control TAKEOFF (20) -> OFFBOARD + armed, climb to hover height  (built-in TakeOffTask)
    /control SETPOINT (102) -> fly to the latest /move_base_simple/goal  (SetpointTask, new goal wins)
    /control 100 -> hold where it is                             (STOP_TASK -> mavros_controller HOVER_MODE)
    /control 21  -> AUTO.LAND: descend, disarm, POSCTL           (built-in landing task)
Publishes /mavros/state, /mavros/local_position/odom, /mavros/battery, /mavros/rc/in at ``hz``.
Publishes /mavros/extended_state (PX4 land detector: in air once armed and off the ground).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

from ..owl import topics
from . import fake_ros


class FakeDrone:
    def __init__(
        self,
        spy: fake_ros.Spy,
        *,
        hover_height_m: float = 1.0,
        speed_mps: float = 1.0,
        yaw_rate_dps: float = 90.0,
        land_speed_mps: float = 0.6,
        hz: float = 20.0,
        battery: float = 0.9,
        voltage: float = 15.8,
        start: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        self.spy = spy
        self.hover_height_m, self.speed_mps, self.land_speed_mps = hover_height_m, speed_mps, land_speed_mps
        self.yaw_rate = math.radians(yaw_rate_dps)
        self.hz = hz
        self.battery, self.voltage = battery, voltage
        self.pos = list(start)
        self.vel = [0.0, 0.0, 0.0]
        self.yaw = 0.0
        self.ekf_yaw_offset = 0.0  # EKF yaw minus true yaw: emulate the mag/vision 180 deg flip
        self.vel_bias_z = 0.0  # velocity mode: EKF vz bias the FCU cannot see (tilt / prop wash)
        self.hold_z_offset = 0.0  # position hold: metres the FCU settles above the reference (Owl: ~0.1)
        self.mode, self.armed = 'POSCTL', False
        self.task: Optional[str] = None  # 'takeoff' | 'setpoint' | 'land' | None (hold)
        self.task_target_z = 0.0
        self.goal: Optional[Dict[str, float]] = None
        self._seen = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t_bat = self._t_rc = 0.0
        self.log: list = []
        self._t_cam = 0.0
        self._t_stream = 0.0
        self.stream_goal: Optional[Dict[str, float]] = None
        self.vel_cmd: Optional[list] = None
        self.vel_yaw_rate = 0.0  # velocity mode with yaw ignored: commanded CCW rate (rad/s)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> 'FakeDrone':
        self._thread = threading.Thread(target=self._loop, daemon=True, name='fake-drone')
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        dt = 1.0 / self.hz
        while not self._stop.wait(dt):
            self.tick(dt)

    def state(self) -> Dict[str, Any]:
        return dict(
            position=list(self.pos),
            yaw=self.yaw,
            mode=self.mode,
            armed=self.armed,
            task=self.task,
            goal=self.goal,
        )

    # ------------------------------------------------------------------ one step
    def tick(self, dt: float) -> None:
        self._drain()
        self._step(dt)
        self._publish()

    def _drain(self) -> None:
        pub = self.spy.published
        for topic, msg, _ in pub[self._seen :]:
            if topic == topics.t('control'):
                self._on_cmd(msg.cmd)
            elif topic == topics.t('goal'):
                q = msg.pose.orientation
                self.goal = dict(
                    x=msg.pose.position.x,
                    y=msg.pose.position.y,
                    z=msg.pose.position.z,
                    yaw=topics.yaw_from_quaternion(q.x, q.y, q.z, q.w),
                )
            elif topic == topics.t('setpoint_raw'):
                # native backend: PositionTarget in the mavros 'map' frame (world rotated +90 deg about z)
                p, v = msg.position, msg.velocity
                wx, wy, wz = p.y, -p.x, p.z
                vx, vy, vz = v.y, -v.x, v.z
                self._t_stream = time.time()
                self.spy.stream_fresh = True
                # yaw setpoints are in the FCU's (EKF) frame; the true heading is that minus the EKF offset
                self.stream_goal = dict(
                    x=wx, y=wy, z=wz, yaw=topics.map_yaw_to_world(msg.yaw - self.ekf_yaw_offset)
                )
                if self.armed and self.mode == 'OFFBOARD':
                    if (getattr(msg, 'type_mask', 0) & 0x7) == 0x7:  # position ignored -> velocity setpoint
                        self.vel_cmd = [vx, vy, vz]  # velocity feed-forward: move at that speed
                        if (msg.type_mask & 1024) and not (
                            msg.type_mask & 2048
                        ):  # yaw ignored, rate used: CCW positive like the world yaw
                            self.vel_yaw_rate = float(msg.yaw_rate)
                    else:
                        self.vel_cmd = None
                        self.vel_yaw_rate = 0.0
                        self.goal = dict(self.stream_goal)  # position setpoint: fly to it
                        self.task = 'setpoint'
            elif not self.armed or self.mode != 'OFFBOARD':
                self.vel_yaw_rate = 0.0
        self._seen = len(pub)

    def _on_cmd(self, cmd: int) -> None:
        self.log.append((time.time(), cmd, self.task))
        if cmd == topics.ControlCmd.TAKEOFF and not self.armed:
            self.armed, self.mode, self.task = True, 'OFFBOARD', 'takeoff'
            self.task_target_z = self.pos[2] + self.hover_height_m
        elif cmd == topics.ControlCmd.SETPOINT:
            if self.armed:
                self.mode, self.task = 'OFFBOARD', 'setpoint'
        elif cmd == topics.ControlCmd.STOP_TASK:
            self.task = None
        elif cmd in (topics.ControlCmd.LAND, topics.ControlCmd.LAND_EXT) and self.armed:
            self.mode, self.task = 'AUTO.LAND', 'land'

    def _step(self, dt: float) -> None:
        x, y, z = self.pos
        if self.armed and self.mode == 'OFFBOARD' and self.vel_cmd:
            x, y, z = (
                x + self.vel_cmd[0] * dt,
                y + self.vel_cmd[1] * dt,
                z + max(-self.speed_mps, min(self.speed_mps, self.vel_cmd[2] + self.vel_bias_z)) * dt,
            )
            z = max(z, 0.0)
            self.yaw += self.vel_yaw_rate * dt
        elif self.task == 'takeoff':
            z = min(z + self.speed_mps * dt, self.task_target_z)
            if z >= self.task_target_z - 1e-6:
                self.task = None

        elif self.task == 'setpoint' and self.goal:
            g = self.goal
            dxy = math.hypot(g['x'] - x, g['y'] - y)
            step = self.speed_mps * dt
            if dxy > 1e-6:
                k = min(1.0, step / dxy)
                x, y = x + (g['x'] - x) * k, y + (g['y'] - y) * k
            z += max(-step, min(step, g['z'] + self.hold_z_offset - z))
            dyaw = math.remainder(g['yaw'] - self.yaw, 2 * math.pi)
            self.yaw += max(-self.yaw_rate * dt, min(self.yaw_rate * dt, dyaw))
        elif self.task == 'land':
            z = max(0.0, z - self.land_speed_mps * dt)
            if z <= 1e-6:
                z, self.armed, self.mode, self.task = 0.0, False, 'POSCTL', None
        self.vel = [(x - self.pos[0]) / dt, (y - self.pos[1]) / dt, (z - self.pos[2]) / dt]
        self.pos = [x, y, z]

    def _publish(self) -> None:
        now = time.time()
        if now - self._t_stream > 0.5:  # PX4 offboard timeout: no setpoint stream -> not armable, failsafe
            self.spy.stream_fresh = False
            self.vel_cmd = None
            self.vel_yaw_rate = 0.0
        if self.spy.mode_override:  # a set_mode service call (SDK / Captain) -> PX4 mode changes
            self.mode, self.spy.mode_override = self.spy.mode_override, None
            if self.mode == 'AUTO.LAND' and self.armed:
                self.task = 'land'
            elif self.mode == 'POSCTL' and self.task == 'setpoint':
                self.task = None
        if self.spy.arm_override is not None:  # a cmd/arming service call (SDK / Captain)
            self.armed, self.spy.arm_override = self.spy.arm_override, None
            if self.armed and self.mode != 'AUTO.LAND':
                self.task = 'setpoint' if self.stream_goal else self.task
        self.spy.px4(self.mode, armed=self.armed)
        self.spy.odom(
            self.pos[0],
            self.pos[1],
            self.pos[2],
            yaw=self.yaw,
            ekf_yaw_offset=self.ekf_yaw_offset,
            vx=self.vel[0],
            vy=self.vel[1],
            vz=self.vel[2],
        )
        self.spy.landed(2 if (self.armed and self.pos[2] > 0.05) else 1)
        if self.spy.extra_stream and self.spy.rx_cb:
            for _ in range(2):  # ~40 Hz foreign stream (2 per 20 Hz tick)
                self.spy.rx_cb(None)
        if now - self._t_bat > 1.0:
            self._t_bat = now
            self.spy.battery(self.battery, self.voltage)
        if now - self._t_rc > 0.2:
            self._t_rc = now
            self.spy.rc()
        if now - self._t_cam > 0.2:
            self._t_cam = now
            self.spy.image(320, 180, data=self._camera_frame())

    def _camera_frame(self):
        """Synthetic gimbal view: sky/ground with a grid that scrolls with the drone, a block standing at
        world (2, 0), a crosshair and a yaw tick. BGR uint8 like the vendor topic."""
        import numpy as np

        h, w = 180, 320
        img = np.zeros((h, w, 3), np.uint8)
        img[: h // 2] = (60, 90, 120)  # sky (BGR)
        img[h // 2 :] = (40, 70, 40)  # ground
        for gx in range(-10, 11):  # 1 m grid, 10 px per metre, moves with x
            px = int(w / 2 + (gx - self.pos[0]) * 10)
            if 0 <= px < w:
                img[h // 2 :, px] = (80, 140, 80)
        for gy in range(9):  # horizontal lines scroll with y
            py = int(h / 2 + (gy + self.pos[1] % 1.0) * 10)
            if h // 2 <= py < h:
                img[py, :] = (80, 140, 80)
        dist = max(0.3, math.hypot(2.0 - self.pos[0], self.pos[1]))  # block ahead at (2, 0)
        size = int(min(160, 120 / dist))
        cx, cy = int(w / 2 - self.pos[1] * 40), int(h * 0.78)
        img[max(cy - size, 0) : cy, max(cx - size // 2, 0) : min(cx + size // 2, w)] = (40, 40, 200)
        img[h // 2 - 10 : h // 2 + 10, w // 2] = (255, 255, 255)  # crosshair
        img[h // 2, w // 2 - 10 : w // 2 + 10] = (255, 255, 255)
        tick = int(w / 2 + math.sin(self.yaw) * 80)  # yaw indicator
        tick = max(1, min(tick, w - 3))
        img[5:12, tick : tick + 2] = (0, 220, 255)
        return img
