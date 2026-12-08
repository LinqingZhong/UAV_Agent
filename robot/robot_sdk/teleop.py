"""Keyboard teleop: held keys -> a target that drifts ahead of the drone; goals streamed to Captain's setpoint task.

    teleop = Teleop(robot, lock=service.motion_lock)
    teleop.update(['w', 'd'])      # the client reports the held keys at >= 5 Hz
    teleop.update([])              # all keys released -> hold immediately
    teleop.status()

Mapping
-------
Body-frame directions: w/s forward/back, a/d left/right, q/e yaw left/right, r/f up/down (arrow keys alias
to wasd). Every tick (rate_hz) the "carrot" moves by speed * dt in the held direction, but it is clamped to
max_lead ahead of the drone's real position so it can never run away from a blocked or slow drone, to
[min_height, max_height], and to max_radius around the odom origin. Each tick publishes one goal; the running
setpoint task picks it up by sequence (no task restart while teleop is active).

Hold semantics: no key held, or no update for deadman_s (client died, Wi-Fi dropped, browser tab hidden)
-> STOP_TASK, the drone brakes and holds where it is. Releasing a key stops that axis at once.
This is kinematics only: every control loop stays in PX4 / mavros_controller / Captain.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Iterable, Optional, Set

from .owl import ControlError, OwlRobot, SafetyError


class Teleop:
    KEYS = {
        'w': 'forward',
        'arrowup': 'forward',
        's': 'back',
        'arrowdown': 'back',
        'a': 'left',
        'arrowleft': 'left',
        'd': 'right',
        'arrowright': 'right',
        'q': 'yaw_left',
        'e': 'yaw_right',
        'r': 'up',
        'f': 'down',
    }

    def __init__(
        self,
        robot: OwlRobot,
        lock: threading.Lock,
        *,
        rate_hz: float = 5.0,
        speed_mps: float = 1.0,
        yaw_rate_dps: float = 45.0,
        max_lead_m: float = 0.5,
        max_height_m: float = 3.0,
        min_height_m: float = 0.3,
        max_radius_m: float = 10.0,
        deadman_s: float = 0.5,
    ):
        self.robot, self.lock = robot, lock
        self.rate_hz, self.dt = float(rate_hz), 1.0 / float(rate_hz)
        self.speed_mps, self.yaw_rate = float(speed_mps), math.radians(float(yaw_rate_dps))
        self.max_lead_m, self.max_height_m, self.min_height_m, self.max_radius_m = map(
            float, (max_lead_m, max_height_m, min_height_m, max_radius_m)
        )
        self.deadman_s = float(deadman_s)
        self._state_lock = threading.Lock()
        self._keys: Set[str] = set()
        self._last_update = 0.0
        self._active = False
        self._holds_lock = False
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._target: Optional[Dict[str, float]] = None
        self.ticks = 0
        self.last_stop: Optional[str] = None
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------ public
    @classmethod
    def normalize(cls, keys: Iterable[str]) -> Set[str]:
        out: Set[str] = set()
        for k in keys or ():
            k = str(k).strip().lower()
            if k in cls.KEYS:
                out.add(cls.KEYS[k])
        return out

    @property
    def active(self) -> bool:
        with self._state_lock:
            return self._active

    def update(self, keys: Iterable[str]) -> Dict[str, Any]:
        """Record the currently held keys. Starts teleop on the first non-empty update, stops it when
        all keys are released. Raises ControlError/SafetyError if teleop cannot start."""
        keys = self.normalize(keys)
        with self._state_lock:
            self._keys = keys
            self._last_update = time.monotonic()
            stop_needed = self._active and not keys
            start_needed = (not self._active) and bool(keys)
        if stop_needed:
            self.stop('keys released')
        if start_needed:
            self._start()
        return self.status()

    def stop(self, reason: str = 'operator') -> Dict[str, Any]:
        """Hold the drone (STOP_TASK) and release the motion lock. Idempotent, safe from any thread."""
        with self._state_lock:
            was_active, self._active = self._active, False
            holds, self._holds_lock = self._holds_lock, False
            self._keys = set()
            self.last_stop = reason if was_active else self.last_stop
        self._stop_evt.set()
        if was_active:
            try:
                self.robot.hover()
            finally:
                if holds:
                    self.lock.release()
        return self.status()

    def status(self) -> Dict[str, Any]:
        with self._state_lock:
            keys, active, target = (
                sorted(self._keys),
                self._active,
                dict(self._target) if self._target else None,
            )
            age = time.monotonic() - self._last_update if self._last_update else None
            return {
                'active': active,
                'keys': keys,
                'target': target,
                'ticks': self.ticks,
                'last_age_s': None if age is None else round(age, 3),
                'last_stop': self.last_stop,
                'last_error': self.last_error,
                'rate_hz': self.rate_hz,
                'speed_mps': self.speed_mps,
            }

    # ------------------------------------------------------------------ internals
    def _start(self) -> None:
        if not self.lock.acquire(blocking=False):
            raise ControlError('teleop: another motion is running (hover/land to interrupt)')
        try:
            s = self.robot.state()
            if not (s['armed'] and s['mode'] in self.robot.ctrl.FLIGHT_MODES):
                raise SafetyError('teleop: drone is not airborne (takeoff first)')
            if not s['localisation_ok']:
                raise SafetyError('teleop: localisation is stale, refusing to move')
            self.robot.ctrl._guard('teleop', self.robot.ctrl.min_flight_battery)
            self._target = dict(x=s['position'][0], y=s['position'][1], z=s['position'][2], yaw=s['yaw'])
            with self._state_lock:
                self._active, self._holds_lock = True, True
                self.last_error, self.last_stop = None, None
                self.ticks = 0
                self._first_tick = True
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name='teleop')
            self._thread.start()
        except Exception:
            self.lock.release()
            raise

    def _loop(self) -> None:
        while not self._stop_evt.wait(self.dt):
            with self._state_lock:
                keys, age = set(self._keys), time.monotonic() - self._last_update
            if not self._active:
                return
            if age > self.deadman_s:
                self.stop('deadman: no key update for %.1fs' % age)
                return
            if not keys:
                self.stop('keys released')
                return
            with self._state_lock:
                first, self._first_tick = self._first_tick, False
            try:
                self._tick(keys, restart=first)  # first goal starts Captain's setpoint task
            except (ControlError, SafetyError) as exc:
                self.last_error = str(exc)
                self.stop('aborted: ' + str(exc))
                return

    def _tick(self, keys: Set[str], restart: bool = False) -> None:
        s = self.robot.state()
        if not s['localisation_ok']:
            raise SafetyError('teleop: localisation lost')
        self.robot.ctrl._guard('teleop', self.robot.ctrl.min_flight_battery)
        fx = float('forward' in keys) - float('back' in keys)
        fy = float('left' in keys) - float('right' in keys)
        fz = float('up' in keys) - float('down' in keys)
        dyaw = self.yaw_rate * (float('yaw_left' in keys) - float('yaw_right' in keys))
        norm = math.hypot(fx, fy)
        if norm > 1.0:
            fx, fy = fx / norm, fy / norm
        if getattr(self.robot, 'backend', None) == 'ego_planner':
            self.robot.set_velocity(
                fx * self.speed_mps,
                fy * self.speed_mps,
                fz * self.speed_mps,
                yaw_rate=dyaw,
                timeout_s=self.deadman_s,
            )
            self.ticks += 1
            return
        yaw = s['heading']  # world heading; the backend maps it into the FCU frame
        c, sn = (
            math.cos(s['heading']),
            math.sin(s['heading']),
        )  # body->world: vision heading (EKF yaw may be 180 deg off)
        px, py, pz = s['position']
        t = self._target if self._target is not None else dict(x=px, y=py, z=pz, yaw=yaw)
        # carrot = previous carrot + this tick's drift (body -> world), then bounded to max_lead ahead of the drone
        tx = t['x'] + (c * fx - sn * fy) * self.speed_mps * self.dt
        ty = t['y'] + (sn * fx + c * fy) * self.speed_mps * self.dt
        gz = self.robot.ground_z or 0.0  # height limits are above the ground, not world z
        tz = min(max(t['z'] + fz * self.speed_mps * self.dt, gz + self.min_height_m), gz + self.max_height_m)
        dx, dy = tx - px, ty - py
        lead = math.hypot(dx, dy)
        if lead > self.max_lead_m:  # bound the carrot ahead of the real position
            dx, dy = dx / lead * self.max_lead_m, dy / lead * self.max_lead_m
        tx, ty = px + dx, py + dy
        radius = math.hypot(tx, ty)
        if radius > self.max_radius_m:  # geofence around the odom origin
            tx, ty = tx / radius * self.max_radius_m, ty / radius * self.max_radius_m
        t.update(x=tx, y=ty, z=tz, yaw=yaw + dyaw * self.dt if dyaw else yaw)
        self.robot.set_goal(tx, ty, tz, yaw=t['yaw'], restart=restart)
        self.ticks += 1
