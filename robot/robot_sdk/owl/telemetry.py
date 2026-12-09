"""Telemetry: thread-safe snapshot of the vendor state topics.

    tele = Telemetry(); tele.start()
    snap = tele.snapshot()      # dict, all plain floats / bools, JSON-safe

Snapshot fields: position[x,y,z], velocity[x,y,z], yaw, armed, mode, airborne, battery_fraction,
battery_voltage, odom_fresh, odom_age_s, rc_ok (True when the RC link is present), landed_state (PX4 land
detector through /mavros/extended_state: 0 undefined, 1 on ground, 2 in air; None until a message arrives),
grounded / in_air (True/False while that message is fresh, else None), position_ok (inside the world
limit), jump_recent (an odom jump was seen within the settle window), jumps (jump count since start),
localisation_ok = odom_fresh and position_ok and not jump_recent.

"localisation_ok" is deliberately more than "messages arrive". On the bench the vendor estimate drifted
1.7 m in 50 min with the drone untouched, and later ran away to the -1e6 clamp while still publishing at
full rate, so freshness alone proves nothing. The checks follow TJK-UAV's owl_nav_v22: a jump between two
samples (> max_jump_m + max_speed*dt, or yaw > max_yaw_jump) invalidates the estimate for a settle window,
an estimate outside the world limit is diverged, and "on the ground" comes from the FCU's land detector,
never from a height.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from statistics import median
from typing import Any, Dict, Optional

from . import topics


class Telemetry:
    def __init__(
        self,
        *,
        home_z: Optional[float] = None,
        stale_s: float = topics.POSE_STALE_S,
        max_position_m: float = topics.MAX_POSITION_M,
        max_jump_m: float = topics.MAX_JUMP_M,
        max_speed_mps: float = topics.MAX_SPEED_MPS,
        max_yaw_jump_rad: float = topics.MAX_YAW_JUMP_RAD,
        jump_settle_s: float = topics.JUMP_SETTLE_S,
        ext_stale_s: float = topics.EXTENDED_STATE_STALE_S,
        vision_required: bool = True,
        track_observations: bool = False,
    ):
        self._lock = threading.Lock()
        self._odom: Optional[Dict[str, Any]] = None
        self._odom_t = 0.0
        self._odom_history = deque(maxlen=4096) if track_observations else None
        self._odom_epoch = 0
        self._vision_yaw: Optional[float] = None  # FAST-LIO heading (same world frame as odom)
        self._vision_t = 0.0
        self._vision_heights: deque = deque(maxlen=32)
        self._mode, self._armed = 'UNKNOWN', False
        self._battery: Dict[str, float] = {}
        self._rc_t = 0.0
        self._rc_channels: tuple = ()
        self._home_z = home_z
        self._stale_s = stale_s
        self._max_position_m = float(max_position_m)
        self._max_jump_m = float(max_jump_m)
        self._max_speed_mps = float(max_speed_mps)
        self._max_yaw_jump_rad = float(max_yaw_jump_rad)
        self._jump_settle_s = float(jump_settle_s)
        self._ext_stale_s = float(ext_stale_s)
        # The Owl's position *is* the FAST-LIO pose fed through the EKF. With the vision pose gone (the
        # MID360 stalled twice in one day) the EKF keeps dead-reckoning for a while and still looks
        # "fresh": without this flag the drone would take off on a drifting estimate.
        self._vision_required = bool(vision_required)
        self._landed: Optional[int] = None
        self._vtol: Optional[int] = None
        self._landed_t = 0.0
        self._jumps = 0
        self._last_jump_t: Optional[float] = None
        self._subs = []
        self._ros = None

    @property
    def max_position_m(self) -> float:
        return self._max_position_m

    # ------------------------------------------------------------------ lifecycle
    def start(self, *, namespace: str = '') -> None:
        import rospy
        from geometry_msgs.msg import PoseStamped
        from mavros_msgs.msg import ExtendedState, RCIn, State
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import BatteryState

        self._ros = rospy
        self._subs += [
            rospy.Subscriber(namespace + topics.t('odom'), Odometry, self._cb_odom, queue_size=1),
            rospy.Subscriber(namespace + topics.t('vision_pose'), PoseStamped, self._cb_vision, queue_size=1),
            rospy.Subscriber(namespace + topics.t('state'), State, self._cb_state, queue_size=1),
            rospy.Subscriber(
                namespace + topics.t('extended_state'), ExtendedState, self._cb_ext, queue_size=1
            ),
            rospy.Subscriber(namespace + topics.t('battery'), BatteryState, self._cb_battery, queue_size=1),
            rospy.Subscriber(namespace + topics.t('rc'), RCIn, self._cb_rc, queue_size=1),
        ]

    def stop(self) -> None:
        for s in self._subs:
            s.unregister()
        self._subs = []

    def wait_for_odom(self, timeout_s: float = 10.0) -> Dict[str, Any]:
        """Wait for a fresh odom. Deliberately not for localisation_ok: a diverged estimate must still let the
        service start, so the console can show *why* every motion is refused."""
        if timeout_s <= 0:
            return self.snapshot()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            snap = self.snapshot()
            if snap['odom_fresh']:
                return snap
            time.sleep(0.05)
        raise TimeoutError(f'no fresh {topics.t("odom")} within {timeout_s}s (is LIO/VIO running?)')

    # ------------------------------------------------------------------ callbacks
    def _cb_odom(self, msg) -> None:
        p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
        yaw = topics.yaw_from_quaternion(q.x, q.y, q.z, q.w)
        now = time.time()
        with self._lock:
            prev, prev_t = self._odom, self._odom_t
            frame = msg.header.frame_id.lstrip('/')
            stamp = getattr(msg.header, 'stamp', None)
            stamp_s = stamp.to_sec() if stamp is not None else None
            jump = False
            if prev is not None and prev.get('frame') == frame and 0.0 <= now - prev_t <= self._stale_s:
                dt = now - prev_t
                jumped = (
                    math.dist([p.x, p.y, p.z], prev['position']) > self._max_jump_m + self._max_speed_mps * dt
                )
                # The EKF yaw may flip 180 deg when it sides with the magnetometer against FAST-LIO (position
                # intact) - not a localisation jump. The vision yaw is the heading we fly by; judge that one.
                turned = (
                    not self._vision_fresh_now(now)
                    and abs(math.remainder(yaw - prev['yaw'], 2 * math.pi)) > self._max_yaw_jump_rad
                )
                if jumped or turned:
                    self._jumps += 1
                    self._last_jump_t = now
                    jump = True
            if prev is not None and (
                jump
                or prev['frame'] != frame
                or now - prev_t > self._stale_s
                or (stamp_s is not None and prev['stamp_s'] is not None and stamp_s < prev['stamp_s'])
            ):
                self._odom_epoch += 1
                if self._odom_history is not None:
                    self._odom_history.clear()
            self._odom = dict(
                position=[p.x, p.y, p.z],
                velocity=[v.x, v.y, v.z],
                yaw=yaw,
                frame=frame,
                quaternion=(q.x, q.y, q.z, q.w),
                stamp_s=stamp_s,
                epoch=self._odom_epoch,
            )
            self._odom_t = now
            if (
                self._odom_history is not None
                and stamp_s
                and (not self._odom_history or stamp_s > self._odom_history[-1]['stamp_s'])
            ):
                heading = self._vision_yaw if self._vision_fresh_now(now) else yaw
                self._odom_history.append(
                    {
                        **self._odom,
                        'position': (p.x, p.y, p.z),
                        'velocity': (v.x, v.y, v.z),
                        'heading': heading,
                    }
                )
            # Floor reference = first *sane* odom z. A diverged estimate (the -1e6 clamp seen after FAST-LIO
            # died) must not become the floor for the lifetime of the process.
            if self._home_z is None and math.sqrt(p.x * p.x + p.y * p.y + p.z * p.z) <= self._max_position_m:
                self._home_z = p.z

    def _vision_fresh_now(self, now: float) -> bool:
        return self._vision_yaw is not None and 0.0 <= now - self._vision_t < self._stale_s

    def _cb_vision(self, msg) -> None:
        q = msg.pose.orientation
        yaw = topics.yaw_from_quaternion(q.x, q.y, q.z, q.w)
        header = getattr(msg, 'header', None)
        stamp = getattr(header, 'stamp', None)
        stamp_s = stamp.to_sec() if stamp is not None else None
        frame = getattr(header, 'frame_id', '').lstrip('/')
        z = getattr(getattr(msg.pose, 'position', None), 'z', None)
        with self._lock:
            prev, now = self._vision_yaw, time.time()
            if (
                self._vision_fresh_now(now)
                and abs(math.remainder(yaw - prev, 2 * math.pi)) > self._max_yaw_jump_rad
            ):
                self._jumps += 1
                self._last_jump_t = now
            self._vision_yaw = yaw
            self._vision_t = now
            if frame and stamp_s and math.isfinite(stamp_s) and z is not None and math.isfinite(z):
                epoch = self._odom_epoch
                if self._vision_heights and self._vision_heights[-1][:2] != (frame, epoch):
                    self._vision_heights.clear()
                if not self._vision_heights or stamp_s > self._vision_heights[-1][2]:
                    self._vision_heights.append((frame, epoch, stamp_s, now, float(z)))
            if self._odom_history and 0 <= now - self._odom_t <= 0.035:
                header_stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
                sample = self._odom_history[-1]
                if header_stamp is None or abs(header_stamp.to_sec() - sample['stamp_s']) <= 0.035:
                    sample['heading'] = yaw

    def _cb_state(self, msg) -> None:
        with self._lock:
            self._mode, self._armed = msg.mode, bool(msg.armed)

    def _cb_ext(self, msg) -> None:
        with self._lock:
            self._landed, self._vtol, self._landed_t = (
                int(msg.landed_state),
                int(getattr(msg, 'vtol_state', 0)),
                time.time(),
            )

    def _cb_battery(self, msg) -> None:
        pct = msg.percentage if msg.percentage <= 1.0 else msg.percentage / 100.0
        with self._lock:
            self._battery = dict(
                fraction=float(pct),
                voltage=float(msg.voltage),
                current=float(getattr(msg, 'current', float('nan'))),
            )

    def _cb_rc(self, msg) -> None:
        with self._lock:
            self._rc_t = time.time()
            self._rc_channels = tuple(msg.channels)

    # ------------------------------------------------------------------ read
    def localization_frame(self):
        """Return the current localization frame and reset epoch for map consumers."""
        with self._lock:
            return (self._odom['frame'], self._odom_epoch) if self._odom else (None, self._odom_epoch)

    def latest_stamped_pose(self):
        with self._lock:
            odom = self._odom
            if odom is None or odom['stamp_s'] is None:
                return None
            return (
                odom['stamp_s'],
                tuple(odom['position']),
                tuple(odom['velocity']),
                odom['quaternion'],
                odom['frame'],
                self._odom_epoch,
            )

    def observation_pose(self, stamp_s: float, epoch: int) -> Optional[Dict[str, Any]]:
        """Recover a sensor-stamped pose within the current odometry epoch."""
        with self._lock:
            if not self._odom_history or epoch != self._odom_epoch or not math.isfinite(stamp_s):
                return None
            newer = None
            for older in reversed(self._odom_history):
                if older['stamp_s'] > stamp_s:
                    newer = older
                    continue
                if older['stamp_s'] == stamp_s:
                    return dict(older)
                if newer is None or newer['stamp_s'] - older['stamp_s'] > 0.12:
                    return None
                fraction = (stamp_s - older['stamp_s']) / (newer['stamp_s'] - older['stamp_s'])
                heading_delta = math.remainder(newer['heading'] - older['heading'], 2 * math.pi)
                quaternion = newer['quaternion']
                if sum(a * b for a, b in zip(older['quaternion'], quaternion)) < 0:
                    quaternion = tuple(-value for value in quaternion)
                return {
                    **older,
                    'stamp_s': stamp_s,
                    'position': tuple(
                        a + fraction * (b - a) for a, b in zip(older['position'], newer['position'])
                    ),
                    'velocity': tuple(
                        a + fraction * (b - a) for a, b in zip(older['velocity'], newer['velocity'])
                    ),
                    'quaternion': tuple(
                        a + fraction * (b - a) for a, b in zip(older['quaternion'], quaternion)
                    ),
                    'heading': math.remainder(older['heading'] + fraction * heading_delta, 2 * math.pi),
                }
        return None

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            odom, odom_t = self._odom, self._odom_t
            vision_yaw, vision_t = self._vision_yaw, self._vision_t
            mode, armed = self._mode, self._armed
            bat = dict(self._battery)
            rc_age = time.time() - self._rc_t if self._rc_t else None
            home_z = self._home_z
            landed, landed_t, jumps, last_jump = self._landed, self._landed_t, self._jumps, self._last_jump_t
            observations = {}
            if self._odom_history is not None:
                observations = dict(
                    odom_stamp_s=odom['stamp_s'] if odom else None,
                    odom_epoch=odom['epoch'] if odom else None,
                    odom_frame=odom['frame'] if odom else None,
                )
            height = None
            if odom is not None and odom['stamp_s'] and self._vision_heights:
                frame, epoch, stamp, received, z = self._vision_heights[-1]
                if (
                    (frame, epoch) == (odom['frame'], odom['epoch'])
                    and 0.0 <= time.time() - received < self._stale_s
                    and abs(stamp - odom['stamp_s']) <= 0.25
                ):
                    recent = [(ts, v) for _, _, ts, _, v in self._vision_heights if stamp - ts <= 0.6]
                    values = [v for _, v in recent]
                    ground = median(values) if len(values) >= 4 and max(values) - min(values) <= 0.035 else None
                    earlier = next(((ts, v) for ts, v in recent if 0.2 <= stamp - ts <= 0.4), None)
                    vz = (z - earlier[1]) / (stamp - earlier[0]) if earlier is not None else None
                    height = dict(z=z, stamp_s=stamp, frame=frame, epoch=epoch, stable_z=ground, vz_mps=vz)
        now = time.time()
        age = now - odom_t if odom_t else float('inf')
        odom_fresh = odom is not None and age < self._stale_s
        if odom is None:
            pos, vel, yaw = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0
        else:
            pos, vel, yaw = list(odom['position']), list(odom['velocity']), odom['yaw']
        # Heading for body<->world rotation: the vision yaw while it is fresh (it is the yaw of the frame
        # the positions are in); the EKF yaw otherwise. The two can differ by 180 deg when the EKF sides
        # with the magnetometer against FAST-LIO (seen at arming on the Owl).
        vision_fresh = vision_yaw is not None and 0.0 <= now - vision_t < self._stale_s
        heading = vision_yaw if vision_fresh else yaw
        ext_fresh = landed is not None and now - landed_t < self._ext_stale_s
        grounded = (landed == topics.LANDED_ON_GROUND) if ext_fresh else None
        in_air = (landed == topics.LANDED_IN_AIR) if ext_fresh else None
        position_ok = odom is not None and math.sqrt(sum(c * c for c in pos)) <= self._max_position_m
        jump_recent = last_jump is not None and now - last_jump < self._jump_settle_s
        if in_air is not None:
            airborne = in_air  # the FCU's land detector decides
        else:
            airborne = odom is not None and (
                (pos[2] - (home_z if home_z is not None else pos[2])) > 0.3 or armed
            )
        return {
            't': odom_t,
            **observations,
            'position': pos,
            'velocity': vel,
            'yaw': yaw,
            'yaw_deg': math.degrees(yaw),
            'vision_yaw': vision_yaw,
            'vision_yaw_deg': None if vision_yaw is None else math.degrees(vision_yaw),
            'vision_fresh': vision_fresh,
            'vision_height': height,
            'heading': heading,
            'heading_deg': math.degrees(heading),
            'armed': armed,
            'mode': mode,
            'airborne': airborne,
            'landed_state': landed,
            'grounded': grounded,
            'in_air': in_air,
            'battery_fraction': bat.get('fraction'),
            'battery_voltage': bat.get('voltage'),
            'battery_current_a': bat.get('current'),
            'odom_fresh': odom_fresh,
            'odom_age_s': age if math.isfinite(age) else None,
            'position_ok': position_ok,
            'max_position_m': self._max_position_m,
            'jump_recent': jump_recent,
            'jumps': jumps,
            'localisation_ok': odom_fresh
            and position_ok
            and not jump_recent
            and (vision_fresh or not self._vision_required),
            'rc_ok': rc_age is not None and rc_age < 1.0,
            'frame': (odom or {}).get('frame'),
        }

    @staticmethod
    def why_not_localised(snap: Dict[str, Any]) -> str:
        """Human-readable reason for localisation_ok == False (empty when it is ok)."""
        if not snap['odom_fresh']:
            return f'odom stale/absent (age {snap["odom_age_s"]})'
        if not snap.get('vision_fresh', True):
            return 'vision pose stale/absent (FAST-LIO / lidar down?); the EKF is dead-reckoning'
        if not snap['position_ok']:
            return f'estimate diverged: position {snap["position"]} outside the {snap["max_position_m"]:.0f} m world limit'
        if snap['jump_recent']:
            return 'odom jump, settling'
        return ''

    def home_z(self) -> Optional[float]:
        with self._lock:
            return self._home_z
