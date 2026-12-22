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
        self._pose_updated = threading.Condition(self._lock)
        self._odom: Optional[Dict[str, Any]] = None
        self._odom_t = 0.0
        self._odom_history = deque(maxlen=4096) if track_observations else None
        self._odom_epoch = 0
        self._vision_yaw: Optional[float] = None  # FAST-LIO heading (same world frame as odom)
        self._vision_t = 0.0  # sample time in the local receipt clock, including ROS transport age
        self._vision_heights: deque = deque(maxlen=32)
        self._vision_position = None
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
                self._pose_updated.notify_all()
            # Floor reference = first *sane* odom z. A diverged estimate (the -1e6 clamp seen after FAST-LIO
            # died) must not become the floor for the lifetime of the process.
            if self._home_z is None and math.sqrt(p.x * p.x + p.y * p.y + p.z * p.z) <= self._max_position_m:
                self._home_z = p.z

    def _vision_fresh_now(self, now: float) -> bool:
        return (
            self._vision_yaw is not None
            and bool(self._vision_heights)
            and 0.0 <= now - self._vision_t < self._stale_s
            and (self._odom is None or self._vision_heights[-1][0] == self._odom['frame'])
        )

    def _cb_vision(self, msg) -> None:
        header = getattr(msg, 'header', None)
        stamp = getattr(header, 'stamp', None)
        frame = getattr(header, 'frame_id', '').lstrip('/')
        if not frame or stamp is None:
            return
        stamp_s = stamp.to_sec()
        q, p = msg.pose.orientation, msg.pose.position
        position = (p.x, p.y, p.z)
        if not all(math.isfinite(v) for v in (*position, q.x, q.y, q.z, q.w, stamp_s)):
            return
        if stamp_s <= 0 or not any((q.x, q.y, q.z, q.w)):
            return
        yaw = topics.yaw_from_quaternion(q.x, q.y, q.z, q.w)
        with self._lock:
            now = time.time()
            ros_now = self._ros.Time.now().to_sec() if self._ros is not None else now
            age = ros_now - stamp_s
            if not 0 <= age < self._stale_s:
                return
            previous = self._vision_heights[-1] if self._vision_heights else None
            if previous and stamp_s <= previous[2]:
                return
            # PX4 odometry can continue through a lidar outage. The first fresh
            # scan afterwards cannot establish continuity with the old map.
            discontinuity = previous is not None and (
                previous[0] != frame
                or stamp_s - previous[2] >= self._stale_s
                or not 0 <= now - previous[3] < self._stale_s
            )
            if discontinuity and previous[1] == self._odom_epoch:
                self._odom_epoch += 1
                if self._odom_history is not None:
                    self._odom_history.clear()
            if discontinuity or (
                self._vision_fresh_now(now)
                and abs(math.remainder(yaw - self._vision_yaw, 2 * math.pi)) > self._max_yaw_jump_rad
            ):
                self._jumps += 1
                self._last_jump_t = now
            self._vision_yaw = yaw
            self._vision_t = now - age
            if previous and previous[:2] != (frame, self._odom_epoch):
                self._vision_heights.clear()
            self._vision_heights.append((frame, self._odom_epoch, stamp_s, now, float(p.z)))
            self._pose_updated.notify_all()
            self._vision_position = position
            if self._odom_history and 0 <= now - self._odom_t <= 0.035:
                sample = self._odom_history[-1]
                if abs(stamp_s - sample['stamp_s']) <= 0.035:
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
            if odom is None or odom['stamp_s'] is None or odom['epoch'] != self._odom_epoch:
                return None
            return (
                odom['stamp_s'],
                tuple(odom['position']),
                tuple(odom['velocity']),
                odom['quaternion'],
                odom['frame'],
                self._odom_epoch,
            )

    def wait_for_capture(self, stamp_s: float, epoch: int, *, vision: bool, timeout_s: float = 0.22):
        """Wait for the right interpolation samples, without blocking ROS callbacks.

        Only wait for data that can still arrive. The normal pose lookups below
        remain responsible for frame, epoch, freshness and interpolation gaps.
        """
        if self._odom_history is None or not math.isfinite(stamp_s) or stamp_s <= 0:
            return

        def ready():
            if epoch != self._odom_epoch:
                return True
            odom = self._odom_history
            heights = self._vision_heights
            if not odom or odom[-1]['stamp_s'] < stamp_s:
                return False
            if not vision or odom[0]['stamp_s'] > stamp_s:
                return True
            return bool(heights and heights[-1][1] == epoch and heights[-1][2] >= stamp_s)

        with self._pose_updated:
            self._pose_updated.wait_for(ready, timeout_s)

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

    def mapping_pose(self, stamp_s: float, epoch: int) -> Optional[Dict[str, Any]]:
        """Match a registered scan to the LiDAR height datum, without changing raw odometry."""
        pose = self.observation_pose(stamp_s, epoch)
        if pose is None:
            return None
        with self._lock:
            if epoch != self._odom_epoch or not self._vision_fresh_now(time.time()):
                return None
            samples = [v for v in self._vision_heights if v[:2] == (pose['frame'], epoch)]
            for lower, upper in zip(samples, samples[1:]):
                dt = upper[2] - lower[2]
                if lower[2] <= stamp_s <= upper[2] and 0 < dt <= 0.12:
                    z = lower[4] + (upper[4] - lower[4]) * (stamp_s - lower[2]) / dt
                    return dict(
                        pose,
                        position=(*pose['position'][:2], z),
                        velocity=(*pose['velocity'][:2], (upper[4] - lower[4]) / dt),
                    )
        return None

    def _window_vz(self, start, end):
        """Mean raw PX4 vz over a fully covered LiDAR interval, under _lock.

        Odometry history is cleared on frame/epoch changes. Clip the first and
        last trapezoids to the sensor timestamps without extrapolating.
        """
        if not self._odom_history or self._odom_history[-1]['stamp_s'] < end:
            return None
        newer = None
        integral = 0.0
        for row in reversed(self._odom_history):
            t, v = row['stamp_s'], row['velocity'][2]
            if newer is not None and t < end:
                right, w = newer
                dt = right - t
                if not 0 < dt <= 0.12 or not (math.isfinite(v) and math.isfinite(w)):
                    return None
                lo, hi = max(t, start), min(right, end)
                mean = v + (w - v) * ((lo - t) + (hi - t)) / (2 * dt)
                integral += mean * (hi - lo)
                if t <= start:
                    return integral / (end - start)
            newer = t, v
        return None

    def _matched_vz(self, recent, earlier):
        """Use a common end time even when the newest LiDAR pose leads PX4."""
        start, z0 = earlier
        end, z1 = recent[-1]
        if not self._odom_history:
            return None
        latest = self._odom_history[-1]['stamp_s']
        if latest < end:
            # Interpolate only inside the last complete scan interval. Do
            # not extend a stale odometry stream or shorten below 200 ms.
            prev, z_prev = recent[-2]
            if not (prev <= latest and 0 < end - prev <= 0.12 and latest - start >= 0.20):
                return None
            z1 = z_prev + (z1 - z_prev) * ((latest - prev) / (end - prev))
            end = latest
        px4 = self._window_vz(start, end)
        if px4 is None:
            return None
        return px4, (z1 - z0) / (end - start)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            odom, odom_t = self._odom, self._odom_t
            now = time.time()
            vision_yaw, vision_fresh = self._vision_yaw, self._vision_fresh_now(now)
            mode, armed = self._mode, self._armed
            bat = dict(self._battery)
            rc_age = time.time() - self._rc_t if self._rc_t else None
            home_z = self._home_z
            landed, landed_t, jumps, last_jump = self._landed, self._landed_t, self._jumps, self._last_jump_t
            observations = {}
            if self._odom_history is not None:
                observations = dict(
                    odom_stamp_s=odom['stamp_s'] if odom else None,
                    odom_epoch=self._odom_epoch if odom else None,
                    odom_frame=odom['frame'] if odom else None,
                )
            height = None
            if odom is not None and odom['stamp_s'] and self._vision_heights:
                frame, epoch, stamp, _, z = self._vision_heights[-1]
                if (
                    (frame, epoch) == (odom['frame'], odom['epoch'])
                    and vision_fresh
                    and abs(stamp - odom['stamp_s']) <= 0.25
                ):
                    recent = [(ts, v) for _, _, ts, _, v in self._vision_heights if stamp - ts <= 0.6]
                    values = [v for _, v in recent]
                    ground = (
                        median(values) if len(values) >= 4 and max(values) - min(values) <= 0.035 else None
                    )
                    earlier = next(((ts, v) for ts, v in recent if 0.2 <= stamp - ts <= 0.4), None)
                    vz = (z - earlier[1]) / (stamp - earlier[0]) if earlier is not None else None
                    height = dict(
                        z=z,
                        stamp_s=stamp,
                        frame=frame,
                        epoch=epoch,
                        stable_z=ground,
                        vz_mps=vz,
                        position=self._vision_position,
                    )
                    if earlier is not None:
                        pair = self._matched_vz(recent, earlier)
                        height['window_vz_mps'] = pair[0] if pair is not None else None
                        height['window_vision_vz_mps'] = pair[1] if pair is not None else None
        age = now - odom_t if odom_t else float('inf')
        odom_fresh = odom is not None and age < self._stale_s
        if odom is None:
            pos, vel, yaw = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0
        else:
            pos, vel, yaw = list(odom['position']), list(odom['velocity']), odom['yaw']
        # Heading for body<->world rotation: the vision yaw while it is fresh (it is the yaw of the frame
        # the positions are in); the EKF yaw otherwise. The two can differ by 180 deg when the EKF sides
        # with the magnetometer against FAST-LIO (seen at arming on the Owl).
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
