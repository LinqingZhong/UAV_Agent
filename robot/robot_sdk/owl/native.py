"""Native flight backend: the SDK talks to PX4 through MAVROS itself (TJK-UAV owl_nav_v22 pattern).

Why this exists
---------------
The vendor path (Captain task ids through /control) turned out to depend on a build detail: the shipped
libcaptain_plugin.so registers the *built-in* TakeOffTask (cmd 20) although the source tree is the Ext one
(cmd 132), Captain's take-off arms 10 ms after switching to OFFBOARD with no setpoint stream of its own, and
mavros_controller only streams in POSCTL. Rather than encode those accidents, this backend does what TJK's
owl_ego does and what every PX4 offboard controller does:

  * a 20 Hz thread publishes /mavros/setpoint_raw/local (PositionTarget, FRAME_LOCAL_NED, frame 'map')
    continuously while armed - PX4 must see a live setpoint stream in OFFBOARD or it fails safe;
  * take-off = stream >= 1.2 s (warm) -> set_mode(OFFBOARD) -> arm -> raise the reference at takeoff_speed,
    leading the measured height by at most takeoff_lead_m (TJK rules). Check upward progress until reaching
    the target altitude, then require a stable height. An altitude overshoot hands landing to the FCU;
  * every motion only moves the *reference* (rate-limited toward the goal); PX4's position controller
    does the actual flying. Landing is always set_mode(AUTO.LAND): the FCU owns the touchdown.

Frames: vendor odom is in 'world'; PX4 expects the mavros 'map' frame = world rotated +90 deg about z
(position (-y, x, z), yaw + pi/2) - exactly mavros_controller.cpp world2Map. TJK's frames.setpoint() adds an
extra pi on top of that; with world-yaw goals that extra pi turned every 'hold heading' into a 180 deg turn
(Owl flight 2026-12-03: 7 turns in 16 s), so it is not used here.

Conflict policy: if anything else publishes /mavros/setpoint_raw/local (mavros_controller, Captain,
TJK owl_ego) the backend refuses to take off instead of fighting it. stop_vendors=True lets the SDK stop
/captain and /mavros_controller itself - on the ground, disarmed, only - as TJK's prepare.py does.

API mirrors owl.control.Control so OwlRobot/teleop/server do not care which backend is active.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from typing import Any, Dict, Optional

from . import topics
from .control import ControlError, SafetyError  # one exception hierarchy for both backends
from .hover_compensation import HoverCompensation
from .telemetry import Telemetry

STREAM_HZ = 20.0
LOGGER = logging.getLogger('rosout.robot_sdk.native')
GIMBAL_TOL_RAD = math.radians(2)
WARM_S = 1.2  # TJK warm(): stream must have run this long before requesting OFFBOARD
TAKEOFF_SPEED_MPS = 0.3
TAKEOFF_LEAD_M = 0.2  # reference may lead measured z by this much during take-off
TAKEOFF_PROGRESS_M = 0.03
TAKEOFF_PROGRESS_TIMEOUT_S = 10.0
TAKEOFF_SETTLE_M = 0.03  # Allow this much height error in either direction.
TAKEOFF_SETTLE_S = 0.35
TAKEOFF_XY_WINDOW_S = 1.0
TAKEOFF_XY_SPREAD_M = 0.03
TAKEOFF_XY_RADIUS_M = 0.06
TAKEOFF_XY_TIMEOUT_S = 5.0
TAKEOFF_XY_WARN_RECOVERED = True  # only for dual-source holds at the settle deadline
TAKEOFF_XY_RECENT_S = 0.5  # same duration as a precise EGO arrival
TAKEOFF_XY_RECOVERY_LIMIT_M = 0.08  # exclude any excursion reaching the turn pause threshold
TAKEOFF_OVERSHOOT_M = 0.15  # Abort above this measured error. It is not a physical ceiling.
TAKEOFF_CORRECTION_SPEED_MPS = 0.08
TAKEOFF_VZ_DISAGREEMENT_MPS = 0.35
TAKEOFF_VZ_DISAGREEMENT_S = 0.5
YAW_RUNAWAY_DPS = (
    75.0  # unsolicited heading turn faster than this, averaged over >= YAW_RUNAWAY_S -> AUTO.LAND
)
YAW_RUNAWAY_S = 0.6  # (Owl 2026-12-03: a 180-deg-off yaw transform spun the airframe 7 turns unnoticed;
#  the SDK itself never asks for more than yaw_rate_dps = 45 deg/s)
ALT_HOLD_K = 2.0  # velocity mode, vz=0: vz correction per metre of altitude error (1/s); a P loop, so
# a 0.15 m/s estimator bias leaves ~0.07 m instead of 0.2-0.35 m per leg
ALT_TRIM_K = 0.5  # hold mode: slow outer integral on the altitude error (reference m per m*s)
ALT_TRIM_MAX_M = 1.0  # how far the published z reference may be trimmed below/above the hold
PHYSICAL_ALT_ERROR_GAIN = 1.0
PHYSICAL_ALT_TRIM_M = 0.18
PHYSICAL_VZ_BIAS_MAX_MPS = 0.25
PHYSICAL_VZ_BIAS_RATE_MPS2 = 0.25
PHYSICAL_VZ_BIAS_TAU_S = 1.5
ALIGNED_VZ_BIAS_TAU_S = 0.5  # ~0.32 Hz cutoff, below the 0.6-0.7 Hz hover oscillation
HOLD_VZ_BIAS_TAU_S = 0.35  # ~0.45 Hz, only for a corroborated height excursion
VENDOR_CONTROLLERS = ('/captain', '/mavros_controller')


def world_to_map(x: float, y: float, z: float):
    return -y, x, z


def yaw_to_map(yaw: float) -> float:
    return topics.world_yaw_to_map(yaw)


class _TakeoffXY:
    """Require both position streams to settle around their own pre-arm origins."""

    def __init__(self, ground):
        self.origins = self._points(ground)
        self.samples = deque(maxlen=64)
        self.radius = self.spread = 0.0
        self.displacements = None

    @staticmethod
    def _points(s):
        points = (tuple(s['position'][:2]), tuple((s['vision_height'].get('position') or ())[:2]))
        if any(
            len(p) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p)
            for p in points
        ):
            raise SafetyError('invalid takeoff horizontal position')
        return points

    def settled(self, s):
        # A small instantaneous EKF velocity can mask steady drift. Use actual
        # displacement in a rolling window, advancing only on fresh timestamps.
        points = self._points(s)
        stamps = (s['odom_stamp_s'], s['vision_height']['stamp_s'])
        self.displacements = tuple(
            tuple(b - a for a, b in zip(origin, point)) for origin, point in zip(self.origins, points)
        )
        self.radius = max(math.hypot(*delta) for delta in self.displacements)
        rows = self.samples
        if not all(t and math.isfinite(t) for t in stamps):
            rows.clear()
            self.spread = 0.0
            return False
        if rows and any(not 0 <= t - prev <= 0.25 for t, prev in zip(stamps, rows[-1][0])):
            rows.clear()
        if not rows or stamps != rows[-1][0]:
            rows.append((stamps, points, self.radius))
        while len(rows) > 1 and all(t - old >= TAKEOFF_XY_WINDOW_S for t, old in zip(stamps, rows[1][0])):
            rows.popleft()
        self.spread = self._spread(rows)
        inside = all(radius <= TAKEOFF_XY_RADIUS_M for _, _, radius in rows)
        return (
            inside
            and self.spread <= TAKEOFF_XY_SPREAD_M
            and all(t - old >= TAKEOFF_XY_WINDOW_S for t, old in zip(stamps, rows[0][0]))
        )

    @staticmethod
    def _spread(rows):
        return max(
            math.hypot(*(max(axis) - min(axis) for axis in zip(*stream)))
            for stream in zip(*(p for _, p, _ in rows))
        )

    def recovered(self, correction, height_error):
        """Only waive the older half of the window after confirmed recovery."""
        rows = self.samples
        if not TAKEOFF_XY_WARN_RECOVERED or not rows or correction['status'] != 'observed':
            return False
        stamps = rows[-1][0]
        aligned = correction['aligned_stamp_s']
        if (
            aligned is None
            or not all(abs(stamp - aligned) <= 0.22 for stamp in stamps)
            or not math.hypot(*correction['aligned_lio_minus_px4_m']) <= TAKEOFF_XY_SPREAD_M
            or math.dist(*self.displacements) > TAKEOFF_XY_SPREAD_M
            or any(t - old < TAKEOFF_XY_WINDOW_S for t, old in zip(stamps, rows[0][0]))
            or any(radius >= TAKEOFF_XY_RECOVERY_LIMIT_M for _, _, radius in rows)
        ):
            return False
        recent = []
        for row in reversed(rows):
            recent.append(row)
            if all(t - old >= TAKEOFF_XY_RECENT_S for t, old in zip(stamps, row[0])):
                break
        # Both sources must be inside the precise arrival envelope, with
        # fresh samples and negligible net drift. A stale pair cannot qualify.
        return (
            all(len({r[0][i] for r in recent}) >= 5 for i in (0, 1))
            and all(math.hypot(radius, height_error) <= TAKEOFF_XY_RADIUS_M for _, _, radius in recent)
            and self._spread(recent) <= TAKEOFF_XY_SPREAD_M / 2
            and all(math.dist(a, b) <= 0.01 for a, b in zip(recent[0][1], recent[-1][1]))
        )


class NativeControl:
    FLIGHT_MODES = ('OFFBOARD',)
    ARRIVE_M = topics.ARRIVE_M
    ARRIVE_Z_M = topics.ARRIVE_Z_M
    YAW_TOL = topics.YAW_TOL_RAD

    def __init__(
        self,
        telemetry: Telemetry,
        *,
        hover_height_m: float = topics.HOVER_HEIGHT_M,
        max_vel_mps: float = 1.0,
        yaw_rate_dps: float = 45.0,
        stop_vendors: bool = False,
        min_takeoff_battery: float = 0.3,
        min_flight_battery: float = 0.2,
        min_height_m: float = 0.3,
        flight_height_reference: str = 'odometry',
        takeoff_speed_mps: float = TAKEOFF_SPEED_MPS,
        takeoff_lead_m: float = TAKEOFF_LEAD_M,
        horizontal_velocity_compensation: bool = False,
        takeoff_horizontal_stability_action: str = 'abort',
    ):
        self.tele = telemetry
        self.hover_height_m = float(hover_height_m)
        self.max_vel, self.yaw_rate = float(max_vel_mps), math.radians(float(yaw_rate_dps))
        self.stop_vendors = bool(stop_vendors)
        self.min_takeoff_battery, self.min_flight_battery = min_takeoff_battery, min_flight_battery
        self.min_height_m = float(min_height_m)
        if flight_height_reference not in ('odometry', 'vision'):
            raise ValueError('flight_height_reference must be odometry or vision')
        self.flight_height_reference = flight_height_reference
        if takeoff_horizontal_stability_action not in ('abort', 'warn'):
            raise ValueError('takeoff_horizontal_stability_action must be abort or warn')
        self.takeoff_horizontal_stability_action = takeoff_horizontal_stability_action
        if horizontal_velocity_compensation and flight_height_reference != 'vision':
            raise ValueError('horizontal velocity compensation requires vision height and position')
        self.takeoff_speed_mps = float(takeoff_speed_mps)
        self.takeoff_lead_m = float(takeoff_lead_m)
        for name, value, maximum in (
            ('takeoff_speed_mps', self.takeoff_speed_mps, TAKEOFF_SPEED_MPS),
            ('takeoff_lead_m', self.takeoff_lead_m, TAKEOFF_LEAD_M),
        ):
            if not math.isfinite(value) or not 0 < value <= maximum:
                raise ValueError(f'{name} must be finite and in (0, {maximum}]')
        self._vision_ground: tuple | None = None
        self._flight_height_offset: float | None = None
        self._height_correction_suspended = False
        self._height_velocity_bias = 0.0
        self._height_velocity_at = None
        self._height_velocity_log_at = -math.inf
        self._horizontal_compensation = HoverCompensation(horizontal_velocity_compensation)
        self.captain_ok = False  # not used by this backend; kept for the facade
        self.captain_ok = True  # health()/gate read this as "control chain ready"
        self.captain_note = 'native mavros backend (no Captain task ids)'
        self._ros = None
        self._pub = self._srv_mode = self._srv_arm = None
        self._lock = threading.Lock()
        self._hold: Optional[Dict[str, float]] = None  # the reference: x, y, z (world), yaw (world)
        self._settled_hold = None
        # None outside a prepared handover. Once invalid, stay on the
        # controller-frame fallback until this handover ends.
        self._landing_hold = None
        self._last_controller_hold = None
        self._goal: Optional[Dict[str, Any]] = None  # set by set_goal/goto; the reference slides toward it
        self._conflicts: set = set()
        self._stream_since: Optional[float] = None
        self._last_out = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._gimbal_pitch = topics.GIMBAL_INIT_PITCH_RAD
        self._pub_gimbal = None
        self._pub_gimbal_angle = self._gimbal_imu_sub = None
        self._gimbal_feedback = None
        self._gimbal_feedback_source_stamp = None
        self._gimbal_feedback_source_age = 0.0
        self._gimbal_command_sent = False
        self._gimbal_timed_out = False
        self._gimbal_condition = threading.Condition()
        self._gimbal_command_lock = threading.Lock()
        self._ground_z: Optional[float] = None
        self._landing = False
        self._vel: Optional[Dict[str, Any]] = (
            None  # active velocity command: vx, vy, vz (world), yaw_rate, deadline
        )
        self.tick_errors: list = []  # last stream-thread exceptions (diagnostics; logged on ROS too)
        self._statustext: list = []  # (monotonic t, text) - last PX4 statustexts, quoted when the FCU refuses
        self._heading_hist: list = []  # yaw-runaway guard: (monotonic t, heading) over the last second
        self.yaw_runaway: Optional[str] = (
            None  # set once the guard engaged AUTO.LAND; cleared by start()/takeoff
        )
        self._z_trim = 0.0  # hold mode: altitude trim added to the published z reference
        self._z_lock: Optional[float] = (
            None  # altitude a level leg must return to (set_velocity; see _hold_z)
        )
        self._takeoff_climb = False  # reference deliberately leads the measurement: no altitude trim

    # ------------------------------------------------------------------ lifecycle
    def start(self, *, namespace: str = '', wait_captain_s: float = 0.0) -> None:
        import rospy
        from mavros_msgs.msg import PositionTarget, StatusText
        from mavros_msgs.srv import CommandBool, SetMode
        from std_msgs.msg import Float32

        self._ros = rospy
        self._PositionTarget = PositionTarget
        self._pub = rospy.Publisher(namespace + topics.t('setpoint_raw'), PositionTarget, queue_size=1)
        self._rx_count = 0
        self._tx_count = 0
        self._rx_sub = rospy.Subscriber(
            namespace + topics.t('setpoint_raw'), PositionTarget, self._on_rx, queue_size=50
        )
        try:  # diagnostics only: a build without StatusText must not stop the backend
            self._status_sub = rospy.Subscriber(
                namespace + topics.t('statustext'), StatusText, self._on_statustext, queue_size=10
            )
        except Exception as exc:  # noqa: BLE001
            self._status_sub = None
            self.tick_errors.append(f'statustext unavailable: {exc!r}')
        self._pub_gimbal = rospy.Publisher(namespace + topics.t('gimbal_pitch'), Float32, queue_size=1)
        try:
            from gimbal_controller.msg import angle
        except ImportError:
            pass  # Older OWL images expose only the relative pitch topic.
        else:
            from sensor_msgs.msg import Imu

            self._GimbalAngle = angle
            self._pub_gimbal_angle = rospy.Publisher(
                namespace + topics.t('gimbal_angle'), angle, queue_size=1
            )
            self._gimbal_imu_sub = rospy.Subscriber(
                namespace + topics.t('gimbal_imu'), Imu, self._on_gimbal_imu, queue_size=5
            )
        rospy.wait_for_service(namespace + topics.t('srv_set_mode'), timeout=5.0)
        rospy.wait_for_service(namespace + topics.t('srv_arming'), timeout=5.0)
        self._srv_mode = rospy.ServiceProxy(namespace + topics.t('srv_set_mode'), SetMode)
        self._srv_arm = rospy.ServiceProxy(namespace + topics.t('srv_arming'), CommandBool)
        self._Float32 = Float32
        self._scan_conflicts()
        if self._conflicts and self.stop_vendors:
            self._stop_vendors()
        self._thread = threading.Thread(target=self._loop, name='owl-native-setpoint', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if getattr(self, '_rx_sub', None) is not None:
            self._rx_sub.unregister()
        if getattr(self, '_status_sub', None) is not None:
            self._status_sub.unregister()
        for handle in (self._gimbal_imu_sub, self._pub_gimbal_angle, self._pub_gimbal):
            if handle is not None:
                handle.unregister()

    def _on_gimbal_imu(self, message) -> None:
        # ROS receipt time alone can turn a queued/replayed IMU into a new
        # acknowledgement. Compare ROS timestamps only with the ROS clock;
        # monotonic time remains the local timeout/freshness clock.
        header = getattr(message, 'header', None)
        source_stamp = None
        source_age = 0.0
        if header is not None:
            source_stamp = header.stamp.to_sec()
            source_age = self._ros.Time.now().to_sec() - source_stamp
            if not (math.isfinite(source_stamp) and source_stamp > 0 and 0 <= source_age < 0.5):
                return
        q = message.orientation
        length = math.hypot(q.x, q.y, q.z, q.w)
        if not 0.9 <= length <= 1.1:
            return
        # OWL publishes a pure Y rotation, including when the camera hangs
        # past vertical. asin folds 112 degrees onto a plausible 68 degrees.
        pitch = math.atan2(2 * (q.w * q.y - q.x * q.z), length * length - 2 * (q.y * q.y + q.z * q.z))
        with self._gimbal_condition:
            previous_stamp = self._gimbal_feedback_source_stamp
            if source_stamp is not None and previous_stamp is not None and source_stamp <= previous_stamp:
                return
            self._gimbal_feedback = time.monotonic(), pitch
            self._gimbal_feedback_source_stamp = source_stamp
            self._gimbal_feedback_source_age = source_age
            if abs(pitch - self._gimbal_pitch) <= GIMBAL_TOL_RAD:
                self._gimbal_timed_out = False
            self._gimbal_condition.notify_all()

    @property
    def gimbal_pitch(self) -> Optional[float]:
        return self.gimbal_status()['usable_pitch']

    def gimbal_status(self) -> Dict[str, Any]:
        with self._gimbal_condition:
            sample = self._gimbal_feedback
            source_stamp = self._gimbal_feedback_source_stamp
            source_age = self._gimbal_feedback_source_age
            absolute = self._pub_gimbal_angle is not None
            commanded = self._gimbal_pitch if self._gimbal_command_sent or not absolute else None
            timed_out = self._gimbal_timed_out
        age = None if sample is None else max(0.0, time.monotonic() - sample[0])
        total_age = None if age is None else age + source_age
        fresh = total_age is not None and total_age < 0.5
        measured = None if sample is None else sample[1]
        fault = None
        if absolute:
            if not fresh:
                fault = 'feedback_stale'
            elif not (
                topics.GIMBAL_MIN_PITCH_RAD - GIMBAL_TOL_RAD
                <= measured
                <= topics.GIMBAL_MAX_PITCH_RAD + GIMBAL_TOL_RAD
            ):
                fault = 'pitch_out_of_range'
            elif timed_out:
                fault = 'target_not_reached'
        return dict(
            commanded_pitch=commanded,
            measured_pitch=measured,
            usable_pitch=None if fault else (measured if absolute else commanded),
            feedback_age_s=total_age,
            feedback_source_stamp_s=source_stamp,
            feedback_fresh=fresh,
            fault=fault,
        )

    def _on_rx(self, _msg) -> None:
        self._rx_count += 1

    def _on_tx(self) -> None:
        self._tx_count += 1

    def _on_statustext(self, msg) -> None:
        self._statustext.append((time.monotonic(), str(getattr(msg, 'text', msg)).strip()))
        del self._statustext[:-10]

    def _statustext_since(self, t0: float) -> str:
        """PX4 texts since ``t0`` (minus 1 s), as a suffix for an error message."""
        recent = [text for t, text in self._statustext if t >= t0 - 1.0]
        return ('; PX4 says: ' + ' | '.join(recent)) if recent else ''

    def _foreign_stream_during(self, seconds: float) -> int:
        """Messages on the setpoint topic during ``seconds`` minus our own ~STREAM_HZ*seconds. > 0 means someone
        else is really streaming (not just registered) - that is the conflict that matters. We subscribe to
        our own topic, so the echo of a message sent just before the counter reset can land inside the
        window: a surplus of one is that race, not a conflict (a real foreign stream is >= 10 Hz)."""
        self._rx_count = self._tx_count = 0
        time.sleep(seconds)
        return max(0, self._rx_count - self._tx_count - 1)

    # ------------------------------------------------------------------ vendor conflict handling
    def _scan_conflicts(self, *, required=False) -> None:
        import rosgraph

        try:
            pubs, _, _ = rosgraph.Master('/robot_sdk').getSystemState()
            topic = getattr(self._pub, 'resolved_name', topics.t('setpoint_raw'))
            self._conflicts = {
                name for path, names in pubs if path == topic for name in names if name in VENDOR_CONTROLLERS
            }
        except Exception as exc:
            if required:
                raise SafetyError('takeoff: cannot verify setpoint publishers') from exc

    def _check_takeoff_publishers(self) -> None:
        # A vendor controller can launch after SDK startup and stay silent
        # until OFFBOARD. A zero pre-switch message count alone is insufficient.
        self._scan_conflicts(required=True)
        if self._conflicts:
            raise SafetyError(
                'takeoff: conflicting setpoint publishers: '
                + ', '.join(sorted(self._conflicts))
                + '; restart the SDK on the ground after vendor startup completes'
            )

    def _stop_vendors(self) -> None:
        """TJK prepare.py: on the ground and disarmed, stop the vendor controllers so they stop streaming
        setpoints. Never done while armed; a refusal is final for this process."""
        s = self.tele.snapshot()
        if s['armed'] or s.get('landed_state') != topics.LANDED_ON_GROUND:
            raise SafetyError('refusing to stop vendor controllers: not confirmed on the ground and disarmed')
        import rosnode

        ok, failed = rosnode.kill_nodes([n for n in VENDOR_CONTROLLERS if n in self._conflicts or True])
        if failed:
            raise ControlError('could not stop ' + ', '.join(failed))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            self._scan_conflicts()
            if not self._conflicts:
                return
            time.sleep(0.2)
        raise ControlError(
            'vendor controllers still publishing setpoints: ' + ', '.join(sorted(self._conflicts))
        )

    # ------------------------------------------------------------------ reads
    @property
    def ground_z(self) -> Optional[float]:
        return self._ground_z if self._ground_z is not None else self.tele.home_z()

    def airborne(self, snap: Optional[Dict[str, Any]] = None) -> bool:
        s = snap or self.tele.snapshot()
        if s.get('in_air') is not None:
            return s['in_air']
        return s['armed']

    def current_goal(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._goal) if self._goal else None

    def arrived(self, snap: Optional[Dict[str, Any]] = None) -> bool:
        g = self.current_goal()
        if g is None:
            return False
        s = snap or self.tele.snapshot()
        return (
            math.dist(s['position'][:2], [g['x'], g['y']]) <= self.ARRIVE_M
            and abs(s['position'][2] - g['z']) <= self.ARRIVE_Z_M
            and (
                g['yaw'] is None or abs(math.remainder(s['heading'] - g['yaw'], 2 * math.pi)) <= self.YAW_TOL
            )
        )

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(
                backend='native',
                hold=dict(self._hold) if self._hold else None,
                goal=dict(self._goal) if self._goal else None,
                streaming=self._stream_since is not None,
                conflicts=sorted(self._conflicts),
                landing=self._landing,
                velocity=self._velocity_status_locked(),
                yaw_runaway=self.yaw_runaway,
            )

    def _velocity_status_locked(self) -> Dict[str, Any]:
        v = self._vel
        if v is None:
            return {'active': False}
        return {
            'active': True,
            'v': [v['vx'], v['vy'], v['vz']],
            'yaw_rate': v['yaw_rate'],
            'since': v['since'],
            'timeout_left_s': (max(0.0, v['deadline'] - time.monotonic()) if v['deadline'] else None),
        }

    def velocity_status(self) -> Dict[str, Any]:
        with self._lock:
            return self._velocity_status_locked()

    # ------------------------------------------------------------------ guards (same contract as Control)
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
    ):
        deadline = time.monotonic() + timeout_s
        while True:
            snap = self.tele.snapshot()
            if predicate(snap):
                return snap
            if self.yaw_runaway:
                raise SafetyError(f'{what}: yaw runaway ({self.yaw_runaway}) - the SDK engaged AUTO.LAND')
            if abort_if_localisation_lost and not snap['localisation_ok']:
                self.hover()
                raise SafetyError(
                    f'{what}: localisation lost mid-motion ({Telemetry.why_not_localised(snap)}), holding'
                )
            if time.monotonic() > deadline:
                raise ControlError(f'timeout ({timeout_s:.0f}s) waiting for {what}')
            time.sleep(poll_s)

    # ------------------------------------------------------------------ the setpoint stream
    def _loop(self) -> None:
        r = self._ros.Rate(STREAM_HZ)
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as exc:  # never let the stream thread die silently
                self.tick_errors.append(f'{time.strftime("%H:%M:%S")} {exc!r}')
                del self.tick_errors[:-20]
                self._ros.logerr_throttle(5.0, f'[owl-native] setpoint tick failed: {exc}')
            r.sleep()

    def _settled_hold_valid(self, s) -> bool:
        """The uninterrupted vision-height hold after takeoff or validated arrival."""
        anchor = self._settled_hold
        return bool(
            anchor is not None
            and anchor[0] is self._hold
            and anchor[1:] == (s.get('odom_epoch'), s.get('odom_frame'))
            and self._goal is None
            and self._vel is None
            and self._z_lock is not None
            and not self._takeoff_climb
            and not self.yaw_runaway
            and s.get('armed')
            and s.get('mode') == 'OFFBOARD'
            and s.get('odom_fresh')
            and s.get('vision_fresh')
            and s.get('localisation_ok')
            and not s.get('jump_recent')
            and (self.height_reference_status(s) or {}).get('ready', False)
        )

    def _tick(self) -> None:
        s = self.tele.snapshot()
        now = time.monotonic()
        with self._lock:
            hold = dict(self._hold) if self._hold else None
            goal = self._goal
            landing = self._landing
            original = self._hold
            from_settled = self._settled_hold is not None and self._settled_hold[0] is original
            last = self._last_controller_hold
            has_encoded_hold = last is not None and last[0] is original
            frame = (s.get('odom_epoch'), s.get('odom_frame'))
            if self._landing_hold == 'active' and not self._settled_hold_valid(s):
                self._landing_hold = 'fallback'
            # A stream tick can run between operator preparation and land(),
            # while waiting for the motion lock or validating a descent goal.
            # Leave the actual landing flag (including yaw protection) alone.
            handing_over = landing or self._landing_hold is not None
            keep_landing_hold = self._landing_hold == 'active'
            takeoff_climb = self._takeoff_climb
            vel = dict(self._vel) if self._vel else None
            if vel and vel['deadline'] and now > vel['deadline']:
                self._vel = vel = None  # deadman: back to position hold where we are
                self._hold = dict(
                    x=s['position'][0], y=s['position'][1], z=self._hold_z(s['position'][2]), yaw=s['heading']
                )
                hold = dict(self._hold)
        # Yaw-runaway guard: nobody asked for a yaw rate, yet the measured heading turns far faster than any
        # reference the SDK issues (<= yaw_rate_dps) -> stop asking for motion, hand the touchdown to the FCU.
        # Judged over a window, not tick-to-tick: the estimate arrives at 10-30 Hz against a 20 Hz stream, so
        # consecutive ticks often share a sample and a per-tick rate would read 0 and reset the timer.
        self._heading_hist.append((now, s['heading']))
        while len(self._heading_hist) > 2 and now - self._heading_hist[0][0] > 1.0:
            self._heading_hist.pop(0)
        if (
            s['armed']
            and s['mode'] == 'OFFBOARD'
            and not landing
            and s['vision_fresh']
            and not (vel and vel['yaw_rate'])
            and self.yaw_runaway is None
        ):
            t_old, h_old = self._heading_hist[0]
            span = now - t_old
            turned = abs(math.degrees(math.remainder(s['heading'] - h_old, 2 * math.pi)))
            if span >= YAW_RUNAWAY_S and turned > YAW_RUNAWAY_DPS * span:
                self.yaw_runaway = 'unsolicited heading turn %.0f deg in %.1f s' % (turned, span)
                with self._lock:
                    self._vel = self._goal = None
                    self._landing = True
                logerr = getattr(self._ros, 'logerr', None)
                try:
                    self._set_mode('AUTO.LAND', timeout_s=2.0)
                except ControlError as exc:
                    self.tick_errors.append('yaw runaway: %r' % exc)
                if logerr is not None:  # after the mode switch: logging must never block it
                    logerr('[owl-native] YAW RUNAWAY: %s -> AUTO.LAND' % self.yaw_runaway)
                else:
                    self.tick_errors.append('yaw runaway: %s -> AUTO.LAND' % self.yaw_runaway)
                return
        if self._navigation_tick(s, now):
            return
        if hold is None:
            # Nothing armed yet: still stream the current pose so PX4 will accept OFFBOARD (warm-up).
            if not s['odom_fresh'] or s['armed']:
                return
            hold = dict(x=s['position'][0], y=s['position'][1], z=s['position'][2], yaw=s['heading'])
        if vel is not None and s['armed'] and s['mode'] == 'OFFBOARD' and s['odom_fresh']:
            # velocity mode: type_mask ignores position, PX4 flies at (vx,vy,vz); the reference follows the
            # measured pose so leaving velocity mode (stop/timeout/loc lost) holds *here*. Floor guard below.
            if s['position'][2] - self.ground_z < self.min_height_m and vel['vz'] < 0:
                vel['vz'] = 0.0
                if s['position'][2] - self.ground_z < self.min_height_m - 0.05:
                    with self._lock:
                        self._vel = None
                    self._publish_hold(s, vel['yaw_rate'])
                    self._last_out = now
                    return
            vz = vel['vz']
            if abs(vz) < 1e-6:  # level flight: PX4's velocity mode only holds *vz = 0*, and the EKF's
                vz = max(
                    -0.5, min(0.5, ALT_HOLD_K * (vel.get('z_ref', s['position'][2]) - s['position'][2]))
                )  # vz bias under tilt/prop
                # wash made the Owl climb 0.2-0.35 m per 1.5 s leg (2026-12-03)
            with self._lock:
                self._hold = dict(
                    x=s['position'][0], y=s['position'][1], z=s['position'][2], yaw=s['heading']
                )
                if self._vel is not None:
                    self._vel['vz'] = vel['vz']
            hold = dict(x=s['position'][0], y=s['position'][1], z=s['position'][2], yaw=s['heading'])
            self._publish(hold, velocity=(vel['vx'], vel['vy'], vz), yaw_rate=vel['yaw_rate'], s=s)
            self._last_out = now
            if self._stream_since is None:
                self._stream_since = now
            return
        # Slide the reference toward the goal, rate limited (only when a goal is set and not landing).
        if goal is not None and not landing and s['armed'] and s['mode'] == 'OFFBOARD' and s['odom_fresh']:
            dt = min(0.1, max(0.0, now - self._last_out)) if self._last_out else 0.05
            step = self.max_vel * dt
            d = [goal['x'] - hold['x'], goal['y'] - hold['y'], goal['z'] - hold['z']]
            dist = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
            if dist > 1e-9:
                k = min(1.0, step / dist)
                hold['x'], hold['y'], hold['z'] = (
                    hold['x'] + d[0] * k,
                    hold['y'] + d[1] * k,
                    hold['z'] + d[2] * k,
                )
            if goal['yaw'] is not None:
                dyaw = math.remainder(goal['yaw'] - hold['yaw'], 2 * math.pi)
                hold['yaw'] += max(-self.yaw_rate * dt, min(self.yaw_rate * dt, dyaw))
            with self._lock:
                self._hold = hold
        # Altitude trim: PX4's height loop carries a steady bias once the airframe has moved horizontally (Owl
        # 2026-12-03: +0.05-0.1 m/s in every hold after the first leg, flat after a vertical take-off, reference
        # fixed). Lower the published reference until the *measured* z stops rising; every fresh reference
        # (hover / deadman / goal / take-off) clears it. Kept across legs so it can converge; a goal, take-off
        # or landing clears it.
        # The landing RPC can precede the FCU mode transition. The saved Z
        # remains a vision coordinate until OFFBOARD actually ends.
        if (
            goal is None
            and (not handing_over or keep_landing_hold)
            and not takeoff_climb
            and s['armed']
            and s['mode'] == 'OFFBOARD'
            and s['odom_fresh']
            and hold is not None
        ):
            dt = min(0.1, max(0.0, now - self._last_out)) if self._last_out else 0.05
            if self.flight_height_reference == 'odometry':
                z = self._trim_altitude(hold['z'], s['position'][2], dt)
            else:
                z = self._physical_altitude_command(
                    hold['z'],
                    s.get('vision_height'),
                    dt,
                    controller_z=s['position'][2],
                )
            hold = dict(hold, z=z)
            if self._settled_hold_valid(s):
                self._last_controller_hold = (original, frame, hold)
        elif handing_over and s['armed'] and (from_settled or has_encoded_hold):
            # Never send a vision-frame Z as a PX4 setpoint if vision goes
            # stale during the mode change. Do not reuse a previous epoch.
            if has_encoded_hold and last[1] == frame and frame[0] is not None and not s.get('jump_recent'):
                hold = last[2]
            else:
                x, y, z = s['position']
                if not s['odom_fresh'] or not all(math.isfinite(v) for v in (x, y, z, s['heading'])):
                    return
                hold = dict(x=x, y=y, z=z, yaw=s['heading'])
        self._publish(hold, s=s)
        self._last_out = now
        if self._stream_since is None:
            self._stream_since = now

    def _navigation_tick(self, s: Dict[str, Any], now: float) -> bool:
        return False

    def _trim_altitude(
        self, reference_z: float, measured_z: float, dt: float, limit: float = ALT_TRIM_MAX_M
    ) -> float:
        error = reference_z - measured_z
        self._z_trim = max(-limit, min(limit, self._z_trim + ALT_TRIM_K * error * dt))
        return reference_z + self._z_trim

    def _physical_altitude_command(
        self, reference_z, vision, dt, *, command_z_limits=None, controller_z=None
    ):
        offset = controller_z - vision['z'] if vision is not None and controller_z is not None else 0.0
        controller_reference = reference_z + offset
        # During a datum disagreement keep frame conversion, floor and limits,
        # but neither apply nor learn extra proportional/integral corrections.
        suspend_correction = self._height_correction_suspended
        correction = 0.0 if suspend_correction else self._z_trim
        if vision is not None and not suspend_correction:
            self._trim_altitude(reference_z, vision['z'], dt, PHYSICAL_ALT_TRIM_M)
            correction = self._z_trim + PHYSICAL_ALT_ERROR_GAIN * (reference_z - vision['z'])
        correction = max(-PHYSICAL_ALT_TRIM_M, min(PHYSICAL_ALT_TRIM_M, correction))
        command = max(self.ground_z + self.min_height_m + offset, controller_reference + correction)
        if command_z_limits is not None:
            lower, upper = command_z_limits
            limited = max(lower, min(upper, command))
            if limited != command and vision is not None and not suspend_correction:
                # Back-calculate the integral so saturation does not carry into the next segment.
                trim = limited - controller_reference - PHYSICAL_ALT_ERROR_GAIN * (reference_z - vision['z'])
                self._z_trim = max(-PHYSICAL_ALT_TRIM_M, min(PHYSICAL_ALT_TRIM_M, trim))
            command = limited
        return command

    def _publish_hold(self, s: Dict[str, Any], yaw_rate: float = 0.0) -> None:
        self._publish(
            dict(x=s['position'][0], y=s['position'][1], z=s['position'][2], yaw=s['heading']),
            yaw_rate=yaw_rate,
            s=s,
        )

    def _height_velocity_correction(self, s, *, position_control=True):
        """Express vertical feed-forward in the velocity estimate consumed by PX4.

        PX4 adds position feedback to feed-forward, then subtracts its estimated
        velocity. A biased EKF vz must not become real climb in a LiDAR height hold.
        Estimate only the slow bias: vision vz is a trailing position difference
        over 0.2-0.4 s, whereas PX4 vz is instantaneous. Following their raw
        difference would feed real motion back into the setpoint and replace
        PX4's velocity damping with a delayed measurement. The low-pass remains
        below the observed 0.6-0.7 Hz hover oscillation; bounds and slew limiting
        are retained, as is the calibrated height-difference guard.
        """
        reference = self.height_reference_status(s) if s is not None else None
        vision = s.get('vision_height') if s is not None else None
        if not (
            position_control
            and not self._height_correction_suspended
            and reference
            and reference['ready']
            and s['armed']
            and s['mode'] == 'OFFBOARD'
            and s.get('odom_fresh')
            and (
                (not self._landing and self._landing_hold is None)
                or (self._landing_hold == 'active' and self._settled_hold_valid(s))
            )
            and vision['vz_mps'] is not None
            and math.isfinite(vision['vz_mps'])
            and math.isfinite(s['velocity'][2])
        ):
            self._height_velocity_bias = 0.0
            self._height_velocity_at = None
            return 0.0
        now = time.monotonic()
        dt = (
            min(0.1, max(0.0, now - self._height_velocity_at))
            if self._height_velocity_at is not None
            else 0.0
        )
        self._height_velocity_at = now
        # Fade in after leaving the floor; do not react to rotor vibration on the ground.
        blend = max(0.0, min(1.0, (reference['height_m'] - 0.1) / 0.2))
        difference = s['velocity'][2] - vision['vz_mps']
        # Use the PX4 integral over the exact LiDAR difference interval.
        # Only matched samples use the faster filter. Missing history falls
        # back to the original slow path, never to instantaneous cancellation.
        matched = vision.get('window_vz_mps')
        visual = vision.get('window_vision_vz_mps', vision['vz_mps'])
        aligned = (
            matched is not None and math.isfinite(matched) and visual is not None and math.isfinite(visual)
        )
        residual = matched - visual if aligned else difference
        tau = ALIGNED_VZ_BIAS_TAU_S if aligned else PHYSICAL_VZ_BIAS_TAU_S
        target = blend * residual
        # Follow a changing bias earlier only when the matched interval shows
        # motion away from a stationary height lock and the bias update would
        # oppose that motion. Do not increase gain on a climb or a handover.
        if (
            aligned
            and not self._landing
            and self._landing_hold is None
            and self._settled_hold_valid(s)
            and getattr(self, '_request', None) is None
        ):
            error = vision['z'] - self._z_lock
            change = target - self._height_velocity_bias
            if (
                0.012 <= abs(error) <= 0.06
                and abs(visual) >= 0.01
                and error * visual > 0
                and abs(change) >= 0.015
                and change * error < 0
            ):
                tau = HOLD_VZ_BIAS_TAU_S
        step = PHYSICAL_VZ_BIAS_RATE_MPS2 * dt
        delta = -math.expm1(-dt / tau) * (target - self._height_velocity_bias)
        # Bound the filtered state, not each input sample: clipping the transient
        # difference first would change its mean when a nonzero bias is present.
        corrected = self._height_velocity_bias + max(-step, min(step, delta))
        self._height_velocity_bias = max(-PHYSICAL_VZ_BIAS_MAX_MPS, min(PHYSICAL_VZ_BIAS_MAX_MPS, corrected))
        if now >= self._height_velocity_log_at:
            LOGGER.info(
                'height_velocity controller_vz_mps=%.3f vision_vz_mps=%.3f '
                'difference_mps=%.3f correction_mps=%.3f height_m=%.3f aligned=%s residual_mps=%.3f '
                'tau_s=%.2f remaining_mps=%.3f',
                s['velocity'][2],
                vision['vz_mps'],
                difference,
                self._height_velocity_bias,
                reference['height_m'],
                aligned,
                residual,
                tau,
                residual - self._height_velocity_bias,
            )
            self._height_velocity_log_at = now + 0.5
        return self._height_velocity_bias

    @staticmethod
    def _ekf_yaw_offset(s: Dict[str, Any]) -> float:
        """FCU (EKF) yaw minus the world heading (normally ~0). Every yaw the SDK holds is a *world* yaw; it is
        shifted by this live offset on the way out, so the command reaches the FCU in the frame its own
        estimator uses even if the EKF yaw ever disagrees with the FAST-LIO frame, and a yaw goal really
        means what the API says: radians in the vendor world frame. (The 180 deg turns of 2026-12-03 were
        not an estimate flip: both estimates agreed, the commanded yaw itself was 180 deg off - yaw_to_map.)"""
        return math.remainder(s['yaw'] - s['heading'], 2 * math.pi) if s.get('vision_fresh') else 0.0

    def _publish(
        self,
        hold: Dict[str, float],
        velocity: Optional[tuple] = None,
        yaw_rate: float = 0.0,
        s: Optional[Dict[str, Any]] = None,
        *,
        acceleration: Optional[tuple] = None,
        height_correction_mps: Optional[float] = None,
        turn_recovery: bool = False,
    ) -> None:
        m = self._PositionTarget()
        m.header.stamp = self._ros.Time.now()
        m.header.frame_id = 'map'
        m.coordinate_frame = self._PositionTarget.FRAME_LOCAL_NED
        PT = self._PositionTarget
        if velocity is None or acceleration is not None:
            m.type_mask = PT.IGNORE_YAW_RATE
        else:
            m.type_mask = (
                PT.IGNORE_PX | PT.IGNORE_PY | PT.IGNORE_PZ | PT.IGNORE_AFX | PT.IGNORE_AFY | PT.IGNORE_AFZ
            )
            m.type_mask |= (
                PT.IGNORE_YAW if yaw_rate else PT.IGNORE_YAW_RATE
            )  # PX4: a rate needs yaw ignored, a hold needs the rate ignored
        mx, my, mz = world_to_map(hold['x'], hold['y'], hold['z'])
        m.position.x, m.position.y, m.position.z = mx, my, mz
        if velocity is None:
            m.velocity.x = m.velocity.y = m.velocity.z = 0.0
        else:
            vx, vy, vz = world_to_map(*velocity)
            m.velocity.x, m.velocity.y, m.velocity.z = vx, vy, vz
        # EGO may already have sampled and limited the bias against the survey band.
        # Never advance the filter a second time, including for a locked-out zero.
        if height_correction_mps is None:
            height_correction_mps = self._height_velocity_correction(
                s, position_control=velocity is None or acceleration is not None
            )
        m.velocity.z += height_correction_mps
        horizontal = self._horizontal_compensation.update(
            dict(s, height_reference=self.height_reference_status(s)) if s is not None else {},
            time.monotonic(),
            self._hold,
            allowed=(
                velocity is None
                and acceleration is None
                and self._goal is None
                and self._vel is None
                and not self.yaw_runaway
                and self.flight_height_reference == 'vision'
            ),
            handing_over=self._landing or self._landing_hold is not None,
            turn_recovery=turn_recovery,
        )
        hx, hy, _ = world_to_map(*horizontal, 0.0)
        m.velocity.x += hx
        m.velocity.y += hy
        ax, ay, az = world_to_map(*acceleration) if acceleration is not None else (0.0, 0.0, 0.0)
        m.acceleration_or_force.x, m.acceleration_or_force.y, m.acceleration_or_force.z = ax, ay, az
        m.yaw = yaw_to_map(hold['yaw'] + (self._ekf_yaw_offset(s) if s else 0.0))
        if velocity is not None:
            m.yaw_rate = yaw_rate  # both CCW positive; mavros negates it for the FCU
            # (Owl 2026-12-03: the old minus sign flew +0.4 rad/s clockwise)
        self._pub.publish(m)
        self._on_tx()

    def _warm(self) -> bool:
        now = time.monotonic()
        return (
            self._stream_since is not None
            and now - self._stream_since >= WARM_S
            and now - self._last_out < 0.15
            and self._pub.get_num_connections() > 0
        )

    # ------------------------------------------------------------------ FCU requests
    def _set_mode(self, mode: str, timeout_s: float = 3.0) -> None:
        resp = self._srv_mode(custom_mode=mode)
        if not getattr(resp, 'mode_sent', getattr(resp, 'success', False)):
            raise ControlError(f'PX4 rejected set_mode({mode})')
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.tele.snapshot()['mode'] == mode:
                return
            time.sleep(0.05)
        raise ControlError(f'PX4 did not enter {mode} (mode={self.tele.snapshot()["mode"]})')

    def _arm(self, value: bool) -> None:
        t0 = time.monotonic()
        resp = self._srv_arm(value=value)
        if not getattr(resp, 'success', getattr(resp, 'mode_sent', False)):
            time.sleep(0.4)  # the reason arrives right behind the refusal
            raise ControlError(
                f'PX4 refused {"arm" if value else "disarm"} (result={getattr(resp, "result", "?")})'
                + self._statustext_since(t0)
            )

    def ensure_posctl(self, timeout_s: float = 3.0) -> Dict[str, Any]:
        s = self.tele.snapshot()
        if s['mode'] in topics.PRE_FLIGHT_MODES:
            return {'ok': True, 'mode': s['mode'], 'changed': False}
        self._set_mode('POSCTL', timeout_s)
        return {'ok': True, 'mode': 'POSCTL', 'changed': True}

    # ------------------------------------------------------------------ flight commands
    def height_reference_status(self, state: dict) -> dict | None:
        if self.flight_height_reference != 'vision':
            return None
        vision = state.get('vision_height')
        status = {'source': 'vision', 'ready': False}
        if not vision or not state['localisation_ok']:
            return status
        if state['armed'] or self._takeoff_climb:
            ground = self._vision_ground
            if ground is None or ground[:2] != (vision['frame'], vision['epoch']):
                return status
            ground_z = ground[2]
        else:
            ground_z = vision['stable_z']
            if ground_z is None or abs(state['position'][2] - ground_z) > 0.25:
                return status
        return {
            'source': 'vision',
            'ready': True,
            'frame': vision['frame'],
            'epoch': vision['epoch'],
            'ground_z_m': ground_z,
            'height_m': vision['z'] - ground_z,
        }

    def _abort_takeoff_with_land(self, reason: str) -> None:
        try:
            self._start_autoland()
        except ControlError as exc:
            raise SafetyError(f'{reason}; AUTO.LAND not confirmed: {exc}') from exc
        raise SafetyError(f'{reason}; PX4 AUTO.LAND engaged')

    def takeoff(
        self, height_m: Optional[float] = None, timeout_s: float = 40.0, *, cancelled=None
    ) -> Dict[str, Any]:
        def check_cancelled():
            if cancelled is not None and cancelled.is_set():
                raise ControlError('takeoff interrupted by operator')

        try:
            return self._climb_from_ground(height_m, timeout_s, check_cancelled)
        finally:
            with self._lock:
                self._takeoff_climb = False

    def _climb_from_ground(self, height_m, timeout_s, check_cancelled):
        check_cancelled()
        self._guard('takeoff', self.min_takeoff_battery)
        s0 = self.tele.snapshot()
        if s0['armed']:
            raise SafetyError('takeoff: already armed')
        height_m = self.hover_height_m if height_m is None else float(height_m)
        reference = self.height_reference_status(s0)
        if reference is not None and not reference['ready']:
            raise SafetyError('takeoff requires a stable, frame-matched FAST-LIO ground height')
        z0 = reference['ground_z_m'] if reference is not None else s0['position'][2]
        xy = _TakeoffXY(s0) if reference is not None and self._horizontal_compensation.enabled else None
        xy_deadline = None
        xy_warning = None
        xy_action = self.takeoff_horizontal_stability_action
        self._ground_z = z0
        self._vision_ground = (reference['frame'], reference['epoch'], z0) if reference is not None else None
        with self._lock:
            check_cancelled()
            self._landing = False
            self._goal = None
            self._z_trim = 0.0
            self._z_lock = None
            self._takeoff_climb = True
            self._settled_hold = None
            self._landing_hold = None
            self._last_controller_hold = None
            self._flight_height_offset = None
            self._height_correction_suspended = False
            self._hold = dict(
                x=s0['position'][0], y=s0['position'][1], z=s0['position'][2], yaw=s0['heading']
            )
            takeoff_hold = self._hold
            self._horizontal_compensation.begin(s0, takeoff_hold)
        # warm the stream, then OFFBOARD, then arm (TJK software_takeoff.prepare order)
        deadline = time.monotonic() + 5.0
        while not self._warm():
            check_cancelled()
            if time.monotonic() > deadline:
                raise ControlError(
                    'setpoint stream did not warm up (no subscriber on /mavros/setpoint_raw/local?)'
                )
            time.sleep(0.05)
        foreign = self._foreign_stream_during(1.0)
        check_cancelled()
        if foreign > 0:
            self.hover()
            raise SafetyError(
                f'takeoff: {foreign} foreign setpoints/s on {topics.t("setpoint_raw")} (Captain/mavros_controller/TJK owl_ego streaming?); stop them or start with stop_vendors=True'
            )
        self._check_takeoff_publishers()
        check_cancelled()
        self._set_mode('OFFBOARD')
        # Reuse the existing mode-settling interval to detect late streams.
        late = self._foreign_stream_during(0.3)
        check_cancelled()
        try:
            if late:
                raise SafetyError(f'takeoff: {late} foreign setpoints in 0.3 s after OFFBOARD')
            self._check_takeoff_publishers()
        except SafetyError:
            check_cancelled()
            state = self.tele.snapshot()
            if state['mode'] == 'OFFBOARD' and state['armed'] is False:
                self._set_mode('POSCTL')
            raise
        check_cancelled()
        try:
            self._arm(True)
        except ControlError:
            self._set_mode('POSCTL')
            raise
        self._wait(lambda q: q['armed'], 3.0, 'arming telemetry', abort_if_localisation_lost=False)
        # climb: the reference leads the measured height by <= TAKEOFF_LEAD_M at TAKEOFF_SPEED
        target_z = z0 + height_m
        climb_z = z0
        progress_z, progress_t = z0, time.monotonic()
        timeout_s = min(timeout_s, 30.0)
        deadline = progress_t + timeout_s
        reached_altitude = False
        settled_since = None
        settled_offset_min = settled_offset_max = None
        next_height_log = progress_t
        velocity_disagreement_since = None
        previous_vision = (s0['vision_height']['stamp_s'], s0['vision_height']['z']) if reference else None
        while True:
            check_cancelled()
            s = self.tele.snapshot()
            now = time.monotonic()
            if s['mode'] != 'OFFBOARD' or not s['armed']:
                raise ControlError('takeoff interrupted by a flight mode or arming change')
            if not s['localisation_ok']:
                if reference is not None:
                    self._abort_takeoff_with_land(
                        f'takeoff: localisation lost ({Telemetry.why_not_localised(s)})'
                    )
                self.hover()
                raise SafetyError(f'takeoff: localisation lost ({Telemetry.why_not_localised(s)}), holding')
            measured_z, sample_stamp = s['position'][2], s.get('odom_stamp_s') or s['t']
            measured_vz = s['velocity'][2]
            if reference is not None:
                live_reference = self.height_reference_status(s)
                if not live_reference['ready']:
                    self._abort_takeoff_with_land('takeoff: FAST-LIO height became stale or changed frame')
                measured_z = z0 + live_reference['height_m']
                sample_stamp = s['vision_height']['stamp_s']
                measured_vz = s['vision_height']['vz_mps']
                dt = sample_stamp - previous_vision[0]
                if dt < 0 or abs(measured_z - previous_vision[1]) > 0.12 + 1.2 * dt:
                    self._abort_takeoff_with_land('takeoff: FAST-LIO height jumped')
                previous_vision = sample_stamp, measured_z
                # OWL-02: the FCU reported descent while LiDAR measured ascent;
                # the bounded velocity correction saturated before the height limit.
                # Require persistence to tolerate the trailing LiDAR derivative.
                disagreement = (
                    measured_z - z0 > 0.2
                    and measured_vz is not None
                    and abs(s['velocity'][2] - measured_vz) > TAKEOFF_VZ_DISAGREEMENT_MPS
                )
                if disagreement:
                    if velocity_disagreement_since is None:
                        velocity_disagreement_since = sample_stamp
                    if sample_stamp - velocity_disagreement_since >= TAKEOFF_VZ_DISAGREEMENT_S:
                        self._abort_takeoff_with_land(
                            f'takeoff: vertical velocity disagreement persists: '
                            f'PX4={s["velocity"][2]:.3f} m/s, FAST-LIO={measured_vz:.3f} m/s'
                        )
                else:
                    velocity_disagreement_since = None
            error_m = measured_z - target_z
            offset_z = s['position'][2] - measured_z
            command_z = self._hold['z'] if self._hold is not None else float('nan')
            diagnostic = (
                f'measured_height_m={measured_z - z0:.3f} target_height_m={height_m:.3f} '
                f'vision_z_m={measured_z:.3f} controller_z_m={s["position"][2]:.3f} '
                f'command_z_m={command_z:.3f} offset_z_m={offset_z:.3f} '
                f'progress_height_m={progress_z - z0:.3f} progress_age_s={now - progress_t:.2f} '
                f'trim_m={self._z_trim:.3f} measured_vz_mps={measured_vz}'
            )
            xy_ready = xy is None
            if xy is not None:
                if xy_deadline is None and error_m >= -TAKEOFF_SETTLE_M:
                    xy_deadline = min(deadline, now + TAKEOFF_XY_TIMEOUT_S)
                    xy.samples.clear()
                try:
                    xy_ready = xy.settled(s)
                except SafetyError as exc:
                    self._abort_takeoff_with_land(str(exc))
                if xy_deadline is None:
                    xy_ready = False
                diagnostic = (
                    f'xy_radius_m={xy.radius:.3f} xy_spread_m={xy.spread:.3f} '
                    f'xy_action={xy_action} '
                    f'xy_ready={xy_ready} {diagnostic}'
                )
                # The publisher and the takeoff loop sample independently. A
                # single over-limit frame seen by either must survive the next
                # in-bounds frame and preempt the settle/warning timeout.
                trip = self._horizontal_compensation.check_drift(xy.radius, now)
                if trip is not None:
                    self._abort_takeoff_with_land(
                        f'takeoff horizontal drift limit: trigger_m={trip:.3f} '
                        f'limit_m={HoverCompensation.EXIT_M:.3f} px4_delta_m={xy.displacements[0]} '
                        f'lio_delta_m={xy.displacements[1]}; {diagnostic}'
                    )
                if now >= next_height_log or (xy_deadline is not None and now >= xy_deadline):
                    correction = self._horizontal_compensation.status()
                    LOGGER.info(
                        'takeoff_xy px4_delta_m=%s lio_delta_m=%s status=%s return_mps=%s output_mps=%s '
                        'aligned_gap_m=%s px4_vxy_mps=%s bias_mps=%s stage_mps=%.3f skew_s=%.3f '
                        'window_bias_mps=%s corrected_window_vxy_mps=%s return_allocated_mps=%s',
                        *xy.displacements,
                        correction['status'],
                        correction['return_target_xy_mps'],
                        correction['feedforward_xy_mps'],
                        correction['aligned_lio_minus_px4_m'],
                        s['velocity'][:2],
                        correction['bias_xy_mps'],
                        correction['stage_limit_mps'],
                        (s['odom_stamp_s'] or math.nan) - sample_stamp,
                        correction['window_bias_xy_mps'],
                        correction['window_velocity_xy_mps'],
                        correction['return_allocated_xy_mps'],
                    )
            if now >= next_height_log:
                LOGGER.info('takeoff_height %s', diagnostic)
                next_height_log = now + 0.5
            if error_m > TAKEOFF_OVERSHOOT_M:
                self._abort_takeoff_with_land(
                    f'takeoff altitude overshoot: {measured_z - z0:.2f} m measured, {height_m:.2f} m target'
                )
            reached_altitude = reached_altitude or error_m >= -TAKEOFF_SETTLE_M
            if measured_z >= progress_z + TAKEOFF_PROGRESS_M:
                progress_z, progress_t = measured_z, now
            if not reached_altitude and now - progress_t > TAKEOFF_PROGRESS_TIMEOUT_S:
                self.hover()
                raise ControlError(
                    f'takeoff has no measured upward progress within {TAKEOFF_PROGRESS_TIMEOUT_S:.0f} s; '
                    f'{diagnostic}'
                )
            with self._lock:
                check_cancelled()
                h = self._hold
                previous_command_z = h['z']
                lead_z = measured_z
                climb_z = min(target_z, climb_z + self.takeoff_speed_mps * 0.05, lead_z + self.takeoff_lead_m)
                h['z'] = climb_z + (offset_z if reference is not None else 0.0)
                if reference is not None and climb_z >= target_z - 1e-6:
                    # Correct a below-target hover without accelerating a climb that is still progressing.
                    # The actual-height overshoot guard remains independent of the controller reference.
                    rising = measured_vz is None or measured_vz > TAKEOFF_CORRECTION_SPEED_MPS
                    trim_dt = 0.05 if error_m >= 0 or not rising else 0.0
                    corrected_z = self._physical_altitude_command(
                        target_z,
                        s['vision_height'],
                        trim_dt,
                        controller_z=s['position'][2],
                    )
                    if rising:
                        corrected_z = min(target_z + offset_z, corrected_z)
                    correction_speed = min(self.takeoff_speed_mps, TAKEOFF_CORRECTION_SPEED_MPS)
                    h['z'] = min(corrected_z, previous_command_z + correction_speed * 0.05)
            settled = (
                measured_z - z0 > 0.3
                and measured_vz is not None
                and abs(measured_vz) < 0.1
                and climb_z >= target_z - 1e-6
                and abs(error_m) <= TAKEOFF_SETTLE_M
                and (reference is None or abs(offset_z) <= PHYSICAL_ALT_TRIM_M)
                and (s.get('in_air') is None or s['in_air'])
            )
            if settled:
                if settled_since is None:
                    settled_since = sample_stamp
                    settled_offset_min = settled_offset_max = offset_z
                settled_offset_min = min(settled_offset_min, offset_z)
                settled_offset_max = max(settled_offset_max, offset_z)
                if reference is not None and settled_offset_max - settled_offset_min > TAKEOFF_SETTLE_M:
                    settled_since = sample_stamp
                    settled_offset_min = settled_offset_max = offset_z
                vertical_ready = sample_stamp - settled_since >= TAKEOFF_SETTLE_S
                if vertical_ready and not xy_ready and xy_action == 'warn':
                    xy_warning = (
                        f'takeoff horizontal stability warning, continuing: {diagnostic} '
                        f'px4_delta_m={xy.displacements[0]} lio_delta_m={xy.displacements[1]}'
                    )
                    LOGGER.warning('%s', xy_warning)
                if (
                    vertical_ready
                    and not xy_ready
                    and xy_action == 'abort'
                    and xy_deadline is not None
                    and now >= xy_deadline
                ):
                    if xy.recovered(correction, error_m):
                        xy_warning = 'horizontal hold recovered over the last 0.5 s of the 1 s window'
                        LOGGER.warning('takeoff_xy %s: %s', xy_warning, diagnostic)
                        xy_ready = True
                if vertical_ready and (xy_ready or xy_action == 'warn'):
                    if reference is not None:
                        self._flight_height_offset = (settled_offset_min + settled_offset_max) / 2
                    break
            else:
                settled_since = None
            if xy_action == 'abort' and xy_deadline is not None and not xy_ready and now >= xy_deadline:
                self._abort_takeoff_with_land(f'takeoff horizontal hold did not settle: {diagnostic}')
            if now > deadline:
                self.hover()
                phase = 'settling at takeoff altitude' if reached_altitude else 'climbing to takeoff altitude'
                speed = f'{measured_vz:.2f} m/s' if measured_vz is not None else 'unavailable'
                raise ControlError(
                    f'timeout ({timeout_s:.0f}s) {phase}: {measured_z - z0:.2f} m measured, '
                    f'{height_m:.2f} m target, vz {speed}; {diagnostic}'
                )
            time.sleep(0.05)
        with self._lock:
            check_cancelled()
            if self._hold is not None:
                self._hold['yaw'] = s['heading']
                self._hold['z'] = target_z
            self._z_lock = target_z  # a later hover()/deadman keeps the take-off height, not "wherever
            # the settle check fired" (Owl 2026-12-03: fired 9 cm low)
            self._takeoff_climb = False  # switch the stored hold to map height atomically
            epoch = s0.get('odom_epoch')
            if (
                reference is not None
                and epoch is not None
                and epoch == s.get('odom_epoch')
                and s0.get('odom_frame') == s.get('odom_frame')
                and self._hold is takeoff_hold
            ):
                self._settled_hold = (takeoff_hold, epoch, s.get('odom_frame'))
        return {
            'ok': True,
            'height_m': round(measured_z - z0, 2),
            'mode': s['mode'],
            'backend': 'native',
            **(
                {
                    'xy_radius_m': xy.radius,
                    'xy_spread_m': xy.spread,
                    'xy_stability_action': xy_action,
                    'xy_stability_ready': xy_ready,
                }
                if xy
                else {}
            ),
            **({'xy_warning': xy_warning} if xy_warning else {}),
            **({'height_reference': live_reference} if reference is not None else {}),
        }

    def set_goal(
        self, x: float, y: float, z: Optional[float] = None, yaw: Optional[float] = None, restart=None
    ):
        s = self.tele.snapshot()
        if z is None:
            z = s['position'][2]
        if yaw is None:
            yaw = s['heading']  # world yaw: hold the current heading
        limit = self.tele.max_position_m
        if max(abs(float(x)), abs(float(y)), abs(float(z))) > limit:
            raise SafetyError(f'goal ({x:.1f}, {y:.1f}, {z:.1f}) is outside the {limit:.0f} m world limit')
        with self._lock:
            if self._hold is None:
                self._hold = dict(
                    x=s['position'][0], y=s['position'][1], z=s['position'][2], yaw=s['heading']
                )
            self._landing = False
            self._z_trim = 0.0
            self._z_lock = None
            self._takeoff_climb = False
            self._goal = dict(x=float(x), y=float(y), z=float(z), yaw=None if yaw is None else float(yaw))
        return dict(x=float(x), y=float(y), z=float(z), yaw=yaw)

    def stop_goal(self) -> None:
        with self._lock:
            self._goal = None

    def _hold_z(self, z_now: float) -> float:
        """Altitude reference when velocity mode ends (deadman / hover()). A level leg (vz = 0) goes back to the
        altitude it started from: once the Owl has moved horizontally PX4's height loop lets it creep up
        ~0.05 m/s (2026-12-03), and adopting the measured z here forgave that on every leg - +0.9 m over one
        manoeuvre set. A leg that asked for vz keeps the altitude it reached (no lock)."""
        return z_now if self._z_lock is None else self._z_lock

    def hover(self) -> Dict[str, Any]:
        """Hold where the drone is: reference := measured pose (altitude: the level-leg lock, see _hold_z), goal
        cleared. Returns at once."""
        s = self.tele.snapshot()
        with self._lock:
            self._goal = None
            self._landing = bool(self.yaw_runaway)  # a runaway landing is never cancelled by hover()
            self._settled_hold = None
            self._landing_hold = None
            self._last_controller_hold = None
            self._vel = None
            self._takeoff_climb = False
            z = s['position'][2]
            reference = self.height_reference_status(s)
            if reference is not None and reference['ready']:
                z = s['vision_height']['z']
            self._hold = dict(x=s['position'][0], y=s['position'][1], z=self._hold_z(z), yaw=s['heading'])
            if self.flight_height_reference == 'vision' and s['armed'] and s['mode'] == 'OFFBOARD':
                # An interrupted manoeuvre must brake at the current XY. The
                # height lock can still be in vision coordinates at this point.
                frame = (s.get('odom_epoch'), s.get('odom_frame'))
                measured = dict(self._hold, z=s['position'][2])
                if all(math.isfinite(v) for v in measured.values()):
                    self._last_controller_hold = (self._hold, frame, measured)
        return {
            'ok': True,
            'cmd': 'hold',
            'mode': s['mode'],
            'note': 'reference = measured pose; drone brakes and holds',
        }

    def goto(
        self,
        x: float,
        y: float,
        z: Optional[float] = None,
        *,
        yaw: Optional[float] = None,
        timeout_s: float = 120.0,
    ):
        self._guard('goto', self.min_flight_battery)
        snap = self.tele.snapshot()
        if not (snap['armed'] and snap['mode'] in self.FLIGHT_MODES):
            raise SafetyError(f'goto: not airborne (armed={snap["armed"]}, mode={snap["mode"]})')
        self.set_goal(x, y, z, yaw)
        t0 = time.monotonic()
        polls = {'n': 0}
        log = getattr(self._ros, 'loginfo', None)

        def _arrived_logged(q: Dict[str, Any]) -> bool:
            polls['n'] += 1
            if log is not None and polls['n'] % 20 == 1:  # ~1 s at the 50 ms poll: why not arrived yet
                g = self.current_goal() or {}
                log(
                    '[goto] t=%.1fs dxy=%.2f dz=%.2f dyaw=%s pos=(%.2f,%.2f,%.2f) yaw=%.1f loc=%s'
                    % (
                        time.monotonic() - t0,
                        math.dist(q['position'][:2], [g.get('x', 0.0), g.get('y', 0.0)]),
                        q['position'][2] - g.get('z', q['position'][2]),
                        'free'
                        if g.get('yaw') is None
                        else '%.1fdeg' % math.degrees(math.remainder(q['heading'] - g['yaw'], 2 * math.pi)),
                        q['position'][0],
                        q['position'][1],
                        q['position'][2],
                        math.degrees(q['heading']),
                        q['localisation_ok'],
                    )
                )
            return self.arrived(q)

        try:
            s = self._wait(_arrived_logged, timeout_s, f'goal ({x:.1f},{y:.1f})')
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
        return self.goto(
            s['position'][0],
            s['position'][1],
            s['position'][2],
            yaw=math.remainder(s['heading'] + dyaw, 2 * math.pi),
            timeout_s=timeout_s,
        )

    # ------------------------------------------------------------------ velocity control
    def set_velocity(
        self,
        vx: float,
        vy: float,
        vz: float = 0.0,
        *,
        yaw_rate: float = 0.0,
        frame: str = 'body',
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Fly at a body/world velocity until stop_velocity()/hover()/land*() or ``timeout_s`` (deadman, None = no
        limit; callers that stream must keep refreshing). |v| is clamped to max_vel. In velocity mode the
        position reference tracks the measured pose, so leaving the mode always holds *where the drone is*; with
        vz = 0 the altitude at call time is held closed-loop (PX4 alone only holds the estimated vertical speed)
        and stays the reference after the leg (_hold_z).
        Floor guard: never commands down below ground_z + min_height_m; reaching that height ends velocity mode."""
        self._guard('velocity', self.min_flight_battery)
        s = self.tele.snapshot()
        if not (s['armed'] and s['mode'] in self.FLIGHT_MODES):
            raise SafetyError(f'velocity: not airborne (armed={s["armed"]}, mode={s["mode"]})')
        vx, vy, vz = float(vx), float(vy), float(vz)
        n = math.sqrt(vx * vx + vy * vy + vz * vz)
        if n > self.max_vel:
            k = self.max_vel / n
            vx, vy, vz = vx * k, vy * k, vz * k
        if frame == 'body':
            wx, wy = topics.body_to_world(vx, vy, s['heading'])  # vision heading, see topics.body_to_world
        elif frame == 'world':
            wx, wy = vx, vy
        else:
            raise ValueError("frame must be 'body' or 'world'")
        now = time.monotonic()
        with self._lock:
            self._goal = None
            self._landing = False
            if abs(vz) >= 1e-6:  # a climb/descent leg ends the level-flight lock
                self._z_lock = None
            elif self._z_lock is None:  # consecutive level legs share one altitude
                self._z_lock = float(s['position'][2])
            self._takeoff_climb = False
            self._vel = dict(
                vx=wx,
                vy=wy,
                vz=vz,
                yaw_rate=float(yaw_rate),
                since=now,
                deadline=(now + float(timeout_s)) if timeout_s is not None else None,
                z_ref=s['position'][2],
            )
        return {
            'ok': True,
            'v_world': [round(wx, 3), round(wy, 3), round(vz, 3)],
            'yaw_rate': yaw_rate,
            'timeout_s': timeout_s,
        }

    def stop_velocity(self) -> Dict[str, Any]:
        """End velocity mode and hold where the drone is (same as hover())."""
        return self.hover()

    def _start_autoland(self) -> None:
        with self._lock:
            self._goal = None
            self._vel = None
            self._landing = True
        if self.tele.snapshot()['mode'] != 'AUTO.LAND':
            self._set_mode('AUTO.LAND', timeout_s=3.0)

    def land(self, timeout_s: float = 60.0) -> Dict[str, Any]:
        """AUTO.LAND: the FCU owns the descent and touchdown; disarm happens on landing."""
        self._start_autoland()
        log = getattr(self._ros, 'loginfo', None)
        if log is not None:
            log('[land] AUTO.LAND set, waiting for touchdown+disarm (up to %.0fs)' % timeout_s)
        s = self._wait(
            lambda q: not q['armed'], timeout_s, 'touchdown+disarm', abort_if_localisation_lost=False
        )
        if log is not None:
            log('[land] disarmed: mode=%s z=%.2f' % (s['mode'], s['position'][2]))
        with self._lock:
            self._hold = None
            self._landing = False
            self._settled_hold = None
            self._landing_hold = None
            self._last_controller_hold = None
            self._z_trim = 0.0
            self._z_lock = None
            self._takeoff_climb = False
        return {'ok': True, 'landed': True, 'landed_z': round(s['position'][2], 2), 'mode': s['mode']}

    def failsafe_land(self):
        """Request FCU landing without a preceding waypoint descent."""
        s = self.tele.snapshot()
        if not s['armed']:
            return {'ok': True, 'requested': False}
        if s['mode'] == 'AUTO.LAND':
            return {'ok': True, 'requested': False, 'mode': 'AUTO.LAND'}
        if s['mode'] != 'OFFBOARD':
            raise SafetyError('aircraft has left OFFBOARD; verify the active controller')
        self._start_autoland()
        return {'ok': True, 'requested': True, 'mode': 'AUTO.LAND'}

    def land_smooth(self, descend_to_m: float = 0.4, timeout_s: float = 60.0) -> Dict[str, Any]:
        s = self.tele.snapshot()
        ref = self.ground_z if self.ground_z is not None else s['position'][2]
        if self.airborne(s) and s['localisation_ok'] and s['position'][2] > ref + descend_to_m + 0.05:
            try:
                self.goto(s['position'][0], s['position'][1], ref + descend_to_m, timeout_s=timeout_s)
            except ControlError:
                pass
        return self.land(timeout_s)

    def set_gimbal(self, pitch: float) -> Dict[str, Any]:
        pitch = float(pitch)
        if not topics.GIMBAL_MIN_PITCH_RAD <= pitch <= topics.GIMBAL_MAX_PITCH_RAD:
            raise ControlError(f'gimbal pitch {math.degrees(pitch):.0f} deg outside range')
        with self._gimbal_command_lock:
            if self._pub_gimbal_angle is not None:
                if not self._pub_gimbal_angle.get_num_connections():
                    raise ControlError('absolute gimbal controller is disconnected')
                with self._gimbal_condition:
                    sent = time.monotonic()
                    sent_source = self._ros.Time.now().to_sec() if self._ros is not None else None
                    deadline = sent + 2.0
                    next_send, attempts = sent, 0
                    while True:
                        now = time.monotonic()
                        if now >= next_send and attempts < 3:
                            self._pub_gimbal_angle.publish(
                                self._GimbalAngle(cmd=self._GimbalAngle.SET_ANGLE, pitch=math.degrees(pitch))
                            )
                            self._gimbal_pitch = (
                                pitch  # Last published target, even if confirmation times out.
                            )
                            self._gimbal_command_sent = True
                            attempts += 1
                            LOGGER.info(
                                'gimbal_command target_rad=%.4f attempt=%d source_stamp_s=%s',
                                pitch,
                                attempts,
                                sent_source,
                            )
                            next_send = now + 0.6
                        feedback = self._gimbal_feedback
                        source_stamp = self._gimbal_feedback_source_stamp
                        source_after_command = source_stamp is None or (
                            sent_source is not None and source_stamp >= sent_source
                        )
                        if (
                            feedback
                            and feedback[0] >= sent
                            and source_after_command
                            and self.gimbal_status()['feedback_fresh']
                            and abs(feedback[1] - pitch) <= GIMBAL_TOL_RAD
                        ):
                            measured = feedback[1]
                            self._gimbal_timed_out = False
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            self._gimbal_timed_out = True
                            status = self.gimbal_status()
                            LOGGER.error(
                                'gimbal_timeout target_rad=%.4f attempts=%d status=%s',
                                pitch,
                                attempts,
                                status,
                            )
                            raise ControlError(
                                f'gimbal did not reach the requested pitch: target={pitch:.4f} rad, '
                                f'measured={status["measured_pitch"]}, feedback_age_s={status["feedback_age_s"]}, '
                                f'fault={status["fault"]}, attempts={attempts}'
                            )
                        self._gimbal_condition.wait(
                            min(remaining, max(0.01, next_send - time.monotonic()))
                            if attempts < 3
                            else remaining
                        )
                self._gimbal_pitch = pitch
                LOGGER.info(
                    'gimbal_reached target_rad=%.4f measured_rad=%.4f attempts=%d', pitch, measured, attempts
                )
                return {
                    'ok': True,
                    'pitch': pitch,
                    'pitch_deg': round(math.degrees(pitch), 1),
                    'measured_pitch': measured,
                    'feedback_confirmed': True,
                    'attempts': attempts,
                }
            self._pub_gimbal.publish(self._Float32(data=pitch - self._gimbal_pitch))
            self._gimbal_pitch = pitch
        return {'ok': True, 'pitch': pitch, 'pitch_deg': round(math.degrees(pitch), 1)}
