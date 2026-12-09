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

import math
import threading
import time
from typing import Any, Dict, Optional

from . import topics
from .control import ControlError, SafetyError  # one exception hierarchy for both backends
from .telemetry import Telemetry

STREAM_HZ = 20.0
WARM_S = 1.2  # TJK warm(): stream must have run this long before requesting OFFBOARD
TAKEOFF_SPEED_MPS = 0.3
TAKEOFF_LEAD_M = 0.2  # reference may lead measured z by this much during take-off
TAKEOFF_PROGRESS_M = 0.03
TAKEOFF_PROGRESS_TIMEOUT_S = 10.0
TAKEOFF_SETTLE_M = 0.03  # Allow this much height error in either direction.
TAKEOFF_SETTLE_S = 0.35
TAKEOFF_OVERSHOOT_M = 0.15  # Abort above this measured error. It is not a physical ceiling.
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
VENDOR_CONTROLLERS = ('/captain', '/mavros_controller')


def world_to_map(x: float, y: float, z: float):
    return -y, x, z


def yaw_to_map(yaw: float) -> float:
    return topics.world_yaw_to_map(yaw)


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
        self.takeoff_speed_mps = float(takeoff_speed_mps)
        self.takeoff_lead_m = float(takeoff_lead_m)
        for name, value, maximum in (
            ('takeoff_speed_mps', self.takeoff_speed_mps, TAKEOFF_SPEED_MPS),
            ('takeoff_lead_m', self.takeoff_lead_m, TAKEOFF_LEAD_M),
        ):
            if not math.isfinite(value) or not 0 < value <= maximum:
                raise ValueError(f'{name} must be finite and in (0, {maximum}]')
        self._vision_ground: tuple | None = None
        self.captain_ok = False  # not used by this backend; kept for the facade
        self.captain_ok = True  # health()/gate read this as "control chain ready"
        self.captain_note = 'native mavros backend (no Captain task ids)'
        self._ros = None
        self._pub = self._srv_mode = self._srv_arm = None
        self._lock = threading.Lock()
        self._hold: Optional[Dict[str, float]] = None  # the reference: x, y, z (world), yaw (world)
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
        q = message.orientation
        length = math.hypot(q.x, q.y, q.z, q.w)
        if not 0.9 <= length <= 1.1:
            return
        sine = 2 * (q.w * q.y - q.x * q.z) / (length * length)
        pitch = math.asin(max(-1.0, min(1.0, sine)))
        with self._gimbal_condition:
            self._gimbal_feedback = time.monotonic(), pitch
            self._gimbal_condition.notify_all()

    @property
    def gimbal_pitch(self) -> float:
        with self._gimbal_condition:
            sample = self._gimbal_feedback
        return sample[1] if sample and time.monotonic() - sample[0] < 0.5 else self._gimbal_pitch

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
    def _scan_conflicts(self) -> None:
        import rosgraph

        try:
            _, pubs, _ = rosgraph.Master('/robot_sdk').getSystemState()
            for topic, names in pubs:
                if topic == topics.t('setpoint_raw'):
                    # Only the vendor controllers count: stale registrations from dead nodes linger in the master
                    # until their sockets time out, and they stream nothing.
                    self._conflicts = set(n for n in names if n in VENDOR_CONTROLLERS)
        except Exception:
            self._conflicts = set()
        self._conflicts = {n for n in self._conflicts if n in VENDOR_CONTROLLERS}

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
        # Registered-but-silent publishers are not a conflict (mavros_controller registers the topic and streams
        # nothing in POSCTL); takeoff() measures the real foreign stream rate before requesting OFFBOARD.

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

    def _tick(self) -> None:
        s = self.tele.snapshot()
        now = time.monotonic()
        with self._lock:
            hold = dict(self._hold) if self._hold else None
            goal = self._goal
            landing = self._landing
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
        if (
            goal is None
            and not landing
            and not self._takeoff_climb
            and s['armed']
            and s['mode'] == 'OFFBOARD'
            and s['odom_fresh']
            and hold is not None
        ):
            dt = min(0.1, max(0.0, now - self._last_out)) if self._last_out else 0.05
            if self.flight_height_reference == 'odometry':
                z = self._trim_altitude(hold['z'], s['position'][2], dt)
            else:
                z = self._physical_altitude_command(hold['z'], s.get('vision_height'), dt)
            hold = dict(hold, z=z)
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

    def _physical_altitude_command(self, reference_z, vision, dt):
        correction = self._z_trim
        if vision is not None:
            self._trim_altitude(reference_z, vision['z'], dt, PHYSICAL_ALT_TRIM_M)
            correction = self._z_trim + PHYSICAL_ALT_ERROR_GAIN * (reference_z - vision['z'])
        correction = max(-PHYSICAL_ALT_TRIM_M, min(PHYSICAL_ALT_TRIM_M, correction))
        return max(self.ground_z + self.min_height_m, reference_z + correction)

    def _publish_hold(self, s: Dict[str, Any], yaw_rate: float = 0.0) -> None:
        self._publish(
            dict(x=s['position'][0], y=s['position'][1], z=s['position'][2], yaw=s['heading']),
            yaw_rate=yaw_rate,
            s=s,
        )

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
        self._ground_z = z0
        self._vision_ground = (reference['frame'], reference['epoch'], z0) if reference is not None else None
        with self._lock:
            check_cancelled()
            self._landing = False
            self._goal = None
            self._z_trim = 0.0
            self._z_lock = None
            self._takeoff_climb = True
            self._hold = dict(
                x=s0['position'][0], y=s0['position'][1], z=s0['position'][2], yaw=s0['heading']
            )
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
        self._set_mode('OFFBOARD')
        time.sleep(0.3)
        check_cancelled()
        try:
            self._arm(True)
        except ControlError:
            self._set_mode('POSCTL')
            raise
        self._wait(lambda q: q['armed'], 3.0, 'arming telemetry', abort_if_localisation_lost=False)
        # climb: the reference leads the measured height by <= TAKEOFF_LEAD_M at TAKEOFF_SPEED
        target_z = z0 + height_m
        climb_z = s0['position'][2]
        progress_z, progress_t = z0, time.monotonic()
        timeout_s = min(timeout_s, 30.0)
        deadline = progress_t + timeout_s
        reached_altitude = False
        settled_since = None
        previous_vision = (s0['vision_height']['stamp_s'], s0['vision_height']['z']) if reference else None
        while True:
            check_cancelled()
            s = self.tele.snapshot()
            now = time.monotonic()
            if s['mode'] != 'OFFBOARD' or not s['armed']:
                raise ControlError('takeoff interrupted by a flight mode or arming change')
            if not s['localisation_ok']:
                if reference is not None:
                    self._abort_takeoff_with_land(f'takeoff: localisation lost ({Telemetry.why_not_localised(s)})')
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
            error_m = measured_z - target_z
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
                    f'takeoff has no measured upward progress within {TAKEOFF_PROGRESS_TIMEOUT_S:.0f} s'
                )
            with self._lock:
                check_cancelled()
                h = self._hold
                lead_z = measured_z
                if reference is not None:
                    # Use the current controller reference at lift-off and blend into vision as the aircraft rises.
                    ground_weight = max(0.0, 1 - max(0.0, measured_z - z0) / 0.20)
                    lead_z += ground_weight * max(0.0, s['position'][2] - measured_z)
                climb_z = min(target_z, climb_z + self.takeoff_speed_mps * 0.05, lead_z + self.takeoff_lead_m)
                h['z'] = climb_z
                if reference is not None and climb_z >= target_z - 1e-6:
                    trim_dt = 0.05 if measured_z > target_z or self._z_trim < 0 else 0.0
                    h['z'] = min(target_z, self._physical_altitude_command(target_z, s['vision_height'], trim_dt))
            settled = (
                measured_z - z0 > 0.3
                and measured_vz is not None and abs(measured_vz) < 0.1
                and climb_z >= target_z - 1e-6
                and abs(error_m) <= TAKEOFF_SETTLE_M
                and (reference is None or abs(s['position'][2] - measured_z) <= 0.06)
                and (s.get('in_air') is None or s['in_air'])
            )
            if settled:
                if settled_since is None:
                    settled_since = sample_stamp
                if sample_stamp - settled_since >= TAKEOFF_SETTLE_S:
                    break
            else:
                settled_since = None
            if now > deadline:
                self.hover()
                phase = 'settling at takeoff altitude' if reached_altitude else 'climbing to takeoff altitude'
                speed = f'{measured_vz:.2f} m/s' if measured_vz is not None else 'unavailable'
                raise ControlError(
                    f'timeout ({timeout_s:.0f}s) {phase}: {measured_z - z0:.2f} m measured, '
                    f'{height_m:.2f} m target, vz {speed}'
                )
            time.sleep(0.05)
        with self._lock:
            check_cancelled()
            if self._hold is not None:
                self._hold['yaw'] = s['heading']
                self._hold['z'] = target_z
            self._z_lock = target_z  # a later hover()/deadman keeps the take-off height, not "wherever
            # the settle check fired" (Owl 2026-12-03: fired 9 cm low)
        return {
            'ok': True,
            'height_m': round(measured_z - z0, 2),
            'mode': s['mode'],
            'backend': 'native',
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
            self._vel = None
            self._takeoff_climb = False
            z = s['position'][2]
            reference = self.height_reference_status(s)
            if reference is not None and reference['ready']:
                z = s['vision_height']['z']
            self._hold = dict(
                x=s['position'][0], y=s['position'][1], z=self._hold_z(z), yaw=s['heading']
            )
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
            self._z_trim = 0.0
            self._z_lock = None
            self._takeoff_climb = False
        return {'ok': True, 'landed': True, 'landed_z': round(s['position'][2], 2), 'mode': s['mode']}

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
            if self._pub_gimbal_angle is not None and self._pub_gimbal_angle.get_num_connections():
                sent = time.monotonic()
                self._pub_gimbal_angle.publish(
                    self._GimbalAngle(cmd=self._GimbalAngle.SET_ANGLE, pitch=math.degrees(pitch))
                )
                deadline = sent + 2.0
                with self._gimbal_condition:
                    while True:
                        feedback = self._gimbal_feedback
                        if feedback and feedback[0] >= sent and abs(feedback[1] - pitch) <= math.radians(2):
                            measured = feedback[1]
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise ControlError('gimbal did not reach the requested pitch')
                        self._gimbal_condition.wait(remaining)
                self._gimbal_pitch = pitch
                return {
                    'ok': True,
                    'pitch': pitch,
                    'pitch_deg': round(math.degrees(pitch), 1),
                    'measured_pitch': measured,
                }
            self._pub_gimbal.publish(self._Float32(data=pitch - self._gimbal_pitch))
            self._gimbal_pitch = pitch
        return {'ok': True, 'pitch': pitch, 'pitch_deg': round(math.degrees(pitch), 1)}
