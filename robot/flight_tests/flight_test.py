"""Real-drone flight test, one step at a time.

On the drone (flight_test.sh sources the vendor ROS environment first; use ssh -t so a prompt can be answered):
    bash ~/uav_agent/tests/flight_test.sh check      # read-only: nothing is published
    bash ~/uav_agent/tests/flight_test.sh takeoff   # takeoff 1.0 m -> hold 3 s -> land_smooth
    bash ~/uav_agent/tests/flight_test.sh nudge     # takeoff -> hold W 0.5 s -> land_smooth
    bash ~/uav_agent/tests/flight_test.sh rotate    # takeoff -> yaw left 30 deg -> land_smooth
    bash ~/uav_agent/tests/flight_test.sh maneuver  # takeoff -> body F/B/L/R + yaw rate both ways + up/down -> land_smooth
    bash ~/uav_agent/tests/flight_test.sh all       # one flight: takeoff + hold + W + yaw
    bash ~/uav_agent/tests/flight_test.sh hover | land_smooth          # only when the drone is already up

A flying step starts on one of two signals: the RC link is up (rc_ok), or - with the RC off - the operator
presses Enter at the prompt ("no RC" = no independent way to take over, so a human has to say so).
FLIGHT_CONFIRM=YES in the environment is the non-interactive stand-in for that Enter (automation / debug);
the operator still has to be next to the drone. Without a terminal and without the variable, a run is
refused. Either way the other gate items must pass.

On a laptop against the kinematic fake drone (same code path, no rospy / Captain):
    python flight_tests/flight_test.py --sim all
    python flight_tests/flight_test.py takeoff --dry-run        # on the drone: gate + countdown, no motion

Every flying step re-runs the gate (Captain on /control, fresh odom, battery, on the ground) and
ends with land_smooth - on success, on error and on Ctrl-C - so the drone never stays up because the
script died. The W nudge goes through robot_sdk.teleop.Teleop, the same path the web console uses.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
# drone layout: ~/uav_agent/{sdk,tests}; repo layout: robot/{robot_sdk,flight_tests}
SDK_DIR = HERE.parent / 'sdk' if (HERE.parent / 'sdk' / 'robot_sdk').is_dir() else HERE.parent
sys.path.insert(0, str(SDK_DIR))

from robot_sdk.owl import CameraError, ControlError, OwlRobot, SafetyError  # noqa: E402
from robot_sdk.owl import topics  # noqa: E402
from robot_sdk.owl.telemetry import Telemetry  # noqa: E402
from robot_sdk.teleop import Teleop  # noqa: E402

FLYING_STEPS = ('takeoff', 'nudge', 'rotate', 'maneuver', 'waypoint', 'all')
STEPS = ('check',) + FLYING_STEPS + ('hover', 'land_smooth')

MANEUVER_SPEED_MPS = 0.25      # translation legs, body frame
MANEUVER_YAW_RATE = 0.4        # rad/s (~23 deg/s), yaw legs
MANEUVER_VZ = 0.2              # vertical legs
WAYPOINT_FWD_M = 1.0           # waypoint step: fly this far straight ahead, then back to the start


def load_cfg() -> Dict[str, Any]:
    try:
        return json.loads((SDK_DIR / 'deploy' / 'owl' / 'robot.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def say(*args: Any, **kwargs: Any) -> None:
    """print that survives a dead terminal (ssh -t dropped: writing to the pty raises EIO)."""
    try:
        kwargs.setdefault('flush', True)
        print(*args, **kwargs)
    except (OSError, ValueError):
        pass


def fmt(s: Dict[str, Any]) -> str:
    bat = '  n/a' if s['battery_fraction'] is None else '%3.0f%%' % (100.0 * s['battery_fraction'])
    agl = '' if s.get('ground_z') is None else ' agl=%5.2f' % (s['position'][2] - s['ground_z'])
    landed = {0: 'undef', 1: 'ground', 2: 'air', None: '-'}[s.get('landed_state')]
    hdg = s.get('heading')
    flip = '' if hdg is None or abs(math.remainder(s['yaw'] - hdg, 2 * math.pi)) < math.radians(10) \
        else ' hdg=%6.1fdeg(EKF yaw flipped vs vision)' % math.degrees(hdg)
    return ('pos=(%5.2f,%5.2f,%5.2f)%s yaw=%6.1fdeg mode=%-11s armed=%-5s landed=%-5s batt=%s %4.1fV loc=%s rc=%s' % (
        s['position'][0], s['position'][1], s['position'][2], agl, s['yaw_deg'], s['mode'], str(s['armed']), landed, bat,
        s['battery_voltage'] or 0.0, 'ok' if s['localisation_ok'] else 'BAD', 'ok' if s['rc_ok'] else 'NO')) + flip


class _CtrlInfo:
    """The few Control attributes the gate reads, mirrored from /health."""
    def __init__(self, client):
        self._c = client

    @property
    def captain_ok(self) -> bool:
        return bool(self._c.health().get('captain'))

    hover_height_m = 1.0        # informational only (the service's robot.json decides)
    min_takeoff_battery = 0.3


class _HttpRobot:
    """OwlRobot-shaped adapter over RobotClient: same calls flight_test uses, executed by the on-board service."""
    def __init__(self, client):
        self._c = client
        self.ctrl = _CtrlInfo(client)

    def _run(self, job):
        """Run one service call; result on success, ControlError carrying the service's message on failure.
        A failed job comes back as HTTP 409 with the job dict in the body - the client raises RobotClientError
        carrying that dict, which is unwrapped here so the gate's 'FAILED:' line shows PX4's own words."""
        if callable(job):
            from robot_sdk.client import RobotClientError
            try:
                job = job()
            except RobotClientError as exc:
                job = exc.job or {'op': '?', 'status': 'error', 'error': str(exc)}
        if job.get('status') == 'done':
            return job.get('result')
        raise ControlError(f"{job.get('op')} failed on the service: {job.get('error')}")

    def health(self):
        return self._c.health()

    def state(self):
        s = self._c.state()
        return s.get('state', s)

    def camera(self, with_depth: bool = False):
        return self._c.camera(with_depth)

    def takeoff(self, height_m=None, timeout_s=40.0):
        return self._run(lambda: self._c.takeoff(height_m, wait=timeout_s))

    def hover(self):
        return self._run(self._c.hover)

    def land(self, timeout_s=60.0):
        return self._run(lambda: self._c.land(wait=timeout_s))

    def land_smooth(self, descend_to_m=0.4, timeout_s=60.0):
        return self._run(lambda: self._c.land_smooth(descend_to_m, wait=timeout_s))

    def goto(self, x, y, z=None, *, yaw=None, timeout_s=120.0):
        return self._run(lambda: self._c.goto(x, y, z, yaw=yaw, wait=timeout_s))

    def rotate(self, dyaw, timeout_s=20.0):
        return self._run(lambda: self._c.rotate(dyaw, wait=timeout_s))

    def set_velocity(self, vx=0.0, vy=0.0, vz=0.0, *, yaw_rate=0.0, frame='body', timeout_s=None):
        return self._c.velocity(vx, vy, vz, yaw_rate=yaw_rate, frame=frame, timeout_s=timeout_s)

    def close(self):
        pass


def settle(robot, timeout_s: float = 5.0) -> None:
    """Wait for the slow telemetry (/mavros/battery is ~1 Hz) so the gate judges real values."""
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end and robot.state()['battery_fraction'] is None:
        time.sleep(0.1)


def confirm_without_rc(timeout_s: float = 30.0) -> bool:
    """Signal 2: the operator presses Enter at a real terminal within timeout_s. Anything else, a timeout,
    Ctrl-C or no tty -> refuse. The timeout matters: the laptop sits on the drone AP (no internet) while this
    runs, so an unanswered prompt must never hang the session. FLIGHT_CONFIRM=YES is the non-interactive
    stand-in for the Enter key (automation); it is still the operator's explicit go."""
    if os.environ.get('FLIGHT_CONFIRM') == 'YES':
        say('  [DEBUG] FLIGHT_CONFIRM=YES -> 视为已按 Enter（操作者必须仍在飞机旁边，手指停在"直接降落"上）')
        return True
    say('  没有遥控器就没有独立于这套链路的接管手段：操作者必须在飞机旁边、连着 AP、手指停在"直接降落"上。')
    if not sys.stdin.isatty():
        say('  当前会话不是终端，没法按 Enter 确认 -> 拒绝（ssh 要带 -t，或者开遥控器）。')
        return False
    import select
    say('  确认起飞请按 Enter（%d s 内有效；输入任何其他内容取消）: ' % timeout_s, end='', flush=True)
    try:
        try:
            ready, _, _ = select.select([sys.stdin], [], [], timeout_s)
        except (OSError, ValueError):                 # Windows console handles cannot be select()ed
            ready = [sys.stdin]
        if not ready:
            say('\n  %d s 内没按 Enter -> 取消' % timeout_s)
            return False
        answer = sys.stdin.readline()
    except (EOFError, KeyboardInterrupt, OSError):
        return False
    if not answer:
        say('\n  输入已结束 -> 取消')
        return False
    return answer.strip() == ''


def gate(robot: OwlRobot, *, flying: bool) -> bool:
    """Pre-flight gate. True = this step may run: hard items pass, and (for flying steps) RC is up or the
    operator confirmed with Enter."""
    s = robot.state()
    batt = s['battery_fraction']
    need = robot.ctrl.min_takeoff_battery
    backend = s.get('backend', 'captain')
    control_ready = robot.ctrl.captain_ok
    rows: List[Tuple[str, bool, str]] = [
        ('控制后端在线 (%s)' % backend, control_ready, '' if control_ready else '控制后端未就绪'),
        ('定位可用（新鲜 / 未发散 / 未跳变）', s['localisation_ok'],
         ('odom age %.2f s, pos %s' % (s['odom_age_s'] or 0.0, [round(c, 2) for c in s['position']])) if s['localisation_ok']
         else Telemetry.why_not_localised(s)),
        ('电量 >= %.0f%%（起飞门槛）' % (100 * need), batt is not None and batt >= need,
         ('%.1f V' % (s['battery_voltage'] or 0.0)) if batt is not None else '没收到 /mavros/battery'),
    ]
    if backend == 'ego_planner':
        planner = s.get('planner') or {}
        rows.append(('EGO 心跳及点云就绪', planner.get('ready') is True,
                     'cloud_age_s=%s, heartbeat_age_s=%s' % (planner.get('cloud_age_s'), planner.get('heartbeat_age_s'))))
    if flying:
        grounded = not s['armed'] and (backend != 'ego_planner' or s.get('landed_state') == 1)
        rows.append(('在地面、未解锁', grounded, '' if grounded else '飞控未确认在地面且未解锁'))
    ok = True
    for name, passed, detail in rows:
        ok = ok and passed
        say('  [%s] %s%s' % ('PASS' if passed else 'FAIL', name, ('  - ' + detail) if detail else ''))
    say('  ' + fmt(s))
    if s.get('ground_z') is not None:
        say('  地面参考 z=%.2f（world 系会漂，所有"离地高度"都相对它）' % s['ground_z'])
    if not ok:
        return False
    if s['rc_ok']:
        say('  [PASS] 遥控器在线')
        return True
    if not flying:
        say('  [WARN] 遥控器未开机（飞行步骤会要求按 Enter 确认）')
        return True
    say('  [WARN] 遥控器未开机')
    return confirm_without_rc()


class Monitor:
    """One telemetry line every period while a blocking SDK call runs."""

    def __init__(self, robot: OwlRobot, period_s: float = 0.5):
        self.robot, self.period_s = robot, period_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True, name='flight-monitor')
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            say('    ' + fmt(self.robot.state()), flush=True)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


def takeoff(robot: OwlRobot, height_m: float) -> None:
    say('takeoff -> %.1f m' % height_m)
    say('  before', fmt(robot.state()), flush=True)
    t0 = time.monotonic()
    r = robot.takeoff(height_m, timeout_s=40)
    say('  done %s in %.1f s' % (json.dumps(r), time.monotonic() - t0))
    say('  after ', fmt(robot.state()), flush=True)


def hold_check(robot: OwlRobot, seconds: float) -> None:
    say('hold %.1f s (no goal; the setpoint stream keeps the last target)' % seconds, flush=True)
    x0 = robot.state()['position']
    worst = 0.0
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        worst = max(worst, math.dist(robot.state()['position'], x0))
        time.sleep(0.1)
    say('  max drift %.2f m' % worst)


def nudge(robot: OwlRobot, lock: threading.Lock, teleop_cfg: Dict[str, Any], seconds: float = 0.5) -> None:
    if isinstance(robot, _HttpRobot):
        return _nudge_http(robot, seconds)
    teleop = Teleop(robot, lock, rate_hz=float(teleop_cfg.get('rate_hz', 5.0)),
                    speed_mps=float(teleop_cfg.get('speed_mps', 1.0)),
                    max_lead_m=float(teleop_cfg.get('max_lead_m', 0.5)))
    s0 = robot.state()
    say('teleop: hold W %.1f s (web console path: carrot %.1f m ahead, %.0f Hz goals)' % (
        seconds, teleop.max_lead_m, teleop.rate_hz), flush=True)
    try:
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            teleop.update(['w'])
            time.sleep(0.1)
        teleop.update([])                              # released -> hold at once
    except (ControlError, SafetyError) as exc:
        say('  teleop refused: %s' % exc)
        teleop.stop('error')
        return
    time.sleep(1.5)                                    # let it brake
    s1 = robot.state()
    dx, dy, dz = (s1['position'][i] - s0['position'][i] for i in range(3))
    st = teleop.status()
    fwd, lat, dz = _body_delta(s0, s1)
    say('  moved forward %.2f m, left %.2f m, up %.2f m; ticks=%d last_stop=%s' % (fwd, lat, dz, st['ticks'], st['last_stop']))
    say('  after ', fmt(s1), flush=True)


def _nudge_http(robot: _HttpRobot, seconds: float) -> None:
    """Same path as the web console: keys -> service Teleop -> setpoints. The service owns the stream."""
    s0 = robot.state()
    say('teleop over HTTP: hold W %.1f s (web console path)' % seconds, flush=True)
    try:
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            st = robot._c.teleop(['w'])                  # noqa: SLF001 - the adapter owns this client
            time.sleep(0.1)
        st = robot._c.teleop([])                         # noqa: SLF001
    except Exception as exc:                             # RobotClientError carries the service's refusal
        say('  teleop refused: %s' % exc)
        try:
            robot._c.teleop([])                          # noqa: SLF001
        except Exception:
            pass
        return
    time.sleep(1.5)
    s1 = robot.state()
    fwd, lat, dz = _body_delta(s0, s1)
    say('  moved forward %.2f m, left %.2f m, up %.2f m; last_stop=%s' % (fwd, lat, dz, st.get('last_stop')))
    say('  after ', fmt(s1), flush=True)


def rotate(robot: OwlRobot, dyaw_deg: float = 30.0) -> None:
    s0 = robot.state()
    say('rotate %+.0f deg (yaw left is positive)' % dyaw_deg, flush=True)
    r = robot.rotate(math.radians(dyaw_deg), timeout_s=20)
    say('  done %s; yaw %.1f -> %.1f deg' % (json.dumps(r), s0['yaw_deg'], robot.state()['yaw_deg']))


def _body_delta(s0: Dict[str, Any], s1: Dict[str, Any]) -> Tuple[float, float, float]:
    """Displacement between two states expressed in the body frame of s0 (vision heading): (forward, left, up)."""
    dx, dy, dz = (s1['position'][i] - s0['position'][i] for i in range(3))
    c, sn = math.cos(s0.get('heading', s0['yaw'])), math.sin(s0.get('heading', s0['yaw']))
    return dx * c + dy * sn, -dx * sn + dy * c, dz


def _velocity_leg(robot: OwlRobot, name: str, seconds: float, **vel: float) -> None:
    """One open-loop leg at hover: body velocity for ``seconds`` (the service's deadman ends it), brake,
    hold, then report the body-frame displacement. Nothing is commanded after the leg."""
    s0 = robot.state()
    r = robot.set_velocity(vel.get('vx', 0.0), vel.get('vy', 0.0), vel.get('vz', 0.0),
                           yaw_rate=vel.get('yaw_rate', 0.0), timeout_s=seconds, frame='body')
    say('  %-5s cmd %s x %.1f s -> v_world=%s' % (name, {k: round(v, 2) for k, v in vel.items()}, seconds, r.get('v_world')))
    time.sleep(seconds + 1.5)                                   # deadman + braking
    robot.hover()
    time.sleep(1.0)
    s1 = robot.state()
    fwd, lat, up = _body_delta(s0, s1)
    say('        moved fwd %+.2f left %+.2f up %+.2f m (world d=%+.2f,%+.2f hdg %.1f) | yaw %.1f -> %.1f deg | z %.2f -> %.2f | loc=%s' % (
        fwd, lat, up, s1['position'][0] - s0['position'][0], s1['position'][1] - s0['position'][1], s0.get('heading_deg', s0['yaw_deg']),
        s0['yaw_deg'], s1['yaw_deg'], s0['position'][2], s1['position'][2],
        'ok' if s1['localisation_ok'] else 'BAD'), flush=True)


def maneuver(robot: OwlRobot) -> None:
    """Hover manoeuvres through the SDK velocity interface: body forward/back/left/right, yaw rate both
    ways, up/down. Aborts the remaining legs (and holds) on localisation loss or > 2 m drift from the
    start; the caller lands in its finally."""
    s0 = robot.state()
    say('maneuvers at hover: %.2f m/s, yaw rate %.0f deg/s, vz %.1f m/s' % (
        MANEUVER_SPEED_MPS, math.degrees(MANEUVER_YAW_RATE), MANEUVER_VZ), flush=True)
    legs = (
        ('fwd', 1.5, dict(vx=MANEUVER_SPEED_MPS)),
        ('back', 1.5, dict(vx=-MANEUVER_SPEED_MPS)),
        ('left', 1.5, dict(vy=MANEUVER_SPEED_MPS)),
        ('right', 1.5, dict(vy=-MANEUVER_SPEED_MPS)),
        ('yaw+', 2.0, dict(yaw_rate=MANEUVER_YAW_RATE)),
        ('yaw-', 2.0, dict(yaw_rate=-MANEUVER_YAW_RATE)),
        ('up', 1.0, dict(vz=MANEUVER_VZ)),
        ('down', 1.0, dict(vz=-MANEUVER_VZ)),
    )
    for name, seconds, vel in legs:
        s = robot.state()
        drift = math.dist(s['position'][:2], s0['position'][:2])
        dz = s['position'][2] - s0['position'][2]
        if not s['localisation_ok'] or drift > 2.0 or abs(dz) > 0.8:
            say('  ABORT before %s: loc_ok=%s drift=%.2f m dz=%+.2f m -> hold' % (
                name, s['localisation_ok'], drift, dz), flush=True)
            robot.hover()
            break
        _velocity_leg(robot, name, seconds, **vel)
    say('  end ', fmt(robot.state()), flush=True)


def waypoint(robot: OwlRobot) -> None:
    """Waypoint control, the TJK-UAV style 'fly to a point': goto WAYPOINT_FWD_M straight ahead (body frame) at
    the take-off altitude, verify the arrival error, then goto back to the start point. Aborts on localisation
    loss; the caller lands in its finally."""
    s0 = robot.state()
    wx, wy = topics.body_to_world(WAYPOINT_FWD_M, 0.0, s0['heading'])
    start = tuple(s0['position'])
    ahead = (start[0] + wx, start[1] + wy, start[2])
    say('waypoints: goto %.1f m ahead (world %.2f, %.2f, %.2f), then back to start (world %.2f, %.2f, %.2f)' % (
        WAYPOINT_FWD_M, *ahead, *start), flush=True)
    for label, target in (('ahead', ahead), ('back', start)):
        s = robot.state()
        if not s['localisation_ok']:
            say('  ABORT before %s: localisation lost -> hold' % label, flush=True)
            robot.hover()
            break
        t0 = time.monotonic()
        r = robot.goto(target[0], target[1], target[2], timeout_s=30)
        dt = time.monotonic() - t0
        s_arr = robot.state()
        time.sleep(1.5)                                    # the reference keeps sliding to the goal after 'arrived'
        s1 = robot.state()
        miss = math.dist(s1['position'], target)
        fwd, lat, dz = _body_delta(s, s1)
        say('  goto %-5s %s in %.1f s: miss on arrival %.2f m, settled %.2f m (body d fwd %+.2f left %+.2f up %+.2f) yaw %.1f -> %.1f deg' % (
            label, 'ok' if r.get('ok') else r, dt, math.dist(s_arr['position'], target), miss, fwd, lat, dz,
            math.degrees(s['yaw']), math.degrees(s1['yaw'])), flush=True)
        if miss > 0.35:
            say('  FAILED: waypoint %s missed by %.2f m' % (label, miss), flush=True)
        time.sleep(0.5)
    say('  end ', fmt(robot.state()), flush=True)


def land(robot: OwlRobot) -> None:
    s = robot.state()
    if not s['armed']:
        say('on the ground, armed=False - nothing to land')
        return
    say('land_smooth ...', flush=True)
    try:
        r = robot.land_smooth(descend_to_m=0.4, timeout_s=60)
    except ControlError as exc:
        say('  land_smooth failed (%s) -> land()' % exc)
        r = robot.land(timeout_s=60)
    say('  landed %s' % json.dumps(r))
    say('  after ', fmt(robot.state()), flush=True)


def fly(robot: OwlRobot, step: str, cfg: Dict[str, Any]) -> None:
    lock = threading.Lock()
    height = float(cfg.get('hover_height_m', robot.ctrl.hover_height_m))
    teleop_cfg = dict(cfg.get('teleop') or {})
    monitor = Monitor(robot)
    monitor.start()
    try:
        if step in FLYING_STEPS:
            takeoff(robot, height)
        if step in ('takeoff', 'all'):
            hold_check(robot, 3.0)
        if step in ('nudge', 'all'):
            nudge(robot, lock, teleop_cfg)
        if step in ('rotate', 'all'):
            rotate(robot)
        if step == 'maneuver':
            maneuver(robot)
        if step == 'waypoint':
            waypoint(robot)
    finally:
        monitor.stop()
        land(robot)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', nargs='?', default='check', choices=STEPS)
    ap.add_argument('--sim', action='store_true', help='run against the kinematic fake drone on this laptop (no ROS)')
    ap.add_argument('--dry-run', action='store_true', help='flying steps: gate + countdown only, no motion command is sent')
    args = ap.parse_args()
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)   # ssh -t dropped: keep going, the finally still lands
    except (AttributeError, ValueError, OSError):
        pass                                              # Windows / not the main thread
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')   # ssh sessions on the drone have no LANG

    cfg = load_cfg()
    robot_kw: Dict[str, Any] = {}
    for key in ('hover_height_m', 'min_takeoff_battery', 'min_flight_battery'):
        if key in cfg:
            robot_kw[key] = float(cfg[key])
    drone = None
    if args.sim:
        from robot_sdk.sim import fake_ros
        from robot_sdk.sim.fake_drone import FakeDrone
        spy = fake_ros.Spy()
        fake_ros.install(spy)
        robot = OwlRobot(ros_node_name=f'flight_test_{os.getpid()}', **robot_kw).start(wait_odom_s=0)
        drone = FakeDrone(spy).start()
        drone.tick(0.05)
        say('== SIM: kinematic fake drone, no ROS ==')
    else:
        # On the real aircraft the native backend streams setpoints from the *service* process; a second
        # OwlRobot here would be a second stream (and takeoff() rightly refuses on the foreign stream). So the
        # script drives the drone through the HTTP service, which is the single owner of the control chain.
        from robot_sdk.client import RobotClient
        srv_cfg = cfg.get('server', {})
        token = srv_cfg.get('token', '')
        if token.startswith('env:'):
            token = os.environ.get(token[4:], '')
        robot = _HttpRobot(RobotClient('127.0.0.1', int(srv_cfg.get('port', 8801)), token=token, timeout_s=8.0))
        robot.health()
        say('== REAL: driving the drone through the on-board HTTP service (single setpoint owner) ==')

    try:
        flying = args.step in FLYING_STEPS
        say('== step: %s ==' % args.step)
        if args.step not in ('hover', 'land_smooth'):          # landing / holding are never gated
            settle(robot)
            if not gate(robot, flying=flying):
                say('GATE FAILED - nothing is published')
                return 1
        if flying and not args.sim:
            say('GO in 3 s - step back (Ctrl-C to abort) ...', flush=True)
            time.sleep(3.0)
        if args.step == 'check':
            t0 = time.time()
            while True:                                         # first frame needs ~100 ms after subscribing
                try:
                    rgb, _, meta = robot.camera()
                    break
                except CameraError:
                    if time.time() - t0 > 3.0:
                        raise
                    time.sleep(0.1)
            t_cam = time.time()
            say('  camera %s %s from %s in %.0f ms, mean px %.1f' % (
                rgb.shape, rgb.dtype, meta['topic'], 1000 * (time.time() - t_cam), float(rgb.mean())))
            say('PASS')
            return 0
        if args.step == 'hover':
            say('hover (STOP_TASK): %s' % json.dumps(robot.hover()))
            say('  after ', fmt(robot.state()))
            return 0
        if args.step == 'land_smooth':
            land(robot)
            return 0
        if args.dry_run:
            say('DRY RUN: gate passed, no motion command sent')
            return 0
        fly(robot, args.step, cfg)
        say('PASS')
        return 0
    except KeyboardInterrupt:
        say('INTERRUPTED')
        return 130
    except (ControlError, SafetyError) as exc:
        say('FAILED: %s' % exc)
        return 1
    finally:
        if drone is not None:
            drone.stop()
        robot.close()


if __name__ == '__main__':
    sys.exit(main())
