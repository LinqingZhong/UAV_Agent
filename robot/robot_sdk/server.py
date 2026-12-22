"""On-drone HTTP service over OwlRobot (or any robot with the same facade).

    python -m robot_sdk.server --config deploy/owl/robot.json
    (on the drone: cd ~/uav_agent/sdk && python3 -m robot_sdk.server --config deploy/owl/robot.json)

Endpoints (JSON unless noted):
    GET  /                        -> keyboard teleop page (web/teleop.html; no auth, token comes from #token=)
    GET  /health                 -> {ok, kind, captain, mode, armed, airborne, battery_*, camera}
    GET  /state                  -> full telemetry snapshot (+ goal, gimbal) and teleop status
    GET  /camera?depth=0|1       -> image/jpeg, meta in header X-Image-Meta (depth as base64 .npy)
    GET  /map3d                  -> current local occupied voxels and their localization frame
    POST /command {"op": "...", "params": {...}, "wait": true}
         ops: takeoff height_m | hover | land | goto x y z yaw | rotate dyaw | set_yaw yaw
              | move_by dx dy dz frame | set_gimbal pitch | return_home | land_smooth descend_to_m
         wait=false (default) returns a job (202); wait=true blocks until done (HTTP 409 on error, 408 if still running)
    GET  /jobs/<id>?wait=s       -> job status/result
    POST /teleop {"keys": ["w", "d", ...]}  -> keyboard teleop (see teleop.py); [] = hold. 0.5 s deadman.
    POST /goal {"x","y","z","yaw"}  -> set/replace a non-blocking goal on the selected backend
    POST /goal/stop                -> hold where it is (STOP_TASK); use command land to land

Only one blocking motion runs at a time (hover/land always allowed: they interrupt).
Auth: ``Authorization: Bearer <token>``; the server refuses to start without a token unless the config
sets ``server.allow_insecure`` (bench only - anyone who can reach the port can fly the drone).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import threading
import time
import uuid
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .operator_control import API_VERSION as OPERATOR_API_VERSION
from .operator_control import OperatorControl
from .owl import CameraError, ControlError, OwlRobot, SafetyError
from .teleop import Teleop

WEB_DIR = Path(__file__).resolve().parent / 'web'

OPS: Dict[str, Callable[[OwlRobot, Dict[str, Any]], Any]] = {
    'takeoff': lambda r, p: r.takeoff(
        height_m=_opt(p, 'height_m', float), timeout_s=float(p.get('timeout_s', 40.0))
    ),
    'hover': lambda r, p: r.hover(),
    'land': lambda r, p: r.land(timeout_s=float(p.get('timeout_s', 60.0))),
    'goto': lambda r, p: r.goto(
        float(p['x']),
        float(p['y']),
        _opt(p, 'z', float),
        yaw=_opt(p, 'yaw', float),
        timeout_s=float(p.get('timeout_s', 120.0)),
    ),
    'rotate': lambda r, p: r.rotate(float(p['dyaw']), timeout_s=float(p.get('timeout_s', 20.0))),
    'set_yaw': lambda r, p: r.set_yaw(float(p['yaw']), timeout_s=float(p.get('timeout_s', 20.0))),
    'move_by': lambda r, p: r.move_by(
        float(p['dx']),
        float(p['dy']),
        float(p.get('dz', 0.0)),
        frame=p.get('frame', 'body'),
        timeout_s=float(p.get('timeout_s', 60.0)),
    ),
    'set_gimbal': lambda r, p: r.set_gimbal(float(p['pitch'])),
    'return_home': lambda r, p: _return_home(r, float(p.get('timeout_s', 120.0))),
    'land_smooth': lambda r, p: r.land_smooth(
        descend_to_m=float(p.get('descend_to_m', 0.4)), timeout_s=float(p.get('timeout_s', 60.0))
    ),
    'velocity': lambda r, p: r.set_velocity(
        float(p['vx']),
        float(p['vy']),
        float(p.get('vz', 0.0)),
        yaw_rate=float(p.get('yaw_rate', 0.0)),
        frame=p.get('frame', 'body'),
        timeout_s=_opt(p, 'timeout_s', float),
    ),
}


def _opt(p: Dict[str, Any], key: str, cast: Callable) -> Optional[Any]:
    return cast(p[key]) if p.get(key) is not None else None


def _return_home(r: OwlRobot, timeout_s: float) -> Dict[str, Any]:
    """Fly back to the odom origin (VIO init = take-off point) at the configured hover height."""
    return r.goto(0.0, 0.0, r.ctrl.hover_height_m, timeout_s=timeout_s)


class Job:
    __slots__ = ('id', 'op', 'params', 'status', 'result', 'error', 't0', 't1')

    def __init__(self, op: str, params: Dict[str, Any]):
        self.id, self.op, self.params = uuid.uuid4().hex[:12], op, dict(params)
        self.status, self.result, self.error, self.t0, self.t1 = 'running', None, None, time.time(), None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'op': self.op,
            'params': self.params,
            'status': self.status,
            'result': self.result,
            'error': self.error,
            't0': self.t0,
            't1': self.t1,
            'elapsed_s': (self.t1 or time.time()) - self.t0,
        }


class Service:
    def __init__(self, robot: OwlRobot, token: str = '', teleop_cfg: Optional[Dict[str, Any]] = None):
        self.robot, self.token = robot, token
        self.jobs: Dict[str, Job] = {}
        self.motion_lock = threading.Lock()  # one blocking motion at a time
        self.teleop = Teleop(robot, self.motion_lock, **(teleop_cfg or {}))
        self.operator = OperatorControl(self)
        self.t_start = time.time()

    @contextmanager
    def admit_motion(self, owner):
        with self.operator.lock:
            self.operator.authorize(owner)
            yield

    def submit(self, op: str, params: Dict[str, Any], owner=None) -> Job:
        with self.admit_motion(owner):
            if op not in OPS:
                raise ControlError(f'unknown op {op!r}; allowed {sorted(OPS)}')
            if owner and op in ('land', 'land_smooth'):
                state = self.robot.state()
                mode = state.get('mode')
                fcu_landing = op == 'land' and mode == 'AUTO.LAND'
                if state.get('armed') is True and mode != 'OFFBOARD' and not fcu_landing:
                    raise SafetyError('aircraft has left OFFBOARD; Agent landing is not authorized')
            if op in ('hover', 'land', 'land_smooth'):
                self.teleop.stop(f'operator {op}')
            job = Job(op, params)
            locked = op not in ('hover', 'land')
            if locked and not self.motion_lock.acquire(blocking=False):
                raise ControlError(f'{op}: another motion is running (hover/land to interrupt)')
            self.jobs[job.id] = job
            if owner and op in ('land', 'land_smooth'):
                self.operator.landing_job = job
            try:
                threading.Thread(
                    target=self._run, args=(job, owner, locked), daemon=True, name=f'job-{job.op}'
                ).start()
            except RuntimeError:
                if locked:
                    self.motion_lock.release()
                self.jobs.pop(job.id, None)
                if self.operator.landing_job is job:
                    self.operator.landing_job = None
                raise
            return job

    def _run(self, job: Job, owner, locked: bool) -> None:
        try:
            if owner:
                with self.operator.lock:
                    self.operator.authorize(owner)
            if owner and job.op == 'takeoff':
                job.result = self.robot.takeoff(
                    height_m=_opt(job.params, 'height_m', float),
                    timeout_s=float(job.params.get('timeout_s', 40.0)),
                    cancelled=self.operator.takeoff_cancel,
                )
            else:
                job.result = OPS[job.op](self.robot, job.params)
            job.status = 'done'
        except Exception as exc:
            job.status = 'error'
            job.error = {'message': str(exc), 'type': type(exc).__name__}
        finally:
            job.t1 = time.time()
            if locked:
                self.motion_lock.release()

    def wait(self, job: Job, timeout_s: float) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while job.status == 'running' and time.monotonic() < deadline:
            time.sleep(0.05)
        return job.to_dict()


def _npy_b64(arr) -> str:
    import numpy as np

    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _json_default(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return str(o)


class Handler(BaseHTTPRequestHandler):
    server_version = 'robot-sdk/0.3'
    svc: Service = None  # type: ignore[assignment]

    def log_message(self, fmt, *args):  # keep stdout clean for systemd
        return

    def _auth(self) -> bool:
        return not self.svc.token or self.headers.get('Authorization') == f'Bearer {self.svc.token}'

    def _json(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False, default=_json_default).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _fail(self, exc: Exception, status: int = 400) -> None:
        self._json({'ok': False, 'error': str(exc), 'type': type(exc).__name__}, status)

    def _page(self) -> None:
        data = (WEB_DIR / 'teleop.html').read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def _dispatch(self, method: str) -> None:
        from urllib.parse import parse_qs, urlparse

        parsed = urlparse(self.path)
        path, query = parsed.path.rstrip('/') or '/', parse_qs(parsed.query)
        if method == 'GET' and path == '/':
            return self._page()  # static page; API calls below carry the token
        if not self._auth():
            self._json({'ok': False, 'error': 'unauthorized'}, HTTPStatus.UNAUTHORIZED)
            return
        body: Dict[str, Any] = {}
        owner = self.headers.get('X-Agent-Run')
        if method == 'POST':
            n = int(self.headers.get('Content-Length') or 0)
            if n > 256 * 1024:
                self._fail(ControlError('body too large'), HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            try:
                body = json.loads(self.rfile.read(n) or b'{}')
            except Exception:
                self._fail(ControlError('invalid json'))
                return
        try:
            if method == 'GET' and path == '/health':
                health = self.svc.robot.health()
                return self._json(
                    {
                        **health,
                        'operator_api': OPERATOR_API_VERSION,
                        'agent_link_api': 1,
                        'trajectory_bounds_api': 1,
                        'trajectory_height_bounds_api': 1,
                    }
                )
            if method == 'POST' and path == '/operator':
                return self._json(
                    self.svc.operator.request(owner, body.get('action'), sequence=body.get('sequence'))
                )
            if method == 'GET' and path == '/state':
                return self._json(
                    {
                        'ok': True,
                        'state': self.svc.robot.state(),
                        'teleop': self.svc.teleop.status(),
                        'velocity': self.svc.robot.velocity_status(),
                    }
                )
            if method == 'GET' and path == '/map3d':
                if query.get('free', ['0'])[0] == '1':
                    return self._json(self.svc.robot.local_map(include_free=True))
                return self._json(self.svc.robot.local_map())
            if method == 'GET' and path == '/survey/scan':
                return self._json(self.svc.robot.survey_scan())
            if method == 'POST' and path == '/teleop':
                keys = body.get('keys')
                if not isinstance(keys, list):
                    raise ControlError('body must be {"keys": [...]}')
                with self.svc.admit_motion(owner):
                    status = self.svc.teleop.update(keys)
                return self._json({'ok': True, 'teleop': status})
            if method == 'GET' and path == '/camera':
                depth = query.get('depth', ['0'])[0] in ('1', 'true')
                aligned = query.get('range', ['0'])[0] == '1'
                camera_options = {'include_range': True} if aligned else {}
                if query.get('sync_pose', ['0'])[0] == '1':
                    camera_options['sync_pose'] = True
                rgb, dep, meta = self.svc.robot.camera(with_depth=depth, **camera_options)
                # Keep the operator's raw preview available to diagnose a failed camera.
                gimbal = meta.get('gimbal') or {}
                if owner and gimbal.get('fault'):
                    if not gimbal.get('feedback_fresh'):
                        raise CameraError('云台反馈失效，无法确认相机朝向')
                    degrees = math.degrees(gimbal['measured_pitch'])
                    raise CameraError(f'云台角度异常，实测 {degrees:.1f}°，请检查云台回位')
                import cv2

                ok, buf = cv2.imencode('.jpg', rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise CameraError('jpeg encode failed')
                if dep is not None:
                    meta['depth_b64_npy'] = _npy_b64(dep)
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(buf)))
                self.send_header('X-Image-Meta', json.dumps(meta, default=_json_default))
                self.end_headers()
                self.wfile.write(buf.tobytes())
                return
            if method == 'GET' and path.startswith('/jobs/'):
                jid = path.rsplit('/', 1)[-1]
                if jid not in self.svc.jobs:
                    raise ControlError('no such job')
                wait = float(query.get('wait', ['0'])[0] or 0)
                j = self.svc.wait(self.svc.jobs[jid], wait) if wait else self.svc.jobs[jid].to_dict()
                return self._json(j)
            if method == 'POST' and path == '/command':
                op, params = body.get('op'), dict(body.get('params') or {})
                job = self.svc.submit(op, params, owner)
                wait = float(query.get('wait', [body.get('wait', 0)])[0] or 0)
                if wait:
                    j = self.svc.wait(job, float(wait))
                    if j['status'] == 'error':
                        return self._json(j, HTTPStatus.CONFLICT)
                    if j['status'] == 'running':
                        return self._json(j, HTTPStatus.REQUEST_TIMEOUT)
                    return self._json(j)
                return self._json(job.to_dict(), HTTPStatus.ACCEPTED)
            if method == 'POST' and path == '/goal':
                observation = {
                    k: body[k] for k in ('frame', 'observation_stamp_s', 'odom_epoch') if k in body
                }
                if 'trajectory_bounds' in body:
                    if not isinstance(body['trajectory_bounds'], dict):
                        raise ControlError('trajectory_bounds must be an object')
                    observation['trajectory_bounds'] = body['trajectory_bounds']
                if 'map_context' in body:
                    if not isinstance(body['map_context'], dict):
                        raise ControlError('map_context must identify a localization session')
                    observation['map_context'] = body['map_context']
                if 'expected_goal_id' in body:
                    if not isinstance(body['expected_goal_id'], str) or not body['expected_goal_id']:
                        raise ControlError('expected_goal_id must be a goal identifier')
                    observation['expected_goal_id'] = body['expected_goal_id']
                if 'turn_only' in body:
                    if type(body['turn_only']) is not bool:
                        raise ControlError('turn_only must be a boolean')
                    observation['turn_only'] = body['turn_only']
                if 'arrival_mode' in body:
                    if body['arrival_mode'] not in ('precise', 'transit'):
                        raise ControlError('arrival_mode must be precise or transit')
                    observation['arrival_mode'] = body['arrival_mode']
                if 'queue_successor' in body:
                    if type(body['queue_successor']) is not bool:
                        raise ControlError('queue_successor must be a boolean')
                    observation['queue_successor'] = body['queue_successor']
                with self.svc.admit_motion(owner):
                    if getattr(self.svc.robot, 'backend', None) == 'ego_planner' and self.svc.teleop.active:
                        if 'map_context' in observation:
                            raise SafetyError('release keyboard controls before submitting a map goal')
                        self.svc.teleop.stop('planner goal')
                    goal = self.svc.robot.set_goal(
                        float(body['x']),
                        float(body['y']),
                        _opt(body, 'z', float),
                        _opt(body, 'yaw', float),
                        **observation,
                    )
                return self._json({'ok': True, 'goal': goal}, HTTPStatus.ACCEPTED)
            if method == 'POST' and path == '/goal/stop':
                with self.svc.admit_motion(owner):
                    if 'expected_goal_id' in body:
                        if not isinstance(body['expected_goal_id'], str) or not body['expected_goal_id']:
                            raise ControlError('expected_goal_id must be a goal identifier')
                        result = self.svc.robot.stop_navigation(body['expected_goal_id'])
                    else:
                        result = self.svc.robot.hover()
                return self._json(result)
            if method == 'POST' and path == '/velocity':
                # non-blocking: {"vx","vy","vz","yaw_rate","frame","timeout_s"}; stop with POST /goal/stop
                with self.svc.admit_motion(owner):
                    if self.svc.teleop.active:
                        self.svc.teleop.stop('velocity mode')
                    r = self.svc.robot.set_velocity(
                        float(body['vx']),
                        float(body['vy']),
                        float(body.get('vz', 0.0)),
                        yaw_rate=float(body.get('yaw_rate', 0.0)),
                        frame=body.get('frame', 'body'),
                        timeout_s=_opt(body, 'timeout_s', float),
                    )
                return self._json(dict(r, velocity=self.svc.robot.velocity_status()), HTTPStatus.ACCEPTED)
            if method == 'GET' and path == '/velocity':
                return self._json({'velocity': self.svc.robot.velocity_status()})
            raise ControlError(f'no route {method} {path}')
        except (ControlError, SafetyError, CameraError, KeyError, ValueError) as exc:
            self._fail(
                exc, HTTPStatus.NOT_FOUND if 'no route' in str(exc) or 'no such job' in str(exc) else 400
            )
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, 500)

    do_GET = lambda self: self._dispatch('GET')  # noqa: E731
    do_POST = lambda self: self._dispatch('POST')  # noqa: E731


def serve(
    robot: OwlRobot, *, host: str, port: int, token: str = '', teleop_cfg: Optional[Dict[str, Any]] = None
) -> ThreadingHTTPServer:
    Handler.svc = Service(robot, token, teleop_cfg)
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.request_queue_size = 32
    print(
        json.dumps({'listening': [host, port], 'health': robot.health()}, default=_json_default), flush=True
    )
    return srv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--port', type=int)
    ap.add_argument('--insecure', action='store_true', help='allow an empty token (bench only)')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    srv_cfg = cfg.get('server', {})
    token = srv_cfg.get('token', '')
    if token.startswith('env:'):
        token = os.environ.get(token[4:], '')
    if not token and not (args.insecure or srv_cfg.get('allow_insecure')):
        raise SystemExit(
            'refusing to start: server.token is empty (flight control over HTTP). Set OWL_TOKEN or pass --insecure on the bench.'
        )
    port = args.port or srv_cfg.get('port', 8801)
    host = srv_cfg.get('host', '0.0.0.0')
    robot = OwlRobot(
        drone_id=int(cfg.get('drone_id', 0)),
        camera=cfg.get('camera', 'gimbal'),
        hover_height_m=float(cfg.get('hover_height_m', 1.0)),
        min_takeoff_battery=float(cfg.get('min_takeoff_battery', 0.3)),
        min_flight_battery=float(cfg.get('min_flight_battery', 0.2)),
        ros_node_name=cfg.get('ros_node_name'),
        max_position_m=cfg.get('max_position_m'),
        backend=cfg.get('backend', 'native'),
        stop_vendors=bool(cfg.get('stop_vendors', False)),
        ego=cfg.get('ego'),
        mapping=cfg.get('mapping'),
        aligned_range=bool(cfg.get('aligned_range', False)),
        stereo_projection=cfg.get('stereo_projection'),
        max_vel_mps=float(cfg.get('max_vel_mps', 1.0)),
        min_height_m=float(cfg.get('min_height_m', 0.3)),
        flight_height_reference=cfg.get('flight_height_reference', 'odometry'),
        horizontal_velocity_compensation=cfg.get('horizontal_velocity_compensation', False),
        takeoff_horizontal_stability_action=cfg.get('takeoff_horizontal_stability_action', 'abort'),
        takeoff_speed_mps=float(cfg.get('takeoff_speed_mps', 0.3)),
        takeoff_lead_m=float(cfg.get('takeoff_lead_m', 0.2)),
        yaw_rate_dps=float(cfg.get('yaw_rate_dps', 45.0)),
    ).start()
    srv = serve(robot, host=host, port=port, token=token, teleop_cfg=cfg.get('teleop') or {})
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        robot.close()


if __name__ == '__main__':
    main()
