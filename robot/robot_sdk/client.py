"""Client for a robot running ``robot_sdk.server``. Pure stdlib + numpy + cv2, works from any machine
that can reach the drone's Wi-Fi.

    from robot_sdk.client import RobotClient
    owl = RobotClient('192.168.2.20', 8801, token=os.environ.get('OWL_TOKEN', ''))
    owl.health(); owl.state()
    rgb, depth, meta = owl.camera()                  # RGB uint8, depth float32 or None
    owl.takeoff(1.2); owl.goto(3, 2); owl.land()     # blocking; raise RobotClientError on failure

Every motion returns the job dict (``status='done'``). ``command(op, wait=0)`` is the async form.
``goal()`` submits or replaces a goal on the selected backend without waiting.
``stop_goal()`` holds the drone and ``land()`` lands it.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np


class RobotClientError(RuntimeError):
    def __init__(self, message: str, status: int = 0, job: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.status, self.job = status, job


class RobotClient:
    def __init__(self, host: str, port: int = 8801, *, token: str = '', timeout_s: float = 5.0):
        self.host, self.port, self.token, self.timeout_s = host, int(port), token, float(timeout_s)
        self.agent_run: str | None = None
        self.agent_interrupted: Callable[[], bool] | None = None
        self.base = f'http://{host}:{port}'
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy

    # ------------------------------------------------------------------ transport
    def _request(
        self,
        method: str,
        path: str,
        body: Optional[dict] = None,
        *,
        timeout_s: Optional[float] = None,
        accept: str = 'application/json',
    ) -> Tuple[bytes, Dict[str, str]]:
        if method == 'POST' and path != '/operator' and self.agent_interrupted and self.agent_interrupted():
            raise RobotClientError('Agent run interrupted before dispatch')
        data = json.dumps(body).encode() if body is not None else None
        headers = {'Accept': accept}
        if self.token:
            headers['Authorization'] = f'Bearer {self.token}'
        if self.agent_run:
            headers['X-Agent-Run'] = self.agent_run
        if data is not None:
            headers['Content-Type'] = 'application/json'
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout_s or self.timeout_s) as r:
                return r.read(), {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', 'replace')
            try:
                j = json.loads(detail)
            except Exception:  # noqa: BLE001
                j = {'error': detail}
            job = j if isinstance(j, dict) and j.get('op') else None
            err = j.get('error', detail) if isinstance(j, dict) else detail
            if isinstance(err, dict):
                err = err.get('message', str(err))
            raise RobotClientError(err, exc.code, job) from exc
        except urllib.error.URLError as exc:
            raise RobotClientError(f'cannot reach robot at {self.base}: {exc.reason}') from exc

    def _json(self, method: str, path: str, body: Optional[dict] = None, **kw) -> Dict[str, Any]:
        raw, _ = self._request(method, path, body, **kw)
        return json.loads(raw.decode('utf-8')) if raw else {}

    # ------------------------------------------------------------------ reads
    def health(self) -> Dict[str, Any]:
        return self._json('GET', '/health', timeout_s=min(self.timeout_s, 2.0))

    def state(self) -> Dict[str, Any]:
        return self._json('GET', '/state')['state']

    def local_map(self, *, include_free: bool = False) -> Dict[str, Any]:
        return self._json(
            'GET',
            '/map3d?free=1' if include_free else '/map3d',
            timeout_s=max(2.5, self.timeout_s) if include_free else self.timeout_s,
        )

    def survey_scan(self) -> Dict[str, Any]:
        """Read a registered scan with its capture pose and localization session."""
        return self._json('GET', '/survey/scan')

    def camera_jpeg(self, *, include_range: bool = False) -> Tuple[bytes, Dict[str, Any]]:
        raw, headers = self._request(
            'GET', '/camera?range=1' if include_range else '/camera?depth=0', accept='image/jpeg'
        )
        return raw, json.loads(headers.get('x-image-meta') or '{}')

    def camera(self, with_depth: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        import cv2

        raw, headers = self._request(
            'GET',
            f'/camera?depth={1 if with_depth else 0}',
            accept='image/jpeg',
            timeout_s=max(self.timeout_s, 10.0),
        )
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RobotClientError('camera frame undecodable')
        meta = json.loads(headers.get('x-image-meta') or '{}')
        depth = None
        if 'depth_b64_npy' in meta:
            depth = np.load(io.BytesIO(base64.b64decode(meta.pop('depth_b64_npy'))), allow_pickle=False)
        return np.ascontiguousarray(bgr[:, :, ::-1]), depth, meta

    # ------------------------------------------------------------------ commands
    def operator(self, action: str, *, sequence=None) -> Dict[str, Any]:
        body = {'action': action}
        if sequence is not None:
            body['sequence'] = sequence
        return self._json('POST', '/operator', body)

    def command(
        self, op: str, *, wait: float = 0.0, timeout_s: Optional[float] = None, **params
    ) -> Dict[str, Any]:
        path = f'/command?wait={float(wait)}' if wait else '/command'
        return self._json(
            'POST',
            path,
            {'op': op, 'params': params},
            timeout_s=(wait + self.timeout_s) if wait else timeout_s,
        )

    def wait_job(self, job_id: str, timeout_s: float) -> Dict[str, Any]:
        return self._json(
            'GET', f'/jobs/{job_id}?wait={float(timeout_s)}', timeout_s=timeout_s + self.timeout_s
        )

    def goal(
        self,
        x: float,
        y: float,
        z: Optional[float] = None,
        yaw: Optional[float] = None,
        *,
        frame: str = 'world',
        observation_stamp_s: Optional[float] = None,
        odom_epoch: Optional[int] = None,
        turn_only: bool = False,
        expected_goal_id: Optional[str] = None,
        map_context: Optional[dict] = None,
        trajectory_bounds: Optional[dict] = None,
        arrival_mode: str = 'precise',
        queue_successor: bool = False,
    ) -> Dict[str, Any]:
        body = {'x': x, 'y': y, 'z': z, 'yaw': yaw}
        if frame != 'world' or observation_stamp_s is not None or odom_epoch is not None:
            body.update(frame=frame, observation_stamp_s=observation_stamp_s, odom_epoch=odom_epoch)
        if turn_only:
            body['turn_only'] = True
        if expected_goal_id is not None:
            body['expected_goal_id'] = expected_goal_id
        if map_context is not None:
            body['map_context'] = map_context
        if trajectory_bounds is not None:
            body['trajectory_bounds'] = trajectory_bounds
        if arrival_mode != 'precise':
            body['arrival_mode'] = arrival_mode
        if queue_successor:
            body['queue_successor'] = True
        return self._json('POST', '/goal', body)

    def stop_goal(self, *, expected_goal_id: Optional[str] = None) -> Dict[str, Any]:
        """Hold where it is (ends the running task; mavros_controller keeps the last target)."""
        body = {} if expected_goal_id is None else {'expected_goal_id': expected_goal_id}
        return self._json('POST', '/goal/stop', body)

    def velocity(
        self,
        vx: float,
        vy: float,
        vz: float = 0.0,
        *,
        yaw_rate: float = 0.0,
        frame: str = 'body',
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Velocity control (native backend): fly at (vx, vy, vz) - body: forward/left, world: vendor world -
        until stop_goal()/hover() or ``timeout_s``. Non-blocking; refresh while streaming."""
        return self._json(
            'POST',
            '/velocity',
            {'vx': vx, 'vy': vy, 'vz': vz, 'yaw_rate': yaw_rate, 'frame': frame, 'timeout_s': timeout_s},
        )

    def velocity_status(self) -> Dict[str, Any]:
        return self._json('GET', '/velocity')['velocity']

    def teleop(self, keys) -> Dict[str, Any]:
        """Keyboard teleop: report the held keys ('w','a','s','d','q','e','r','f'); [] holds. Call at >= 5 Hz
        while any key is held - the server holds the drone after 0.5 s without an update."""
        return self._json('POST', '/teleop', {'keys': list(keys)}, timeout_s=2.0)['teleop']

    # blocking convenience (defaults sized for a ~10 m flight)
    def takeoff(self, height_m: Optional[float] = None, wait: float = 45.0) -> Dict[str, Any]:
        return self.command('takeoff', wait=wait, height_m=height_m, timeout_s=wait)

    def goto(
        self,
        x: float,
        y: float,
        z: Optional[float] = None,
        *,
        yaw: Optional[float] = None,
        wait: float = 120.0,
    ) -> Dict[str, Any]:
        return self.command('goto', wait=wait, x=x, y=y, z=z, yaw=yaw, timeout_s=wait)

    def move_by(
        self, dx: float, dy: float, dz: float = 0.0, *, frame: str = 'body', wait: float = 60.0
    ) -> Dict[str, Any]:
        return self.command('move_by', wait=wait, dx=dx, dy=dy, dz=dz, frame=frame, timeout_s=wait)

    def rotate(self, dyaw: float, wait: float = 20.0) -> Dict[str, Any]:
        return self.command('rotate', wait=wait, dyaw=dyaw, timeout_s=wait)

    def set_yaw(self, yaw: float, wait: float = 20.0) -> Dict[str, Any]:
        return self.command('set_yaw', wait=wait, yaw=yaw, timeout_s=wait)

    def set_gimbal(self, pitch: float) -> Dict[str, Any]:
        return self.command('set_gimbal', wait=5.0, pitch=pitch)

    def hover(self) -> Dict[str, Any]:
        return self.command('hover', wait=8.0)

    def land(self, wait: float = 90.0) -> Dict[str, Any]:
        return self.command('land', wait=wait, timeout_s=wait)

    def land_smooth(self, descend_to_m: float = 0.4, wait: float = 120.0) -> Dict[str, Any]:
        """Gentle landing: position-controlled descent to ``descend_to_m``, then AUTO.LAND."""
        return self.command('land_smooth', wait=wait, descend_to_m=descend_to_m, timeout_s=wait)

    def return_home(self, wait: float = 120.0) -> Dict[str, Any]:
        return self.command('return_home', wait=wait, timeout_s=wait)


class UnitreeClient(RobotClient):
    def projection_frame(self):
        return self._json('GET', '/projection-preview')

    def fusion_frame(self):
        return self._json('GET', '/fusion')

    def follow_waypoints(
        self,
        points,
        *,
        frame,
        task_id=None,
        wait=0.0,
        execution='preview',
        observe_yaw_rad=None,
        search_anchor=None,
        sweep_rate_rad_s=None,
        approach_epoch=None,
        approach_target=None,
        return_via=False,
    ):
        params = {'points': list(points), 'frame': frame}
        if return_via:
            params['return_via'] = True
        if approach_epoch is not None:
            params['approach_epoch'] = approach_epoch
        if approach_target is not None:
            params['approach_target'] = list(approach_target)
        if observe_yaw_rad is not None:
            params['observe_yaw_rad'] = observe_yaw_rad
        if search_anchor is not None:
            params['search_anchor'] = list(search_anchor)
        if sweep_rate_rad_s is not None:
            params['sweep_rate_rad_s'] = sweep_rate_rad_s
        if execution != 'preview':
            params['execution'] = execution
        if task_id is not None:
            params['task_id'] = task_id
        return self.command('follow_waypoints', wait=wait, **params)

    def finish_sweep(self, job_id, task_id):
        from urllib.parse import quote

        return self._json('POST', '/jobs/' + quote(job_id, safe='') + '/finish-sweep', {'task_id': task_id})

    def cancel_job(self, job_id):
        from urllib.parse import quote

        return self._json('POST', '/jobs/' + quote(job_id, safe='') + '/cancel', {})
