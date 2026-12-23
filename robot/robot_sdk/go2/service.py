"""Loopback Go2 service with persistent onboard tasks and SSH observer sessions."""

import hmac
import json
import math
import os
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .hardware import Unitree
from .motion import Controller


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *unused):
        pass

    def task_status(self):
        manager = getattr(self.server, 'autonomy', None)
        if manager:
            try:
                return manager.status()
            except ValueError:
                pass
        return None

    def mapping_status(self):
        manager = getattr(self.server, 'mapping', None)
        if manager:
            try:
                return manager.status()
            except ValueError:
                pass
        return None

    def mapping_read(self, path):
        manager = self.server.mapping
        if path == '/mapping':
            return dict(mappings=manager.list_tasks(), current=self.mapping_status())
        parts = path.strip('/').split('/')
        if len(parts) < 2 or not re.fullmatch('[a-f0-9]{32}', parts[1]):
            raise ValueError('invalid onboard mapping ID')
        if len(parts) == 2:
            return dict(mapping=manager.status(parts[1]))
        if parts[2:] == ['snapshot']:
            return manager.snapshot(parts[1])
        if parts[2:] == ['map']:
            data = manager.snapshot(parts[1])['map']
            if data is None:
                raise ValueError('onboard mapping data is insufficient')
            return data
        raise ValueError('unknown onboard mapping artifact')

    def task_read(self, path, query):
        manager = self.server.autonomy
        if path == '/autonomy':
            return dict(tasks=manager.list_tasks(), current=self.task_status())
        parts = path.strip('/').split('/')
        if len(parts) < 2 or not re.fullmatch('[a-f0-9]{32}', parts[1]):
            raise ValueError('invalid onboard task ID')
        status = manager.status(parts[1])
        if len(parts) == 2:
            return dict(task=status)
        directory = manager.directory / parts[1]
        if parts[2:] == ['events']:
            after = int(query.get('after', ['0'])[0])
            if after < 0:
                raise ValueError('invalid event cursor')
            events = []
            file = directory / 'events.jsonl'
            if file.exists():
                with file.open(encoding='utf-8') as stream:
                    for index, line in enumerate(stream):
                        if index >= after:
                            events.append(json.loads(line))
                            if len(events) >= 200:
                                break
            return dict(events=events, next=after + len(events))
        if parts[2:] == ['grid']:
            task = getattr(manager, 'active', None)
            if task and task['id'] == parts[1]:
                with self.server.control.lock:
                    grid = self.server.control.grid.snapshot()
                    state = self.server.control.state()
                return dict(
                    task=status,
                    grid=dict(cell_m=grid.cell_m, free=list(grid.free), occupied=list(grid.occupied)),
                    position=state.get('position'),
                    heading=state.get('heading'),
                    navigation=state.get('navigation'),
                )
            from ..survey_map import SavedMap

            name = status.get('map_file')
            if not name or Path(name).name != name:
                return dict(task=status, grid=None)
            saved = SavedMap.decode((directory / name).read_bytes())
            grid = saved.ground
            return dict(
                task=status,
                grid=dict(cell_m=grid.cell_m, free=list(grid.free), occupied=list(grid.occupied)),
                position=None,
                heading=None,
            )
        if parts[2:] == ['map']:
            name = status.get('map_file')
            if not name or Path(name).name != name:
                raise ValueError('onboard map is not saved yet')
            return json.loads((directory / name).read_text(encoding='utf-8'))
        if len(parts) == 4 and parts[2] == 'images':
            name = parts[3]
            if name not in status.get('images', {}).values() or Path(name).name != name:
                raise ValueError('unknown onboard image')
            file = directory / name
            self._image_meta = dict(t=file.stat().st_mtime, task_id=parts[1], name=name)
            return file.read_bytes()
        raise ValueError('unknown onboard artifact')

    def _job(self, key, wait):
        if not math.isfinite(wait) or not 0 <= wait <= 125:
            raise ValueError('invalid wait')
        end = time.monotonic() + wait
        while True:
            with self.server.control.lock:
                job = dict(self.server.control.jobs[key])
            if job['status'] != 'running' or time.monotonic() >= end:
                return job
            time.sleep(0.04)

    def dispatch(self, method):
        c = self.server.control
        url = urlsplit(self.path)
        path = url.path
        wait = float(parse_qs(url.query).get('wait', [0])[0])
        if method == 'GET':
            if path == '/health':
                task = self.task_status()
                mapping = self.mapping_status()
                return dict(
                    ok=True,
                    kind='dog',
                    backend='go2',
                    operator_api=1,
                    agent_link_api=1,
                    allow_motion=c.allow_motion and getattr(self, 'motion_permission', True),
                    worker_allow_motion=c.allow_motion,
                    autonomy_api=1 if hasattr(self.server, 'autonomy') else 0,
                    autonomy_active=bool(task and task.get('status') in ('running', 'cancelling')),
                    mapping_api=1 if hasattr(self.server, 'mapping') else 0,
                    mapping_active=bool(mapping and mapping.get('status') == 'capturing'),
                    controlled=c.owner is not None,
                    persistent=getattr(self.server, 'persistent', False),
                    worker_pid=os.getpid(),
                )
            if path == '/state':
                state = c.state()
                task = self.task_status()
                state['native_task'] = task
                state['native_mapping_api'] = 1 if hasattr(self.server, 'mapping') else 0
                state['native_mapping'] = self.mapping_status()
                if not getattr(self, 'motion_permission', True):
                    # Session permissions must not hide a latched control fault.
                    state.update(
                        allow_motion=False,
                        motion_ready=False,
                        motion_blocked=state.get('motion_blocked') or '只读连接',
                    )
                return dict(state=state)
            if path == '/autonomy' or path.startswith('/autonomy/'):
                return self.task_read(path, parse_qs(url.query))
            if path == '/mapping' or path.startswith('/mapping/'):
                return self.mapping_read(path)
            if path == '/navigation/grid':
                with c.lock:
                    if c.current or not c.grid:
                        raise ValueError('navigation grid export requires a stopped robot')
                    return dict(
                        cell_m=c.grid.cell_m,
                        stamp_s=c.grid.stamp,
                        free=list(c.grid.free),
                        evidence=list(c.grid._evidence.items()),
                        hit_sources=list(c.grid.hit_sources.items()),
                        occupied=list(c.grid.occupied),
                        context=c.grid.context,
                        height_filter=dict(c.grid.height_filter),
                    )
            if path == '/camera':
                return c.hw.camera()
            if path == '/velocity':
                return dict(velocity=c.state()['velocity'])
            if path == '/map3d':
                return c.hw.frame(occupancy=True)
            if path == '/survey/scan':
                return c.hw.frame()
            if path == '/navigation/preview':
                query = parse_qs(url.query)
                return c.preview(
                    float(query['x'][0]), float(query['y'][0]), fixed=query.get('fixed') == ['1']
                )
            if path.startswith('/jobs/'):
                return self._job(path[6:], wait)
            raise ValueError('unknown Go2 read')
        length = int(self.headers.get('Content-Length', 0))
        if not 0 < length <= 8192 or not math.isfinite(wait) or not 0 <= wait <= 125:
            raise ValueError('invalid command length or wait')
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError('expected command object')
        if path == '/session':
            if not getattr(self, 'is_master', False):
                raise ValueError('session registration requires the worker credential')
            token = data.get('token')
            if not isinstance(token, str) or not re.fullmatch('[A-Za-z0-9_-]{32,128}', token):
                raise ValueError('invalid session token')
            if type(data.get('allow_motion')) is not bool:
                raise ValueError('invalid session motion permission')
            with self.server.session_lock:
                self.server.sessions[token] = data['allow_motion']
            return dict(ok=True)
        if path == '/session/revoke':
            with self.server.session_lock:
                self.server.sessions.pop(self.session_token, None)
            return dict(ok=True)
        # Passive map capture never acquires motion ownership. It is available
        # through an authenticated read-only attachment as well.
        if path == '/mapping':
            with self.server.work_lock:
                if self.server.done.is_set():
                    raise ValueError('Go2 worker is shutting down')
                if getattr(self.server.autonomy, 'active', None):
                    raise ValueError('autonomous task is active')
                return dict(mapping=self.server.mapping.start(data))
        if re.fullmatch('/mapping/[a-f0-9]{32}/(finish|discard)', path):
            key, action = path.split('/')[2:]
            if action == 'finish':
                return dict(mapping=self.server.mapping.finish(key, data.get('name')))
            return dict(mapping=self.server.mapping.discard(key))
        if not getattr(self, 'motion_permission', True):
            raise ValueError('Go2 session is read only')
        if path == '/transport/beat':
            c.link_at = time.monotonic()
            return dict(ok=True)
        if path == '/lifecycle/shutdown':
            with self.server.work_lock:
                if (
                    not getattr(self, 'is_master', False)
                    or c.current
                    or c.owner
                    or getattr(self.server.autonomy, 'active', None)
                    or getattr(getattr(self.server, 'mapping', None), 'active', None)
                ):
                    raise ValueError('Go2 worker must be idle before shutdown')
                self.server.done.set()
                return dict(ok=True)
        if path == '/autonomy':
            with self.server.work_lock:
                if self.server.done.is_set():
                    raise ValueError('Go2 worker is shutting down')
                if getattr(self.server.mapping, 'active', None):
                    raise ValueError('manual mapping capture is active')
                return dict(task=self.server.autonomy.start(data))
        if re.fullmatch('/autonomy/[a-f0-9]{32}/cancel', path):
            return dict(task=self.server.autonomy.cancel(path.split('/')[2]))
        owner = self.headers.get('X-Agent-Run')
        if path == '/operator':
            if data['action'] == 'stop' and c._onboard_owner(owner):
                return dict(phase='stopping', task=self.server.autonomy.cancel(owner))
            if data['action'] in ('acquire', 'release') and c._onboard_owner(c.owner):
                raise ValueError('onboard task owns control; use its task cancellation')
            return c.operator(owner, data['action'], data.get('sequence'))
        if path == '/goal/stop':
            return dict(stopped=c.stop(owner, data.get('expected_goal_id')))
        if path == '/velocity':
            return c.submit(owner, 'velocity', data)
        if path == '/goal':
            previous = data.pop('previous_goal_id', None)
            more = data.pop('more_legs', False)
            job = c.submit(owner, 'goto', data, previous_goal_id=previous, more_legs=more)
            return dict(goal=dict(id=job['id'], state='executing'))
        if path == '/command':
            op, p = data['op'], data.get('params', {})
            if not isinstance(p, dict):
                raise ValueError('invalid params')
            if op in ('stop', 'hover'):
                c.stop(owner)
                return dict(op=op, status='done')
            job = c.submit(owner, op, p)
            return self._job(job['id'], wait) if wait else job
        raise ValueError('unknown Go2 command')

    def handle_request(self):
        code = 200
        self._image_meta = None
        try:
            authorization = self.headers.get('Authorization', '')
            self.session_token = authorization[7:] if authorization.startswith('Bearer ') else ''
            self.is_master = hmac.compare_digest(authorization, 'Bearer ' + self.server.token)
            sessions = getattr(self.server, 'sessions', {})
            self.motion_permission = self.is_master or sessions.get(self.session_token, False)
            if not self.is_master and self.session_token not in sessions:
                code, result = 401, dict(error='invalid Go2 token')
            else:
                result = self.dispatch(self.command)
                if isinstance(result, dict) and result.get('status') == 'error' and self.command == 'POST':
                    code = 409
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            code, result = 400, dict(error=str(exc))
        except Exception as exc:
            code, result = 503, dict(error=str(exc))
        is_image = isinstance(result, bytes)
        raw = result if is_image else json.dumps(result, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'image/jpeg' if is_image else 'application/json')
        if is_image:
            self.send_header(
                'X-Image-Meta', json.dumps(self._image_meta or dict(t=time.time(), camera='go2_front'))
            )
        self.send_header('Content-Length', str(len(raw)))
        if code >= 400:
            self.close_connection = True
            self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(raw)

    do_GET = do_POST = handle_request


class Go2HTTPServer(ThreadingHTTPServer):
    request_queue_size = 64


def run(config):
    # Bind before initializing DDS. A second session must never claim the same robot.
    with Go2HTTPServer(('127.0.0.1', 18802), Handler) as server:
        server.token = config['token']
        server.sessions = {}
        server.session_lock = threading.Lock()
        server.persistent = config.get('persistent', False)
        c = server.control = Controller(
            Unitree(config['interface'], registered_lidar_origin_m=config.get('registered_lidar_origin_m')),
            config['allow_motion'],
            config.get('motion_limits'),
            config.get('navigation'),
            battery_telemetry_override=config.get('battery_telemetry_override', False),
            battery_telemetry_override_ttl_s=config.get('battery_telemetry_override_ttl_s', 180),
            drive_model=config.get('drive_model', 'holonomic'),
            background_mapping=True,
            minimum_battery_fraction=config.get('minimum_battery_fraction', 0.25),
        )
        server.timeout = 0.15
        done = server.done = threading.Event()
        from .autonomy import AutonomyManager
        from .manual_mapping import ManualMappingManager

        directory = Path(config.get('data_directory', Path.home() / '.local/share/uav-agent-go2/data'))
        server.autonomy = AutonomyManager(c, directory / 'tasks')
        server.work_lock = threading.Lock()
        server.mapping = ManualMappingManager(
            c, directory / 'mapping', is_busy=lambda: server.autonomy.active is not None
        )

        def watch():
            try:
                while sys.stdin.buffer.read(1) == b'.':
                    c.link_at = time.monotonic()
            finally:
                done.set()

        if not server.persistent:
            threading.Thread(target=watch, daemon=True).start()
        else:
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, lambda *unused: done.set())
        print('GO2_READY', flush=True)
        try:
            while not done.is_set() and (server.persistent or time.monotonic() - c.link_at < 3):
                server.handle_request()
        finally:
            server.mapping.close()
            server.autonomy.close()
            c.close()
