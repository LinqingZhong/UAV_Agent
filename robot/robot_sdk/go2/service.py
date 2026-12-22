"""Transient, loopback-only Go2 worker for an authenticated SSH session."""

import hmac
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .hardware import Unitree
from .motion import Controller


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *unused):
        pass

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
                return dict(
                    ok=True,
                    kind='dog',
                    backend='go2',
                    operator_api=1,
                    agent_link_api=1,
                    allow_motion=c.allow_motion,
                )
            if path == '/state':
                return dict(state=c.state())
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
        owner = self.headers.get('X-Agent-Run')
        if path == '/operator':
            return c.operator(owner, data['action'], data.get('sequence'))
        if path == '/goal/stop':
            return dict(stopped=c.stop(owner, data.get('expected_goal_id')))
        if path == '/velocity':
            return c.submit(owner, 'velocity', data)
        if path == '/goal':
            job = c.submit(owner, 'goto', data)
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
        try:
            if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + self.server.token):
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
            self.send_header('X-Image-Meta', json.dumps(dict(t=time.time(), camera='go2_front')))
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_GET = do_POST = handle_request


def run(config):
    # Bind before initializing DDS. A second session must never claim the same robot.
    with ThreadingHTTPServer(('127.0.0.1', 18802), Handler) as server:
        server.token = config['token']
        c = server.control = Controller(
            Unitree(config['interface']),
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
        done = threading.Event()

        def watch():
            try:
                while sys.stdin.buffer.read(1) == b'.':
                    c.link_at = time.monotonic()
            finally:
                done.set()

        threading.Thread(target=watch, daemon=True).start()
        print('GO2_READY', flush=True)
        try:
            while not done.is_set() and time.monotonic() - c.link_at < 3:
                server.handle_request()
        finally:
            c.close()
