"""Workstation-only Go2 telemetry, independent of the UI and robot-side SDK."""

import asyncio
import json
import logging
import re
import socket
import subprocess
import threading
import time
from contextlib import contextmanager

from robot_sdk.client import UnitreeClient


class PendingReads:
    """Share concurrent GETs only. Never reuse a completed response or cross a dispatch."""

    def __init__(self):
        self.pending = {}
        self.shared = 0

    async def read(self, key, get):
        now = time.monotonic()
        started, task = self.pending.get(key, (0.0, None))
        if task is None or task.done() or now - started > 0.05:
            task = asyncio.create_task(asyncio.to_thread(get))
            self.pending[key] = now, task

            def finished(done):
                if self.pending.get(key, (None, None))[1] is done:
                    del self.pending[key]
                if not done.cancelled():
                    done.exception()  # A waiting monitor may have been cancelled.

            task.add_done_callback(finished)
        else:
            self.shared += 1
        return await asyncio.shield(task)


class TimedClient(UnitreeClient):
    """Record transport time separately from retries, camera decoding and policy decisions."""

    def __init__(self, *args, metrics, **kwargs):
        super().__init__(*args, **kwargs)
        self.metrics = metrics
        self.lock = threading.Lock()

    def _request(self, method, path, body=None, **kwargs):
        start = time.monotonic()
        size, status = 0, 'ok'
        try:
            raw, headers = super()._request(method, path, body, **kwargs)
            size = len(raw)
            return raw, headers
        except Exception as exc:
            cause = getattr(exc.__cause__, 'reason', exc)
            status = 'timeout' if isinstance(cause, TimeoutError) else type(exc).__name__
            raise
        finally:
            endpoint = re.sub(r'^/jobs/[^/]+', '/jobs/:id', path.partition('?')[0])
            row = dict(
                ts=time.time(),
                method=method,
                endpoint=endpoint,
                status=status,
                elapsed_ms=round((time.monotonic() - start) * 1000, 2),
                bytes=size,
            )
            try:
                with self.lock, self.metrics.open('a', encoding='utf8') as out:
                    print(json.dumps(row), file=out)
            except OSError:
                logging.warning('Go2 request metrics could not be saved')


@contextmanager
def agent_channel(target):
    """Optional dedicated tunnel. Use the caller's SSH authentication and known hosts."""
    if not target:
        yield 8810
        return
    if not re.fullmatch(r'[\w.]+@[\w.-]+', target):
        raise ValueError('expected user@host for GO2_AGENT_SSH')
    with socket.socket() as local:
        local.bind(('127.0.0.1', 0))
        port = local.getsockname()[1]
    cmd = [
        'ssh',
        '-F',
        'none',
        '-N',
        '-o',
        'ExitOnForwardFailure=yes',
        '-o',
        'StrictHostKeyChecking=yes',
        '-o',
        'ConnectTimeout=6',
        '-o',
        'ServerAliveInterval=10',
        '-o',
        'ServerAliveCountMax=2',
        '-L',
        f'127.0.0.1:{port}:127.0.0.1:8810',
        target,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 10
        while True:
            if proc.poll() is not None or time.monotonic() >= deadline:
                raise ConnectionError('Go2 dedicated SSH channel unavailable')
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        yield port
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
