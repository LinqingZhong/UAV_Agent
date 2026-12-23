"""Keep Go2 ownership alive independently of planning and map processing."""

import asyncio
import http.client
import json
import threading
import time


class Go2HeartbeatClient:
    """One authenticated HTTP connection, reserved for control heartbeats."""

    def __init__(self, host, port, token, owner):
        self.connection = http.client.HTTPConnection(host, port, timeout=1.0)
        self.headers = {
            'Authorization': 'Bearer ' + token,
            'X-Agent-Run': owner,
            'Content-Type': 'application/json',
        }

    def send(self, sequence):
        try:
            body = json.dumps(dict(action='link_beat', sequence=sequence))
            self.connection.request('POST', '/operator', body, self.headers)
            response = self.connection.getresponse()
            raw = response.read(65537)
            if len(raw) > 65536:
                raise RuntimeError('Go2 heartbeat response exceeds limit')
            result = json.loads(raw)
            if response.status != 200:
                raise RuntimeError(str(result.get('error', 'Go2 heartbeat rejected')))
            return result
        except Exception:
            self.close()
            raise

    def close(self):
        self.connection.close()


class Go2Heartbeat:
    def __init__(self, send, interval_s=0.35):
        self.send = send
        self.interval = interval_s
        self.stop = threading.Event()
        self.thread = None
        self.count = 0
        self.max_rpc_s = 0.0
        self.max_interval_s = 0.0
        self.error = None

    def summary(self):
        return dict(
            count=self.count, max_rpc_s=self.max_rpc_s, max_interval_s=self.max_interval_s, error=self.error
        )

    async def run(self):
        loop = asyncio.get_running_loop()
        failed = loop.create_future()

        def deliver(exc):
            if not failed.done():
                failed.set_exception(exc)

        def work():
            sequence = 1
            previous = time.monotonic()
            try:
                while not self.stop.wait(self.interval):
                    sequence += 1
                    began = time.monotonic()
                    self.max_interval_s = max(self.max_interval_s, began - previous)
                    self.send(sequence)
                    self.max_rpc_s = max(self.max_rpc_s, time.monotonic() - began)
                    self.count += 1
                    previous = began
            except Exception as exc:
                if not self.stop.is_set():
                    self.error = str(exc)
                    loop.call_soon_threadsafe(deliver, exc)

        self.thread = threading.Thread(target=work, name='go2-heartbeat', daemon=True)
        self.thread.start()
        try:
            await failed
        finally:
            self.stop.set()
            await asyncio.to_thread(self.thread.join, 1.25)
