"""Rate limits for the read-only Go2 watch server. Never cache Agent or control data."""

import threading
import time

from robot_sdk.fleet import Fleet
from robot_sdk.fleet_transport import UnitreeLink


class WatchLink(UnitreeLink):
    def __init__(self, spec):
        super().__init__(spec)
        self.busy_until = 0.0
        self.latest_epoch = (0.0, None)
        self.media = {}
        self.media_lock = threading.Lock()

    @property
    def congested(self):
        return time.monotonic() < self.busy_until

    def map_epoch(self):
        stamp, epoch = self.latest_epoch
        return epoch if time.monotonic() - stamp < 4 else None

    def _fetch(self, path, body, timeout):
        start = time.monotonic()
        try:
            result = super().request(path, body, timeout=timeout)
        except Exception:
            self.busy_until = time.monotonic() + 8
            raise
        elapsed = time.monotonic() - start
        if elapsed > (0.35 if path == '/state' else 0.7):
            self.busy_until = time.monotonic() + 8
        if path == '/map3d':
            self.latest_epoch = time.monotonic(), result.get('epoch')
        return result

    def request(self, path, body=None, *, timeout=1.4):
        if body is not None or path not in ('/camera?depth=0', '/projection-preview'):
            return self._fetch(path, body, timeout)
        # Multiple tabs can request the same frame. Limit only monitor traffic.
        with self.media_lock:
            stamp, result = self.media.get(path, (0.0, None))
            if result is not None and time.monotonic() - stamp < (1.15 if self.congested else 0.45):
                return result
            result = self._fetch(path, body, timeout)
            self.media[path] = time.monotonic(), result
            return result


class WatchFleet(Fleet):
    def _collect_map(self, device):
        link = device.link
        if isinstance(link, WatchLink) and link.congested and time.monotonic() - link.latest_epoch[0] < 2.5:
            return
        return super()._collect_map(device)
