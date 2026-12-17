"""Rate limits for the read-only Go2 watch server. Never cache Agent or control data."""

import gzip
import hashlib
import io
import json
import threading
import time
from urllib.parse import urlsplit

from robot_sdk.fleet import Fleet, Handler
from robot_sdk.fleet_transport import UnitreeLink


def preview_jpeg(data):
    """Resize the watch copy only. Model and projection inputs stay full resolution."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        image.draft('RGB', (800, 450))
        image.thumbnail((800, 450), Image.Resampling.BILINEAR)
        out = io.BytesIO()
        image.save(out, format='JPEG', quality=72)
        return out.getvalue()


class WatchHandler(Handler):
    """Negotiate compression only on the Jetson watch server."""

    def send(self, content, mime='application/json; charset=utf-8', status=200):
        self.watch_headers = {}
        path = urlsplit(self.path).path
        if path in ('/api/maps', '/api/fleet', '/api/far') and status == 200:
            self.watch_headers['Vary'] = 'Accept-Encoding'
            encodings = self.headers.get('Accept-Encoding', '').lower().split(',')
            if any(value.strip() == 'gzip' for value in encodings):
                data = json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                content = gzip.compress(data.encode(), compresslevel=1)
                self.watch_headers['Content-Encoding'] = 'gzip'
        elif mime == 'image/jpeg' and path.startswith('/api/camera/'):
            self.watch_headers['X-Preview-Frame'] = hashlib.blake2s(content, digest_size=8).hexdigest()
        return super().send(content, mime, status)

    def end_headers(self):
        for k, v in getattr(self, 'watch_headers', {}).items():
            self.send_header(k, v)
        super().end_headers()


class WatchLink(UnitreeLink):
    def __init__(self, spec):
        super().__init__(spec)
        self.busy_until = 0.0
        self.latest_epoch = (0.0, None)
        self.media = {}
        self.media_lock = threading.Lock()
        self.preview = False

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
            preview = self.preview and path == '/camera?depth=0'
            ttl = (0.45 if self.congested else 0.13) if preview else (1.15 if self.congested else 0.45)
            if result is not None and time.monotonic() - stamp < ttl:
                return result
            if preview:
                result = preview_jpeg(self._fetch(path + '&preview=1', body, timeout))
            else:
                result = self._fetch(path, body, timeout)
            self.media[path] = time.monotonic(), result
            return result


class WatchFleet(Fleet):
    def _collect_map(self, device):
        link = device.link
        if isinstance(link, WatchLink) and link.congested and time.monotonic() - link.latest_epoch[0] < 2.5:
            return
        return super()._collect_map(device)
