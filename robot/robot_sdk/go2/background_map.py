"""Single map writer publishes independent snapshots; motion never waits for cloud work."""

import threading
import time
from collections import deque

from .navigation import GroundGrid


class BackgroundMap:
    def __init__(self, hardware, options):
        self.hardware = hardware
        self.options = options
        self.grid = GroundGrid(**options)
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.view = None
        self.error = 'waiting for registered ground scan'
        self.sequence = 0
        self.processing_s = 0.0
        self.support = deque(maxlen=300)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _publish(self, error=None):
        view = self.grid.snapshot()
        with self.lock:
            self.view = view
            self.error = error
            self.sequence += 1

    def note_support(self, position, context):
        with self.lock:
            self.support.append((tuple(position[:2]), context))

    def _support(self):
        with self.lock:
            records = list(self.support)
            self.support.clear()
        before = len(self.grid.free)
        for position, context in records:
            if context == self.grid.context:
                self.grid.mark_support(position)
        return len(self.grid.free) != before

    def _run(self):
        supported = False
        while not self.done.wait(0.02):
            began = time.monotonic()
            try:
                state = self.hardware.state()
                standing = 0.20 <= (state.get('body_height_m') or 0.0) <= 0.50
                if not standing:
                    if supported:
                        self.grid = GroundGrid(**self.options)
                        self._publish('waiting for standing ground scan')
                    supported = False
                    continue
                supported = True
                frame = self.hardware.frame()
                if frame.get('status') == 'stale':
                    # The sensor can recover before the next published grid.
                    # Keep this a recoverable freshness stop, rather than
                    # passing an unavailable frame to the geometry validator.
                    with self.lock:
                        self.error = 'validated ground scan is stale'
                    continue
                ctx = frame.get('context') or {}
                context = (ctx.get('session'), ctx.get('frame'), ctx.get('epoch'))
                if self.grid.context not in (None, context) and frame.get('status') == 'ready':
                    self.grid = GroundGrid(**self.options)
                generation = self.grid.generation
                self.grid.update(frame)
                support_changed = self._support()
                self.processing_s = time.monotonic() - began
                if self.grid.generation != generation:
                    # Account for computation time in freshness, not only publication time.
                    self.grid.accepted_at = began
                    self._publish()
                elif support_changed:
                    self._publish()
                elif self.grid.warning:
                    self._publish(self.grid.warning)
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)

    def latest(self):
        with self.lock:
            return self.sequence, self.view, self.error, self.processing_s

    def close(self):
        self.done.set()
        self.thread.join(3.0)
