"""Onboard, per-owner deadline for browser-originated Agent heartbeats."""

import threading
import time


class AgentLinkWatch:
    TIMEOUT = 2.0

    def __init__(self, operator, owner):
        self.operator, self.owner = operator, owner
        self.stop = threading.Event()
        self.beat = time.monotonic()
        self.sequence = -1
        self.expired = self.finished = self.pending = False
        self.attempts = 0
        self.next_retry = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True, name='agent-link-watch')

    def renew(self, sequence, now=None):
        now = time.monotonic() if now is None else now
        # Never revive a timed-out lease, or count a retry as a new heartbeat.
        if self.expired or now - self.beat >= self.TIMEOUT or self.stop.is_set():
            return False
        if type(sequence) is not int or not 0 <= sequence < 2**53:
            raise ValueError('invalid Agent heartbeat sequence')
        if sequence <= self.sequence:
            return False
        self.sequence, self.beat = sequence, now
        return True

    def view(self):
        return dict(
            timeout_s=self.TIMEOUT,
            expired=self.expired,
            sequence=self.sequence,
            age_s=max(0.0, time.monotonic() - self.beat),
            finished=self.finished,
            attempts=self.attempts,
        )

    def tick(self, now, state):
        op = self.operator
        with op.lock:
            if op.owner != self.owner or self.stop.is_set() or self.finished:
                return
            if not self.expired and now - self.beat >= self.TIMEOUT:
                self.expired = True
                op.intent, op.phase = 'land', 'landing'
                op.error = 'Agent link heartbeat timed out'
                op.takeoff_cancel.set()
            if not self.expired:
                return
            # Keep checking until a concurrent arming operation has settled.
            if op.grounded(state) and not op.service.motion_lock.locked():
                self.finished, op.phase = True, 'grounded'
                return
            if state.get('mode') == 'AUTO.LAND':
                op.phase = 'landing'
                return
            if (state and state.get('armed') is not True) or self.pending or now < self.next_retry:
                return
            self.pending = True
            self.next_retry = now + 1.0
            self.attempts += 1
            threading.Thread(target=self._land, daemon=True, name='agent-link-land').start()

    def _land(self):
        op = self.operator
        try:
            # This must not wait behind a long-running takeoff or waypoint job.
            # The aircraft backend verifies mode and requests AUTO.LAND directly.
            op.service.robot.failsafe_land()
        except Exception as exc:
            with op.lock:
                if op.owner == self.owner:
                    op.phase, op.error = 'unverified', 'Link-loss landing unverified: ' + str(exc)[:160]
        finally:
            with op.lock:
                self.pending = False

    def _run(self):
        while not self.stop.wait(0.1):
            try:
                state = self.operator.service.robot.state()
                self.tick(time.monotonic(), state)
                if self.finished or self.operator.owner != self.owner:
                    return
            except Exception as exc:
                with self.operator.lock:
                    self.operator.error = 'Link monitor state unavailable: ' + str(exc)[:160]
                self.tick(time.monotonic(), {})
