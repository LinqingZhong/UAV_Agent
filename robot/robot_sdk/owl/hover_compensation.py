"""Bounded XY velocity feed-forward for fixed takeoff and EGO references."""
import math
import threading

from ..hover_velocity import HoverVelocity


class HoverCompensation:
    ENTRY_M = .10
    EXIT_M = .12

    def __init__(self, enabled=False):
        if type(enabled) is not bool:
            raise ValueError('horizontal_velocity_compensation must be boolean')
        self.enabled = enabled
        self._lock = threading.RLock()
        self._observer = HoverVelocity()
        self._reference = None
        self._takeoff_reference = None
        self._seen_airborne = False
        self._serial = 0
        self._since = None
        self._output = (0., 0.)
        self._status = 'disabled' if not enabled else 'idle'

    def _clear(self, reason, *, forget=False):
        self._observer = HoverVelocity()
        self._since = None
        self._output = (0., 0.)
        self._status = reason
        if forget:
            self._reference = None
            self._takeoff_reference = None
        return self._output

    def begin(self, state, reference):
        """Called only when constructing a new takeoff reference on the ground."""
        with self._lock:
            self._clear('idle', forget=True)
            self._seen_airborne = False
            if not self.enabled:
                self._status = 'disabled'
                return
            try:
                if state['armed'] is not False or state['grounded'] is not True:
                    return
                frame, epoch = state['odom_frame'], state['odom_epoch']
                vision = state['vision_height']
                points = (tuple(state['position'][:2]), tuple(vision['position'][:2]))
                if (not frame or epoch is None or (frame, epoch) != (vision['frame'], vision['epoch'])
                        or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in points)):
                    return
                self._serial += 1
                self._reference = (reference, frame, epoch, points)
                self._takeoff_reference = reference
                self._status = 'waiting_for_airborne'
            except (KeyError, TypeError, ValueError):
                self._status = 'invalid_ground_reference'

    def can_bind_terminal(self, s, goal_xy):
        """Wait for initial capture. Once bound, leaving EXIT_M still latches off."""
        if not self.enabled:
            return True
        try:
            return all(
                math.dist(p[:2], goal_xy) <= self.ENTRY_M
                for p in (s['position'], s['vision_height']['position'])
            )
        except (KeyError, TypeError, ValueError):
            return False

    def terminal(self, s, previous, reference, goal_xy, *, translated):
        """Bind once per stopped trajectory. Never recapture a drifting measured XY."""
        with self._lock:
            if not self.enabled:
                return
            if not translated:
                # A yaw-only change must keep both original anchors and the filter.
                if self._reference is not None and self._reference[0] is previous:
                    self._reference = (reference, *self._reference[1:])
                return
            self._clear('terminal', forget=True)
            self._serial += 1
            point = tuple(goal_xy)
            self._reference = (reference, s['odom_frame'], s['odom_epoch'], (point, point))

    def update(self, s, now, reference, *, allowed, handing_over=False):
        with self._lock:
            if not self.enabled:
                return self._clear('disabled', forget=True)
            if self._reference is None:
                return self._clear('idle')
            original, frame, epoch, points = self._reference
            if reference is not original or not allowed:
                return self._clear('reference_changed', forget=True)
            try:
                vision = s['vision_height']
                if (s['odom_epoch'] != epoch or s['odom_frame'] != frame
                        or (vision['frame'], vision['epoch']) != (frame, epoch)):
                    return self._clear('coordinate_changed', forget=True)
                if s['mode'] != 'OFFBOARD' or s['armed'] is not True:
                    return self._clear('inactive', forget=self._seen_airborne)
                if (s.get('airborne') is not True or not s['height_reference']['ready']
                        or s['height_reference']['height_m'] <= .20):
                    return self._clear('waiting_for_airborne')
                if (s.get('jump_recent') is not False
                        or any(s.get(k) is not True for k in ('odom_fresh', 'vision_fresh', 'localisation_ok'))):
                    return self._clear('localization')
                self._seen_airborne = True
                for current, origin in zip((s['position'][:2], vision['position'][:2]), points):
                    if len(current) != 2 or not all(math.isfinite(v) for v in current):
                        return self._clear('invalid_sample')
                    if math.dist(current, origin) > self.EXIT_M:
                        return self._clear('outside_original_anchors', forget=True)
                # t is the last odometry receipt, not the snapshot time. A
                # newer vision frame can arrive between odometry callbacks.
                now_source = s['t'] + s.get('odom_age_s', 0.)
                ot, vt = s['odom_stamp_s'], vision['stamp_s']
                if (not all(math.isfinite(t) for t in (now, now_source, ot, vt))
                        or not -.03 <= now_source - ot <= .15 or not -.03 <= now_source - vt <= .22):
                    return self._clear('source_age')
                if handing_over:
                    # Preserve the last feed-forward until the FCU changes mode.
                    self._status = 'handover'
                    return self._output
                self._since = now if self._since is None else self._since
                observed = dict(s, t=now_source, linear_velocity=s['velocity'], localization_session=str(self._serial))
                anchors = points if reference is self._takeoff_reference else None
                result = self._observer.observe(observed, now - self._since, 'hold', anchors=anchors)
                self._status = result['status']
                # b = estimated velocity minus motion from position.
                # PX4 subtracts its estimated velocity after adding this feed-forward.
                self._output = tuple(result['bias_xy_mps'])
                return self._output
            except (KeyError, TypeError, ValueError, ArithmeticError):
                return self._clear('invalid_sample')

    def status(self):
        with self._lock:
            anchored = self._reference is not None and self._reference[0] is self._takeoff_reference
            return dict(enabled=self.enabled, status=self._status, feedforward_xy_mps=list(self._output),
                        max_mps=(HoverVelocity.PERSISTENT_MAX_BIAS if anchored else HoverVelocity.MAX_BIAS),
                        max_rate_mps2=HoverVelocity.MAX_RATE,
                        reference_active=self._reference is not None)
