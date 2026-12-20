"""Bounded XY velocity feed-forward for fixed takeoff and EGO references."""

import math
import threading

from ..hover_velocity import HoverVelocity, _limit

TURN_DRIFT_LIMIT_M = 0.15


class HoverCompensation:
    ENTRY_M = 0.10
    EXIT_M = 0.12
    POSITION_DEADBAND_M = 0.02
    MIN_PROJECTION_M = 0.01
    POSITION_GAIN = 0.6  # per second
    MAX_RETURN_MPS = 0.04
    HANDOVER_GRACE_S = 0.25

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
        self._output = (0.0, 0.0)
        self._output_stamp = None
        self._return_target = self._return_allocated = (0.0, 0.0)
        self._bias = (0.0, 0.0)
        self._limit_mps = HoverVelocity.MAX_BIAS
        self._aligned_gap = None
        self._window_bias = self._window_velocity = None
        self._trip_radius = self._trip_at = self._decay_at = None
        self._status = 'disabled' if not enabled else 'idle'

    def _clear(self, reason, *, forget=False):
        self._observer = HoverVelocity()
        self._since = None
        self._output = (0.0, 0.0)
        self._output_stamp = None
        self._return_target = self._return_allocated = (0.0, 0.0)
        self._bias = (0.0, 0.0)
        self._limit_mps = HoverVelocity.MAX_BIAS
        self._aligned_gap = None
        self._window_bias = self._window_velocity = None
        self._status = reason
        if forget:
            self._reference = None
            self._takeoff_reference = None
        return self._output

    def begin(self, state, reference):
        """Called only when constructing a new takeoff reference on the ground."""
        with self._lock:
            self._clear('idle', forget=True)
            self._trip_radius = self._trip_at = self._decay_at = None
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
                if (
                    not frame
                    or epoch is None
                    or (frame, epoch) != (vision['frame'], vision['epoch'])
                    or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in points)
                ):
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
                    if self._takeoff_reference is previous:
                        self._takeoff_reference = reference
                return
            self._clear('terminal', forget=True)
            self._trip_radius = self._trip_at = self._decay_at = None
            self._serial += 1
            point = tuple(goal_xy)
            self._reference = (reference, s['odom_frame'], s['odom_epoch'], (point, point))

    def turn_radius(self, s, reference):
        """Check the same two fixed origins as the compensator, before changing yaw."""
        with self._lock:
            if not self.enabled:
                return 0.0
            if self._trip_radius is not None:
                # A previous takeoff/hold trip has latched compensation off.
                # Its frozen distance is not a live turn recovery measurement.
                return None
            if self._reference is None or self._reference[0] is not reference:
                return 0.0
            _, frame, epoch, points = self._reference
            try:
                vision = s['vision_height']
                if (
                    (s['odom_frame'], s['odom_epoch']) != (frame, epoch)
                    or (vision['frame'], vision['epoch']) != (frame, epoch)
                    or not s['vision_fresh']
                    or not s['odom_fresh']
                    or s['jump_recent']
                ):
                    return None
                radii = (
                    math.dist(s['position'][:2], points[0]),
                    math.dist(vision['position'][:2], points[1]),
                )
                return max(radii) if all(map(math.isfinite, radii)) else None
            except (KeyError, TypeError, ValueError):
                return None

    def _return_velocity(self, anchors, positions, *, recovering=False):
        """Only correct displacement corroborated by both sources, in world XY."""
        errors = [tuple(a - b for a, b in zip(origin, end)) for origin, (_, end) in zip(anchors, positions)]
        norms = [math.hypot(*error) for error in errors]
        if min(norms) <= self.MIN_PROJECTION_M:
            return (0.0, 0.0)
        if sum(a * b for a, b in zip(*errors)) < 0.8 * norms[0] * norms[1]:
            return (0.0, 0.0)
        direction = tuple(a + b for a, b in zip(*errors))
        length = math.hypot(*direction)
        unit = tuple(x / length for x in direction)
        # The midpoint minimizes the larger of the two residuals. Taper the
        # correction as the nearer source approaches its own ground anchor.
        near = min(sum(a * u for a, u in zip(error, unit)) for error in errors)
        distance = min(length / 2 - self.POSITION_DEADBAND_M, 2 * (near - self.MIN_PROJECTION_M))
        if distance <= 0:
            return (0.0, 0.0)
        # Ease off when either position stream already shows a return.
        closing = max(
            sum((b - a) * u for a, b, u in zip(start, end, unit)) / HoverVelocity.WINDOW_S
            for start, end in positions
        )
        speed = self.POSITION_GAIN * distance
        if recovering and closing < 0:
            # Both tracks are receding. Brake only their common outward speed.
            speed -= closing
        speed = max(0.0, min(self.MAX_RETURN_MPS, speed) - max(0.0, closing))
        return tuple(speed * u for u in unit)

    @staticmethod
    def _allocate_return(bias, requested, limit):
        """Keep the bias intact and fit the return along its requested direction."""
        # A falling stage can be below the bias while the latter slews down.
        ceiling = max(limit, math.hypot(*bias))
        if math.hypot(*(b + r for b, r in zip(bias, requested))) <= ceiling:
            return requested
        length = math.hypot(*requested)
        unit = tuple(r / length for r in requested)
        along = sum(b * u for b, u in zip(bias, unit))
        # Positive intersection of |bias + distance * unit| with the ceiling.
        spare = max(0.0, ceiling**2 - math.hypot(*bias) ** 2)
        distance = min(length, math.sqrt(along**2 + spare) - along)
        return tuple(distance * u for u in unit)

    def _exit_hold(self, now, errors):
        """Stop learning on breach. Never bind to the displaced pose."""
        self._status = 'drift_limit'
        self._return_target = self._return_allocated = (0.0, 0.0)
        self._window_velocity = self._window_bias = self._aligned_gap = None
        # Only bridge a previously issued correction that still points back
        # to BOTH anchors. Invalid telemetry never reaches this path.
        if (
            self._output_stamp is None
            or now + 0.05 < self._trip_at
            or any(sum(e * v for e, v in zip(error, self._output)) <= 0 for error in errors)
        ):
            return self._clear('drift_limit', forget=True)
        # Allow one short OFFBOARD -> LAND handover, then decay even if the
        # mode request fails. A brief re-entry must not restart the timer.
        if now > self._decay_at:
            dt = min(0.20, now - self._decay_at)
            self._decay_at = now
            step = _limit(self._output, HoverVelocity.MAX_RATE * dt)
            self._output = tuple(v - d for v, d in zip(self._output, step))
        return self._output

    def check_drift(self, radius, now, *, turn_recovery=False):
        """Latch a single crossing from either the publisher or takeoff loop."""
        with self._lock:
            # During a paused turn the controller is still actively recovering.
            # Takeoff and ordinary holds retain their independent 12 cm cutoff.
            limit = TURN_DRIFT_LIMIT_M if turn_recovery else self.EXIT_M
            if radius >= limit and self._trip_at is None:
                self._trip_radius, self._trip_at = radius, now
                self._decay_at = now + self.HANDOVER_GRACE_S
            return self._trip_radius

    def update(self, s, now, reference, *, allowed, handing_over=False, turn_recovery=False):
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
                if (
                    s['odom_epoch'] != epoch
                    or s['odom_frame'] != frame
                    or (vision['frame'], vision['epoch']) != (frame, epoch)
                ):
                    return self._clear('coordinate_changed', forget=True)
                if s['mode'] != 'OFFBOARD' or s['armed'] is not True:
                    return self._clear('inactive', forget=self._seen_airborne)
                if (
                    s.get('airborne') is not True
                    or not s['height_reference']['ready']
                    or not math.isfinite(s['height_reference']['height_m'])
                    or s['height_reference']['height_m'] <= 0.20
                ):
                    return self._clear('waiting_for_airborne')
                if s.get('jump_recent') is not False or any(
                    s.get(k) is not True for k in ('odom_fresh', 'vision_fresh', 'localisation_ok')
                ):
                    return self._clear('localization')
                self._seen_airborne = True
                errors = []
                for current, origin in zip((s['position'][:2], vision['position'][:2]), points):
                    if len(current) != 2 or not all(math.isfinite(v) for v in current):
                        return self._clear('invalid_sample')
                    errors.append(tuple(a - b for a, b in zip(origin, current)))
                radius = max(math.hypot(*error) for error in errors)
                self.check_drift(radius, now, turn_recovery=turn_recovery)
                # t is the last odometry receipt, not the snapshot time. A
                # newer vision frame can arrive between odometry callbacks.
                now_source = s['t'] + s.get('odom_age_s', 0.0)
                ot, vt = s['odom_stamp_s'], vision['stamp_s']
                if (
                    not all(math.isfinite(t) for t in (now, now_source, ot, vt))
                    or not -0.03 <= now_source - ot <= 0.15
                    or not -0.03 <= now_source - vt <= 0.22
                    or abs(ot - vt) > 0.22
                ):
                    return self._clear('source_age')
                if self._trip_at is not None:
                    self._observer.track_handover(s)
                    return self._exit_hold(now, errors)
                if handing_over:
                    # Preserve the last feed-forward until the FCU changes mode.
                    self._status = 'handover'
                    return self._output
                self._since = now if self._since is None else self._since
                observed = dict(
                    s, t=now_source, linear_velocity=s['velocity'], localization_session=str(self._serial)
                )
                takeoff_hold = reference is self._takeoff_reference
                result = self._observer.observe(
                    observed, now - self._since, 'hold', takeoff_hold=takeoff_hold
                )
                self._status = result['status']
                # b = estimated velocity minus motion from position.
                # PX4 subtracts its estimated velocity after adding this feed-forward.
                self._bias = result['bias_xy_mps']
                self._window_bias = result.get('window_bias_xy_mps')
                self._window_velocity = result.get('window_velocity_xy_mps')
                self._limit_mps = result.get('limit_mps', HoverVelocity.MAX_BIAS)
                if result['status'] != 'observed':
                    self._output = self._return_target = self._return_allocated = (0.0, 0.0)
                    self._output_stamp = None
                    self._aligned_gap = None
                    return self._output
                stamp = result['stamp_s']
                if stamp == self._output_stamp:
                    return self._output
                dt = 0.05 if self._output_stamp is None else min(0.20, stamp - self._output_stamp)
                self._output_stamp = stamp
                px, lio = (
                    tuple(b - a for a, b in zip(origin, end))
                    for origin, (_, end) in zip(points, result['positions'])
                )
                self._aligned_gap = tuple(b - a for a, b in zip(px, lio))
                self._return_target = (
                    self._return_velocity(points, result['positions'], recovering=turn_recovery)
                    if takeoff_hold or turn_recovery
                    else (0.0, 0.0)
                )
                self._return_allocated = self._allocate_return(
                    self._bias, self._return_target, self._limit_mps
                )
                desired = tuple(b + r for b, r in zip(self._bias, self._return_allocated))
                delta = _limit(
                    tuple(a - b for a, b in zip(desired, self._output)), HoverVelocity.MAX_RATE * dt
                )
                self._output = tuple(a + b for a, b in zip(self._output, delta))
                return self._output
            except (KeyError, TypeError, ValueError, ArithmeticError):
                return self._clear('invalid_sample')

    def status(self):
        with self._lock:
            anchored = self._reference is not None and self._reference[0] is self._takeoff_reference
            return dict(
                enabled=self.enabled,
                status=self._status,
                feedforward_xy_mps=list(self._output),
                return_target_xy_mps=list(self._return_target),
                return_allocated_xy_mps=list(self._return_allocated),
                bias_xy_mps=list(self._bias),
                stage_limit_mps=self._limit_mps,
                window_bias_xy_mps=self._window_bias,
                window_velocity_xy_mps=self._window_velocity,
                drift_trip_m=self._trip_radius,
                aligned_lio_minus_px4_m=self._aligned_gap,
                aligned_stamp_s=self._output_stamp,
                max_mps=(HoverVelocity.MAX_CONFIRMED_BIAS if anchored else HoverVelocity.MAX_BIAS),
                max_rate_mps2=HoverVelocity.MAX_RATE,
                reference_active=self._reference is not None,
            )
