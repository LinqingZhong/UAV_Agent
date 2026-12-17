"""Causal horizontal velocity estimate for fixed holds and diagnostics.

All vectors use the SDK world frame. Nothing here sends setpoints or alters the
raw state consumed by the hover envelope, the controller or the flight log.
"""

import math
from collections import deque


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _xy(row):
    if len(row) != 3 or not all(_finite(v) for v in row):
        raise ValueError('invalid vector')
    return tuple(row[:2])


def _at(rows, stamp):
    for left, right in zip(rows, list(rows)[1:]):
        if left[0] <= stamp <= right[0]:
            w = (stamp - left[0]) / (right[0] - left[0])
            return (stamp, *(a + w * (b - a) for a, b in zip(left[1:], right[1:])))
    raise ValueError('uncovered timestamp')


def _limit(xy, maximum):
    scale = max(1.0, math.hypot(*xy) / maximum)
    return tuple(x / scale for x in xy)


class HoverVelocity:
    """Compare two displacements with PX4 velocity integrated over the same window."""

    WINDOW_S = 1.2
    MAX_BIAS = 0.04
    ANCHORED_MAX_BIAS = 0.06
    PERSISTENT_MAX_BIAS = 0.08
    MAX_CONFIRMED_BIAS = 0.12  # m/s, only with persistent velocity evidence
    MAX_RATE_DISAGREEMENT = 0.03
    MAX_HOLD_SPEED = 0.05
    MAX_RATE = 0.04
    DEAD_ZONE = 0.012

    def __init__(self):
        self._odom = deque(maxlen=100)
        self._vision = deque(maxlen=50)
        self._reset('initial')

    def _reset(self, reason):
        self._odom.clear()
        self._vision.clear()
        self._context = self._elapsed = self._updated = None
        self._progress = (None, None)
        self._bias = (0.0, 0.0)
        self._limit_mps = self.MAX_BIAS
        self._aligned_positions = None
        self._window_bias = self._window_velocity = None
        self._supported_since = self._support_direction = None
        return dict(status=reason, bias_xy_mps=self._bias, estimate_xy_mps=None)

    @staticmethod
    def _append(rows, row):
        if rows:
            if row == rows[-1]:
                return
            dt = row[0] - rows[-1][0]
            if not 0 < dt <= 0.32 or math.dist(row[1:3], rows[-1][1:3]) > 0.025 + 0.5 * dt:
                raise ValueError('source gap or jump')
        rows.append(row)

    def _track(self, s, velocity):
        v = s['vision_height']
        # Keep Z last so the horizontal integrator uses the same columns as before.
        self._append(self._odom, (s['odom_stamp_s'], *_xy(s['position']), *velocity, s['position'][2]))
        self._append(self._vision, (v['stamp_s'], *_xy(v['position']), v['position'][2]))

    def track_handover(self, s):
        """Retain source continuity checks while the bias filter is frozen."""
        self._track(s, _xy(s['velocity']))

    def observe(self, state, elapsed, phase, *, takeoff_hold=False):
        """Return a separate estimate. Ground observations never carry over into flight."""
        try:
            return self._observe(state, elapsed, phase, takeoff_hold)
        except (KeyError, TypeError, ValueError, ArithmeticError, IndexError):
            return self._reset('invalid_sample')

    def survey_motion(self, state, elapsed, *, for_turn=False):
        """Host-only estimate for a stationary rescan. Never feed it to a motion command."""
        velocity = state.get('linear_velocity')
        age = state.get('odom_age_s')
        if (
            not _finite(age)
            or not 0 <= age <= 0.15
            or not _finite(state.get('t'))
            or not isinstance(velocity, (list, tuple))
            or len(velocity) != 3
            or not all(map(_finite, velocity))
            or (state.get('navigation') or {}).get('state') in ('planning', 'executing')
            or abs(velocity[2]) > (0.18 if for_turn else 0.15)
            or math.hypot(*velocity[:2]) > 0.18
        ):
            return self._reset('moving_or_invalid')

        # The SDK's t is the odometry receipt time on the aircraft, not the PC clock.
        sample = self.observe(dict(state, t=state['t'] + age), elapsed, 'hold')
        if sample['status'] != 'observed':
            return sample
        end = sample['stamp_s']
        rates = [
            tuple((b - a) / self.WINDOW_S for a, b in zip(start, finish))
            for start, finish in sample['positions']
        ]
        # Reject excursions (including out-and-back motion) hidden by a small net displacement.
        z_rates = []
        for stream in (self._odom, self._vision):
            window = [row for row in stream if row[0] >= end - self.WINDOW_S]
            points = [row[1:3] for row in window]
            if math.hypot(*(max(col) - min(col) for col in zip(*points))) > 0.06:
                return {'status': 'drifting'}
            # A late acceleration can be invisible in the full window average.
            recent = _at(stream, end - 0.36)
            if math.dist(recent[1:3], stream[-1][1:3]) > 0.11 * (stream[-1][0] - recent[0]):
                return {'status': 'drifting'}
            if for_turn:
                # The two sources can have different Z origins. Compare changes at matched times.
                start_z = _at(stream, end - self.WINDOW_S)[-1]
                heights = [start_z, *(row[-1] for row in window)]
                z_rates.append((_at(stream, end)[-1] - start_z) / self.WINDOW_S)
                if max(heights) - min(heights) > 0.06 or abs(stream[-1][-1] - recent[-1]) > 0.11 * (
                    stream[-1][0] - recent[0]
                ):
                    return {'status': 'drifting'}
        if for_turn and abs(z_rates[0] - z_rates[1]) > self.MAX_RATE_DISAGREEMENT:
            return {'status': 'drifting'}
        bias = sample['window_bias_xy_mps']
        mean = tuple(v + b for v, b in zip(sample['window_velocity_xy_mps'], bias))
        correction = _limit(bias, self.MAX_CONFIRMED_BIAS)
        corrected = tuple(v - b for v, b in zip(mean, correction))
        stable = (
            math.dist(*rates) <= self.MAX_RATE_DISAGREEMENT
            and all(math.hypot(*rate) <= self.MAX_HOLD_SPEED for rate in rates)
            and math.hypot(*corrected) <= self.MAX_HOLD_SPEED
        )
        return dict(
            status='stable' if stable else 'moving',
            stamp_s=end,
            mean_xy_mps=mean,
            bias_xy_mps=correction,
            corrected_xy_mps=corrected,
            odom_speed_mps=math.hypot(*rates[0]),
            vision_speed_mps=math.hypot(*rates[1]),
        )

    def _bias_limit(self, target, end, takeoff_hold):
        """Qualify the speed residual without using distance to a goal or commands."""
        magnitude = math.hypot(*target)
        rates = [
            tuple((b - a) / self.WINDOW_S for a, b in zip(start, finish))
            for start, finish in self._aligned_positions
        ]
        if (
            not takeoff_hold
            or magnitude <= self.MAX_BIAS
            or math.dist(*rates) > self.MAX_RATE_DISAGREEMENT
            or any(math.hypot(*rate) > self.MAX_HOLD_SPEED for rate in rates)
        ):
            self._supported_since = self._support_direction = None
            return self.MAX_BIAS

        direction = tuple(v / magnitude for v in target)
        if (
            self._support_direction is None
            or sum(a * b for a, b in zip(direction, self._support_direction)) < 0.8
        ):
            self._supported_since, self._support_direction = end, direction
        duration = end - self._supported_since
        if duration < 0.4:
            return self.MAX_BIAS
        if duration < 0.9:
            return self.ANCHORED_MAX_BIAS
        return min(self.MAX_CONFIRMED_BIAS, max(self.PERSISTENT_MAX_BIAS, magnitude))

    def _observe(self, s, elapsed, phase, takeoff_hold):
        if phase not in ('ground', 'climb', 'hold'):
            return self._reset('inactive')
        if phase == 'ground':
            if s['armed'] is not False or s['grounded'] is not True:
                return self._reset('inactive')
        elif s['mode'] != 'OFFBOARD' or s['armed'] is not True or s['airborne'] is not True:
            return self._reset('inactive')
        if (
            not _finite(elapsed)
            or elapsed < 0
            or (self._elapsed is not None and not 0 < elapsed - self._elapsed <= 0.32)
        ):
            return self._reset('clock_gap')
        v = s['vision_height']
        context = (s['localization_session'], s['odom_epoch'], s['odom_frame'], phase == 'ground')
        if (
            not context[0]
            or context[1] is None
            or not context[2]
            or (v['epoch'], v['frame']) != context[1:3]
            or s['jump_recent'] is not False
            or any(s[key] is not True for key in ('odom_fresh', 'vision_fresh', 'localisation_ok'))
        ):
            return self._reset('localization')
        if self._context is not None and context != self._context:
            return self._reset('context_changed')
        ot, vt, now = s['odom_stamp_s'], v['stamp_s'], s['t']
        if (
            not all(map(_finite, (now, ot, vt)))
            or not -0.03 <= now - ot <= 0.15
            or not -0.03 <= now - vt <= 0.22
            or abs(ot - vt) > 0.22
        ):
            return self._reset('source_age')
        velocity = _xy(s['linear_velocity'])
        progress = []
        for stream, stamp, changed in zip((self._odom, self._vision), (ot, vt), self._progress):
            if not stream or stream[-1][0] != stamp:
                changed = elapsed
            if elapsed - changed > 0.25:
                return self._reset('frozen')
            progress.append(changed)
        self._progress = tuple(progress)
        self._track(s, velocity)
        self._elapsed, self._context = elapsed, context
        end = min(ot, vt)
        begin = end - self.WINDOW_S
        if begin < max(self._odom[0][0], self._vision[0][0]):
            return dict(status='warming', bias_xy_mps=self._bias, estimate_xy_mps=None)

        if self._updated != end:
            start_o, end_o = _at(self._odom, begin), _at(self._odom, end)
            start_v, end_v = _at(self._vision, begin), _at(self._vision, end)
            # Positions at the same two instants for the fixed-hold controller.
            # Keep its position correction separate from the velocity estimate.
            self._aligned_positions = tuple(
                (start[1:3], finish[1:3]) for start, finish in ((start_o, end_o), (start_v, end_v))
            )
            odom = [start_o, *(r for r in self._odom if begin < r[0] < end), end_o]
            target, measured, mean_velocity = [], [], []
            for axis in (1, 2):
                displacement = sum(
                    (left[axis + 2] + right[axis + 2]) * 0.5 * (right[0] - left[0])
                    for left, right in zip(odom, odom[1:])
                )
                local = (displacement - end_o[axis] + start_o[axis]) / self.WINDOW_S
                visual = (displacement - end_v[axis] + start_v[axis]) / self.WINDOW_S
                # Retain only the component supported by both position streams.
                shared = min(abs(local), abs(visual)) if local * visual > 0 else 0.0
                measured.append(math.copysign(shared, local))
                mean_velocity.append(displacement / self.WINDOW_S)
                target.append(math.copysign(max(0.0, shared - self.DEAD_ZONE), local))
            # Keep the physical observation independent of the command limiter.
            # Do not subtract a window average from an instantaneous velocity.
            self._window_bias = tuple(measured)
            self._window_velocity = tuple(v - b for v, b in zip(mean_velocity, measured))
            dt = 0.05 if self._updated is None else min(0.20, end - self._updated)
            if dt <= 0:
                return self._reset('clock_gap')
            self._updated = end
            limit = self._bias_limit(target, end, takeoff_hold and phase == 'hold')
            self._limit_mps = limit
            alpha = -math.expm1(-dt / 0.50)
            delta = _limit(tuple(alpha * (a - b) for a, b in zip(target, self._bias)), self.MAX_RATE * dt)
            candidate = _limit(tuple(x + d for x, d in zip(self._bias, delta)), limit)
            # Ramp down at the same rate if agreement disappears. Invalid
            # localization goes through _reset and still clears immediately.
            step = _limit(tuple(x - b for x, b in zip(candidate, self._bias)), self.MAX_RATE * dt)
            self._bias = tuple(b + d for b, d in zip(self._bias, step))
        return dict(
            status='observed',
            stamp_s=end,
            bias_xy_mps=self._bias,
            positions=self._aligned_positions,
            limit_mps=self._limit_mps,
            window_bias_xy_mps=self._window_bias,
            window_velocity_xy_mps=self._window_velocity,
            estimate_xy_mps=tuple(x - b for x, b in zip(velocity, self._bias)),
        )
