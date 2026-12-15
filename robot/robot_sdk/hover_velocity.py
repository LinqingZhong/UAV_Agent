"""Causal horizontal velocity estimate for fixed holds and diagnostics.

All vectors use the SDK world frame. Nothing here sends setpoints or alters the
raw state consumed by the hover envelope, the controller or the flight log.
"""
from collections import deque
import math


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
    scale = max(1., math.hypot(*xy) / maximum)
    return tuple(x / scale for x in xy)


class HoverVelocity:
    """Compare two displacements with PX4 velocity integrated over the same window."""

    WINDOW_S = 1.2
    MAX_BIAS = .04
    ANCHORED_MAX_BIAS = .06
    PERSISTENT_MAX_BIAS = .08
    MAX_RATE = .04
    DEAD_ZONE = .012

    def __init__(self):
        self._odom = deque(maxlen=100)
        self._vision = deque(maxlen=50)
        self._reset('initial')

    def _reset(self, reason):
        self._odom.clear()
        self._vision.clear()
        self._context = self._elapsed = self._updated = None
        self._progress = (None, None)
        self._bias = (0., 0.)
        self._supported_since = None
        self._saturated_since = None
        return dict(status=reason, bias_xy_mps=self._bias, estimate_xy_mps=None)

    @staticmethod
    def _append(rows, row):
        if rows:
            if row == rows[-1]:
                return
            dt = row[0] - rows[-1][0]
            if not 0 < dt <= .32 or math.dist(row[1:3], rows[-1][1:3]) > .025 + .5 * dt:
                raise ValueError('source gap or jump')
        rows.append(row)

    def observe(self, state, elapsed, phase, *, anchors=None):
        """Return a separate estimate. Ground observations never carry over into flight."""
        try:
            return self._observe(state, elapsed, phase, anchors)
        except (KeyError, TypeError, ValueError, ArithmeticError, IndexError):
            return self._reset('invalid_sample')

    def _observe(self, s, elapsed, phase, anchors):
        if phase not in ('ground', 'climb', 'hold'):
            return self._reset('inactive')
        if phase == 'ground':
            if s['armed'] is not False or s['grounded'] is not True:
                return self._reset('inactive')
        elif s['mode'] != 'OFFBOARD' or s['armed'] is not True or s['airborne'] is not True:
            return self._reset('inactive')
        if not _finite(elapsed) or elapsed < 0 or (
            self._elapsed is not None and not 0 < elapsed - self._elapsed <= .32
        ):
            return self._reset('clock_gap')
        v = s['vision_height']
        context = (s['localization_session'], s['odom_epoch'], s['odom_frame'], phase == 'ground')
        if (not context[0] or context[1] is None or not context[2]
                or (v['epoch'], v['frame']) != context[1:3]
                or s['jump_recent'] is not False
                or any(s[key] is not True for key in ('odom_fresh', 'vision_fresh', 'localisation_ok'))):
            return self._reset('localization')
        if self._context is not None and context != self._context:
            return self._reset('context_changed')
        ot, vt, now = s['odom_stamp_s'], v['stamp_s'], s['t']
        if (not all(map(_finite, (now, ot, vt))) or not -.03 <= now - ot <= .15
                or not -.03 <= now - vt <= .22 or abs(ot - vt) > .22):
            return self._reset('source_age')
        velocity = _xy(s['linear_velocity'])
        progress = []
        for stream, stamp, changed in zip((self._odom, self._vision), (ot, vt), self._progress):
            if not stream or stream[-1][0] != stamp:
                changed = elapsed
            if elapsed - changed > .25:
                return self._reset('frozen')
            progress.append(changed)
        self._progress = tuple(progress)
        self._append(self._odom, (ot, *_xy(s['position']), *velocity))
        self._append(self._vision, (vt, *_xy(v['position'])))
        self._elapsed, self._context = elapsed, context
        end = min(ot, vt)
        begin = end - self.WINDOW_S
        if begin < max(self._odom[0][0], self._vision[0][0]):
            return dict(status='warming', bias_xy_mps=self._bias, estimate_xy_mps=None)

        if self._updated != end:
            start_o, end_o = _at(self._odom, begin), _at(self._odom, end)
            start_v, end_v = _at(self._vision, begin), _at(self._vision, end)
            odom = [start_o, *(r for r in self._odom if begin < r[0] < end), end_o]
            target = []
            for axis in (1, 2):
                displacement = sum(
                    (l[axis + 2] + r[axis + 2]) * .5 * (r[0] - l[0])
                    for l, r in zip(odom, odom[1:])
                )
                local = (displacement - end_o[axis] + start_o[axis]) / self.WINDOW_S
                visual = (displacement - end_v[axis] + start_v[axis]) / self.WINDOW_S
                # Retain only the component supported by both position streams.
                shared = min(abs(local), abs(visual)) if local * visual > 0 else 0.
                target.append(math.copysign(max(0., shared - self.DEAD_ZONE), local))
            dt = .05 if self._updated is None else min(.20, end - self._updated)
            if dt <= 0:
                return self._reset('clock_gap')
            self._updated = end
            # On an uninterrupted vertical takeoff the original two ground
            # positions are known. Allow more of the measured bias only if
            # BOTH displacements are opposite to the correction for 0.4 s.
            # A velocity discrepancy by itself cannot raise the normal cap.
            limit = self.MAX_BIAS
            magnitude = math.hypot(*target)
            projections = (0., 0.)
            if anchors is not None and len(anchors) == 2 and phase == 'hold' and magnitude > self.MAX_BIAS:
                projections = tuple(
                    sum((origin[i] - row[i + 1]) * target[i] for i in (0, 1)) / magnitude
                    for origin, row in zip(anchors, (end_o, end_v))
                )
                if min(projections) >= .015:
                    if self._supported_since is None:
                        self._supported_since = end
                    if end - self._supported_since >= .4:
                        limit = self.ANCHORED_MAX_BIAS
                else:
                    self._supported_since = None
            else:
                self._supported_since = None
            # Only an original ground hold can reach this stage. Require both
            # positions to be displaced, one by at least 5 cm, and a sustained
            # saturated output in the same direction as the measured bias.
            if (limit == self.ANCHORED_MAX_BIAS and min(projections) >= .025 and max(projections) >= .05
                    and magnitude > self.ANCHORED_MAX_BIAS
                    and sum(a * b for a, b in zip(self._bias, target)) / magnitude >= self.ANCHORED_MAX_BIAS - .001):
                if self._saturated_since is None:
                    self._saturated_since = end
                if end - self._saturated_since >= .5:
                    limit = self.PERSISTENT_MAX_BIAS
            else:
                self._saturated_since = None
            alpha = -math.expm1(-dt / .50)
            delta = _limit(tuple(alpha * (a - b) for a, b in zip(target, self._bias)), self.MAX_RATE * dt)
            candidate = _limit(tuple(x + d for x, d in zip(self._bias, delta)), limit)
            # Ramp down at the same rate if agreement disappears. Invalid
            # localization goes through _reset and still clears immediately.
            step = _limit(tuple(x - b for x, b in zip(candidate, self._bias)), self.MAX_RATE * dt)
            self._bias = tuple(b + d for b, d in zip(self._bias, step))
        return dict(status='observed', stamp_s=end, bias_xy_mps=self._bias,
                    estimate_xy_mps=tuple(x - b for x, b in zip(velocity, self._bias)))
