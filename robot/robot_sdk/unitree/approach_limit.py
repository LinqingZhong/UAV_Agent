"""Limit only planner-provided approach velocities. Never synthesize motion."""

import math


class ApproachLimit:
    def __init__(self, now):
        self.at, self.speed = now, 0.0

    def scale(self, now, speed, remaining):
        if not all(math.isfinite(v) and v >= 0 for v in (now, speed, remaining)) or now < self.at:
            raise ValueError('invalid motion envelope')
        dt = min(0.10, now - self.at)
        self.at = now
        # Leave braking to the planner if it requests less. Ramp up after every stop.
        cap = min(0.50, self.speed + 0.55 * dt, math.sqrt(2 * 0.65 * max(0.0, remaining - 0.08)))
        self.speed = min(speed, cap)
        return self.speed / speed if speed else 0.0


def sensor_guard(feed, epoch):
    if feed is None:
        return 'fusion unavailable'
    try:
        if feed.sample()[0] != epoch:
            return 'fusion epoch changed'
    except (RuntimeError, ConnectionError, ValueError) as exc:
        return str(exc) or 'fusion unavailable'
    return ''
