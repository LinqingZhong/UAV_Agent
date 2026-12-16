"""Continuous Go2 approach policy. Pure computation, no chassis or transport access."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .fusion import Frame, TargetFusion


@dataclass(frozen=True)
class Command:
    phase: str
    speed: float
    yaw_rate: float
    distance: float | None
    returns: int
    reason: str


class ProgressiveApproach:
    cruise = 0.50
    acceleration = 0.55
    braking = 0.65
    max_turn = 0.70

    def __init__(self, fusion: TargetFusion, *, standoff=0.80):
        if not 0.6 <= standoff <= 2.0:
            raise ValueError('invalid centre-to-surface standoff')
        self.fusion = fusion
        self.standoff = standoff
        self.speed = self.turn = 0.0
        self.last = self.stamps = self.epoch = self.target = self.last_fix = None
        self.settled = 0
        self.probe_left = 0.65
        self.terminal = None

    def update(self, frame: Frame) -> Command:
        if self.terminal:
            return self.terminal
        fix = self.fusion.measure(frame)

        def end(phase, reason, distance=None):
            self.speed = self.turn = 0.0
            self.terminal = Command(phase, 0.0, 0.0, distance, fix.returns, reason)
            return self.terminal

        dt = 0.05 if self.last is None else frame.now - self.last
        if (
            not 0 < dt <= 0.16
            or (self.epoch is not None and self.epoch != frame.epoch)
            or (self.stamps and (frame.camera_s <= self.stamps[0] or frame.lidar_s <= self.stamps[1]))
            or not math.isfinite(frame.corridor_m)
            or frame.corridor_m <= 0
        ):
            return end('blocked', 'invalid timing, epoch or clearance')
        self.epoch, self.last = frame.epoch, frame.now
        self.stamps = frame.camera_s, frame.lidar_s
        if fix.reason not in ('fused', 'sparse', 'lost'):
            return end('blocked', fix.reason)
        x, y, yaw = frame.pose
        if fix.xy is not None:
            if self.target is None:
                self.target = fix.xy
            elif math.dist(self.target, fix.xy) > 0.24:
                return end('blocked', 'inconsistent target')
            else:
                self.target = tuple(0.72 * a + 0.28 * b for a, b in zip(self.target, fix.xy))
            self.last_fix = frame.now
        elif self.target is not None:
            if frame.now - self.last_fix > 0.30:
                return end('blocked', 'expired track')
        elif fix.reason == 'lost':
            return end('blocked', 'lost before lock')

        distance = None
        bearing = fix.bearing
        if self.target is not None:
            distance = math.dist(self.target, (x, y))
            bearing = math.remainder(math.atan2(self.target[1] - y, self.target[0] - x) - yaw, math.tau)
            if fix.reason != 'lost' and abs(math.remainder(fix.bearing - bearing, math.tau)) > 0.20:
                return end('blocked', 'visual bearing changed')
            if distance < self.standoff - 0.05:
                return end('blocked', 'too close', distance)
        locked = self.target is not None
        if locked:
            remaining = distance - self.standoff
            phase = 'brake' if remaining < 0.32 else 'track'
        else:
            # One bounded observation move, not a series of stop-and-go waypoints.
            remaining = self.probe_left
            phase = 'probe'
        if locked and abs(remaining) <= 0.035 and abs(bearing) < 0.06 and self.speed < 0.025 and fix.xy:
            self.settled += 1
            if self.settled >= 4:
                return end('arrived', 'verified standoff', distance)
        else:
            self.settled = 0
        if not locked and self.probe_left < 0.012 and self.speed < 0.025:
            return end('blocked', 'probe exhausted')
        budget = min(remaining, frame.corridor_m)
        if frame.corridor_m < self.speed**2 / (2 * self.braking):
            return end('blocked', 'insufficient braking room')
        if budget < 0.012 and self.speed < 0.025 and frame.corridor_m < remaining:
            return end('blocked', 'corridor ends')
        # Bound next speed by stopping distance including the next control interval.
        bd = self.braking * dt
        limit = math.sqrt(bd * bd + 2 * self.braking * max(0.0, budget)) - bd
        desired = min(self.cruise if locked else 0.22, limit, 2.8 * max(0.0, budget))
        if abs(bearing) > 0.60:
            desired = 0.0
        else:
            desired *= max(0.25, math.cos(2 * bearing))
        if locked and abs(remaining) < 0.018:
            desired = 0.0
        self.speed += max(-bd, min(self.acceleration * dt, desired - self.speed))
        rate = max(-self.max_turn, min(self.max_turn, 2.4 * bearing))
        self.turn += max(-2 * dt, min(2 * dt, rate - self.turn))
        if not locked:
            self.probe_left -= self.speed * dt
        return Command(phase, self.speed, self.turn, distance, fix.returns, fix.reason)
