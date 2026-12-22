"""Camera evidence for looking behind nearby occluders during live visual searches."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .cloud_vision import triangulate
from .mission import InstructionMission

Cell = tuple[int, int]


@dataclass(frozen=True)
class SightLine:
    """Tentative camera ray in mission coordinates. Only used to rank viewing poses."""

    origin: tuple[float, float]
    yaw: float  # radians
    observed_at: float
    stamp: float | None
    depth: float | None = None

    @property
    def direction(self):
        return math.cos(self.yaw), math.sin(self.yaw)

    def point(self, distance):
        return tuple(x + distance * d for x, d in zip(self.origin, self.direction))

    def agrees(self, other: SightLine) -> bool:
        if math.dist(self.origin, other.origin) > 2.0:
            return False
        if self.depth and other.depth:
            return math.dist(self.point(self.depth), other.point(other.depth)) < 0.85
        # Compare rays at a common range before trying to intersect them.
        distance = self.depth or other.depth or CameraCoverage.range_m
        return math.dist(self.point(distance), other.point(distance)) < 1.0 and abs(
            math.remainder(self.yaw - other.yaw, math.tau)
        ) < math.radians(55)


@dataclass
class SearchHints:
    """Bound the detour for a description even if a distractor keeps reappearing."""

    recent: list[SightLine] = field(default_factory=list)
    focus: SightLine | None = None
    attempts: int = 0
    total: int = 0
    blocked_edge: bool = False

    def observe(self, ray: SightLine) -> bool:
        if self.focus and ray.observed_at < self.focus.observed_at:
            return False
        if self.recent and ray.observed_at < self.recent[-1].observed_at - 90:
            return False
        self.recent = [r for r in self.recent if abs(ray.observed_at - r.observed_at) <= 90][-7:]
        prior = next((r for r in reversed(self.recent) if ray.agrees(r)), None)
        if prior and (
            ray.observed_at == prior.observed_at or (ray.stamp is not None and ray.stamp == prior.stamp)
        ):
            return False
        self.recent.append(ray)
        if not prior:
            return False
        if not ray.depth and math.dist(prior.origin, ray.origin) >= 0.35:
            point = triangulate([(r.origin, r.direction) for r in (prior, ray)])
            if point and 0.6 <= math.dist(point, ray.origin) <= 5.0:
                ray = replace(ray, depth=math.dist(point, ray.origin))
        if self.focus is None or self.blocked_edge or not self.focus.agrees(ray):
            self.attempts = 0
        self.focus, self.blocked_edge = ray, False
        return True

    def after_blocked_turn(self, ray: SightLine) -> None:
        self.focus, self.blocked_edge, self.attempts = ray, True, 0

    def active(self, now: float, position: tuple) -> SightLine | None:
        ray = self.focus
        if (
            not ray
            or self.total >= 6
            or self.attempts >= (1 if self.blocked_edge else 3)
            or not 0 <= now - ray.observed_at <= (20 if self.blocked_edge else 90)
            or math.dist(position[:2], ray.origin) > 2.0
        ):
            return None
        return ray

    def dismiss(self):
        self.focus = None
        self.recent.clear()


@dataclass
class CameraCoverage:
    """Track occluded sight lines independently of the free-space navigation map.

    Samples are possible subjects, never destinations or evidence of a safe flight path.
    Keep the original bearing until a camera view from the side resolves the sample.
    """

    resolution = 0.25
    range_m = 2.4
    pending: dict[Cell, float] = field(default_factory=dict)
    checked: set[Cell] = field(default_factory=set)

    @staticmethod
    def _nearby(origin, obstacles):
        layer = obstacles[np.abs(obstacles[:, 2] - origin[2]) < 0.28, :2] - origin[:2]
        return layer[np.hypot(layer[:, 0], layer[:, 1]) <= CameraCoverage.range_m]

    @staticmethod
    def _blocker(delta, distance, nearby):
        # Allow a return on the subject's own surface at the end of the ray.
        x, y = delta[0] / distance, delta[1] / distance
        along = nearby[:, 0] * x + nearby[:, 1] * y
        across = np.abs(nearby[:, 0] * y - nearby[:, 1] * x)
        return float(np.min(along, where=(along > 0) & (across < 0.15), initial=math.inf))

    def observe(self, origin, yaw, fov, obstacles, mission: InstructionMission):
        """Only a successfully inspected frame may retire a hidden sample."""
        nearby = self._nearby(origin, obstacles)
        step = self.resolution
        radius = math.ceil(self.range_m / step)
        cx, cy = (round(x / step) for x in origin[:2])
        for i in range(cx - radius, cx + radius + 1):
            for j in range(cy - radius, cy + radius + 1):
                cell = i, j
                if cell in self.checked:
                    continue
                x, y = i * step, j * step
                dx, dy = x - origin[0], y - origin[1]
                distance = math.hypot(dx, dy)
                if not 0.25 <= distance <= self.range_m or not mission.contains((x, y, origin[2])):
                    continue
                angle = math.degrees(math.atan2(dy, dx))
                error = abs(math.remainder(angle - yaw, 360))
                if error > fov / 2:
                    continue
                blocker = self._blocker((dx, dy), distance, nearby)
                if 0.35 <= distance - blocker <= 1.1 and blocker <= 1.5:
                    self.pending.setdefault(cell, angle)
                elif blocker >= distance - 0.20 and error <= 0.38 * fov:
                    # Losing a LiDAR return at the same viewpoint is not a side view.
                    previous = self.pending.get(cell)
                    if previous is not None and abs(math.remainder(angle - previous, 360)) < 25:
                        continue
                    self.pending.pop(cell, None)
                    self.checked.add(cell)

    def aim(self, origin, heading, fov, obstacles):
        """Find a clear oblique line of sight to a cluster, even between compass headings."""
        nearby = self._nearby(origin, obstacles)
        options = []
        for (i, j), previous in self.pending.items():
            dx, dy = i * self.resolution - origin[0], j * self.resolution - origin[1]
            distance = math.hypot(dx, dy)
            if not 0.45 <= distance <= self.range_m:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            if abs(math.remainder(angle - previous, 360)) < 25:
                continue
            if self._blocker((dx, dy), distance, nearby) < distance - 0.20:
                continue
            options.append(angle)
        best = None
        for angle in options:
            offsets = [math.remainder(a - angle, 360) for a in options]
            group = [offset for offset in offsets if abs(offset) <= 0.24 * fov]
            # Don't divert a flight for one isolated voxel behind a noisy return.
            if len(group) < 2:
                continue
            yaw = math.remainder(angle + sum(group) / len(group), 360)
            gain = sum(abs(math.remainder(a - yaw, 360)) <= 0.38 * fov for a in options)
            score = gain, -abs(math.remainder(yaw - heading, 360))
            if best is None or score > best[0]:
                best = score, yaw
        return (best[1], best[0][0]) if best else None
