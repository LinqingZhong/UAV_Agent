"""Camera evidence for looking behind nearby occluders during live visual searches."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .mission import InstructionMission

Cell = tuple[int, int]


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
