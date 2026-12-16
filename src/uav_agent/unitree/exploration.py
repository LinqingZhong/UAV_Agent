"""Ground viewpoint selection using the shared occupancy and reachability checks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..exploration import CandidateView, ExplorationMap
from ..mission import Waypoint
from ..robot import segment_distance


@dataclass
class Go2ExplorationMap(ExplorationMap):
    """Prefer a new cell over an extra sector scan and reserve room to rotate."""

    prefer_translation = True
    alternate_bearing_deg: float | None = None
    shifts: int = 0

    def _allow_bearings(self, state):
        return bool(state.get('observation_turn'))

    def _position_filter(self, state, local_map, obstacles, height):
        if state.get('backend') != 'unitree':
            raise ValueError('Go2 exploration requires Unitree odometry')
        if not self._allow_bearings(state):
            return None
        radius = 0.48 + local_map.get('voxel_m', 0.15) / math.sqrt(2)
        points = obstacles[(obstacles[:, 2] >= height - 0.20) & (obstacles[:, 2] <= height + 0.35), :2]

        def turn_clear(point):
            return not len(points) or np.all(np.linalg.norm(points - point[:2], axis=1) >= radius)

        return turn_clear

    def _preferred_views(self, current, near, position, obstacles):
        bearing = self.alternate_bearing_deg
        if bearing is None:
            return None
        angle = math.radians(bearing)
        c, s = math.cos(angle), math.sin(angle)
        sides = {}
        for grid in near:
            if grid in self.visited:
                continue
            end = position(grid)
            dx, dy = end[0] - current[0], end[1] - current[1]
            along, across = c * dx + s * dy, c * dy - s * dx
            if not 0.32 <= abs(across) <= 1.05 or not -0.45 <= along <= 0.15:
                continue
            clearance = min((segment_distance(p, current, end) for p in obstacles), default=math.inf)
            if clearance < self.mission.clearance_m:
                continue
            # Converge slightly toward the original line of sight. No inferred range is used for travel.
            correction = min(self.camera_horizontal_fov_deg * 0.35, 22.0)
            yaw = math.remainder(bearing - math.copysign(correction, across), 360)
            score = min(clearance, 1.0) - abs(abs(across) - 0.6) - abs(along)
            side = across > 0
            if side not in sides or score > sides[side].priority:
                waypoint = Waypoint(f'side_{grid[0]}_{grid[1]}', end, yaw)
                sides[side] = CandidateView(
                    waypoint,
                    math.dist(current, end),
                    None if math.isinf(clearance) else clearance,
                    grid,
                    priority=score,
                )
        if sides:
            return sorted(sides.values(), key=lambda v: -v.priority), 'alternate_view'
        return None
