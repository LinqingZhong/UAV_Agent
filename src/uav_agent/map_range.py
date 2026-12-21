"""Range to what the camera sees, from the LiDAR occupancy map instead of a depth camera.

A detection box gives a bearing (horizontal from the box centre, vertical from the gimbal pitch and the box row);
the range is where that ray first meets an occupied voxel of the robot's local map (`local_map()['occupied']`).
Rays that leave the mapped volume going down meet the floor (z = 0 in the harness frame). The MID360 looks at most
7 degrees below the horizon, so low objects close by (a box on the floor, a rover) are often not in the map; those
come from the floor plane, or from the caller's own geometry (see encircle.py).

  ranger = MapRanger(local_map['occupied'], local_map['voxel_m'])
  ranger.ray((x, y, z), (dx, dy, dz))                      # -> (range_m, 'map' | 'floor') or None
  ranger.subject_range(pose, heading, pitch, box, fov)      # same, for a detection box (several rays, robust median)
"""
from __future__ import annotations

import math

import numpy as np


def box_ray(heading: float, pitch: float | None, u: float, v: float, fov_deg: float, aspect: float = 16 / 9):
    """Unit direction (harness frame: x north, y west, z up) through image point (u, v) in 0-1000 coordinates.
    Pitch is positive looking down."""
    half_h = math.tan(math.radians(fov_deg / 2))
    half_v = half_h / aspect
    az = math.atan((1 - u / 500) * half_h)                  # left positive
    el = -(pitch or 0.0) - math.atan((v / 500 - 1) * half_v)
    h = heading + az
    return math.cos(el) * math.cos(h), math.cos(el) * math.sin(h), math.sin(el)


class MapRanger:
    def __init__(self, occupied, voxel_m: float = 0.1, *, floor_z: float = 0.0, max_range_m: float = 10.0):
        self.voxel = float(voxel_m or 0.1)
        self.floor_z = floor_z
        self.max_range = max_range_m
        pts = np.asarray(occupied or [], float).reshape(-1, 3)
        pts = pts[pts[:, 2] > floor_z + 0.05] if len(pts) else pts     # the floor itself is handled as a plane
        self.keys = set(map(tuple, np.floor(pts / self.voxel).astype(np.int64).tolist())) if len(pts) else set()

    def _hit(self, p) -> bool:
        i, j, k = (int(math.floor(c / self.voxel)) for c in p)
        if (i, j, k) in self.keys:
            return True
        # LiDAR returns are sparse on small surfaces: accept a neighbour voxel too
        return any((i + a, j + b, k + c) in self.keys for a, b, c in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                                                                      (0, 0, 1), (0, 0, -1)))

    def ray(self, origin, direction):
        dx, dy, dz = direction
        step = self.voxel / 2
        floor_t = (self.floor_z - origin[2]) / dz if dz < -1e-6 else math.inf
        end = min(self.max_range, floor_t)
        t = 0.3                                             # clear of the robot's own body
        while t <= end:
            p = (origin[0] + dx * t, origin[1] + dy * t, origin[2] + dz * t)
            if self._hit(p):
                return t, 'map'
            t += step
        if floor_t <= self.max_range:
            return floor_t, 'floor'
        return None

    def subject_range(self, pose, heading: float, pitch: float | None, box, fov_deg: float):
        """Use the nearest range only when at least two box samples agree; a farther surface may be background."""
        x1, y1, x2, y2 = box
        cu, cv_ = (x1 + x2) / 2, (y1 + y2) / 2
        du, dv = 0.2 * (x2 - x1), 0.2 * (y2 - y1)
        hits = []
        for u, v in ((cu, cv_), (cu - du, cv_), (cu + du, cv_), (cu, cv_ - dv), (cu, cv_ + dv)):
            found = self.ray(pose, box_ray(heading, pitch, u, v, fov_deg))
            if found:
                hits.append(found)
        if not hits:
            return None
        ranges = sorted(r for r, _ in hits)
        near = [r for r in ranges if r <= ranges[0] + 0.4]
        if len(near) < 2:
            return None
        source = 'map' if any(s == 'map' and r <= ranges[0] + 0.4 for r, s in hits) else 'floor'
        return float(np.median(near)), source
