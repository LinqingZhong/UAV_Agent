"""Short-range visual coverage estimates for Go2. Never used as traversability."""

import math

import numpy as np


class VisualCoverage:
    distance = 4.5
    half_sector = 60.0
    move_limit = 3
    look_limit = 8

    def __init__(self):
        self.hidden = set()
        self.moves = 0
        self.looks = 0
        self.pending = []
        self.last_course = None
        self.reason = None
        self.voxel = 0.15

    def sector_weights(self, seen, step):
        """Weight new cells in poorly observed bearings around the mission start."""
        radius = math.ceil(self.distance / step)
        sectors = {}
        totals, covered = [0] * 12, [0] * 12
        for x in range(-radius, radius + 1):
            for y in range(-radius, radius + 1):
                if not 0 < math.hypot(x, y) * step <= self.distance:
                    continue
                index = round(math.degrees(math.atan2(y, x)) / 30) % 12
                sectors[x, y] = index
                totals[index] += 1
                covered[index] += (x, y) in seen
        # Cells beyond the initial search disk still count, at a lower weight.
        return {cell: 1.0 + 0.8 * (1.0 - covered[i] / totals[i]) for cell, i in sectors.items()}

    def visibility(self, origin, obstacles, step):
        """Build one 360 degree depth buffer for all headings at this origin."""
        x, y, z = origin
        radius = math.ceil(self.distance / step)
        axis = np.arange(-radius, radius + 1)
        i, j = np.meshgrid(axis + round(x / step), axis + round(y / step))
        dx, dy = i * step - x, j * step - y
        r = np.hypot(dx, dy)
        az = np.degrees(np.arctan2(dy, dx))
        in_range = (r >= step) & (r <= self.distance)
        points = obstacles[(obstacles[:, 2] >= z - 0.15) & (obstacles[:, 2] <= z + 1.1), :2]
        depth = np.full(360, np.inf)
        if len(points):
            ox, oy = (points - (x, y)).T
            d = np.hypot(ox, oy)
            use = (d > 0.12) & (d <= self.distance)
            angles = np.rint(np.degrees(np.arctan2(oy[use], ox[use]))).astype(int)
            half = np.ceil(np.degrees(np.arctan2(self.voxel * 0.707, d[use]))).astype(int)
            # Expand each angular interval once. Repeated bins must keep the
            # closest obstacle even when intervals wrap around zero degrees.
            widths = 2 * half + 1
            starts = widths.cumsum() - widths
            bins = np.repeat(angles - half - starts, widths) + np.arange(widths.sum())
            np.minimum.at(depth, bins % 360, np.repeat(d[use], widths))
        visible = r <= depth[np.rint(az).astype(int) % 360] + step / 2
        return i[in_range], j[in_range], az[in_range], visible[in_range]

    @staticmethod
    def sector_cells(visibility, heading, fov, *, include_hidden=True):
        i, j, az, visible = visibility
        sector = abs((az - heading + 180) % 360 - 180) <= fov / 2

        def cells(mask):
            return set(zip(i[mask].tolist(), j[mask].tolist()))

        return cells(sector & visible), cells(sector & ~visible) if include_hidden else None

    def footprint(self, origin, heading, obstacles, step, fov):
        return self.sector_cells(self.visibility(origin, obstacles, step), heading, fov)

    def snapshot(self, seen, step, fov):
        return dict(
            step=step,
            range_m=self.distance,
            fov_deg=fov,
            seen=sorted(seen),
            hidden=sorted(self.hidden - seen),
            moves=self.moves,
            move_limit=self.move_limit,
            looks=self.looks,
            look_limit=self.look_limit,
            reason=self.reason,
        )
