"""Ground paths through observed LiDAR free space; unknown cells are not traversable."""

import copy
import heapq
import math
import time

import numpy as np

LIDAR_FRESH_S = 3.0
LIDAR_RECEIVE_TIMEOUT_S = 1.0
LIDAR_SLOW_AFTER_S = 1.0


class NoTurnSpace(ValueError):
    """A direct approach to a turn pocket is not feasible."""


class NoGroundPath(ValueError):
    """Observed start and goal footprints are disconnected."""


class NoStartSpace(ValueError):
    """The circular start buffer does not allow a turning path."""


class DestinationOccupied(ValueError):
    """The requested destination footprint contains an occupied cell."""


class NoObservedCorridor(ValueError):
    """No safe continuation has yet been observed."""


def survey_continuation(position, heading, active, candidate, max_turn_deg):
    """Classify geometry only. Both planning and execution still check the live corridor."""
    dx, dy = candidate[0] - position[0], candidate[1] - position[1]
    distance = math.hypot(dx, dy)
    turn = abs(math.remainder(math.atan2(dy, dx) - heading, math.tau))
    if (
        not 0.60 <= distance <= 3.0
        or math.dist(candidate[:2], active[:2]) < 0.60
        or turn > math.radians(max_turn_deg)
    ):
        return None
    c, s = math.cos(heading), math.sin(heading)
    if (candidate[0] - active[0]) * c + (candidate[1] - active[1]) * s >= 0.35:
        return 'forward'
    # Near the end of a corridor the next visible frontier may be on a
    # flank. Enter the bend before the old point, never turn back toward it.
    remaining = math.dist(position[:2], active[:2])
    if (
        0.35 < remaining <= 1.30
        and turn >= math.radians(15)
        and dx * c + dy * s >= 0.50
        and distance >= max(0.70, 0.8 * remaining)
    ):
        return 'bend'
    return None


def inside_region(point, region):
    if region is None:
        return True
    ox, oy, yaw, xmin, ymin, xmax, ymax = region
    dx, dy = point[0] - ox, point[1] - oy
    x = math.cos(yaw) * dx + math.sin(yaw) * dy
    y = math.cos(yaw) * dy - math.sin(yaw) * dx
    return xmin <= x <= xmax and ymin <= y <= ymax


def ray_cells(samples, cell_m):
    """Deduplicate the bounded ray samples before converting them to Python cells."""
    if not len(samples):
        return set()
    cells = np.floor(samples / cell_m).astype(np.int64)
    axes = cells.T
    lower = np.array([a.min() for a in axes])
    span = np.array([a.max() for a in axes]) - lower + 1
    codes = np.ravel_multi_index(tuple(a - lo for a, lo in zip(axes, lower)), span)
    if math.prod(map(int, span)) <= 300000:
        mask = np.zeros(int(np.prod(span)), dtype=bool)
        mask[codes] = True
        unique = np.flatnonzero(mask)
    else:
        unique = np.unique(codes)
    rows = np.stack(np.unravel_index(unique, span), axis=1) + lower
    return set(map(tuple, rows.tolist()))


def visible_free_voxels(cells, origin, rays, distance, cell_m):
    """Intersect measured finite rays with old voxel interiors, in bounded batches.

    Uniform ray samples can skip a diagonally crossed voxel. Stopping a whole
    cell before a measured endpoint also leaves stale hits in adjacent cells.
    Current hit voxels must be excluded by the caller, so real returns win.
    """
    cells = np.asarray(list(cells), dtype=int).reshape(-1, 3)
    if not len(cells) or not len(rays):
        return set()
    origin = np.asarray(origin)
    cells = cells[np.linalg.norm((cells + 0.5) * cell_m - origin, axis=1) <= 5.0 + math.sqrt(3) * cell_m / 2]
    unit = rays / distance[:, None]
    parallel = abs(unit) < 1e-12
    inverse = np.divide(1.0, unit, out=np.zeros_like(unit), where=~parallel)
    limits = np.minimum(5.0, distance - 1e-5)
    visible = []
    for begin in range(0, len(cells), 128):
        batch = cells[begin : begin + 128]
        # A ray reaching a voxel must intersect its enclosing sphere. Only
        # run the exact finite-ray slab test on those candidate pairs.
        center = (batch + 0.5) * cell_m - origin
        radius = math.sqrt(3) * cell_m / 2 + 1e-8
        d2 = np.einsum('ij,ij->i', center, center)
        tangent = np.sqrt(np.maximum(0, d2 - radius**2))
        tangent[d2 <= radius**2] = -np.inf
        projection = np.einsum('ij,kj->ik', center, unit)
        i, j = np.nonzero(projection >= tangent[:, None] - 1e-8)
        if not len(i):
            continue
        lower = batch[i] * cell_m
        upper = lower + cell_m
        a = (lower - origin) * inverse[j]
        b = (upper - origin) * inverse[j]
        flat = parallel[j]
        near = np.where(flat, -np.inf, np.minimum(a, b)).max(axis=1)
        far = np.where(flat, np.inf, np.maximum(a, b)).min(axis=1)
        outside = (flat & ((origin <= lower + 1e-9) | (origin >= upper - 1e-9))).any(axis=1)
        crossed = (np.minimum(far, limits[j]) > np.maximum(near, 0.0) + 1e-7) & ~outside
        visible.extend(batch[np.unique(i[crossed])].tolist())
    return set(map(tuple, visible))


def fit_ground_plane(points, position):
    """Fit local floor returns; coefficients use registered world XY coordinates."""
    points, position = np.asarray(points), np.asarray(position)
    points = points[np.any(points != 0, axis=1)]
    radius = np.linalg.norm(points[:, :2] - position[:2], axis=1)
    floor = points[
        (radius > 0.4)
        & (radius < 2.0)
        & (points[:, 2] > position[2] - 0.5)
        & (points[:, 2] < position[2] - 0.1)
    ]
    if len(floor) < 80:
        return None
    design = np.column_stack((floor[:, :2] - position[:2], np.ones(len(floor))))
    keep = np.ones(len(floor), dtype=bool)
    for _ in range(4):
        plane, _, rank, _ = np.linalg.lstsq(design[keep], floor[keep, 2], rcond=None)
        if rank < 3:
            return None
        error = abs(design @ plane - floor[:, 2])
        keep = error < max(0.025, float(np.quantile(error, 0.7)))
    plane[2] -= plane[0] * position[0] + plane[1] * position[1]
    return plane


def flat_ground_error(points, position):
    """Validate registered floor geometry within this flat-floor navigation mode."""
    plane = fit_ground_plane(points, position)
    if plane is None:
        return None
    if math.hypot(*plane[:2]) > math.tan(math.radians(8)):
        return 'registered ground exceeds the flat-floor navigation envelope'
    return None


class GroundGrid:
    def __init__(
        self,
        cell_m=0.10,
        clearance_m=0.40,
        side_clearance_m=None,
        obstacle_height_min_m=-0.30,
        obstacle_height_max_m=0.30,
        ground_clearance_m=None,
        footprint_mode='rectangle',
    ):
        if not 0.05 <= cell_m <= 0.20 or not 0.35 <= clearance_m <= 0.65:
            raise ValueError('invalid ground grid resolution or clearance')
        self.cell_m, self.clearance_m = cell_m, clearance_m
        if side_clearance_m is not None and not 0.05 <= side_clearance_m <= 0.30:
            raise ValueError('invalid Go2 side clearance')
        self.side_clearance_m = side_clearance_m
        if footprint_mode not in ('rectangle', 'rounded') or (
            footprint_mode == 'rounded' and side_clearance_m is None
        ):
            raise ValueError('invalid Go2 footprint mode')
        self.footprint_mode = footprint_mode
        if (
            not all(
                type(v) in (int, float) and math.isfinite(v)
                for v in (obstacle_height_min_m, obstacle_height_max_m)
            )
            or not -1 <= obstacle_height_min_m < obstacle_height_max_m <= 1
        ):
            raise ValueError('invalid Go2 body-relative obstacle height interval')
        if ground_clearance_m is not None and (
            type(ground_clearance_m) not in (int, float) or not 0 <= ground_clearance_m <= 0.05
        ):
            raise ValueError('invalid Go2 ground clearance filter')
        self.obstacle_height_min_m = obstacle_height_min_m
        self.obstacle_height_max_m = obstacle_height_max_m
        self.ground_clearance_m = ground_clearance_m
        self.ground_plane = None
        self.ground_plane_at = -math.inf
        self.height_filter = {}
        self.free, self.occupied = set(), set()
        self._evidence = {}
        self.hit_sources = {}
        self.context = None
        self.stamp = 0
        self.generation = 0
        self.accepted_at = -math.inf
        self.rejected_scans = 0
        self.rejected_stamp = None
        self.warning = None
        self._cache = None
        radius = math.ceil(clearance_m / cell_m) + 1
        self.margin = tuple(
            (x, y)
            for x in range(-radius, radius + 1)
            for y in range(-radius, radius + 1)
            if math.hypot(max(0, abs(x) - 0.5), max(0, abs(y) - 0.5)) * cell_m <= clearance_m
        )

    def cell(self, point):
        return tuple(math.floor(float(v) / self.cell_m) for v in point[:2])

    def snapshot(self):
        result = copy.copy(self)
        result.free = self.free.copy()
        result.occupied = self.occupied.copy()
        result._evidence = self._evidence.copy()
        result.hit_sources = self.hit_sources.copy()
        result.height_filter = self.height_filter.copy()
        result._cache = None
        return result

    def center(self, cell):
        return tuple((v + 0.5) * self.cell_m for v in cell)

    def mark_support(self, position):
        """Keep the current measured support footprint, including between scan poses."""
        cells = self.support_cells(position)
        if cells - self.free:
            self.free.update(cells)
            self._cache = None

    def footprint_diagnostics(self, position, heading=None, *, physical=False):
        # A circular support envelope covers every heading, so a nearby flank
        # obstacle can lie inside it without touching the current body. When
        # pose is known, use the same buffered body as motion collision checks.
        footprint = (
            self.swept_cells(position, position, heading, physical=physical)
            if heading is not None and self.side_clearance_m is not None
            else self.support_cells(position)
        )
        return dict(unknown_cells=len(footprint - self.free), occupied_cells=len(footprint & self.occupied))

    def support_sources(self, position, heading):
        """Explain grid overlap at rest. The recorded endpoint is only one sample per voxel."""
        cells = self.swept_cells(position, position, heading, physical=True) & self.occupied
        c, s = math.cos(heading), math.sin(heading)
        samples = []
        for key, source in self.hit_sources.items():
            if key[:2] not in cells:
                continue
            point = source['point']
            dx, dy = point[0] - position[0], point[1] - position[1]
            x, y = c * dx + s * dy, -s * dx + c * dy
            samples.append(
                dict(
                    voxel=list(key),
                    stamp_s=source['stamp_s'],
                    point=point,
                    body_xy_m=[x, y],
                    endpoint_inside=abs(x) <= 0.35 and abs(y) <= 0.155,
                    weight=self._evidence.get(key),
                )
            )
        return dict(overlapping_cells=sorted(cells), samples=samples[:32], omitted=max(0, len(samples) - 32))

    def support_cells(self, position):
        # A sub-cell pose can differ from its cell centre by up to 3.5 cm.
        # Centre the measured support on the pose, not on that rounded centre.
        radius = self.clearance_m
        lo = self.cell((position[0] - radius, position[1] - radius))
        hi = self.cell((position[0] + radius, position[1] + radius))
        ix, iy = np.ogrid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
        dx = np.maximum(0, abs((ix + 0.5) * self.cell_m - position[0]) - self.cell_m / 2)
        dy = np.maximum(0, abs((iy + 0.5) * self.cell_m - position[1]) - self.cell_m / 2)
        cells = np.argwhere(dx * dx + dy * dy <= radius * radius + 1e-12) + lo
        return set(map(tuple, cells.tolist()))

    def restore_late_hits(self, hits, context, stamp):
        """Insert delayed obstacles once, without ray carving or advancing scan freshness."""
        if not hits or self.context not in (None, context):
            return
        for hit in hits:
            if hit['epoch'] != context[2] or not self.stamp < hit['stamp_s'] < stamp:
                continue
            for point in hit['points']:
                cell = tuple(math.floor(x / self.cell_m) for x in point)
                if self.hit_sources.get(cell, {}).get('stamp_s', 0) >= hit['stamp_s']:
                    continue
                self._evidence[cell] = min(5, self._evidence.get(cell, 0) + 2)
                self.hit_sources[cell] = dict(
                    point=point,
                    stamp_s=hit['stamp_s'],
                    position=hit['position'],
                    heading=hit['heading'],
                    body_z=hit['position'][2],
                    delayed=True,
                )
                self.occupied.add(cell[:2])
                self._cache = None

    def update(self, scan):
        c = scan.get('context') or {}
        context = (c.get('session'), c.get('frame'), c.get('epoch'))
        if scan.get('status') != 'ready' or not context[0] or not context[1]:
            raise ValueError('ground navigation requires a fresh registered scan')
        if self.context is not None and self.context != context:
            raise ValueError('ground navigation localization changed')
        if scan.get('stamp_s', 0) <= self.stamp:
            return
        points = np.asarray(scan['points'], dtype=float).reshape(-1, 3)
        raw_count = len(points)
        points = points[np.any(points != 0, axis=1)]
        origin = np.asarray(scan['origin'], dtype=float)
        z = float(scan['position'][2])
        if len(points) < 32 or not np.isfinite(points).all() or not np.isfinite(origin).all():
            raise ValueError('invalid ground navigation scan')
        plane = fit_ground_plane(points, scan['position'])
        fit_plane_fresh = plane is not None
        warning = None
        if plane is not None and math.hypot(*plane[:2]) > math.tan(math.radians(8)):
            warning = 'registered ground exceeds the flat-floor navigation envelope'
        if self.ground_clearance_m is not None and plane is None:
            if scan['stamp_s'] - self.ground_plane_at <= 2.0:
                plane = self.ground_plane
            else:
                warning = 'ground filter requires an observed floor plane'
        if warning:
            if self.rejected_stamp != scan['stamp_s']:
                self.rejected_scans += 1
            self.rejected_stamp, self.warning = scan['stamp_s'], warning
            return False
        # The requested interval is centred on registered body height. A separate
        # floor fit is essential: standing height minus 30 cm can include the floor.
        low, high = z + self.obstacle_height_min_m, z + self.obstacle_height_max_m
        band = (points[:, 2] >= low) & (points[:, 2] <= high)
        ground = np.zeros(len(points), dtype=bool)
        if self.ground_clearance_m is not None:
            ground_z = points[:, :2] @ plane[:2] + plane[2]
            ground = points[:, 2] - ground_z <= self.ground_clearance_m
        if plane is not None:
            self.ground_plane = plane.copy()
            if self.ground_plane_at == -math.inf or fit_plane_fresh:
                self.ground_plane_at = scan['stamp_s']
        self.height_filter = dict(
            body_z_m=z,
            ray_origin_m=origin.tolist(),
            min_z_m=low,
            max_z_m=high,
            raw_points=raw_count,
            invalid_zero_points=raw_count - len(points),
            valid_points=len(points),
            outside_band_points=int((~band).sum()),
            ground_points=int((band & ground).sum()),
            obstacle_points=int((band & ~ground).sum()),
            ground_plane=self.ground_plane.tolist() if self.ground_plane is not None else None,
        )
        self.restore_late_hits(scan.get('late_obstacles'), context, scan['stamp_s'])
        obstacles = points[band & ~ground]
        obstacle_cells = list(map(tuple, np.floor(obstacles / self.cell_m).astype(int).tolist()))
        hit_samples = dict(zip(obstacle_cells, obstacles.tolist()))
        hit_cells = set(hit_samples)
        rays = points[:: max(1, math.ceil(len(points) / 1800))] - origin
        distance = np.linalg.norm(rays, axis=1)
        keep = distance > 0.1
        rays, distance = rays[keep], distance[keep]
        # Interpolate real 3-D free rays and retain only the body-height band.
        steps = max(1, math.ceil(min(5.0, float(distance.max(initial=0))) / (0.7 * self.cell_m)))
        t = np.arange(steps) * (0.7 * self.cell_m)
        sample = origin + rays[:, None, :] * (t[None, :] / distance[:, None])[:, :, None]
        valid = (t[None, :] < distance[:, None] - self.cell_m) & (t[None, :] < 5.0)
        # Exact near-field intersections remove persistent margin ghosts. Farther
        # cells use conservative ray samples, keeping map updates bounded on ARM.
        free_3d = ray_cells(sample[valid], self.cell_m)
        free_3d &= self._evidence.keys() - hit_cells
        ox, oy, oz = map(float, origin)
        spacing = self.cell_m
        near = {
            (x, y, z)
            for x, y, z in self._evidence.keys() - hit_cells - free_3d
            if ((x + 0.5) * spacing - ox) ** 2
            + ((y + 0.5) * spacing - oy) ** 2
            + ((z + 0.5) * spacing - oz) ** 2
            < 1.6**2
        }
        free_3d |= visible_free_voxels(near, origin, rays, distance, self.cell_m)
        self.height_filter['observed_free_evidence_voxels'] = len(free_3d)
        # A return blocks immediately. Independent later free rays can clear that
        # same 3-D voxel; rays passing above a low obstacle cannot clear it.
        for cell in free_3d:
            value = self._evidence[cell] - 1
            if value <= 0:
                del self._evidence[cell]
                self.hit_sources.pop(cell, None)
            else:
                self._evidence[cell] = value
        for cell in hit_cells:
            self._evidence[cell] = min(5, self._evidence.get(cell, 0) + 2)
            self.hit_sources[cell] = dict(
                stamp_s=scan['stamp_s'],
                point=hit_samples[cell],
                position=list(scan['position']),
                ray_origin_m=origin.tolist(),
                heading=scan.get('heading'),
                body_z=z,
                obstacle_z_min=low,
                obstacle_z_max=high,
            )
            if math.dist(hit_samples[cell], scan['position']) <= 0.65:
                self.hit_sources[cell].update(
                    pose_quaternion=scan.get('pose_quaternion'),
                    self_filter=scan.get('self_filter'),
                )
        self.occupied = {(cell[0], cell[1]) for cell in self._evidence}
        valid &= (sample[:, :, 2] >= low) & (sample[:, :, 2] <= high)
        self.free.update(ray_cells(sample[:, :, :2][valid], self.cell_m))
        # The current support footprint is known occupied by this robot itself.
        self.mark_support(scan['position'])
        if len(self.free) + len(self.occupied) > 180000:
            raise ValueError('ground navigation grid capacity reached')
        self.context, self.stamp = context, scan['stamp_s']
        self.accepted_at = time.monotonic()
        self.warning = None
        self.generation += 1
        self._cache = None

    def allowed(self):
        if self._cache is None:
            if not self.free:
                self._cache = set()
                return self._cache
            cells = np.array(list(self.free), dtype=np.int64)
            lower, upper = cells.min(axis=0), cells.max(axis=0)
            size = upper - lower + 1
            pad = max(max(abs(dx), abs(dy)) for dx, dy in self.margin)
            observed = np.zeros(tuple(size + 2 * pad), dtype=bool)
            ij = cells - lower + pad
            observed[ij[:, 0], ij[:, 1]] = True
            if self.occupied:
                obstacles = np.array(list(self.occupied), dtype=np.int64) - lower + pad
                inside = ((obstacles >= 0) & (obstacles < size + 2 * pad)).all(axis=1)
                obstacles = obstacles[inside]
                observed[obstacles[:, 0], obstacles[:, 1]] = False
            valid = np.ones(tuple(size), dtype=bool)
            # The same full-footprint erosion, using array slices so planning
            # cannot spend seconds building millions of Python neighbour tuples.
            for dx, dy in self.margin:
                valid &= observed[pad + dx : pad + dx + size[0], pad + dy : pad + dy + size[1]]
            self._cache = set(map(tuple, (np.argwhere(valid) + lower).tolist()))
        return self._cache

    def _clear(self, cell):
        if self._cache is not None:
            return cell in self._cache
        x, y = cell
        for dx, dy in self.margin:
            point = x + dx, y + dy
            if point not in self.free or point in self.occupied:
                return False
        return True

    def segment_clear(self, start, end):
        # Check only the swept footprint during control. Build the whole
        # traversability map only for an actual detour or viewpoint search.
        n = max(1, math.ceil(math.dist(start[:2], end[:2]) / (0.35 * self.cell_m)))
        cells = {
            self.cell((start[0] + (end[0] - start[0]) * i / n, start[1] + (end[1] - start[1]) * i / n))
            for i in range(n + 1)
        }
        return all(self._clear(cell) for cell in cells)

    def swept_cells(self, start, end, heading, extra=0.0, *, physical=False):
        """Intersect the translated Go2 rectangle with full grid squares.

        The separating axes of the swept polygon and a cell are the two
        body axes, the two grid axes and the normal of the translation.
        Keep both flanks clear, including when walking diagonally.
        """
        length = max(self.clearance_m, 0.40) + extra
        width = 0.155 + (self.side_clearance_m or 0) + extra
        c, s = math.cos(heading), math.sin(heading)
        dx, dy = end[0] - start[0], end[1] - start[1]
        rounded = self.footprint_mode == 'rounded'
        core_length = max(0.35, max(self.clearance_m, 0.40) - self.side_clearance_m) if rounded else length
        core_width = 0.155 if rounded else width
        margin = self.side_clearance_m + extra if rounded else 0.0
        if physical:
            rounded = True
            core_length, core_width, margin = 0.35, 0.155, extra
        radius = math.hypot(core_length, core_width) + margin
        lo = self.cell([min(a, b) - radius for a, b in zip(start[:2], end[:2])])
        hi = self.cell([max(a, b) + radius for a, b in zip(start[:2], end[:2])])
        ix, iy = np.ogrid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
        x = (ix + 0.5) * self.cell_m - start[0] - dx / 2
        y = (iy + 0.5) * self.cell_m - start[1] - dy / 2
        overlap = np.ones((ix.size, iy.size), dtype=bool)
        axes = [(1, 0), (0, 1), (c, s), (-s, c), (-dy, dx)]
        if rounded:
            # Supporting half-planes form an OUTER approximation to the body
            # rectangle plus a clearance disk, including every cell square.
            axes += [
                (math.cos(heading + i * math.pi / 16), math.sin(heading + i * math.pi / 16))
                for i in range(16)
            ]
        for u, v in axes:
            if u == v == 0:
                continue
            span = core_length * abs(c * u + s * v) + core_width * abs(c * v - s * u)
            span += margin * math.hypot(u, v)
            span += (abs(dx * u + dy * v) + self.cell_m * (abs(u) + abs(v))) / 2
            overlap &= abs(x * u + y * v) < span
        return set(map(tuple, (np.argwhere(overlap) + lo).tolist()))

    def turn_radius(self):
        if self.footprint_mode == 'rounded':
            length = max(0.35, max(self.clearance_m, 0.40) - self.side_clearance_m)
            return math.hypot(length, 0.155) + self.side_clearance_m
        return math.hypot(max(self.clearance_m, 0.40), 0.155 + (self.side_clearance_m or 0))

    def pivot_cells(self, position, start_heading, end_heading, extra=0.0, *, physical=False):
        """Union of short continuous sweep hulls; retain concave gaps on a long turn."""
        steps = max(1, math.ceil(abs(end_heading - start_heading) / math.radians(3)))
        cells = set()
        for i in range(steps):
            a = start_heading + (end_heading - start_heading) * i / steps
            b = start_heading + (end_heading - start_heading) * (i + 1) / steps
            cells.update(self._pivot_hull_cells(position, a, b, extra, physical=physical))
        return cells

    def _pivot_hull_cells(self, position, start_heading, end_heading, extra=0.0, *, physical=False):
        """Outer supporting half-planes of the exact continuous short yaw sweep."""
        if physical:
            length, width, margin = 0.35, 0.155, extra
        elif self.footprint_mode == 'rounded':
            length = max(0.35, max(self.clearance_m, 0.40) - self.side_clearance_m)
            width, margin = 0.155, self.side_clearance_m + extra
        else:
            length, width, margin = (
                max(self.clearance_m, 0.40) + extra,
                0.155 + (self.side_clearance_m or 0) + extra,
                0.0,
            )
        core_radius = math.hypot(length, width)
        radius = core_radius + margin
        lo = self.cell((position[0] - radius, position[1] - radius))
        hi = self.cell((position[0] + radius, position[1] + radius))
        ix, iy = np.ogrid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
        x = (ix + 0.5) * self.cell_m - position[0]
        y = (iy + 0.5) * self.cell_m - position[1]
        dx = np.maximum(0, abs(x) - self.cell_m / 2)
        dy = np.maximum(0, abs(y) - self.cell_m / 2)
        mask = dx * dx + dy * dy <= radius * radius + 1e-12
        lower, upper = sorted((start_heading, end_heading))
        corner_angles = [math.atan2(b * width, a * length) for a in (-1, 1) for b in (-1, 1)]
        axes = [i * math.pi / 32 for i in range(32)] + [
            start_heading,
            end_heading,
            start_heading + math.pi / 2,
            end_heading + math.pi / 2,
        ]
        for phi in axes:
            support = max(
                length * abs(math.cos(theta - phi)) + width * abs(math.sin(theta - phi))
                for theta in (lower, upper)
            )
            for corner in corner_angles:
                peak = phi - corner
                peak += math.ceil((lower - peak) / math.tau) * math.tau
                if peak <= upper + 1e-12:
                    support = core_radius
                    break
            u, v = math.cos(phi), math.sin(phi)
            mask &= abs(x * u + y * v) <= support + margin + self.cell_m * (abs(u) + abs(v)) / 2 + 1e-12
        return set(map(tuple, (np.argwhere(mask) + lo).tolist()))

    def swept_clear(self, start, end, heading, extra=0.0, *, allow_receding=False):
        if self.side_clearance_m is None:
            return self.segment_clear(start, end)
        cells = self.swept_cells(start, end, heading, extra)
        c, s = math.cos(heading), math.sin(heading)
        dx, dy = end[0] - start[0], end[1] - start[1]
        if not cells.isdisjoint(self.occupied):
            return False
        unknown = cells - self.free
        if not unknown:
            return True
        # The blind strip *behind* the physical tail cannot be entered
        # on a forward translation. Do not add it to observed free space.
        # Still require all known obstacles outside the entire buffer.
        if (extra and not allow_receding) or dx * c + dy * s <= 0:
            return False
        half = self.cell_m / 2
        for x, y in map(self.center, unknown):
            x, y = x - start[0], y - start[1]
            # All points in the square must be behind us and receding.
            rear = x * c + y * s + half * (abs(c) + abs(s))
            if rear >= 0 or x * dx + y * dy + half * (abs(dx) + abs(dy)) >= 0:
                return False
            lateral_near = max(0.0, abs(-x * s + y * c) - half * (abs(c) + abs(s)))
            if rear >= -0.35 and lateral_near <= 0.155:
                return False
        return True

    def arc_clear(self, position, heading, velocity, duration, region=None):
        """Check the body sweep for a constant body-frame twist after ramping."""
        vx, vy, yaw_rate = velocity
        speed = math.hypot(vx, vy)
        # A complete observed pivot disk is already an exact bound for every
        # angle; discretization padding must not protrude beyond that disk.
        if not speed and yaw_rate and inside_region(position, region) and self.turn_clear(position):
            return True
        if not speed and not yaw_rate:
            return inside_region(position, region) and self.swept_clear(position, position, heading)
        if not speed:
            cells = self.pivot_cells(position, heading, heading + yaw_rate * duration)
            return inside_region(position, region) and not cells & self.occupied and not cells - self.free
        angle = yaw_rate * duration
        steps = (
            max(
                1,
                math.ceil(abs(angle) / math.radians(3 if self.footprint_mode == 'rounded' else 6)),
                math.ceil(speed * duration / 0.08),
            )
            if angle
            else 1
        )
        da, dt = angle / steps, duration / steps
        # Integrate each arc exactly. The mid-heading rectangle is enlarged
        # by a bound on corner rotation and centreline deviation from the chord.
        chord_dt = dt * (math.sin(da / 2) / (da / 2) if da else 1.0)
        radius = self.turn_radius()
        padding = abs(da) * (radius / 2 + speed * dt / 8)
        length = max(self.clearance_m, 0.40)
        width = 0.155 + (self.side_clearance_m or 0)
        # Allow the existing receding rear strip on a gentle forward arc only
        # when every buffered corner advances throughout the complete arc.
        turn = abs(angle)
        receding = turn < math.pi / 2 and vx * math.cos(turn) - abs(vy) * math.sin(turn) > abs(yaw_rate) * (
            width + length * math.sin(turn)
        )
        p = position[:2]
        for i in range(steps):
            mid = heading + (i + 0.5) * da
            c, s = math.cos(mid), math.sin(mid)
            q = p[0] + chord_dt * (c * vx - s * vy), p[1] + chord_dt * (s * vx + c * vy)
            if not inside_region(q, region) or not self.swept_clear(
                p, q, mid, padding, allow_receding=receding
            ):
                return False
            p = q
        return True

    def turn_toward_corridor(self, start, heading, goal, region=None):
        """Find a bounded car-style scan turn with a checked outgoing corridor.

        A blocked full pivot circle need not block a clockwise-only corner.
        Check every buffered rectangle along the intended yaw sweep instead.
        """
        if not inside_region(start, region) or not inside_region(goal, region):
            raise ValueError('outside Go2 exploration region')
        delta = math.remainder(math.atan2(goal[1] - start[1], goal[0] - start[0]) - heading, math.tau)
        preferred = -1 if delta < 0 else 1
        offsets = [max(-math.pi / 2, min(math.pi / 2, delta))]
        offsets += [preferred * math.radians(deg) for deg in (15, 30, 45, 60, 90)]
        offsets += [-preferred * math.radians(deg) for deg in (15, 30, 45, 60, 90)]
        seen = set()
        deadline = time.monotonic() + 0.35
        for offset in offsets:
            if time.monotonic() > deadline:
                break
            key = round(offset, 6)
            if abs(offset) < math.radians(5) or key in seen:
                continue
            seen.add(key)
            if not self.arc_clear(start, heading, (0, 0, offset), 1, region):
                continue
            yaw = heading + offset
            try:
                route = self.rolling_route(start, yaw, goal, region, differential=True)
            except ValueError:
                continue
            first = math.atan2(route[0][1] - start[1], route[0][0] - start[0])
            if abs(math.remainder(first - yaw, math.tau)) <= math.radians(55):
                return yaw
        return None

    def turn_clear(self, position, extra=0.0):
        """A pivot sweeps the corners, even if either flank is open."""
        if self.side_clearance_m is None:
            return self._clear(self.cell(position))
        radius = self.turn_radius() + max(0.0, extra)
        cx, cy = self.cell(position)
        n = math.ceil(radius / self.cell_m)
        for i in range(cx - n, cx + n + 1):
            for j in range(cy - n, cy + n + 1):
                if (i, j) in self.free and (i, j) not in self.occupied:
                    continue
                x, y = self.center((i, j))
                if (
                    math.hypot(
                        max(0, abs(x - position[0]) - self.cell_m / 2),
                        max(0, abs(y - position[1]) - self.cell_m / 2),
                    )
                    < radius
                ):
                    return False
        return True

    def plan(self, start, goal, max_length_m=8.0, *, fixed_heading=None, region=None):
        if not inside_region(start, region) or not inside_region(goal, region):
            raise ValueError('outside Go2 exploration region')

        def traversable(p, q):
            if fixed_heading is None:
                return self.segment_clear(p, q)
            return self.swept_clear(p, q, fixed_heading)

        if traversable(start, goal):
            if math.dist(start[:2], goal[:2]) > max_length_m:
                raise ValueError('ground path exceeds distance budget')
            return [tuple(goal[:2])]
        a, b = self.cell(start), self.cell(goal)
        if not self._clear(a):
            raise NoStartSpace('ground start lacks observed footprint clearance')
        if not self._clear(b):
            raise ValueError('ground goal lacks observed footprint clearance')
        allowed = self.allowed()
        if region is not None:
            allowed = {cell for cell in allowed if inside_region(self.center(cell), region)}
            allowed.update((a, b))
        queue = [(0.0, a)]
        cost, previous = {a: 0.0}, {}
        while queue:
            _, current = heapq.heappop(queue)
            if current == b:
                break
            if len(cost) > 50000:
                raise ValueError('ground path search capacity reached')
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nxt = current[0] + dx, current[1] + dy
                if nxt not in allowed or (
                    dx
                    and dy
                    and (
                        (current[0] + dx, current[1]) not in allowed
                        or (current[0], current[1] + dy) not in allowed
                    )
                ):
                    continue
                value = cost[current] + math.hypot(dx, dy) * self.cell_m
                if value <= max_length_m and value < cost.get(nxt, math.inf):
                    cost[nxt], previous[nxt] = value, current
                    heapq.heappush(queue, (value + math.dist(nxt, b) * self.cell_m, nxt))
        if b not in cost:
            raise NoGroundPath('no ground path through observed free space')
        cells, cursor = [b], b
        while cursor != a:
            cursor = previous[cursor]
            cells.append(cursor)
        points = [tuple(start[:2]), *(self.center(cell) for cell in reversed(cells[:-1]))]
        points[-1] = tuple(goal[:2])
        route, index = [], 0
        while index < len(points) - 1:
            nxt = index + 1
            for candidate in range(index + 2, len(points)):
                if not traversable(points[index], points[candidate]):
                    break
                nxt = candidate
            if not traversable(points[index], points[nxt]):
                raise NoGroundPath('no ground path through observed free space')
            route.append(points[nxt])
            index = nxt
        if sum(math.dist(x, y) for x, y in zip([start[:2], *route], route)) > max_length_m:
            raise ValueError('ground path exceeds distance budget')
        return route

    def check_destination(self, start, goal, heading=None, *, approach=False):
        """Distant edge hits forbid arrival but can still allow a better viewpoint."""
        occupied = (
            self.footprint_diagnostics(goal)['occupied_cells']
            if heading is None
            else bool(self.swept_cells(goal, goal, heading) & self.occupied)
        )
        if not occupied:
            return
        # Rolling navigation may approach through independently observed free
        # space to reobserve a distant target. Its occupancy still blocks every
        # sweep and prevents a complete path or arrival at that target.
        if approach and (math.dist(start[:2], goal[:2]) > 1.05 or self.cell(goal) not in self.occupied):
            return
        if self.cell(goal) in self.occupied or math.dist(start[:2], goal[:2]) <= 1.05:
            raise DestinationOccupied('Go2 destination is occupied')

    def destination_evidence(self, goal, heading=None):
        if heading is None:
            x, y = self.cell(goal)
            cells = {(x + dx, y + dy) for dx, dy in self.margin}
        else:
            cells = self.swept_cells(goal, goal, heading)
        evidence = [
            dict(voxel=list(cell), weight=weight, source=self.hit_sources.get(cell))
            for cell, weight in self._evidence.items()
            if cell[:2] in cells
        ]
        evidence.sort(key=lambda item: (item['source'] or {}).get('stamp_s', 0), reverse=True)
        return dict(
            occupied_cells=sorted(cells & self.occupied),
            samples=evidence[:16],
            omitted_samples=max(0, len(evidence) - 16),
        )

    def corner_path(self, start, heading, goal, region=None):
        """Reach a turn pocket by rounding a corner in two observed segments."""
        if not inside_region(start, region) or not inside_region(goal, region):
            raise ValueError('outside Go2 exploration region')
        self.check_destination(start, goal)
        distance = math.dist(start[:2], goal[:2])
        if (
            distance < 0.5
            or (goal[0] - start[0]) * math.cos(heading) + (goal[1] - start[1]) * math.sin(heading) < 0
        ):
            return None
        for offset in (44, 40, 36, 32, 28):
            for side in (-1, 1):
                a = heading + side * math.radians(offset)
                via = start[0] + 0.24 * math.cos(a), start[1] + 0.24 * math.sin(a)
                if not (
                    inside_region(via, region)
                    and self.turn_clear(via, 0.02)
                    and self.swept_clear(start, via, heading)
                ):
                    continue
                for angle in (60, 55, 50, 45):
                    b = heading + side * math.radians(angle)
                    for length in (0.40, 0.35, 0.30, 0.25):
                        p = via[0] + length * math.cos(b), via[1] + length * math.sin(b)
                        if (
                            math.dist(p, goal[:2]) + 0.12 <= distance
                            and inside_region(p, region)
                            and self.turn_clear(p, 0.06)
                            and self.swept_clear(via, p, heading)
                        ):
                            return [via, p]
        return None

    def turn_entry(self, start, heading, goal, region=None, *, differential=False):
        """Find space to face a rear goal or a blind corner without clipping it."""
        if not inside_region(start, region) or not inside_region(goal, region):
            raise ValueError('outside Go2 exploration region')
        self.check_destination(
            start, goal, goal[2] if differential and len(goal) > 2 else None, approach=differential
        )
        if differential and not self.turn_clear(start):
            bearing = math.atan2(goal[1] - start[1], goal[0] - start[0])
            if math.dist(start[:2], goal[:2]) >= 0.5 and abs(
                math.remainder(bearing - heading, math.tau)
            ) < math.radians(55):
                try:
                    self.rolling_route(start, heading, goal, region, differential=True)
                    return None
                except ValueError:
                    pass
            # A car cannot execute the diagonal fixed-yaw approaches below.
            # Reach a visible turn pocket by driving along its current axis.
            for sign in (1, -1):
                for distance in (0.30, 0.25, 0.20, 0.15, 0.10, 0.40, 0.50, 0.65, 0.90):
                    p = (
                        start[0] + sign * distance * math.cos(heading),
                        start[1] + sign * distance * math.sin(heading),
                    )
                    if (
                        inside_region(p, region)
                        and self.turn_clear(p)
                        and self.swept_clear(start, p, heading)
                    ):
                        return p
            raise NoTurnSpace('Go2 has no observed forward or reverse turn approach')
        dx, dy = goal[0] - start[0], goal[1] - start[1]
        c, s = math.cos(heading), math.sin(heading)
        if math.hypot(dx, dy) < 0.5 and self.turn_clear(start):
            return None
        ahead = dx * c + dy * s >= 0
        if ahead:
            try:
                first = self.rolling_route(start, heading, goal, region)[0]
                bearing = math.atan2(first[1] - start[1], first[0] - start[0])
                if self.turn_clear(start) or abs(math.remainder(bearing - heading, math.tau)) < 0.075:
                    return None
            except ValueError:
                # A short scan turn can expose the lateral exit of a corner.
                pass
        # A visible gap can be diagonal even when the goal lies straight
        # ahead. Use a checked fixed-yaw translation to reach the gap before
        # steering, including when there is no room to pivot here.
        if ahead:
            candidates = []
            for offset in range(-64, 65, 2):
                angle = heading + math.radians(offset)
                for d in (0.65, 0.55, 0.45, 0.35):
                    p = start[0] + d * math.cos(angle), start[1] + d * math.sin(angle)
                    gain = math.hypot(dx, dy) - math.dist(p, goal[:2])
                    if (
                        gain >= 0.12
                        and inside_region(p, region)
                        and self.turn_clear(p, 0.06)
                        and self.swept_clear(start, p, heading)
                    ):
                        # In a tight corner a mostly forward command can stall
                        # against the avoidance service. Prefer a wider pocket
                        # and a distinct lateral component over a few cm of gain.
                        width = self.turn_clear(p, 0.12)
                        lateral = min(1.0, abs(math.sin(math.radians(offset))) / 0.78)
                        candidates.append((gain + 0.15 * width + 0.32 * lateral**3, p))
                        if width:
                            break
            if candidates:
                return max(candidates)[1]
        if self.turn_clear(start):
            return tuple(start[:2])
        # Do not advance into unknown space to resolve the rear blind strip.
        # Entire approach, including the turn footprint, must be observed.
        # Select a stable pocket instead of turning at the first clear
        # centimetre. A small lateral offset may leave more room to settle.
        for d in (0.30, 0.25, 0.20, 0.15):
            for offsets in ((0, -15, 15), (-55, 55, -60, 60), (-30, 30, -45, 45)):
                candidates = []
                for offset in offsets:
                    angle = heading + math.radians(offset)
                    p = start[0] + d * math.cos(angle), start[1] + d * math.sin(angle)
                    if (
                        inside_region(p, region)
                        and self.turn_clear(p, 0.06)
                        and self.swept_clear(start, p, heading)
                    ):
                        candidates.append((self.turn_clear(p, 0.10), -math.dist(p, goal[:2]), p))
                if candidates:
                    return max(candidates)[-1]
        raise NoTurnSpace('Go2 cannot safely turn toward the goal')

    def rolling_route(self, start, heading, goal, region=None, *, differential=False, max_path_length_m=8.0):
        """Plan to the real goal or extend through a visible, reachable corridor."""
        if not inside_region(start, region) or not inside_region(goal, region):
            raise ValueError('outside Go2 exploration region')
        self.check_destination(
            start, goal, goal[2] if differential and len(goal) > 2 else None, approach=True
        )
        if differential:
            bearing = math.atan2(goal[1] - start[1], goal[0] - start[0])
            if (
                abs(math.remainder(bearing - heading, math.tau)) < 0.16
                and self.swept_clear(start, goal, heading)
                and self.swept_clear(goal, goal, goal[2] if len(goal) > 2 else heading)
            ):
                return [tuple(goal[:2])]
        if self._clear(self.cell(goal)):
            try:
                return self.plan(start, goal, max_length_m=max_path_length_m, region=region)
            except (NoGroundPath, NoStartSpace):
                pass
        distance = math.dist(start[:2], goal[:2])
        bearing = math.atan2(goal[1] - start[1], goal[0] - start[0])
        candidates = []
        # With a blind rear corner only a straight, receding approach is valid.
        pivot = self.turn_clear(start)
        offsets = range(-70, 71, 10) if pivot else (range(-35, 36, 5) if differential else (0,))
        for offset in offsets:
            a = bearing + math.radians(offset) if pivot else heading + math.radians(offset)
            turn = abs(math.remainder(a - heading, math.tau))
            if turn >= math.pi / 2:
                continue
            for length in (1.65, 1.4, 1.15, 0.90, 0.70, 0.50, 0.35):
                if length >= distance or (not pivot and length > 0.90):
                    continue
                p = start[0] + length * math.cos(a), start[1] + length * math.sin(a)
                gain = distance - math.dist(p, goal[:2])
                endpoint_clear = (
                    self.swept_clear(p, p, heading) if differential else self._clear(self.cell(p))
                )
                if gain < 0.20 or not inside_region(p, region) or not endpoint_clear:
                    continue
                if not self.swept_clear(start, p, heading):
                    continue
                if not differential and pivot and not self.segment_clear(start, p):
                    continue
                margin = self.swept_clear(start, p, a, 0.15)
                score = gain - 0.18 * turn + 0.2 * margin + 0.1 * self.turn_clear(p)
                candidates.append((score, p))
                break
        if not candidates and pivot:
            # A lateral step need not reduce range if it clears a known
            # obstruction. Unknown cells may never be used for the step.
            for side in (-1, 1):
                for length in (0.45, 0.65, 0.85, 1.05):
                    a = bearing + side * math.pi / 2
                    p = start[0] + length * math.cos(a), start[1] + length * math.sin(a)
                    if (
                        not inside_region(p, region)
                        or not self.turn_clear(p)
                        or not self.segment_clear(start, p)
                        or not self.swept_clear(start, p, heading)
                    ):
                        continue
                    # Only accept an offset with an observed continuation toward
                    # the destination. Check both legs before leaving the route.
                    scale = min(1.0, (length + 0.30) / math.dist(p, goal[:2]))
                    q = tuple(p[i] + scale * (goal[i] - p[i]) for i in (0, 1))
                    if (
                        inside_region(q, region)
                        and self.segment_clear(p, q)
                        and math.dist(q, goal[:2]) + 0.20 < distance
                    ):
                        return [p, q]
        if not candidates:
            raise NoObservedCorridor('no observed Go2 corridor advancing toward goal')
        return [max(candidates)[1]]

    def viewpoints(self, start, visited=(), radius_m=1.5):
        candidates = []
        for cell in self.allowed():
            point = self.center(cell)
            distance = math.dist(start[:2], point)
            if not 0.65 <= distance <= radius_m or any(math.dist(point, old[:2]) < 0.6 for old in visited):
                continue
            unknown = sum(
                (cell[0] + dx * 7, cell[1] + dy * 7) not in self.free
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            candidates.append((unknown + distance * 0.2, point))
        for _, point in sorted(candidates, reverse=True)[:30]:
            try:
                self.plan(start, point, max_length_m=3.0)
            except ValueError:
                continue
            yield point
