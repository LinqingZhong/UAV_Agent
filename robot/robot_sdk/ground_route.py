"""Go2 map coordinates and coarse route guidance. The onboard planner checks each leg."""

from __future__ import annotations

import math

import numpy as np

from .go2.navigation import GroundGrid, NoStartSpace, inside_region
from .survey_map import CELL_M
from .survey_registration import apply, inverse


def new_grid(state):
    config = state.get('ground_grid') or {}
    low, high = config.get('obstacle_height_offsets_m', (-0.30, 0.30))
    return GroundGrid(
        side_clearance_m=config.get('side_clearance_m'),
        footprint_mode=config.get('footprint_mode', 'rectangle'),
        obstacle_height_min_m=low,
        obstacle_height_max_m=high,
        ground_clearance_m=config.get('ground_clearance_m'),
    )


def decode_grid(data):
    if not isinstance(data, dict) or data.get('cell_m') != 0.1:
        raise ValueError('无效的 Go2 地图分辨率')
    grid = GroundGrid()
    for key in ('free', 'occupied'):
        cells = data.get(key)
        if (
            not isinstance(cells, list)
            or len(cells) > 180000
            or any(
                not isinstance(cell, list)
                or len(cell) != 2
                or any(type(i) is not int or abs(i) > 10001 for i in cell)
                for cell in cells
            )
        ):
            raise ValueError('无效的 Go2 地面栅格')
        setattr(grid, key, set(map(tuple, cells)))
    if not grid.free or len(grid.free) + len(grid.occupied) > 180000:
        raise ValueError('Go2 地面栅格数量异常')
    return grid


def reference_grid(reference, height):
    if reference.ground is not None:
        return reference.ground
    # Older Go2 files contain only 3D rays. Do not project the floor into the obstacle band.
    grid = GroundGrid()
    level = math.floor(height / CELL_M)
    grid.free = {
        (2 * int(x) + i, 2 * int(y) + j)
        for x, y, z in reference.free
        if z == level
        for i in (0, 1)
        for j in (0, 1)
    }
    points = reference.points
    band = points[(points[:, 2] > height - 0.22) & (points[:, 2] < height + 0.35)]
    grid.occupied = set(map(tuple, np.floor(band[:, :2] / grid.cell_m).astype(int).tolist()))
    return grid


def forward_entry(grid, start, heading, limit, region=None):
    """Bridge only cell rounding at a measured start with a verified straight approach."""
    if grid.side_clearance_m is None or not inside_region(start, region):
        return None
    for i in range(1 + min(24, math.floor(limit * 40 + 1e-8))):
        d = i / 40
        p = start[0] + d * math.cos(heading), start[1] + d * math.sin(heading)
        if (
            not inside_region(p, region)
            or grid.footprint_diagnostics(p, heading)['occupied_cells']
            or grid.footprint_diagnostics(p)['unknown_cells']
        ):
            return None
        if d >= 0.30 and grid.cell(p) in grid.allowed() and grid.turn_clear(p):
            if grid.swept_clear(start, p, heading):
                return p, d
    return None


def plan_route(grid, start, target, *, heading=None):
    """Plan on complete observations, never the downsampled display."""
    if not grid or not grid.free:
        raise ValueError('等待有效的地面地图')
    if grid.cell(target) not in grid.free:
        raise ValueError('目标位置未观测')
    if grid.cell(target) in grid.occupied or not grid._clear(grid.cell(target)):
        raise ValueError('目标附近有障碍或缺少机身净空')
    # Bound dense erosion for sparse, potentially untrusted imported files.
    xs, ys = zip(*grid.free)
    if (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) > 4000000:
        raise ValueError('地图跨度过大，无法验证通行区域')
    try:
        return grid.plan(start, target, max_length_m=200.0)
    except NoStartSpace:
        if heading is None:
            raise
        entry = forward_entry(grid, start, heading, math.dist(start[:2], target[:2]))
        if entry is None:
            raise
        p, d = entry
        # A click still owns the endpoint. Only combine legs if the entire
        # translation is straight, observed and safe in the measured heading.
        dx, dy = target[0] - start[0], target[1] - start[1]
        if (
            math.hypot(dx, dy) <= 3.0
            and abs(math.remainder(math.atan2(dy, dx) - heading, math.tau)) < 1e-6
            and grid.swept_clear(start, target, heading)
            and grid.segment_clear(p, target)
        ):
            return [tuple(target[:2])]
        return [p, *grid.plan(p, target, max_length_m=200.0 - d)]


def next_leg(route, position, transform, *, limit=3.0):
    """Use the first straight part, retaining the actual clicked endpoint for replans."""
    start = apply(transform, position)
    point = route[0]
    fraction = min(1.0, limit / max(1e-6, math.dist(start[:2], point)))
    xy = start[:2] + (np.asarray(point) - start[:2]) * fraction
    return tuple(inverse(transform, [*xy, start[2]])[:2].tolist()), len(route) == 1 and fraction == 1.0
