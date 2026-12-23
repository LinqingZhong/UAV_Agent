"""Bounded escape from an already violated planning margin; never erase obstacles."""

import math
import time
from dataclasses import dataclass

import numpy as np

from .navigation import inside_region

BODY_MARGIN_M = 0.02
# A stopped robot can already violate the outer guard after braking. Only
# pre-existing margin cells may use this smaller reserve on a checked escape;
# new obstacles retain the full 2 cm reserve and the body is never exempted.
EXISTING_ESCAPE_MARGIN_M = 0.01
BRAKE_RESERVE_S = 0.25


def scan_turn_safe(grid, position, start, end, region=None):
    """The same clearance as an in-place recovery, with no occupied exceptions."""
    if not inside_region(position, region) or grid.side_clearance_m is None:
        return False
    body = grid.pivot_cells(position, start, end, BODY_MARGIN_M, physical=True)
    if body - grid.free or body & grid.occupied:
        return False
    return not grid.pivot_cells(position, start, end) & grid.occupied


def scan_turn(grid, position, heading, previous=()):
    """Choose a stationary observation toward an already measured exit."""
    choices = []
    for degrees in (45, -45, 60, -60, 75, -75, 90, -90, 30, -30):
        yaw = heading + math.radians(degrees)
        if any(abs(math.remainder(yaw - angle, math.tau)) < 0.35 for angle in previous):
            continue
        if not grid.swept_clear(position, position, yaw):
            continue
        for distance in (1.2, 0.9, 0.6, 0.4, 0.3):
            end = position[0] + distance * math.cos(yaw), position[1] + distance * math.sin(yaw)
            if grid.swept_clear(position, end, yaw):
                choices.append((distance, -abs(degrees), yaw))
                break
    for _, _, yaw in sorted(choices, reverse=True):
        if scan_turn_safe(grid, position, heading, yaw):
            return math.remainder(yaw, math.tau)
    return None


def body_gaps(grid, position, heading, cells):
    """Exact distance between the physical 70x31 cm body and each full cell square."""
    if not len(cells):
        return np.empty(0)
    c, s = math.cos(heading), math.sin(heading)
    corners = np.array([[-0.35, -0.155], [0.35, -0.155], [0.35, 0.155], [-0.35, 0.155]])
    body = corners @ np.array([[c, s], [-s, c]]) + position[:2]
    cell = np.asarray(cells)[:, None, :] * grid.cell_m
    cell = cell + grid.cell_m * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])

    def point_edges(points, polygons):
        starts = polygons
        edges = np.roll(polygons, -1, axis=-2) - starts
        delta = points[..., :, None, :] - starts[..., None, :, :]
        ratio = np.clip(
            (delta * edges[..., None, :, :]).sum(-1) / (edges * edges).sum(-1)[..., None, :], 0, 1
        )
        distance = delta - ratio[..., None] * edges[..., None, :, :]
        return (distance * distance).sum(-1).min(axis=(-1, -2))

    square_to_body = point_edges(cell, np.broadcast_to(body, cell.shape))
    body_to_square = point_edges(np.broadcast_to(body, cell.shape), cell)
    distance = np.sqrt(np.minimum(square_to_body, body_to_square))
    separated = np.zeros(len(cells), dtype=bool)
    for axis in ((1, 0), (0, 1), (c, s), (-s, c)):
        a, b = body @ axis, cell @ axis
        separated |= (b.min(axis=1) > a.max()) | (b.max(axis=1) < a.min())
    return np.where(separated, distance, 0.0)


def advance(position, heading, velocity, duration):
    vx, _, w = velocity
    da = w * duration
    if abs(da) < 1e-10:
        return (
            position[0] + vx * duration * math.cos(heading),
            position[1] + vx * duration * math.sin(heading),
        ), heading + da
    return (
        position[0] + vx / w * (math.sin(heading + da) - math.sin(heading)),
        position[1] + vx / w * (math.cos(heading) - math.cos(heading + da)),
    ), heading + da


@dataclass
class Recovery:
    velocity: tuple
    duration: float
    endpoint: tuple
    end_heading: float
    cells: tuple
    minimum: np.ndarray
    occupied: frozenset
    unknown: frozenset
    position: tuple
    heading: float
    started_at: float = 0.0
    clear_at: object = None
    full_margin: bool = True

    @property
    def phase(self):
        vx, _, w = self.velocity
        if not vx:
            return 'recovery_left' if w > 0 else 'recovery_right'
        if w:
            return 'recovery_forward_arc' if vx > 0 else 'recovery_reverse_arc'
        return 'recovery_forward' if vx > 0 else 'recovery_reverse'

    def remaining_s(self, position, heading):
        vx, _, w = self.velocity
        if w:
            return max(0.0, math.remainder(self.end_heading - heading, math.tau) / w)
        axis = np.array([math.cos(self.heading), math.sin(self.heading)])
        return max(0.0, float((np.asarray(self.endpoint) - position[:2]) @ axis) / vx)

    def clear_for_braking(self, grid, position, heading):
        """Avoid stopping a checked pivot in a momentary gap between blind margin cells."""
        if not grid.swept_clear(position, position, heading):
            return False
        vx, _, yaw = self.velocity
        if vx or not yaw or self.occupied or not self.unknown:
            return True
        # Only an unknown outer strip on an in-place turn can defer early
        # completion. A new hit always requests braking. Each subsequent
        # command must still pass recovery_safe, including the 2 cm sweep.
        sweep = grid.pivot_cells(position, heading, heading + yaw * BRAKE_RESERVE_S)
        return bool(sweep & grid.occupied) or sweep <= grid.free

    def record(self):
        return dict(
            velocity=list(self.velocity),
            endpoint=list(self.endpoint),
            end_heading=self.end_heading,
            initial_occupied=len(self.occupied),
            initial_unknown=len(self.unknown),
            initial_body_gap_m=float(self.minimum.min()) if len(self.minimum) else None,
            initial_cells=[dict(voxel=list(c), gap_m=float(gap)) for c, gap in zip(self.cells, self.minimum)],
            initial_position=list(self.position),
            initial_heading_rad=self.heading,
            physical_margin_m=BODY_MARGIN_M,
            existing_escape_margin_m=EXISTING_ESCAPE_MARGIN_M
            if len(self.minimum) and self.minimum.min() < BODY_MARGIN_M
            else BODY_MARGIN_M,
            max_duration_s=4.0,
            restores_full_margin=self.full_margin,
            phase=self.phase,
        )


def recovery_safe(
    grid,
    plan,
    position,
    heading,
    velocity,
    duration,
    region=None,
    *,
    clearance_tolerance_m=0.0,
    diagnostics=None,
):
    """Keep every original clearance, reject new intrusions and check the physical sweep.

    Only the original intersecting margin cells are exempt from the normal margin
    check. They remain in the map. Their distance to the body cannot decrease.
    """

    def reject(reason, p, a, cells=(), **details):
        if diagnostics is not None:
            diagnostics.update(
                reason=reason,
                position=list(p[:2]),
                heading_rad=a,
                cells=[
                    dict(voxel=list(c), sources=[v for k, v in grid.hit_sources.items() if k[:2] == c][:4])
                    for c in sorted(cells)[:12]
                ],
                **details,
            )
        return False

    if not inside_region(position, region):
        return reject('outside_region', position, heading)
    tolerance = min(0.005, max(0.0, clearance_tolerance_m)) + 1e-6
    gaps = body_gaps(grid, position, heading, plan.cells)
    bad = np.flatnonzero(gaps < plan.minimum - tolerance)
    if len(bad):
        return reject(
            'measured_clearance_decreased',
            position,
            heading,
            [plan.cells[i] for i in bad],
            initial_gaps_m=plan.minimum[bad].tolist(),
            gaps_m=gaps[bad].tolist(),
        )
    allowed = plan.occupied
    tight = {c for c, gap in zip(plan.cells, plan.minimum) if gap < BODY_MARGIN_M}
    vx, _, w = velocity
    steps = max(1, math.ceil(abs(vx) * duration / 0.02), math.ceil(abs(w) * duration / math.radians(1)))
    dt = duration / steps
    radius = math.hypot(0.35, 0.155) + BODY_MARGIN_M
    padding = abs(w * dt) * (radius / 2 + abs(vx) * dt / 8)
    p, a = position[:2], heading
    for _ in range(steps):
        q, b = advance(p, a, velocity, dt)
        if not inside_region(q, region):
            return reject('sweep_outside_region', q, b)
        physical = (
            grid.pivot_cells(p, a, b, BODY_MARGIN_M, physical=True)
            if not vx
            else grid.swept_cells(p, q, (a + b) / 2, BODY_MARGIN_M + padding, physical=True)
        )
        occupied = physical & grid.occupied
        if occupied - tight:
            return reject('physical_sweep_occupied', q, b, occupied - tight)
        if occupied:
            inner = (
                grid.pivot_cells(p, a, b, EXISTING_ESCAPE_MARGIN_M, physical=True)
                if not vx
                else grid.swept_cells(p, q, (a + b) / 2, EXISTING_ESCAPE_MARGIN_M + padding, physical=True)
            )
            if inner & grid.occupied:
                return reject('physical_sweep_occupied', q, b, inner & grid.occupied)
        if physical - grid.free:
            return reject('physical_sweep_unobserved', q, b, physical - grid.free)
        buffered = grid.pivot_cells(p, a, b) if not vx else grid.swept_cells(p, q, (a + b) / 2, padding)
        # A stationary observation turn may expose a previously blind margin.
        # The physical body plus 2 cm must still be fully observed and empty.
        if (buffered & grid.occupied) - allowed:
            return reject('new_margin_occupied', q, b, (buffered & grid.occupied) - allowed)
        if vx and (buffered - grid.free) - plan.unknown:
            return reject('new_margin_unobserved', q, b, (buffered - grid.free) - plan.unknown)
        gaps = body_gaps(grid, q, b, plan.cells)
        bad = np.flatnonzero(gaps < plan.minimum - tolerance)
        if len(bad):
            return reject(
                'predicted_clearance_decreased',
                q,
                b,
                [plan.cells[i] for i in bad],
                initial_gaps_m=plan.minimum[bad].tolist(),
                gaps_m=gaps[bad].tolist(),
            )
        p, a = q, b
    return True


def find_recovery(grid, position, heading, goal, limits, region=None, budget_s=0.30):
    """Search both directions and curvatures; require full clearance or less margin debt."""
    initial = grid.swept_cells(position, position, heading)
    occupied = frozenset(initial & grid.occupied)
    unknown = frozenset(initial - grid.free)
    cells = tuple(sorted(occupied))
    debt = len(occupied | unknown)
    if not debt or debt > 96 or not inside_region(position, region):
        return None
    minimum = body_gaps(grid, position, heading, cells)
    physical = grid.swept_cells(position, position, heading, BODY_MARGIN_M, physical=True)
    inner = grid.swept_cells(position, position, heading, EXISTING_ESCAPE_MARGIN_M, physical=True)
    if inner & grid.occupied or physical - grid.free:
        return None
    speed = min(0.22, limits['max_speed_m_s'])
    yaw = min(0.52, limits['max_yaw_rate_rad_s'])
    if not speed or not yaw:
        return None
    candidates = []
    for degrees in (10, 15, 20, 30, 45):
        for sign in (1, -1):
            candidates.append(((0.0, 0.0, sign * yaw), math.radians(degrees) / yaw))
    for distance in (0.15, 0.25, 0.35):
        for sign in (-1, 1):
            candidates.append(((sign * speed, 0.0, 0.0), distance / speed))
    for duration in (0.8, 1.2):
        for forward in (1, -1):
            for turn in (1, -1):
                candidates.append(((forward * speed, 0.0, turn * yaw), duration))
    best = None
    deadline = time.monotonic() + budget_s
    for velocity, duration in candidates:
        if time.monotonic() > deadline:
            break
        endpoint, end_heading = advance(position, heading, velocity, duration)
        if not inside_region(endpoint, region):
            continue
        end_cells = grid.swept_cells(endpoint, endpoint, end_heading)
        end_debt = len((end_cells & grid.occupied) | (end_cells - grid.free))
        if end_debt >= debt:
            continue
        plan = Recovery(
            velocity,
            duration,
            endpoint,
            end_heading,
            cells,
            minimum,
            occupied,
            unknown,
            tuple(position[:2]),
            heading,
            full_margin=end_debt == 0,
        )
        if not recovery_safe(grid, plan, position, heading, velocity, duration + BRAKE_RESERVE_S, region):
            continue
        gain = math.dist(position[:2], goal[:2]) - math.dist(endpoint, goal[:2])
        bearing = math.atan2(goal[1] - position[1], goal[0] - position[0])
        alignment_gain = abs(math.remainder(bearing - heading, math.tau)) - abs(
            math.remainder(bearing - end_heading, math.tau)
        )
        score = (
            end_debt == 0,
            debt - end_debt,
            gain
            - 0.5 * math.dist(position[:2], endpoint)
            - 0.1 * abs(end_heading - heading)
            + 0.2 * alignment_gain,
        )
        if best is None or score > best[0]:
            best = score, plan
    return None if best is None else best[1]
