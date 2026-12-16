"""Shortcuts for Go2 return legs, selected in odometry coordinates."""

import math

from ..robot import SkillError
from .open_search import DISPATCH_MARGIN_M, envelope


def _supported(start, end, ground, obstacles, voxel):
    """An empty scan is not evidence for a shortcut. Keep checking while en route in FAR."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if not ground or length < 0.10:
        return False
    radius = envelope(voxel)
    for x, y, *_ in obstacles:
        t = max(0.0, min(1.0, ((x - start[0]) * dx + (y - start[1]) * dy) / (length * length)))
        if math.hypot(x - start[0] - t * dx, y - start[1] - t * dy) <= radius:
            return False
    # Require floor returns along the chord including the destination. Allow
    # for the scanner's blind spot under the robot and the voxel quantization.
    support = min(0.36, 0.15 + 1.4 * voxel)
    steps = math.ceil(length / min(0.15, voxel))
    for i in range(1, steps + 1):
        px, py = start[0] + dx * i / steps, start[1] + dy * i / steps
        if not any(math.hypot(px - x, py - y) <= support for x, y, *_ in ground):
            return False
    return True


def shortcut_index(route, stop_index, next_index, frame, state, scan, max_leg):
    """Prefer the earliest reachable breadcrumb. None preserves ordinary planner routing."""
    start = state['position']
    voxel = scan.get('voxel_m', 0.0)
    if (
        scan.get('status') != 'ready'
        or scan.get('frame_id') != 'odom'
        or not scan.get('epoch')
        or not 0 < voxel <= 0.30
        or not scan.get('position')
        or math.dist(start[:2], scan['position'][:2]) > 0.15
        or not scan.get('stamp_s')
        or not state.get('odom_stamp_s')
        or abs(scan['stamp_s'] - state['odom_stamp_s']) > 0.5
    ):
        return None
    if state.get('odom_epoch') != frame.epoch:
        raise SkillError('odometry changed before return shortcut')
    points = scan.get('occupied', ())
    # The live monitor splits the ground layer out of the original SDK response.
    ground = scan.get('ground')
    if ground is None:
        ground = [p for p in points if abs(p[2]) < 0.10]
    obstacles = [p for p in points if start[2] - 0.18 <= p[2] <= start[2] + 0.55 and abs(p[2]) >= 0.10]
    for index in range(stop_index, next_index):
        end = frame.to_world(route[index])
        if math.dist(start[:2], end[:2]) <= max_leg - DISPATCH_MARGIN_M and _supported(
            start, end, ground, obstacles, voxel
        ):
            return index
    return None
