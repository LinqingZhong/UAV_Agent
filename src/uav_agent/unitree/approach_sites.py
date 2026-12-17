"""Pick forward Go2 endpoints. Only FAR and localPlanner evaluate the route."""

import base64
import math

import numpy as np

from ..robot import SkillError
from .open_search import BODY_RADIUS_M, DISPATCH_MARGIN_M, envelope


def far_obstacles(snapshot, position, now):
    """Optional additional veto from the existing decimated FAR monitor, never a free-space proof."""
    if not isinstance(snapshot, dict) or snapshot.get('frame') != 'odom':
        return None
    try:
        age = now - snapshot['ts']
        if not (
            0 <= age <= 2
            and all(0 <= snapshot['age'][k] <= 2 - age for k in ('obs', 'pose'))
            and math.dist(snapshot['pose'][:2], position[:2]) <= 0.08
        ):
            return None
        cloud = snapshot['obs']
        xyz = np.frombuffer(base64.b64decode(cloud['data'], validate=True), '<i2').reshape(-1, 3)
        points = xyz * 0.01 + np.asarray(cloud['origin'], dtype=float).reshape(3)
        return points[:, :2] if len(points) and np.isfinite(points).all() else None
    except (KeyError, ValueError, TypeError):
        return None


def select_site(scan, state, target, epoch, direct, standoff, max_leg, contains, far=None):
    """Try the original point, then the near side of the standoff circle, then a shorter leg."""
    pos = state['position']
    if not (
        scan.get('status') == 'ready'
        and scan.get('frame_id') == 'odom'
        and scan.get('epoch')
        and epoch == 'static:' + scan['epoch']
        and math.dist(scan['position'], pos) <= 0.08
        and abs(scan['stamp_s'] - state['odom_stamp_s']) <= 0.5
    ):
        raise SkillError('stale or inconsistent approach map')
    voxel = scan['voxel_m']
    radius = envelope(voxel)
    support = min(0.30, 1.5 * voxel)
    ground = np.asarray(scan.get('ground', []), dtype=float).reshape(-1, 3)[:, :2]
    obstacles = np.asarray(scan['occupied'], dtype=float).reshape(-1, 3)[:, :2]
    if (
        not len(ground)
        or not len(obstacles)
        or not np.isfinite(ground).all()
        or not np.isfinite(obstacles).all()
    ):
        raise SkillError('missing ground or invalid approach map')

    def clear(point):
        # Check the stopping area only. Sampling the straight corridor here would veto valid detours.
        if not contains(point) or math.dist(point, pos) > max_leg - DISPATCH_MARGIN_M + 1e-9:
            return False
        xy = point[:2]
        if not np.any(np.hypot(*(ground - xy).T) <= support):
            return False
        if np.any(np.hypot(*(obstacles - xy).T) < radius):
            return False
        return far is None or not np.any(np.hypot(*(far - xy).T) < BODY_RADIUS_M + 0.01)

    def open_view(point):
        # Prefer an unobstructed view *from the stop to the object*. Ignore returns
        # close to the target itself. This is a ranking hint, not a collision check.
        delta = obstacles - point[:2]
        direction = np.subtract(target, point[:2]) / standoff
        along = delta @ direction
        lateral = np.abs(delta[:, 0] * direction[1] - delta[:, 1] * direction[0])
        return not np.any((along > 0) & (along < standoff - BODY_RADIUS_M) & (lateral < voxel))

    bearing = math.atan2(target[1] - pos[1], target[0] - pos[0])
    distance = math.dist(pos[:2], target)
    if distance - standoff <= max_leg - DISPATCH_MARGIN_M:
        fallback = (direct, 'direct') if clear(direct) else None
        if fallback and open_view(direct):
            return fallback
        for angle in range(5, 61, 5):
            for sign in (-1, 1):
                yaw = bearing + math.radians(sign * angle)
                point = (target[0] - standoff * math.cos(yaw), target[1] - standoff * math.sin(yaw), pos[2])
                if not clear(point):
                    continue
                if open_view(point):
                    return point, 'side'
                fallback = fallback or (point, 'side')
        if fallback:
            return fallback
    elif clear(direct):
        return direct, 'direct'
    # Make measured progress and re-check the original anchor after arriving.
    # Do not spend a leg on a point within the arrival tolerance.
    length = math.dist(pos, direct)
    while length >= 0.35:
        for angle in (0, -15, 15, -30, 30, -45, 45):
            yaw = bearing + math.radians(angle)
            point = (pos[0] + length * math.cos(yaw), pos[1] + length * math.sin(yaw), pos[2])
            remaining = math.dist(point[:2], target)
            if standoff <= remaining <= distance - 0.20 and clear(point):
                return point, 'forward'
        length -= 0.20
    raise SkillError('no supported forward approach waypoint with body clearance')
