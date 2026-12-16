"""Bounded viewpoint changes for a stationary Go2 tree search."""

import math
from dataclasses import dataclass

from ..robot import SkillError
from .open_search import DISPATCH_MARGIN_M, OCCUPIED_RADIUS_M

CENTER_RAD = math.radians(9)


def camera_error(box):
    # Invert the horizontal radial model used by stationary_fix. Left is +yaw.
    left, _, right, _ = box
    a = (965 - 0.96 * (left + right)) / 1100
    slope = a
    for _ in range(4):
        slope = a / (1 - 0.12 * slope**2 + 0.025 * slope**4)
    return math.atan(slope)


@dataclass(frozen=True)
class ViewChange:
    heading: float
    stamp: float
    epoch: str
    state: dict
    turn: bool
    remembered: bool = False


def observation_step(scan, change, max_leg):
    """Match the waypoint occupancy test. FAR and localPlanner choose the path."""
    pos = change.state['position']
    if (
        scan.get('status') != 'ready'
        or scan.get('frame_id') != 'odom'
        or scan.get('epoch') != change.epoch
        or math.dist(scan['position'], pos) > 0.08
        or not -0.25 <= scan['stamp_s'] - change.stamp <= 6
    ):
        raise SkillError('observation map is stale or inconsistent')
    c, s = math.cos(change.heading), math.sin(change.heading)
    for length in (1.25, 1.0, 0.75, 0.50, 0.35, 0.25, 0.20):
        if length > max_leg - DISPATCH_MARGIN_M or (change.remembered and length > 0.75):
            continue
        end = (pos[0] + length * c, pos[1] + length * s, pos[2])
        if not any(math.dist(end, voxel) < OCCUPIED_RADIUS_M for voxel in scan['occupied']):
            return end
    raise SkillError('no unoccupied observation waypoint toward target')


class TreeAlignment:
    """One bearing per confirmed view. Never infer range from image size."""

    def __init__(self, allow_steps):
        self.allow_steps = allow_steps
        self.epoch = None
        self.bearing = None
        self.has_visual_bearing = False
        self.used_memory = False

    def remember(self, heading):
        if self.bearing is None:
            self.bearing = heading
        # Box extent depends on object shape and cropping, not just range.
        self.has_visual_bearing = True
        self.used_memory = False

    def check_epoch(self, epoch):
        if not epoch or (self.epoch is not None and epoch != self.epoch):
            raise SkillError('tree observation map changed')
        self.epoch = epoch

    def check_bearing(self, box, state):
        error = camera_error(box)
        heading = state['heading'] + error
        if self.bearing is not None and abs(math.remainder(heading - self.bearing, math.tau)) > math.radians(
            25
        ):
            raise SkillError('target bearing changed after observation step')
        return heading

    def consider(self, box, state, stamp, sparse=False):
        if not sparse or not self.allow_steps:
            return None
        if box is not None:
            self.remember(self.check_bearing(box, state))
        if not self.has_visual_bearing or self.used_memory or self.bearing is None:
            return None
        self.used_memory = box is None
        return ViewChange(self.bearing, stamp, self.epoch, state, False, remembered=self.used_memory)


def target_bearing(state, xy, fallback):
    if xy is None:
        return fallback
    x, y = state['position'][:2]
    return math.atan2(xy[1] - y, xy[0] - x)
