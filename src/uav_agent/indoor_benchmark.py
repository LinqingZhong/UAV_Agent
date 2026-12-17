"""Self-contained indoor scenarios and scoring. The WRP evaluator remains a separate backend."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

SEARCH = 'Fly to the yellow toolbox with a black handle and take a photo, then return to the starting point and land.'
TEAM = 'Keep two drones on opposite sides of the marked cart at 1.5 to 2.5 m radius, at least 140 degrees apart, 1.2 to 1.8 m high for 3 seconds.'


def indoor_case(name: str, command: str) -> dict:
    team = command == 'encircle'
    if team != (name == 'indoor_encirclement') and command != 'nav-test':
        raise ValueError(f'case {name!r} is incompatible with {command}')
    if name not in ('indoor_toolbox_search', 'indoor_toolbox_search_unlimited', 'indoor_encirclement'):
        raise ValueError(f'unknown built-in case {name!r}. Use --backend wrp for external cases')
    case = {
        'scene': {'camera': {'pitch_rad': math.radians(-18)}},
        'initial_task': {'input': [{'message': TEAM if team else SEARCH}]},
    }
    if team:
        case['encirclement'] = dict(
            radius_m=[1.5, 2.5], min_angle_deg=140, height_m=[1.2, 1.8], hold_s=3, deadline_s=120
        )
    else:
        case['inspection'] = dict(deadline_s=900 if name.endswith('_unlimited') else 180, max_distance_m=2.5)
    return case


def project(position, heading, pitch, target):
    """Project a point into an 85-degree, 16:9 camera. World coordinates are north, west, up."""
    x, y, z = (a - b for a, b in zip(target, position))
    forward = x * math.cos(heading) + y * math.sin(heading)
    left = y * math.cos(heading) - x * math.sin(heading)
    depth = forward * math.cos(pitch) - z * math.sin(pitch)
    if depth <= 0.05:
        return None
    scale = 500 / (math.tan(math.radians(42.5)) * depth)
    down = -z * math.cos(pitch) - forward * math.sin(pitch)
    return 500 - left * scale, 500 + down * scale * 16 / 9, scale


def photo_matches(photo: dict, target, limit: float) -> bool:
    """Require a complete frame and match the saved detection to the actual toolbox, not a distractor."""
    box = photo.get('box_1000')
    if not box or min(box) <= 0 or max(box) >= 1000:
        return False
    position = photo['observer_pose_m']
    if math.dist(position, target) > limit:
        return False
    projected = project(position, photo['heading_rad'], photo.get('gimbal_pitch_rad') or 0, target)
    if not projected:
        return False
    x, y, scale = projected
    return (
        box[0] <= x <= box[2]
        and box[1] <= y <= box[3]
        and 0.23 * scale <= min(x, 1000 - x)
        and 0.15 * scale * 16 / 9 <= min(y, 1000 - y)
    )


class IndoorBenchmark:
    """Adapt a sensor scene to AirSimWorld. Only this evaluator sees the scene's ground truth."""

    def __init__(self, scene, case, ground):
        self.scene, self.case = scene, case
        self.ground = ground
        self.team = case.get('encirclement')
        self.limit = (self.team or case['inspection'])['deadline_s']
        self.held_since = None
        self.longest_hold = 0.0
        self.collided = False
        self.elapsed = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.scene.close()

    def reset(self):
        self.scene.start()
        self.start_time = time.monotonic()
        self.home = {v: self.scene.state(v)['position'] for v in self.scene.names}
        self.floor = next(iter(self.home.values()))[2] + 0.08
        return self.observe(30, include_images=False)

    def rotate_camera(self, vehicle, direction, degrees):
        return self.scene.rotate_camera(vehicle, direction, degrees)

    def act(self, actions):
        self.scene.act(actions)

    def read_rgbd(self, vehicle):
        return self.scene.image(vehicle)

    def _formation(self, positions, target):
        if len(positions) != 2:
            raise ValueError('encircle requires two simulated vehicles')
        lo, hi = self.team['radius_m']
        bottom, top = self.team['height_m']
        angles = [math.atan2(p[1] - target[1], p[0] - target[0]) for p in positions]
        angle = abs(math.degrees(math.remainder(angles[1] - angles[0], math.tau)))
        valid = angle >= self.team['min_angle_deg'] and all(
            lo <= math.dist(p[:2], target[:2]) <= hi and bottom <= self.floor - p[2] <= top for p in positions
        )
        if not valid:
            self.held_since = None
        elif self.held_since is None:
            self.held_since = self.elapsed
        else:
            self.longest_hold = max(self.longest_hold, self.elapsed - self.held_since)

    def observe(self, timeout, *, include_images):
        self.elapsed = time.monotonic() - self.start_time
        vehicles = {}
        for v in self.scene.names:
            state = self.scene.state(v)
            self.collided |= bool(state.get('has_collided'))
            vehicles[v] = {'state': state}
            if include_images:
                vehicles[v]['images'] = {'front': self.scene.image(v)}
        done = self.elapsed >= self.limit
        if self.team and not done:
            self._formation([r['state']['position'] for r in vehicles.values()], self.scene.target())
            done = self.longest_hold >= self.team['hold_s']
        return SimpleNamespace(vehicles=vehicles, done=done, time_s=self.elapsed)

    def result(self, report=None):
        verdict = {
            'evaluator': 'indoor-v1',
            'collision_free': not self.collided,
            'in_time': self.elapsed <= self.limit,
        }
        if self.team:
            verdict.update(
                held_s=round(self.longest_hold, 3), formation=self.longest_hold >= self.team['hold_s']
            )
        else:
            v = self.scene.names[0]
            end = self.scene.state(v)['position']
            x, y, z = self.scene.target()
            photos = [r['photo'] for r in report['results'] if r.get('photo')]
            verdict.update(
                correct_photo=any(
                    photo_matches(p, (x, -y, self.floor - z), self.case['inspection']['max_distance_m'])
                    for p in photos
                ),
                returned=math.dist(end[:2], self.home[v][:2]) <= 0.35,
                landed=self.ground is not None
                or (self.floor - end[2] <= 0.15 and report['cleanup'] == 'grounded'),
                completed=report['status'] in ('completed', 'found'),
            )
        checks = ('formation',) if self.team else ('correct_photo', 'returned', 'landed', 'completed')
        verdict['success'] = all(verdict[k] for k in ('collision_free', 'in_time', *checks))
        return verdict
