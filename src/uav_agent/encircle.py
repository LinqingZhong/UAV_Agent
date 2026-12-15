"""Two-robot encirclement of a moving marked target, built on the SDK robot contract (WRP indoor_encirclement).

The instruction harness runs one robot per instruction; encirclement needs a shared target track and paired slots,
so it is a team skill here. Each robot keeps using its own SDK port (`goal`, `camera`, `state`, `command`); the
planner backend (EGO on OWL, airsim_robot in simulation) avoids obstacles on the way to each slot.

Pipeline:
  1. cloud: read the task -> encirclement parameters (radius band, angle, height band, hold time, marker hint)
  2. take off to the middle of the height band; LiDAR map is built by the backend
  3. search: both robots turn in place (and step to frontier points if needed) until a camera frame shows the marker
  4. track: ArUco detection + aligned depth give the target position; a 3-s window linear fit gives position and velocity
  5. encircle: two opposite slots on a shared axis through the target, re-planned every tick; the gimbal keeps the
     marker vertically centred
  6. hold: once the formation is inside the bands, stop requesting camera frames for a few seconds and hold the slots on
     the predicted track (an image request blocks the simulator loop for ~0.4 s per robot)
"""
from __future__ import annotations

import asyncio
import io
import json
import math
import time

import numpy as np
from PIL import Image

from .cloud_vision import CloudVision
from .mission import label

PARSE = ('Read this multi-robot task and extract the encirclement parameters. Reply with one JSON object: '
         '{"is_encirclement": <true|false>, "robots": <number of robots>, "target": <short description of the target>, '
         '"marker": <description of any visual marker on the target, or null>, "radius_m": [<min>, <max>], '
         '"min_angle_deg": <minimum angle between the robots seen from the target>, "height_m": [<min>, <max>], '
         '"hold_s": <seconds the formation must be held>, "deadline_s": <time limit or null>}. Task: ')


async def parse_task(cloud: CloudVision, task: str) -> dict:
    raw = await cloud.complete(PARSE + json.dumps(task, ensure_ascii=False), tokens=250)
    radius = raw.get('radius_m') or [1.5, 2.5]
    height = raw.get('height_m') or [1.2, 1.8]
    return {'is_encirclement': bool(raw.get('is_encirclement')), 'target': label(str(raw.get('target') or 'target'), 'target'),
            'marker': raw.get('marker'), 'radius_m': [float(radius[0]), float(radius[1])],
            'min_angle_deg': float(raw.get('min_angle_deg') or 140), 'height_m': [float(height[0]), float(height[1])],
            'hold_s': float(raw.get('hold_s') or 3), 'deadline_s': raw.get('deadline_s')}


class MarkerTracker:
    """ArUco marker -> target position (harness frame) from the aligned depth of the same camera frame."""

    def __init__(self, fov_deg: float = 85.0):
        import cv2
        self.cv2 = cv2
        self.fov = math.radians(fov_deg)
        self.detectors = [cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)))
                          for name in ('DICT_4X4_50', 'DICT_5X5_50', 'DICT_6X6_50', 'DICT_APRILTAG_36h11')]
        self.history: list[tuple[float, float, float]] = []
        self.seen: dict[str, float] = {}
        self.marker_id = None
        self.rejected = 0
        self.detections: dict[str, dict] = {}               # last marker detection per robot (recording)

    def detect(self, jpeg: bytes) -> tuple[np.ndarray, int] | None:
        rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert('RGB'))
        best = None
        for det in self.detectors:
            corners, ids, _ = det.detectMarkers(rgb)
            if ids is None:
                continue
            for quad, ident in zip(corners, ids.flatten()):
                if self.marker_id is not None and ident != self.marker_id:
                    continue
                q = quad.reshape(4, 2)
                side = min(np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4))
                if best is None or side > best[2]:
                    best = (q, int(ident), side)
            if best is not None:
                self.detectors = [det]                       # keep the dictionary that fired
                break
        return (best[0], best[1]) if best else None

    def locate(self, v: str, jpeg: bytes, meta: dict, pitch_rad: float) -> tuple[float, float] | None:
        found = self.detect(jpeg)
        if found is None:
            self.detections[v] = {'stamp': meta.get('stamp'), 'quad': None}
            return None
        quad, ident = found
        self.marker_id = ident
        h, w = Image.open(io.BytesIO(jpeg)).size[::-1]
        self.detections[v] = {'stamp': meta.get('stamp'), 'quad': (quad / np.array([w, h])).round(4).tolist(), 'xy': None}
        u, vv = quad.mean(axis=0)
        full = meta.get('depth_full')
        if full is not None:                                 # synchronised full-resolution depth: inside the marker
            fh, fw = full.shape
            mask = np.zeros((fh, fw), np.uint8)
            self.cv2.fillPoly(mask, [np.int32(np.round(quad * np.array([fw / w, fh / h])))], 1)
            values = full[mask.astype(bool)]
            values = values[(values > 0.05) & (values < 40)]
            if len(values) < 3:
                return None
            rng = float(np.median(values))
        else:
            depth = meta.get('aligned_depth_mm')
            if not depth:
                return None
            grid = np.asarray(depth, float)
            gy, gx = grid.shape
            i, j = min(gy - 1, int(vv / h * gy)), min(gx - 1, int(u / w * gx))
            patch = grid[max(0, i - 1):i + 2, max(0, j - 1):j + 2]
            patch = patch[patch > 0]
            if not len(patch):
                return None
            rng = float(np.min(patch)) / 1000                # the marker is the nearest surface around its centre
        f = (w / 2) / math.tan(self.fov / 2)
        az = math.atan((w / 2 - u) / f)                      # left positive
        el = -pitch_rad - math.atan((vv - h / 2) / f)        # harness pitch is positive downward
        pose = meta['capture_pose']
        horizontal = rng * math.cos(el)
        heading = pose['heading'] + az
        x = pose['position'][0] + horizontal * math.cos(heading)
        y = pose['position'][1] + horizontal * math.sin(heading)
        now = time.time()
        current = self.estimate() if self.history and now - self.history[-1][0] < 2.0 else None
        if current is not None and math.dist(current[0], (x, y)) > 1.5:
            self.rejected += 1                               # depth through the marker edge hit the background
            return None
        self.history = [p for p in self.history if now - p[0] < 3.0] + [(now, x, y)]
        self.seen[v] = now
        self.detections[v]['xy'] = [round(x, 2), round(y, 2)]
        return x, y

    def estimate(self, ahead_s: float = 0.0) -> tuple[tuple[float, float], tuple[float, float]] | None:
        if not self.history:
            return None
        ts = np.array([p[0] for p in self.history])
        xs, ys = np.array([p[1] for p in self.history]), np.array([p[2] for p in self.history])
        now = time.time()
        if len(ts) >= 4 and ts[-1] - ts[0] > 1.0:
            A = np.stack([ts - now, np.ones_like(ts)], 1)
            (vx, x0), (vy, y0) = (np.linalg.lstsq(A, b, rcond=None)[0] for b in (xs, ys))
            sp = math.hypot(vx, vy)
            if sp > 0.6:
                vx, vy = vx * 0.6 / sp, vy * 0.6 / sp
        else:
            x0, y0, vx, vy = xs.mean(), ys.mean(), 0.0, 0.0
        return (float(x0 + vx * ahead_s), float(y0 + vy * ahead_s)), (float(vx), float(vy))


class EncircleTeam:
    def __init__(self, world, robots: dict, params: dict, log, *, fov_deg: float = 85.0):
        self.world, self.robots, self.p, self.log = world, robots, params, log
        self.tracker = MarkerTracker(fov_deg)
        self.axis: tuple[float, float] | None = None
        self.names = list(robots)
        self.hold_until = 0.0
        self.slots: list | None = None
        self.check: dict | None = None
        self.trail: list = []                                # target positions for the review video
        self.hold_started = None

    async def run(self, deadline_s: float) -> dict:
        t_end = time.time() + deadline_s
        height = sum(self.p['height_m']) / 2
        for robot in self.robots.values():                  # both take off together
            await robot.command('takeoff', height_m=height)
        while any(self.world.phase[v] != 'airborne' for v in self.names) and time.time() < t_end:
            await asyncio.sleep(0.1)
        self.log({'what': 'airborne', 'height_m': height})
        turn = {v: 0 for v in self.names}
        phase = 'search'
        self._publish(phase, None)
        while time.time() < t_end and not self.world.done:
            if time.time() < self.world.blind_until:
                await self._hold_step(height)
                self._publish('hold', self.tracker.estimate(0.6))
                await asyncio.sleep(0.15)
                continue
            frames = await asyncio.gather(*(self._frame(v) for v in self.names))
            for v, frame in zip(self.names, frames):
                if frame:
                    self.tracker.locate(v, *frame, pitch_rad=(await self.robots[v].state())['gimbal_pitch'])
            est = self.tracker.estimate(0.6)
            if est is None or time.time() - self.tracker.history[-1][0] > 6:
                phase = 'search'
                self._publish(phase, None)
                for v in self.names:                         # turn in place in 60-degree steps
                    st = await self.robots[v].state()
                    nav = st['navigation']
                    if not nav or nav.get('state') in ('arrived', 'failed', 'cancelled'):
                        turn[v] += 1
                        await self.robots[v].goal(st['position'], st['heading'] + math.radians(60), turn_only=True)
                await asyncio.sleep(0.2)
                continue
            if phase == 'search':
                self.log({'what': 'target_found', 'xy': [round(c, 2) for c in est[0]]})
                phase = 'encircle'
            await self._encircle_step(est, height)
            self._publish(phase, est)
            if time.time() - getattr(self, '_t_log', 0) > 2.0:
                self._t_log = time.time()
                ps = [self.world.to_harness(self.world.state_of(v)['position']) for v in self.names]
                self.log({'what': 'tick', 'target': [round(c, 2) for c in est[0]], 'vel': [round(c, 2) for c in est[1]],
                          'drones': [[round(c, 2) for c in p] for p in ps], 'axis': [round(c, 2) for c in self.axis],
                          'radii': [round(math.dist(p[:2], est[0]), 2) for p in ps], 'rejected': self.tracker.rejected,
                          'seen_age': {v: round(time.time() - self.tracker.seen.get(v, -99), 1) for v in self.names}})
            await asyncio.sleep(0.05)
        return {'phase': phase, 'track_points': len(self.tracker.history)}

    def _publish(self, phase: str, est) -> None:
        """Team state for the episode recorder (world.team): what each robot is doing and why."""
        now = time.time()
        if est is not None and (not self.trail or now - self.trail[-1][0] > 0.4):
            self.trail = [p for p in self.trail if now - p[0] < 20] + [(now, round(est[0][0], 2), round(est[0][1], 2))]
        holding = now < self.world.blind_until
        if holding and self.hold_started is None:
            self.hold_started = now
        if not holding:
            self.hold_started = None
        self.world.team = {
            'phase': phase, 'params': {k: self.p[k] for k in ('radius_m', 'min_angle_deg', 'height_m', 'hold_s')},
            'target': None if est is None else {'xy': [round(c, 2) for c in est[0]], 'vel': [round(c, 2) for c in est[1]]},
            'trail': [[x, y] for _, x, y in self.trail],
            'axis': None if self.axis is None else [round(c, 3) for c in self.axis],
            'slots': None if self.slots is None else [[round(c, 2) for c in q] for q in self.slots],
            'check': self.check, 'holding': holding,
            'hold_elapsed_s': round(now - self.hold_started, 2) if self.hold_started else 0.0,
            'detections': {v: d for v, d in self.tracker.detections.items()},
            'seen_age_s': {v: round(now - self.tracker.seen[v], 2) for v in self.names if v in self.tracker.seen},
            'names': self.names}

    async def _frame(self, v):
        try:
            return await self.robots[v].camera()
        except Exception:                                   # noqa: BLE001
            return None

    def _slots(self, centre, r):
        if self.axis is None:
            p0 = self.world.to_harness(self.world.state_of(self.names[0])['position'])
            a = math.atan2(p0[1] - centre[1], p0[0] - centre[0])
            self.axis = (math.cos(a), math.sin(a))
        a0 = math.atan2(self.axis[1], self.axis[0])
        blocked = self.world._slice(sum(self.p['height_m']) / 2)
        for da in [0.0] + [k * s for k in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.57) for s in (1, -1)]:
            n = (math.cos(a0 + da), math.sin(a0 + da))
            slots = [(centre[0] + r * n[0], centre[1] + r * n[1]), (centre[0] - r * n[0], centre[1] - r * n[1])]
            if all(self._free(blocked, q) for q in slots):
                self.axis = n
                return slots
        n = self.axis
        return [(centre[0] + r * n[0], centre[1] + r * n[1]), (centre[0] - r * n[0], centre[1] - r * n[1])]

    def _free(self, blocked, q) -> bool:
        i, j = self.world.planner.ij(q)
        return 0 <= i < blocked.shape[0] and 0 <= j < blocked.shape[1] and not blocked[i, j]

    async def _encircle_step(self, est, height) -> None:
        (cx, cy), vel = est
        r = sum(self.p['radius_m']) / 2
        slots = self._slots((cx, cy), r)
        self.slots = slots
        for v, slot in zip(self.names, slots):
            st = await self.robots[v].state()
            p = st['position']
            face = math.atan2(cy - p[1], cx - p[0])
            await self.robots[v].goal((slot[0], slot[1], height), face)
            # gimbal: keep the marker (about 0.4 m above the floor) centred vertically
            horiz = math.dist(p[:2], (cx, cy))
            pitch = math.atan2(p[2] - 0.4, max(0.5, horiz))
            if abs(pitch - st['gimbal_pitch']) > math.radians(3):
                await self.robots[v].command('set_gimbal', pitch=pitch)
        self._maybe_hold((cx, cy))

    def _maybe_hold(self, centre) -> None:
        ps = [self.world.to_harness(self.world.state_of(v)['position']) for v in self.names]
        radii = [math.dist(p[:2], centre) for p in ps]
        a = [math.atan2(p[1] - centre[1], p[0] - centre[0]) for p in ps]
        angle = abs(math.degrees(math.remainder(a[0] - a[1], math.tau)))
        lo, hi = self.p['radius_m']
        hlo, hhi = self.p['height_m']
        fresh = all(time.time() - self.tracker.seen.get(v, -9) < 1.5 for v in self.names)
        checks = {'radius': all(lo + 0.2 <= x <= hi - 0.2 for x in radii), 'angle': angle >= self.p['min_angle_deg'] + 15,
                  'height': all(hlo + 0.1 <= p[2] <= hhi - 0.1 for p in ps), 'marker': fresh}
        ok = all(checks.values())
        self.check = {**checks, 'radii': [round(x, 2) for x in radii], 'angle_deg': round(angle, 1),
                      'heights': [round(p[2], 2) for p in ps]}
        if ok and time.time() - self.hold_until > 2.0:
            self.world.blind_until = time.time() + self.p['hold_s'] + 1.5
            self.hold_until = self.world.blind_until
            self.log({'what': 'formation_hold', 'radii': [round(x, 2) for x in radii], 'angle': round(angle),
                      'heights': [round(p[2], 2) for p in ps]})

    async def _hold_step(self, height) -> None:
        est = self.tracker.estimate(0.6)
        if est is None:
            return
        await self._encircle_step(est, height)
