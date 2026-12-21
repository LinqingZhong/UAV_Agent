"""Two-robot encirclement of a moving marked target, built on the SDK robot contract (WRP indoor_encirclement).

The instruction harness runs one robot per instruction; encirclement needs a shared target track and paired slots,
so it is a team skill here. Each robot keeps using its own SDK port (`goal`, `camera`, `state`, `command`); the
planner backend (EGO on OWL, airsim_robot in simulation) avoids obstacles on the way to each slot.

Pipeline:
  1. cloud: read the task -> encirclement parameters (radius band, angle, height band, hold time, marker hint)
  2. take off within the height band, leaving headroom for tracking error
  3. map the whole room first (TeamMapper): both robots share the LiDAR map and split the frontier between them;
     the cameras keep looking for the marker meanwhile
  4. search (only if the marker was not seen while mapping): both robots turn in place until a frame shows it
  5. track: an open-vocabulary detector (OWLv2, the repo's detector slot; queries from the task's target text) boxes
     the target car in both cameras; optional cloud review confirms the first lock. The box gives the bearing; the position comes
     without a depth camera (see
     MarkerTracker.locate): both robots' rays crossed in 3D, or one ray against the LiDAR map / the marker's height
     plane; a 3-s window linear fit gives position and velocity
  6. encircle: two opposite slots on a shared axis through the target, re-planned every tick; the gimbal keeps the
     marker vertically centred
  7. hold: once the formation is inside the bands, stop requesting camera frames for a few seconds and hold the slots on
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
from .map_range import MapRanger, box_ray
from .mission import label

PARSE = ('Read this multi-robot task and extract the encirclement parameters. Reply with one JSON object: '
         '{"is_encirclement": <true|false>, "robots": <number of robots>, "target": <short description of the target, with any text written on it>, '
         '"marker": <description of any visual marker on the target, or null>, "radius_m": [<min>, <max>], '
         '"min_angle_deg": <minimum angle between the robots seen from the target>, "height_m": [<min>, <max>], '
         '"hold_s": <seconds the formation must be held>, "deadline_s": <time limit or null>, '
         '"detector_queries": [<2-3 short English noun phrases an open-vocabulary object detector can use to find the '
         'target, most specific first>]}. Task: ')


async def parse_task(cloud: CloudVision, task: str) -> dict:
    raw = await cloud.complete(PARSE + json.dumps(task, ensure_ascii=False), tokens=250)
    radius = raw.get('radius_m') or [1.5, 2.5]
    height = raw.get('height_m') or [1.2, 1.8]
    return {'is_encirclement': bool(raw.get('is_encirclement')), 'target': label(str(raw.get('target') or 'target'), 'target'),
            'marker': raw.get('marker'), 'radius_m': [float(radius[0]), float(radius[1])],
            'min_angle_deg': float(raw.get('min_angle_deg') or 140), 'height_m': [float(height[0]), float(height[1])],
            'hold_s': float(raw.get('hold_s') or 3), 'deadline_s': raw.get('deadline_s'),
            'detector_queries': [str(q) for q in (raw.get('detector_queries') or []) if str(q).strip()][:3]
            or ['a small vehicle']}


def _crossing(o1, d1, o2, d2):
    """Midpoint of the shortest segment between two rays, if they nearly meet in front of both observers."""
    o1, d1, o2, d2 = (np.asarray(x, float) for x in (o1, d1, o2, d2))
    w = o1 - o2
    b = d1 @ d2
    denom = 1 - b * b
    if denom < math.sin(math.radians(15)) ** 2:            # nearly parallel: no usable crossing
        return None
    t1 = (b * (d2 @ w) - (d1 @ w)) / denom
    t2 = ((d2 @ w) - b * (d1 @ w)) / denom
    if t1 < 0.3 or t2 < 0.3:
        return None
    p1, p2 = o1 + t1 * d1, o2 + t2 * d2
    if np.linalg.norm(p1 - p2) > 0.5:
        return None
    return (p1 + p2) / 2


class CarDetector:
    """Open-vocabulary detection of the target vehicle (no fiducial marker): OWLv2, both robots' frames in one batch."""

    def __init__(self, model_path: str, queries: tuple[str, ...], device: str = 'cuda:0', threshold: float = 0.25):
        self.path, self.queries, self.device, self.threshold = model_path, queries, device, threshold
        self._model = None
        self.forward_calls = self.image_inputs = 0

    def _load(self) -> None:
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self._torch = torch
        self._processor = Owlv2Processor.from_pretrained(self.path, local_files_only=True, use_fast=True)
        self._model = Owlv2ForObjectDetection.from_pretrained(self.path, local_files_only=True,
                                                            use_safetensors=True).to(self.device).eval()

    def detect_batch(self, jpegs: list[bytes]) -> list[list[tuple[float, tuple[float, float, float, float]]]]:
        """Per image: [(score, (x1, y1, x2, y2) normalised 0-1)], best first."""
        if self._model is None:
            self._load()
        images = [Image.open(io.BytesIO(j)).convert('RGB') for j in jpegs]
        request = self._processor(text=[list(self.queries)] * len(images), images=images,
                                  return_tensors='pt').to(self.device)
        with self._torch.inference_mode():
            self.forward_calls += 1
            self.image_inputs += len(images)
            output = self._model(**request)
        results = self._processor.post_process_grounded_object_detection(
            output, threshold=self.threshold, target_sizes=[(im.height, im.width) for im in images])
        out = []
        for im, res in zip(images, results):
            found = [(float(sc), (b[0] / im.width, b[1] / im.height, b[2] / im.width, b[3] / im.height))
                     for b, sc in zip(res['boxes'].tolist(), res['scores'].tolist())]
            out.append(sorted(found, key=lambda item: -item[0]))
        return out


class MarkerTracker:
    """Detected target box -> target position (harness frame), without a depth camera.

    The marker gives a bearing ray from each camera. The position is, in this order:
      two_views  both robots saw it within 0.35 s: the rays' crossing in 3D. They look from opposite sides and from
                 above, so they cross cleanly in the vertical plane even 180 degrees apart; this also learns the
                 height of the box centre above the floor.
      ray        one robot: the nearer of where its ray meets the LiDAR map and where it meets the horizontal plane at
                 that learned height (a small ground robot's middle before any two-view fix). The MID360 sees at most 7 degrees
                 down, so a rover close by is usually not in the map and the plane gives the range.
    """

    def __init__(self, fov_deg: float = 85.0, camera_offset_m: float = 0.0):
        self.fov_deg = fov_deg
        self.camera_offset = camera_offset_m                 # camera ahead of the body origin along the heading
        self.rays: dict[str, tuple[float, tuple, tuple]] = {}
        self.marker_z: float | None = None
        self.default_marker_z = 0.33                       # box centre of a small ground robot, until two views fix it
        self.sources: dict[str, int] = {}
        self.history: list[tuple[float, float, float]] = []
        self.seen: dict[str, float] = {}
        self.rejected = 0
        self.detections: dict[str, dict] = {}               # last target detection per robot (recording)

    def locate_box(self, v: str, box, image_size, meta: dict, pitch_rad: float,
                   ranger: MapRanger | None = None) -> tuple[float, float] | None:
        """`box` normalised (x1, y1, x2, y2) of the target in this robot's frame, or None when not detected."""
        if box is None:
            self.detections[v] = {'stamp': meta.get('stamp'), 'quad': None}
            return None
        x1, y1, x2, y2 = box
        w, h = image_size
        self.detections[v] = {'stamp': meta.get('stamp'), 'quad': [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], 'xy': None}
        u, vv = (x1 + x2) / 2 * w, (y1 + y2) / 2 * h          # box centre: the car's middle
        pose = meta['capture_pose']
        heading = pose['heading']
        p0 = pose['position']
        origin = meta.get('camera_origin_m')
        if origin is None:
            origin = (p0[0] + self.camera_offset * math.cos(heading),
                      p0[1] + self.camera_offset * math.sin(heading), p0[2])
        direction = box_ray(heading, pitch_rad, u / w * 1000, vv / h * 1000, self.fov_deg, aspect=w / h)
        now = time.time()
        self.rays[v] = (now, origin, direction)
        point, source = self._fix(v, origin, direction, ranger, now)
        if point is None:
            return None
        x, y = float(point[0]), float(point[1])
        current = self.estimate() if self.history and now - self.history[-1][0] < 2.0 else None
        if current is not None and math.dist(current[0], (x, y)) > 1.5:
            self.rejected += 1                               # inconsistent with the track
            return None
        self.sources[source] = self.sources.get(source, 0) + 1
        self.history = [p for p in self.history if now - p[0] < 3.0] + [(now, x, y)]
        self.seen[v] = now
        self.detections[v].update(xy=[round(x, 2), round(y, 2)], source=source)
        return x, y

    def _fix(self, v, origin, direction, ranger, now):
        for other, (t, o2, d2) in self.rays.items():
            if other != v and now - t < 0.35:
                p = _crossing(origin, direction, o2, d2)
                if p is not None:
                    self.marker_z = float(p[2]) if self.marker_z is None else 0.7 * self.marker_z + 0.3 * float(p[2])
                    return p, 'two_views'
        best = None
        # before a two-view fix, a marker on a small ground robot is assumed ~0.5 m up (the floor would put a 0.5 m
        # marker 1.5x too far from 1.5 m flight height)
        plane_z = self.marker_z if self.marker_z is not None else self.default_marker_z
        if direction[2] < -0.02:
            t = (plane_z - origin[2]) / direction[2]
            if 0.3 < t < 12:
                best = (t, 'plane' if self.marker_z is not None else 'prior_plane')
        if ranger is not None:
            hit = ranger.ray(origin, direction)
            if hit and hit[1] == 'map' and (best is None or hit[0] < best[0]):
                best = (hit[0], 'map')
        if best is None:
            return None, None
        t = best[0]
        return np.asarray(origin) + t * np.asarray(direction), best[1]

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


class TeamMapper:
    """Cooperative frontier mapping of the whole room before the task, on the robots' shared LiDAR map.

    Frontier: free, observed cells of the planner grid (0.2 m, body margin included) at flight height that touch an
    unobserved cell. Whenever a robot is idle it gets the frontier cluster with the best size-for-distance score that is
    at least 2.5 m from the other robot's goal, so the two spread over the room instead of mapping the same corner;
    goals a robot could not reach are skipped. The LiDAR sees all around, so no turning in place: each robot faces its
    direction of travel (which also sweeps the camera over the room). Done when no cluster of `min_cells` is left.
    """

    def __init__(self, world, robots: dict, height: float, log, *, min_cells: int = 4, spread_m: float = 2.5):
        self.world, self.robots, self.height, self.log = world, robots, height, log
        self.names = list(robots)
        self.min_cells, self.spread = min_cells, spread_m
        self.goals: dict[str, tuple | None] = {v: None for v in self.names}
        self.failed: list[tuple[float, float]] = []
        self.frontier_xy: list = []
        self.assigned = 0

    def clusters(self) -> list[np.ndarray]:
        planner = self.world.planner
        blocked = self.world._slice(self.height)
        _, seen = self.world.map.blocked_2d(self.height - 0.3, self.height + 0.3)
        f = int(round(planner.cell / self.world.map.cell))
        nx, ny = blocked.shape
        observed = seen[:nx * f, :ny * f].reshape(nx, f, ny, f).any(axis=(1, 3))
        free = observed & ~blocked
        unknown = ~observed
        touch = np.zeros_like(unknown)
        touch[1:] |= unknown[:-1]
        touch[:-1] |= unknown[1:]
        touch[:, 1:] |= unknown[:, :-1]
        touch[:, :-1] |= unknown[:, 1:]
        frontier = free & touch
        label = np.zeros(frontier.shape, np.int32)
        out = []
        for start in zip(*np.nonzero(frontier)):              # 8-connected components
            if label[start]:
                continue
            label[start] = len(out) + 1
            stack, cells = [start], []
            while stack:
                i, j = stack.pop()
                cells.append((i, j))
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        q = (i + a, j + b)
                        if 0 <= q[0] < nx and 0 <= q[1] < ny and frontier[q] and not label[q]:
                            label[q] = len(out) + 1
                            stack.append(q)
            out.append(np.array(cells))
        return out

    async def step(self) -> bool:
        """Hand out goals to idle robots; True when the room is mapped."""
        planner = self.world.planner
        clusters = []
        for cells in self.clusters():
            if len(cells) < self.min_cells:
                continue
            pts = np.array([planner.xy(c) for c in cells])
            centre = pts.mean(axis=0)
            goal = tuple(pts[np.argmin(np.linalg.norm(pts - centre, axis=1))])
            if any(math.dist(goal, q) < 1.0 for q in self.failed):
                continue
            clusters.append((goal, len(cells)))
        self.frontier_xy = [list(map(float, g)) + [n] for g, n in clusters]
        if not clusters:
            return True
        for v in self.names:
            st = await self.robots[v].state()
            nav = st.get('navigation') or {}
            state = nav.get('state')
            goal = self.goals[v]
            if goal is not None and state == 'failed':
                self.failed.append(goal)
                self.goals[v] = goal = None
            still_frontier = goal is not None and any(math.dist(goal, g) < 1.0 for g, _ in clusters)
            if goal is not None and state not in ('arrived', 'cancelled', None) and still_frontier:
                continue                                     # on its way to a frontier that is still open
            p = st['position']
            others = [g for o, g in self.goals.items() if o != v and g is not None]
            def cost(item, spread=True):
                g, n = item
                if spread and any(math.dist(g, q) < self.spread for q in others):
                    return math.inf
                return math.dist(p[:2], g) - 0.1 * min(n, 30)   # nearer first, larger clusters a little earlier
            best = min(clusters, key=cost)
            if cost(best) == math.inf:
                best = min(clusters, key=lambda item: cost(item, spread=False))
            g = best[0]
            await self.robots[v].goal((g[0], g[1], self.height), math.atan2(g[1] - p[1], g[0] - p[0]))
            self.goals[v] = g
            self.assigned += 1
            self.log({'what': 'map_goal', 'v': v, 'goal': [round(c, 2) for c in g], 'cells': best[1],
                      'open_clusters': len(clusters)})
        return False

    def coverage_m2(self) -> float:
        _, seen = self.world.map.blocked_2d(self.height - 0.3, self.height + 0.3)
        return float(seen.sum()) * self.world.map.cell ** 2


class EncircleTeam:
    def __init__(self, world, robots: dict, params: dict, log, *, fov_deg: float = 85.0, camera_offset_m: float = 0.0,
                 map_budget_s: float | None = None, detector: CarDetector | None = None, cloud=None):
        self.world, self.robots, self.p, self.log = world, robots, params, log
        self.detector, self.cloud = detector, cloud
        self.confirmed = cloud is None                      # the cloud confirms the first lock
        self.tracker = MarkerTracker(fov_deg, camera_offset_m)
        self.map_budget_s = map_budget_s
        self.mapper: TeamMapper | None = None
        self._ranger: tuple[float, MapRanger] | None = None
        self._looked_from: list = []
        self._chased_trail = False
        self.axis: tuple[float, float] | None = None
        self.names = list(robots)
        self.hold_until = 0.0
        self.slots: list | None = None
        self.check: dict | None = None
        self.trail: list = []                                # target positions for the review video
        self.hold_started = None

    def _camera_height(self) -> float:
        # The upward-mounted scanner can miss the near edge of low partitions.
        # Allow up to 15 cm extra vertical clearance, retaining at least 15 cm
        # of headroom when the band permits. Keep narrow bands centred.
        low, high = self.p['height_m']
        middle = (low + high) / 2
        return middle + min(0.15, max(0.0, high - middle - 0.15))

    async def run(self, deadline_s: float) -> dict:
        t_end = self._sim_deadline(deadline_s)
        height = self._camera_height()
        for robot in self.robots.values():                  # both take off together
            await robot.command('takeoff', height_m=height)
        while any(self.world.phase[v] != 'airborne' for v in self.names) and self.world.now_sim() < t_end:
            await asyncio.sleep(0.1)
        self.log({'what': 'airborne', 'height_m': height})
        await self._map_room(height, t_end, deadline_s)
        turn = {v: 0 for v in self.names}
        phase = 'search'
        self._publish(phase, None)
        while self.world.now_sim() < t_end and not self.world.done:
            if self.world.now_sim() < self.world.blind_until:
                await self._hold_step(height)
                self._publish('hold', self.tracker.estimate(0.6))
                await asyncio.sleep(0.15)
                continue
            await self._look()
            est = self.tracker.estimate(0.6)
            if est is None or time.time() - self.tracker.history[-1][0] > 6:
                phase = 'search'
                self._publish(phase, None)
                for v in self.names:
                    st = await self.robots[v].state()
                    nav = st['navigation']
                    if nav and nav.get('state') not in ('arrived', 'failed', 'cancelled'):
                        continue
                    if turn[v] < 6:                          # one full look around in 60-degree steps
                        turn[v] += 1
                        await self.robots[v].goal(st['position'], st['heading'] + math.radians(60), turn_only=True)
                    else:                                    # then move: the target may be parked out of sight
                        turn[v] = 0
                        await self._search_move(v, st, height)
                await asyncio.sleep(0.2)
                continue
            if phase == 'search':
                self.log({'what': 'target_found', 'xy': [round(c, 2) for c in est[0]]})
                phase = 'encircle'
                self._chased_trail = False
                turn = {v: 0 for v in self.names}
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
        return {'phase': phase, 'track_points': len(self.tracker.history), 'fix_sources': self.tracker.sources,
                'marker_height_m': None if self.tracker.marker_z is None else round(self.tracker.marker_z, 2)}

    def _sim_deadline(self, deadline_s: float) -> float:
        """Deadline on the simulation clock (the evaluator's; with a gated clock it runs slower than the wall)."""
        return self.world.now_sim() + deadline_s

    async def _search_move(self, v, st, height) -> None:
        """Next search viewpoint for one robot: first ahead of the target's last track, then free mapped cells far
        from the places either robot has already looked from (each robot keeps to the cells nearer to itself)."""
        p = st['position']
        other = next(o for o in self.names if o != v)
        po = self.world.to_harness(self.world.state_of(other)['position'])
        planner, blocked = self.world.planner, self.world._slice(height)
        _, seen = self.world.map.blocked_2d(height - 0.3, height + 0.3)
        f = int(round(planner.cell / self.world.map.cell))
        nx, ny = blocked.shape
        free = seen[:nx * f, :ny * f].reshape(nx, f, ny, f).any(axis=(1, 3)) & ~blocked
        cells = np.argwhere(free)
        if not len(cells):
            return
        pts = np.array([planner.xy(c) for c in cells[::3]])
        looked = np.array(self._looked_from + [p[:2], po[:2]])
        far = np.min(np.linalg.norm(pts[:, None, :] - looked[None, :, :], axis=2), axis=1)
        mine = np.linalg.norm(pts - np.asarray(p[:2]), axis=1) <= np.linalg.norm(pts - np.asarray(po[:2]), axis=1)
        score = far - 0.15 * np.linalg.norm(pts - np.asarray(p[:2]), axis=1) - np.where(mine, 0.0, 3.0)
        if self.trail and not self._chased_trail:
            # ahead of the last track: the target kept driving after it was lost
            (t, x, y), last = self.trail[-1], self.tracker.estimate()
            vx, vy = last[1] if last else (0.0, 0.0)
            ahead = np.array([x + vx * min(20.0, time.time() - t), y + vy * min(20.0, time.time() - t)])
            score = score - 0.6 * np.linalg.norm(pts - ahead, axis=1)
            self._chased_trail = True
        goal = pts[int(np.argmax(score))]
        self._looked_from.append(tuple(goal))
        await self.robots[v].goal((float(goal[0]), float(goal[1]), height),
                                  math.atan2(goal[1] - p[1], goal[0] - p[0]))
        self.log({'what': 'search_move', 'v': v, 'goal': [round(float(c), 2) for c in goal]})

    async def _look(self) -> None:
        """One frame from each robot; the detector boxes the car, rays locate it (no depth camera, no marker)."""
        ranger = await self._map_ranger()
        frames = await asyncio.gather(*(self._frame(v) for v in self.names))
        got = [(v, f) for v, f in zip(self.names, frames) if f]
        if not got:
            return
        boxes = await asyncio.to_thread(self.detector.detect_batch, [f[0] for _, f in got])
        for (v, (jpeg, meta)), found in zip(got, boxes):
            size = Image.open(io.BytesIO(jpeg)).size
            box = found[0][1] if found else None
            if box is not None and not self.confirmed:
                box = await self._confirm(v, jpeg, box)
            pitch = (await self.robots[v].state())['gimbal_pitch']
            self.tracker.locate_box(v, box, size, meta, pitch, ranger)

    async def _confirm(self, v, jpeg, box):
        """First lock only: the cloud checks the crop is the task's target (not a box, plant or the other drone)."""
        x1, y1, x2, y2 = box
        im = Image.open(io.BytesIO(jpeg)).convert('RGB')
        w, h = im.size
        pad = 0.5 * max(x2 - x1, y2 - y1)
        crop = im.crop((max(0, int((x1 - pad) * w)), max(0, int((y1 - pad) * h)),
                        min(w, int((x2 + pad) * w)), min(h, int((y2 + pad) * h))))
        if crop.width < 336:
            crop = crop.resize((336, max(1, round(crop.height * 336 / crop.width))))
        buf = io.BytesIO()
        crop.save(buf, 'JPEG', quality=92)
        target = self.p.get('target') or 'target vehicle'
        marker = self.p.get('marker')
        question = (f'Is the main object in the middle of this crop the {target}'
                    + (f' (it carries {marker})' if marker else '') +
                    '? Reply with one JSON object: {"is_target": <true|false>}.')
        try:
            raw = await self.cloud.complete(question, buf.getvalue(), tokens=60)
        except Exception as exc:                            # noqa: BLE001  (cloud down: trust the detector)
            self.log({'what': 'confirm_unavailable', 'error': repr(exc)[:120]})
            self.confirmed = True
            return box
        ok = bool(raw.get('is_target'))
        self.log({'what': 'target_confirmed' if ok else 'target_rejected', 'v': v, 'box': [round(c, 3) for c in box]})
        self.confirmed = ok
        return box if ok else None

    async def _map_ranger(self) -> MapRanger | None:
        if self._ranger and time.time() - self._ranger[0] < 1.0:
            return self._ranger[1]
        try:
            local = await self.robots[self.names[0]].local_map()
        except Exception:                                   # noqa: BLE001
            return self._ranger[1] if self._ranger else None
        if local.get('status') != 'ready':
            return self._ranger[1] if self._ranger else None
        ranger = await asyncio.to_thread(MapRanger, local.get('occupied'), local.get('voxel_m', 0.1))
        self._ranger = (time.time(), ranger)
        return ranger

    async def _map_room(self, height: float, t_end: float, deadline_s: float) -> None:
        """Map the whole room together before the task (the cameras keep looking for the marker)."""
        # until no frontier is left; the cap (simulation seconds, the evaluator's clock) only guards against a frontier
        # that never closes
        budget = self.map_budget_s if self.map_budget_s is not None else min(600.0, 0.6 * deadline_s)
        self.mapper = TeamMapper(self.world, self.robots, height, self.log)
        started, sim0 = time.time(), self.world.now_sim()
        reason = 'budget'
        while self.world.now_sim() < t_end and self.world.now_sim() < sim0 + budget and not self.world.done:
            await self._look()
            if await self.mapper.step():
                reason = 'no_frontier_left'
                break
            self._publish('map', self.tracker.estimate(0.6))
            await asyncio.sleep(0.2)
        self.log({'what': 'map_done', 'reason': reason, 'seconds': round(self.world.now_sim() - sim0, 1),
                  'mapped_m2': round(self.mapper.coverage_m2(), 1), 'goals': self.mapper.assigned,
                  'target_seen': bool(self.tracker.history)})

    def _publish(self, phase: str, est) -> None:
        """Team state for the episode recorder (world.team): what each robot is doing and why."""
        now = time.time()
        if est is not None and (not self.trail or now - self.trail[-1][0] > 0.4):
            self.trail = [p for p in self.trail if now - p[0] < 20] + [(now, round(est[0][0], 2), round(est[0][1], 2))]
        sim = self.world.now_sim()
        holding = sim < self.world.blind_until
        if holding and self.hold_started is None:
            self.hold_started = sim
        if not holding:
            self.hold_started = None
        self.world.team = {
            'phase': phase, 'params': {k: self.p[k] for k in ('radius_m', 'min_angle_deg', 'height_m', 'hold_s')},
            'target': None if est is None else {'xy': [round(c, 2) for c in est[0]], 'vel': [round(c, 2) for c in est[1]]},
            'trail': [[x, y] for _, x, y in self.trail],
            'axis': None if self.axis is None else [round(c, 3) for c in self.axis],
            'slots': None if self.slots is None else [[round(c, 2) for c in q] for q in self.slots],
            'check': self.check, 'holding': holding,
            'hold_elapsed_s': round(sim - self.hold_started, 2) if self.hold_started else 0.0,
            'detections': {v: d for v, d in self.tracker.detections.items()},
            'seen_age_s': {v: round(now - self.tracker.seen[v], 2) for v in self.names if v in self.tracker.seen},
            'names': self.names,
            'frontier': (self.mapper.frontier_xy[:300] if self.mapper is not None and phase == 'map' else None),
            'marker_z': None if self.tracker.marker_z is None else round(self.tracker.marker_z, 2)}

    async def _frame(self, v):
        try:
            return await self.robots[v].camera()
        except Exception:                                   # noqa: BLE001
            return None

    def _slots(self, centre, r, height):
        if self.axis is None:
            p0 = self.world.to_harness(self.world.state_of(self.names[0])['position'])
            a = math.atan2(p0[1] - centre[1], p0[0] - centre[0])
            self.axis = (math.cos(a), math.sin(a))
        a0 = math.atan2(self.axis[1], self.axis[0])
        blocked = self.world._slice(height)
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
        slots = self._slots((cx, cy), r, height)
        self.slots = slots
        for v, slot in zip(self.names, slots):
            st = await self.robots[v].state()
            p = st['position']
            face = math.atan2(cy - p[1], cx - p[0])
            await self.robots[v].goal((slot[0], slot[1], height), face)
            # gimbal: keep the target centred vertically (its learned height, or a small ground robot's middle)
            horiz = math.dist(p[:2], (cx, cy))
            z = self.tracker.marker_z if self.tracker.marker_z is not None else self.tracker.default_marker_z
            pitch = math.atan2(p[2] - z, max(0.5, horiz))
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
        if ok and self.world.now_sim() - self.hold_until > 2.0:      # simulation seconds (the evaluator's clock)
            self.world.blind_until = self.world.now_sim() + self.p['hold_s'] + 1.5
            self.hold_until = self.world.blind_until
            self.log({'what': 'formation_hold', 'radii': [round(x, 2) for x in radii], 'angle': round(angle),
                      'heights': [round(p[2], 2) for p in ps]})

    async def _hold_step(self, height) -> None:
        est = self.tracker.estimate(0.6)
        if est is None:
            return
        await self._encircle_step(est, height)
