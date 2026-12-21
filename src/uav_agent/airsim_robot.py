"""System 0 double on the WRP AirSim indoor benchmark: live LiDAR mapping and an EGO-style waypoint planner.

The harness talks to `AirSimRobot` exactly as it talks to the OWL SDK (`state`, `camera`, `local_map`, `goal`, ...).
`AirSimWorld` owns the benchmark episode and runs one loop for all vehicles:
observe (images only when a camera frame was requested) -> read each vehicle's LiDAR -> update the voxel map ->
track / re-plan each active goal -> act.

Frames: the harness frame is x north, y west, z up from the floor (right-handed, heading counter-clockwise).
AirSim world NED is x north, y east, z down.

Map: no prior map is loaded. Occupied and free voxels come only from the simulated MID360-like LiDAR that
scripts/launch_indoor_search.py adds when INDOOR_LIDAR=1. Free space is ray-cast, so an obstacle that moves away is
cleared and one that appears is added on the next scans.

Planner (`ego_planner` semantics): a goal is planned on a 2-D slice of the live map around the goal height and
tracked with velocity commands. Every tick the next 2 m of the path is re-checked against the newest map; a blocked
path is re-planned (an obstacle that appears near the route is avoided). In `ground` mode the vehicle keeps a fixed
height and the slice spans the whole body height, so obstacles can only be bypassed, never overflown.
"""
from __future__ import annotations

import asyncio
import heapq
import io
import math
import os
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .robot import SkillError


VELOCITY_COMMAND_S = 0.6


def quat_rotation(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


def ned_yaw(q) -> float:
    x, y, z, w = q
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


def _grid(depth: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Depth image -> (rows, cols) grid covering the whole image: median of each cell's pixels (0 = invalid)."""
    gx, gy = grid
    h, w = depth.shape
    if h % gy == 0 and w % gx == 0:                          # 540x960 into 90x160: whole 6x6 blocks
        out = np.median(depth.reshape(gy, h // gy, gx, w // gx), axis=(1, 3)).astype(np.float32)
        out[(out <= 0.05) | (out > 40)] = 0
        return out
    rows = np.minimum(np.arange(h) * gy // h, gy - 1)
    cols = np.minimum(np.arange(w) * gx // w, gx - 1)
    out = np.zeros((gy, gx), np.float32)
    for r in range(gy):
        band = depth[rows == r]
        for c in range(gx):
            cell = band[:, cols == c]
            out[r, c] = np.median(cell) if cell.size else 0
    out[(out <= 0.05) | (out > 40)] = 0
    return out


class VoxelMap:
    """Log-odds voxel grid in the harness frame, built from LiDAR scans only."""

    def __init__(self, center_xy, size_m=(30.0, 30.0, 5.0), cell=0.1):
        self.cell = cell
        self.shape = tuple(int(round(s / cell)) for s in size_m)
        self.origin = np.array([center_xy[0] - size_m[0]/2, center_xy[1] - size_m[1]/2, -0.5])
        self.logodds = np.zeros(self.shape, np.float32)
        self.seen = np.zeros(self.shape, bool)
        self.occ = np.zeros(self.shape, bool)              # logodds > 0.5, kept up to date per scan
        self.stamp = 0.0
        self.scans = 0
        self.version = 0

    def index(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ijk = np.floor((points - self.origin) / self.cell).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < np.array(self.shape)), axis=1)
        return ijk, ok

    def center(self, ijk: np.ndarray) -> np.ndarray:
        return self.origin + (ijk + 0.5) * self.cell

    def _flat(self, points: np.ndarray) -> np.ndarray:
        ijk, ok = self.index(points)
        ijk = ijk[ok]
        return np.unique(np.ravel_multi_index(ijk.T, self.shape))

    def integrate(self, sensor: np.ndarray, points: np.ndarray, max_range=14.0, free_step=0.12, free_range=10.0,
                  free_only: np.ndarray | None = None) -> None:
        """`free_only`: end points of beams that returned nothing (free up to the sensor's range, no hit)."""
        if free_only is not None and len(free_only):
            d = free_only - sensor
            t = np.arange(free_step, 1.0, free_step / max(1e-6, float(np.linalg.norm(d, axis=1).max())))
            open_samples = (sensor + d[:, None, :] * t[None, :, None]).reshape(-1, 3)
            flat = self._flat(open_samples)
            lo, se, oc = self.logodds.reshape(-1), self.seen.reshape(-1), self.occ.reshape(-1)
            lo[flat] = np.maximum(lo[flat] - 0.5, -2.0)
            se[flat] = True
            oc[flat] = lo[flat] > 0.5
        if not len(points):
            if free_only is not None and len(free_only):
                self.scans += 1
                self.version += 1
                self.stamp = time.time()
            return
        delta = points - sensor
        rng = np.linalg.norm(delta, axis=1)
        keep = (rng > 0.25) & (rng < max_range)
        points, delta, rng = points[keep], delta[keep], rng[keep]
        steps = np.arange(free_step, free_range, free_step)
        fractions = steps[None, :] / rng[:, None]
        valid = fractions < 1 - self.cell * 1.5 / np.maximum(rng[:, None], 1e-6)
        samples = (sensor + delta[:, None, :] * fractions[..., None])[valid]
        lo, se, oc = self.logodds.reshape(-1), self.seen.reshape(-1), self.occ.reshape(-1)
        free = self._flat(samples)
        lo[free] = np.maximum(lo[free] - 0.5, -2.0)          # stale hits (a moving rover) clear in ~4 scans
        se[free] = True
        # returns off the floor itself (a grounded drone's low beam) are free floor, never an obstacle for a ground robot
        hits = self._flat(points[points[:, 2] >= 0.12])
        lo[hits] = np.minimum(lo[hits] + 0.9, 2.0)
        se[hits] = True
        changed = np.concatenate([free, hits])
        oc[changed] = lo[changed] > 0.5
        self.scans += 1
        self.version += 1
        self.stamp = time.time()

    def occupied(self) -> np.ndarray:
        return self.occ

    def blocked_2d(self, z_lo: float, z_hi: float) -> tuple[np.ndarray, np.ndarray]:
        """Occupied and observed columns of a height band."""
        k0 = max(0, int((z_lo - self.origin[2]) / self.cell))
        k1 = min(self.shape[2], int(math.ceil((z_hi - self.origin[2]) / self.cell)))
        return self.occupied()[:, :, k0:k1].any(axis=2), self.seen[:, :, k0:k1].any(axis=2)

    def occupied_points(self, center, radius: float, limit=40000, z_band=(0.1, 2.8)) -> list:
        ijk = np.argwhere(self.occupied())
        pts = self.center(ijk)
        pts = pts[(np.linalg.norm(pts[:, :2] - np.asarray(center[:2]), axis=1) <= radius)
                  & (pts[:, 2] >= z_band[0]) & (pts[:, 2] <= z_band[1])]
        if len(pts) > limit:
            pts = pts[np.argsort(np.linalg.norm(pts[:, :2] - np.asarray(center[:2]), axis=1))[:limit]]
        return np.round(pts, 3).tolist()

    def free_points(self, center, radius: float, voxel=0.2, z_band=(0.15, 2.6)) -> list:
        """Free voxels of size `voxel`: every fine cell observed, none occupied."""
        f = int(round(voxel / self.cell))
        nx, ny, nz = (s // f for s in self.shape)
        seen = self.seen[:nx*f, :ny*f, :nz*f].reshape(nx, f, ny, f, nz, f)
        occ = self.occupied()[:nx*f, :ny*f, :nz*f].reshape(nx, f, ny, f, nz, f)
        free = seen.any(axis=(1, 3, 5)) & ~occ.any(axis=(1, 3, 5))
        ijk = np.argwhere(free)
        pts = self.origin + (ijk + 0.5) * voxel
        keep = (np.linalg.norm(pts[:, :2] - np.asarray(center[:2]), axis=1) <= radius) & \
            (pts[:, 2] >= z_band[0]) & (pts[:, 2] <= z_band[1])
        return np.round(pts[keep], 3).tolist()


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di*di + dj*dj > r*r or (di == 0 and dj == 0):
                continue
            shifted = np.zeros_like(mask)
            src = mask[max(0, -di):mask.shape[0]-max(0, di), max(0, -dj):mask.shape[1]-max(0, dj)]
            shifted[max(0, di):max(0, di)+src.shape[0], max(0, dj):max(0, dj)+src.shape[1]] = src
            out |= shifted
    return out


class GridPlanner:
    """A* on a coarse 2-D slice of the voxel map (EGO-like role: the agent only sends the goal)."""

    def __init__(self, vmap: VoxelMap, cell=0.2, radius=0.45):
        self.vmap, self.cell, self.radius = vmap, cell, radius

    def grid(self, z_lo: float, z_hi: float, radius: float | None = None) -> np.ndarray:
        key = (round(z_lo, 1), round(z_hi, 1), round(self.radius if radius is None else radius, 2), self.vmap.version)
        cache = getattr(self, '_cache', {})
        if key in cache:
            self.raw = cache[key][1]
            return cache[key][0]
        if cache and next(iter(cache))[3] != self.vmap.version:
            cache = {}
        fine, seen = self.vmap.blocked_2d(z_lo, z_hi)
        f = int(round(self.cell / self.vmap.cell))
        nx, ny = fine.shape[0] // f, fine.shape[1] // f
        coarse = fine[:nx*f, :ny*f].reshape(nx, f, ny, f).any(axis=(1, 3))
        observed = seen[:nx*f, :ny*f].reshape(nx, f, ny, f).any(axis=(1, 3))
        # occlusion shadow: unobserved cells right behind a seen surface are treated as part of the obstacle
        coarse = coarse | (~observed & dilate(coarse, int(round(0.4 / self.cell))))
        self.raw = coarse
        clearance = self.radius if radius is None else radius
        out = dilate(coarse, int(math.ceil(clearance / self.cell)))
        # A stop must leave the footprint inside the volume where LiDAR hits are retained.
        border = math.ceil(clearance / self.cell - 0.5)
        if border > 0:
            out[:border] = out[-border:] = True
            out[:, :border] = out[:, -border:] = True
        cache[key] = (out, coarse)
        self._cache = cache
        return out

    def ij(self, xy) -> tuple[int, int]:
        return (int((xy[0] - self.vmap.origin[0]) // self.cell), int((xy[1] - self.vmap.origin[1]) // self.cell))

    def xy(self, ij) -> tuple[float, float]:
        return (self.vmap.origin[0] + (ij[0] + 0.5) * self.cell, self.vmap.origin[1] + (ij[1] + 0.5) * self.cell)

    def plan(self, start, goal, blocked: np.ndarray, goal_ok: np.ndarray | None = None, *,
             footprint: np.ndarray | None = None) -> list[tuple[float, float]] | None:
        """`goal_ok`: cells where the body fits (smaller margin); a goal inside the planning margin may still be used."""
        s, g = self.ij(start), self.ij(goal)
        n = blocked.shape
        if not (0 <= g[0] < n[0] and 0 <= g[1] < n[1] and 0 <= s[0] < n[0] and 0 <= s[1] < n[1]):
            return None
        passable = ~blocked
        k = int(math.ceil(self.radius / self.cell)) + 1         # the robot may start inside the inflation margin
        raw = getattr(self, 'raw', np.zeros_like(blocked))
        passable[max(0, s[0]-k):s[0]+k+1, max(0, s[1]-k):s[1]+k+1] |= ~raw[max(0, s[0]-k):s[0]+k+1, max(0, s[1]-k):s[1]+k+1]
        passable[s] = True
        if not passable[g] and goal_ok is not None and goal_ok[g]:
            passable[max(0, g[0]-k):g[0]+k+1, max(0, g[1]-k):g[1]+k+1] |= goal_ok[max(0, g[0]-k):g[0]+k+1,
                                                                             max(0, g[1]-k):g[1]+k+1]
        if footprint is not None:
            passable &= ~footprint
        if not passable[s] or not passable[g]:
            return None
        h = lambda c: math.hypot(c[0] - g[0], c[1] - g[1])
        openq, came, cost = [(h(s), 0.0, s)], {}, {s: 0.0}
        steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while openq:
            _, c, cur = heapq.heappop(openq)
            if cur == g:
                path = [cur]
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                pts = [self.xy(p) for p in reversed(path)]
                pts[0], pts[-1] = tuple(start[:2]), tuple(goal[:2])
                return self.simplify(pts, ~passable)
            if c > cost.get(cur, 1e18):
                continue
            for di, dj, w in steps:
                nb = cur[0] + di, cur[1] + dj
                if not (0 <= nb[0] < n[0] and 0 <= nb[1] < n[1]) or not passable[nb]:
                    continue
                nc = c + w
                if nc < cost.get(nb, 1e18):
                    cost[nb], came[nb] = nc, cur
                    heapq.heappush(openq, (nc + h(nb), nc, nb))
        return None

    def line_free(self, a, b, blocked: np.ndarray) -> bool:
        length = math.dist(a[:2], b[:2])
        for t in np.linspace(0, 1, max(2, int(length / (self.cell * 0.5)))):
            i, j = self.ij((a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1])))
            if not (0 <= i < blocked.shape[0] and 0 <= j < blocked.shape[1]) or blocked[i, j]:
                return False
        return True

    def body_clear(self, start, end, radius):
        """Continuous clearance from a swept centre line to the latest occupied and shadow cells."""
        a, b = np.asarray(start[:2]), np.asarray(end[:2])
        origin = self.vmap.origin[:2]
        upper = origin + np.asarray(self.raw.shape) * self.cell
        if np.any(np.minimum(a, b) - radius < origin) or np.any(np.maximum(a, b) + radius > upper):
            return False
        # The circumscribed circle cheaply rules out distant cells.
        limit = radius + self.cell / math.sqrt(2)
        lo = np.maximum(0, self.ij(np.minimum(a, b)-limit))
        hi = np.minimum(self.raw.shape, np.add(self.ij(np.maximum(a, b)+limit), 1))
        cells = np.argwhere(self.raw[lo[0]:hi[0], lo[1]:hi[1]])
        if not len(cells):
            return True
        centers = self.vmap.origin[:2] + (cells + lo + 0.5) * self.cell
        delta = b-a
        squared_length = float(delta @ delta)
        offsets = centers-a
        if squared_length:
            along = np.clip((offsets @ delta)/squared_length, 0, 1)
            offsets = offsets - along[:, None]*delta
        centers = centers[np.sum(offsets * offsets, axis=1) < limit * limit]
        if not len(centers):
            return True

        # For a disjoint segment and square, a closest pair includes an endpoint
        # of the segment or a corner of the square. Check both against the true
        # square so an overestimate of its footprint cannot trap a stationary robot.
        half = self.cell / 2
        for point in (a, b):
            gap = np.maximum(np.abs(centers - point) - half, 0)
            if np.any(np.sum(gap * gap, axis=1) < radius * radius):
                return False
        if not squared_length:
            return True

        # Intersection is the remaining case. The separating axes for a segment
        # and an axis-aligned square are x, y and the segment normal.
        overlap = np.all((centers + half >= np.minimum(a, b)) & (centers - half <= np.maximum(a, b)), axis=1)
        normal = np.array([-delta[1], delta[0]])
        if np.any(overlap & (np.abs((centers - a) @ normal) <= half * np.abs(normal).sum())):
            return False
        for corner in ((-half, -half), (-half, half), (half, -half), (half, half)):
            relative = centers + corner - a
            along = np.clip((relative @ delta) / squared_length, 0, 1)
            gap = relative - along[:, None] * delta
            if np.any(np.sum(gap * gap, axis=1) < radius * radius):
                return False
        return True

    def simplify(self, pts, blocked):
        out, k = [pts[0]], 0
        while k < len(pts) - 1:
            nxt = len(pts) - 1
            while nxt > k + 1 and not self.line_free(pts[k], pts[nxt], blocked):
                nxt -= 1
            out.append(pts[nxt])
            k = nxt
        return out


@dataclass
class RoverNav:
    goal: tuple[float, float]
    yaw: float | None = None
    state: str = 'planning'
    error: str = ''
    path: list | None = None
    planned: float = 0.0
    fails: int = 0
    closest_m: float = math.inf
    last_heading: float | None = None
    swept_rad: float = 0.0

    def circling_goal(self, distance: float, heading: float) -> bool:
        """Detect a full turn on the final leg without getting closer to the parking position."""
        if self.last_heading is None or distance < self.closest_m - 0.1:
            self.closest_m, self.swept_rad = distance, 0.0
        else:
            self.swept_rad += math.remainder(heading - self.last_heading, math.tau)
        self.last_heading = heading
        return abs(self.swept_rad) >= math.tau


@dataclass
class Navigation:
    id: str
    goal: tuple[float, float, float]
    yaw: float
    turn_only: bool = False
    state: str = 'planning'
    error: str = ''
    path: list | None = None
    replans: int = 0
    started: float = field(default_factory=time.time)
    settled_since: float | None = None
    progress: list = field(default_factory=list)
    extra_margin: float = 0.0
    brake_until: float = 0.0


class AirSimWorld:
    """One benchmark episode shared by all vehicles."""

    def __init__(self, env, lidar_client, vehicles: list[str], *, ground_height_m: float | None = None,
                 max_speed=1.1, yaw_rate_deg_s=44.0, log=None, body_radius_m=0.5, profiles: dict | None = None,
                 rovers: dict | None = None, inspection_grid: bool = False):
        self.env, self._client, self.vehicles = env, lidar_client, vehicles
        # ground robots driven by the benchmark's Drive/Stop actions (bicycle kinematics): name -> capabilities
        self.rovers = dict(rovers or {})
        self.rover_nav: dict[str, RoverNav | None] = {r: None for r in self.rovers}
        import threading
        self.client_lock = threading.Lock()                  # the msgpack-rpc client is not thread-safe
        self.profiles = profiles or {}
        self.ground_height = ground_height_m
        self.inspection_grid = inspection_grid
        self.tracking_moving_target = False
        self.max_speed, self.yaw_rate = max_speed, yaw_rate_deg_s
        self.decel = 1.2                                     # m/s^2 used for the approach speed profile
        self.lag_s = float(os.environ.get('AIRSIM_LAG_S', 0.7))   # velocity-loop lag compensated for (measured)
        self.log = log or (lambda *_: None)
        self.obs = None
        self.floor_ned: float | None = None
        self.map: VoxelMap | None = None
        self.planner: GridPlanner | None = None
        self.nav: dict[str, Navigation | None] = {v: None for v in vehicles}
        self.manual: dict[str, tuple | None] = {v: None for v in vehicles}
        self.phase = {v: 'grounding' for v in vehicles}     # grounding -> grounded -> takeoff -> airborne -> landing
        self.target_height = {v: 0.0 for v in vehicles}
        self.pitch_deg = {v: 0.0 for v in vehicles}
        self.images: dict[str, tuple[bytes, dict]] = {}
        self.image_request = asyncio.Event()
        self.image_ready = asyncio.Event()
        self.jobs: dict[str, dict] = {}
        self.done = False
        self.ticks = 0
        self.tick_times: list[float] = []
        self.events: list[dict] = []
        self._braking_for_peer = set()
        self.error: str | None = None
        self.blind_until = -1.0                             # no camera requests until this simulation time
        self._touched: dict[str, bool] = {}
        # 'env': frames from the benchmark observation (the search evaluator scores those);
        # 'direct': synchronised colour + depth from one AirSim request (encirclement: no stalled observations)
        self.camera_source = 'env'
        self.inspection_camera_mounts = {}
        self._local_offset: dict[str, np.ndarray] = {}
        self._descent: dict[str, list] = {}
        # the search map uses the stock AirSim quadrotor (~1 m span); the encirclement map scales it to 0.4 m
        self.body_radius = body_radius_m
        self.recorder = None                                # airsim_record.Recorder for review videos
        self._lidar_stamp: dict = {}
        self._last_obs_lidar = 0.0
        # gated clock (as in the benchmark's own owl_sign example): the simulator stays paused and advances a fixed
        # step per control tick, so heavy observations and in-loop evaluation do not let sim time run ahead of control
        self.step_s: float | None = None
        # ablation only (--range-source aligned_depth): send a depth grid with each frame, as a depth camera would
        self.depth_enabled = False
        self.last_frames: dict[str, tuple[float, bytes]] = {}  # latest direct camera frame per vehicle (recording)
        self.team: dict | None = None                       # team-skill state published for recording
        self.team_events: list = []

    # ---------------------------------------------------------------- frames
    def to_harness(self, ned) -> tuple[float, float, float]:
        return float(ned[0]), float(-ned[1]), float(self.floor_ned - ned[2])

    def heading(self, q) -> float:
        return -ned_yaw(q)

    def state_of(self, v) -> dict:
        st = self.obs.vehicles[v]['state']
        return st

    # ---------------------------------------------------------------- main loop
    async def run(self) -> None:
        try:
            await self._run()
        except Exception as exc:                            # noqa: BLE001
            import traceback
            self.error = traceback.format_exc()
            self.log({'what': 'world_loop_error', 'error': repr(exc)})
            raise
        finally:
            self.done = True
            self.image_ready.set()
            if self.step_s:                                  # leave the simulator running for the evaluator's report
                try:
                    with self.client_lock:
                        self._client.simPause(False)
                except Exception:                           # noqa: BLE001
                    pass

    async def _run(self) -> None:
        self.obs = await asyncio.to_thread(self.env.observe, 30, include_images=self.camera_source == 'env')
        with_images = for_agent = True
        while not self.obs.done and not self.done:
            t0 = time.time()
            self._scan_all()
            if with_images and for_agent:
                for v in self.vehicles:
                    self._store_images(v)
                self.image_ready.set()
            if self.recorder is not None:
                try:
                    self.recorder.tick(self)
                except Exception as exc:                    # noqa: BLE001  (review aid only: never stop the flight)
                    self.log({'what': 'recorder_error', 'error': repr(exc)})
                    self.recorder = None
            actions = {v: self._control(v) for v in self.vehicles}
            self._guard_peer_clearance(actions)
            actions.update({r: self._rover_control(r) for r in self.rovers})
            await asyncio.to_thread(self.env.act, {v: a for v, a in actions.items() if a})
            if self.step_s:
                await asyncio.to_thread(self._advance_clock, self.step_s)
            for_agent = self.image_request.is_set()
            # frames the recorder asks for are not handed to the agent (it gets only frames taken after its request)
            # the recorder only takes observation frames when the agent uses them too (direct requests: never)
            recording = self.recorder is not None and self.camera_source == 'env' and self.recorder.due()
            with_images = (for_agent or recording) and self.now_sim() >= self.blind_until
            if with_images and for_agent:
                self.image_request.clear()
            if self.rovers:                                  # LiDAR through the observation costs ~0.35 s: rovers 1 Hz
                lidar = time.time() - self._last_obs_lidar > 1.0
                if lidar:
                    self._last_obs_lidar = time.time()
                self.obs = await asyncio.to_thread(self.env.observe, 30, include_images=with_images, include_lidar=lidar)
            else:
                self.obs = await asyncio.to_thread(self.env.observe, 30, include_images=with_images)
            self.ticks += 1
            self.tick_times.append(round(time.time() - t0, 3))
            if not self.step_s:
                await asyncio.sleep(max(0.0, 0.12 - (time.time() - t0)))
        self.done = True
        self.image_ready.set()

    def _store_images(self, v) -> None:
        img = (self.obs.vehicles[v].get('images') or {})
        if not img or self.floor_ned is None:
            return
        raw = next(iter(img.values()))
        st = self.state_of(v)
        pil = Image.open(io.BytesIO(raw['data'])).convert('RGB')
        buf = io.BytesIO()
        pil.save(buf, 'JPEG', quality=90)
        now = time.time()
        pose = {'position': list(self.to_harness(st['position'])), 'heading': self.heading(st['orientation_xyzw']),
                'epoch': 0, 'frame': 'world'}
        # colour only by default: ranges come from the LiDAR map (map_range.py), as on a robot without a depth camera
        meta = {'stamp_s': now, 'stamp': now, 'capture_pose': pose, 'sim_time_s': self.obs.time_s}
        if v in self.inspection_camera_mounts:
            camera_ned = np.asarray(st['position']) + quat_rotation(st['orientation_xyzw']) @ self.inspection_camera_mounts[v]
            meta['camera_origin_m'] = self.to_harness(camera_ned)
        if self.depth_enabled:
            depth = self._aligned_depth(v)
            if depth is not None:
                meta['aligned_depth_mm'] = depth
        self.images[v] = (buf.getvalue(), meta)

    def direct_frame(self, v) -> tuple[bytes, dict]:
        """One colour frame straight from AirSim (no observation round trip), with its capture pose."""
        import airsim
        st = self.state_of(v)
        pose = {'position': list(self.to_harness(st['position'])), 'heading': self.heading(st['orientation_xyzw']),
                'epoch': 0, 'frame': 'world'}
        with self.client_lock:
            scene = self._client.simGetImages([airsim.ImageRequest('FrontCamera', airsim.ImageType.Scene, False, True)],
                                              vehicle_name=v)[0]
        now = time.time()
        pil = Image.open(io.BytesIO(bytes(scene.image_data_uint8))).convert('RGB')
        buf = io.BytesIO()
        pil.save(buf, 'JPEG', quality=90)
        self.last_frames[v] = (now, buf.getvalue())
        return buf.getvalue(), {'stamp_s': now, 'stamp': now, 'capture_pose': pose, 'sim_time_s': self.obs.time_s}

    def _aligned_depth(self, v, grid=(160, 90)) -> list | None:
        """Depth from the same camera (the OWL gimbal camera's aligned range), as a coarse grid in millimetres."""
        import airsim
        try:
            with self.client_lock:
                response = self._client.simGetImages([airsim.ImageRequest('FrontCamera', airsim.ImageType.DepthPerspective,
                                                                          True, False)], vehicle_name=v)[0]
        except Exception:                                    # noqa: BLE001
            return None
        if not response.width:
            return None
        depth = np.asarray(response.image_data_float, np.float32).reshape(response.height, response.width)
        coarse = _grid(depth, grid)
        return np.round(coarse * 1000).astype(int).tolist()

    def _scan_obs_lidar(self, v) -> bool:
        """LiDAR frames delivered with the observation (sensor-local NED, body axes); True if one was used."""
        frames = self.obs.vehicles.get(v, {}).get('lidars') or {}
        caps = (self.obs.vehicles.get(v, {}).get('capabilities') or {}).get('lidars') or {}
        used = False
        for name, frame in frames.items():
            pts = np.asarray(frame.get('points') or [], np.float32).reshape(-1, 3)
            if not len(pts) or frame.get('timestamp') == self._lidar_stamp.get((v, name)):
                continue
            self._lidar_stamp[(v, name)] = frame.get('timestamp')
            st = self.state_of(v)
            R = quat_rotation(tuple(st['orientation_xyzw']))
            offset = np.asarray((caps.get(name) or {}).get('position_body_m', [0, 0, 0]), float)
            sensor_ned = np.asarray(st['position'], float) + R @ offset
            world_ned = pts @ R.T + sensor_ned
            cfg = caps.get(name) or {}
            missing = self._missing_beams(pts, cfg) * float(cfg.get('range_m', 3.0))
            open_ned = missing @ R.T + sensor_ned
            used = True
            if self.floor_ned is None:
                continue
            # ground robots report heights against their own floor level (the drones' frame starts at their spawn)
            floor = self.rovers[v].get('floor_z_ned_m', self.floor_ned) if v in self.rovers else self.floor_ned
            sensor = np.array([sensor_ned[0], -sensor_ned[1], floor - sensor_ned[2]])
            if self.map is None:
                self._initialize_map(sensor[:2])
            harness = np.column_stack([world_ned[:, 0], -world_ned[:, 1], floor - world_ned[:, 2]])
            open_h = np.column_stack([open_ned[:, 0], -open_ned[:, 1], floor - open_ned[:, 2]])
            self.map.integrate(sensor, self._drop_team(harness, v), free_only=open_h)
        return used

    @staticmethod
    def _missing_beams(pts_sensor: np.ndarray, cfg: dict, az_step_deg: float = 3.0) -> np.ndarray:
        """Unit directions (sensor NED axes) of the scan's beams that returned nothing, from the declared pattern."""
        channels = int(cfg.get('channels') or 0)
        low, high = cfg.get('vertical_fov_deg', [-7, 52])
        if channels < 1:
            return np.zeros((0, 3))
        elev = np.radians(np.linspace(low, high, channels)) if channels > 1 else np.radians([low])
        n_az = int(round(360 / az_step_deg))
        hit = np.zeros((channels, n_az), bool)
        if len(pts_sensor):
            e = np.arctan2(-pts_sensor[:, 2], np.hypot(pts_sensor[:, 0], pts_sensor[:, 1]))
            a = np.arctan2(pts_sensor[:, 1], pts_sensor[:, 0])
            ci = np.argmin(np.abs(e[:, None] - elev[None, :]), axis=1)
            ai = (np.floor((a % (2 * np.pi)) / np.radians(az_step_deg)).astype(int)) % n_az
            hit[ci, ai] = True
        ci, ai = np.nonzero(~hit)
        az = (ai + 0.5) * np.radians(az_step_deg)
        el = elev[ci]
        return np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)])

    def _drop_team(self, pts: np.ndarray, observer: str) -> np.ndarray:
        """Remove returns off the team's own robots (their poses are known): another robot is not a static obstacle,
        and marking it would wall in the robot it hit."""
        if not len(pts):
            return pts
        keep = np.ones(len(pts), bool)
        for v in self.vehicles:
            if v != observer:
                x, y, z = self.to_harness(self.state_of(v)['position'])
                keep &= ~((np.hypot(pts[:, 0] - x, pts[:, 1] - y) < 0.45) & (np.abs(pts[:, 2] - z) < 0.4))
        for r in self.rovers:
            if r != observer:
                x, y, z, _ = self.rover_pose(r)
                keep &= ~((np.hypot(pts[:, 0] - x, pts[:, 1] - y) < 0.55) & (pts[:, 2] < z + 0.5))
        return pts[keep]

    def now_sim(self) -> float:
        """Simulation time of the latest observation (the evaluator's clock)."""
        return self.obs.time_s if self.obs is not None else 0.0

    def _advance_clock(self, dt: float) -> None:
        with self.client_lock:
            if not self._client.simIsPause():
                self._client.simPause(True)
            self._client.simContinueForTime(dt)
        end = time.monotonic() + 20
        while time.monotonic() < end:
            with self.client_lock:
                if self._client.simIsPause():
                    return
            time.sleep(0.003)
        raise TimeoutError('simulation did not pause after a clock step')

    def _lidar_name(self, v) -> str:
        names = list((self.profiles.get(v) or {}).get('lidars') or {})
        return names[0] if names else 'Lidar'

    def _scan_all(self) -> None:
        for r in self.rovers:                                # ground robots: only through the observation
            self._scan_obs_lidar(r)
        for v in self.vehicles:
            st = self.state_of(v)
            try:
                with self.client_lock:
                    data = self._client.getLidarData(lidar_name=self._lidar_name(v), vehicle_name=v)
            except Exception as exc:                        # noqa: BLE001
                self.log({'what': 'lidar_error', 'v': v, 'error': repr(exc)})
                continue
            pts = np.asarray(data.point_cloud, np.float32).reshape(-1, 3)
            if not len(pts):
                continue
            # use the pose the LiDAR reports for its own scan (vehicle-local NED); the offset to the world frame of the
            # observations is constant, measured once while the vehicle is still
            lp, lq = data.pose.position, data.pose.orientation
            local = np.array([lp.x_val, lp.y_val, lp.z_val])
            vel = st.get('velocity') or [0, 0, 0]
            if v not in self._local_offset:
                if math.hypot(*vel[:3]) > 0.05:
                    continue
                self._local_offset[v] = np.asarray(st['position']) - local
            R = quat_rotation((lq.x_val, lq.y_val, lq.z_val, lq.w_val))
            cfg = ((self.profiles.get(v) or {}).get('lidars') or {}).get(self._lidar_name(v)) or {}
            mount = np.asarray(cfg.get('position_body_m', [0.0, 0.0, -0.12]), float)
            sensor_ned = local + self._local_offset[v] + R @ mount
            world_ned = pts @ R.T + sensor_ned
            open_ned = None
            if cfg.get('channels'):                           # sparse sensor: beams without a return are free
                open_ned = (self._missing_beams(pts, cfg) * float(cfg.get('range_m', 3.0))) @ R.T + sensor_ned
            if self.floor_ned is None:
                continue                                    # set by touch-down in the grounding phase
            if self.map is None:
                self._initialize_map(self.to_harness(sensor_ned)[:2])
            harness = np.column_stack([world_ned[:, 0], -world_ned[:, 1], self.floor_ned - world_ned[:, 2]])
            open_h = None if open_ned is None else np.column_stack([open_ned[:, 0], -open_ned[:, 1],
                                                                    self.floor_ned - open_ned[:, 2]])
            self.map.integrate(np.array(self.to_harness(sensor_ned)), self._drop_team(harness, v), free_only=open_h)

    # ---------------------------------------------------------------- control
    # ---------------------------------------------------------------- ground robots
    def rover_pose(self, r) -> tuple[float, float, float, float]:
        """(x, y, z, heading) of a ground robot in the harness frame."""
        st = self.state_of(r)
        floor = self.rovers[r].get('floor_z_ned_m', 0.0)
        return st['position'][0], -st['position'][1], floor - st['position'][2], self.heading(st['orientation_xyzw'])

    def rover_frame(self, r) -> tuple[bytes, dict]:
        """The ground robot's fixed front camera (external AirSim camera), with its capture pose."""
        import airsim
        x, y, z, h = self.rover_pose(r)
        with self.client_lock:
            scene = self._client.simGetImages([airsim.ImageRequest(r + '_front', airsim.ImageType.Scene, False, True)],
                                              external=True)[0]
        now = time.time()
        pil = Image.open(io.BytesIO(bytes(scene.image_data_uint8))).convert('RGB')
        buf = io.BytesIO()
        pil.save(buf, 'JPEG', quality=90)
        self.last_frames[r] = (now, buf.getvalue())
        cam = (self.rovers[r].get('camera') or {}).get('position_body_m', [0.38, 0, -0.025])
        # The mount is forward/right/down. The harness frame uses left and up.
        origin = [x + cam[0] * math.cos(h) + cam[1] * math.sin(h),
                  y + cam[0] * math.sin(h) - cam[1] * math.cos(h), z - cam[2]]
        pose = {'position': [x, y, z], 'heading': h, 'epoch': 0, 'frame': 'world'}
        return buf.getvalue(), {'stamp_s': now, 'stamp': now, 'capture_pose': pose, 'camera_origin_m': origin,
                                'sim_time_s': self.obs.time_s}

    def _rover_control(self, r) -> dict | None:
        """Pure pursuit on the LiDAR map (body-height slice, rover footprint) with Drive/Stop; reverses with opposite
        steering when the path or the final heading lies behind (bicycle kinematics: no turning in place)."""
        nav = self.rover_nav.get(r)
        if nav is None or self.map is None:
            return None                                      # Drive commands lapse on their own (duration)
        if nav.state in ('arrived', 'failed'):
            return {'type': 'Stop'}
        caps = self.rovers[r]
        max_speed = 0.98 * caps.get('max_speed_mps', 0.7)
        max_steer = 0.98 * caps.get('max_steering_deg', 30)
        wheelbase = caps.get('wheelbase_m', 0.46)
        x, y, _, h = self.rover_pose(r)
        radius = 0.5 * max(caps.get('size_m', [0.75, 0.48])[1], 0.4) + 0.2
        blocked = self.planner.grid(0.08, 0.75, radius=radius)
        dist = math.dist((x, y), nav.goal[:2])
        if dist < 0.3:
            nav.last_heading = None
            if nav.yaw is None:
                nav.state = 'arrived'
                return {'type': 'Stop'}
            err = math.remainder(nav.yaw - h, math.tau)
            if abs(err) < math.radians(10):
                nav.state = 'arrived'
                return {'type': 'Stop'}
            # align in place by alternating short forward/backward arcs (a K-turn)
            nav.k_turn = getattr(nav, 'k_turn', 0) + 1
            forward = (nav.k_turn // 8) % 2 == 0
            steer = max_steer * (1 if err > 0 else -1) * (1 if forward else -1)
            return {'type': 'Drive', 'params': {'speed_mps': 0.25 if forward else -0.25, 'steering_deg': -steer,
                                                'duration_s': 0.4}}
        if nav.path is None or time.time() - nav.planned > 2.0:
            nav.path = self.planner.plan((x, y), nav.goal[:2], blocked, goal_ok=~self.planner.grid(0.08, 0.75, radius=0.3))
            nav.planned = time.time()
            if nav.path is None:
                nav.fails += 1
                if nav.fails > 15:
                    nav.state, nav.error = 'failed', 'no path for the ground robot'
                return {'type': 'Stop'}
            nav.fails = 0
        while len(nav.path) > 1 and math.dist((x, y), nav.path[0]) < 0.35:
            nav.path.pop(0)
        if len(nav.path) > 1:
            nav.last_heading = None
        elif nav.circling_goal(dist, h):
            nav.state, nav.error = 'failed', 'ground robot circled the waypoint without approaching'
            return {'type': 'Stop'}
        target = self._lookahead((x, y, 0), nav.path, 0.7)
        dx, dy = target[0] - x, target[1] - y
        lx = math.cos(h) * dx + math.sin(h) * dy               # target in the rover frame (x forward, y left)
        ly = -math.sin(h) * dx + math.cos(h) * dy
        reverse = lx < -0.1 and abs(ly) < 1.5 * abs(lx)
        if reverse:
            lx, ly = -lx, ly
        curvature = 2 * ly / max(0.2, lx * lx + ly * ly)
        steer = math.degrees(math.atan(wheelbase * curvature))
        if not reverse and lx < 0.1:                         # target beside or behind: full lock
            steer = max_steer * (1 if ly > 0 else -1)
        steer = max(-max_steer, min(max_steer, steer))
        speed = min(max_speed, 0.25 + 0.5 * dist, 0.45 if abs(steer) > 15 else max_speed)
        nav.state = 'moving'
        # benchmark steering is positive to the right (NED yaw); harness left-positive
        return {'type': 'Drive', 'params': {'speed_mps': -speed if reverse else speed, 'steering_deg': -steer,
                                            'duration_s': 0.6}}

    def _guard_peer_clearance(self, actions):
        """Stop simulated aircraft commands that close on another aircraft's body."""
        if len(self.vehicles) < 2:
            return
        positions = {}
        measured = {}
        commands = {}
        for vehicle in self.vehicles:
            state = self.state_of(vehicle)
            positions[vehicle] = np.asarray(state['position'])
            measured[vehicle] = np.asarray(state.get('velocity') or [0, 0, 0])
            action = actions.get(vehicle) or {}
            if action.get('type') == 'MoveByVelocity':
                commands[vehicle] = np.asarray(action['params']['velocity'])

        clearance = 2 * self.body_radius + 0.05
        stopped = set()
        stationary = np.zeros(3)
        for vehicle, command in commands.items():
            duration = actions[vehicle]['params']['duration_s']
            for peer in self.vehicles:
                offset = positions[peer] - positions[vehicle]
                if command @ offset <= 0:
                    continue
                # A peer may be coasting, following its command, or braking in this tick.
                for velocity in (measured[peer], commands.get(peer, stationary), stationary):
                    relative = command - velocity
                    approach = float(relative @ offset)
                    if approach <= 0:
                        continue
                    speed_sq = float(relative @ relative)
                    horizon = duration + self.lag_s + math.sqrt(speed_sq) / (2 * self.decel)
                    closest = offset - min(horizon, approach / speed_sq) * relative
                    if closest @ closest < clearance ** 2:
                        stopped.add(vehicle)
                        break
                if vehicle in stopped:
                    break
        for vehicle in stopped:
            actions[vehicle]['params']['velocity'] = [0.0, 0.0, 0.0]
        for vehicle in stopped - self._braking_for_peer:
            self.events.append({'what': 'peer_brake', 'v': vehicle, 't': time.time()})
        self._braking_for_peer = stopped

    def _velocity(self, v, vx, vy, vz, yaw_rate) -> dict:
        """Velocity command in the harness frame -> benchmark action (world NED), within the vehicle's limits."""
        profile = self.profiles.get(v, {})
        limit = 0.98 * profile.get('max_speed_mps', 1e9)
        norm = math.sqrt(vx*vx + vy*vy + vz*vz)
        if norm > limit:
            vx, vy, vz = (c * limit / norm for c in (vx, vy, vz))
        yaw_limit = math.radians(0.98 * profile.get('max_yaw_rate_deg_s', 45))
        yaw_rate = max(-yaw_limit, min(yaw_limit, yaw_rate))
        return {'type': 'MoveByVelocity', 'params': {'velocity': [float(vx), float(-vy), float(-vz)], 'frame': 'world_ned',
                                                    'duration_s': VELOCITY_COMMAND_S, 'yaw_rate_deg_s': float(-math.degrees(yaw_rate))}}

    def _control(self, v) -> dict | None:
        st = self.state_of(v)
        if self.floor_ned is None or self.phase[v] == 'grounding' and not self._touched.get(v):
            # touch-down calibration: descend until the vehicle rests on the floor; the floor is 8 cm below its origin
            vz_ned = (st.get('velocity') or [0, 0, 0])[2]
            hist = self._descent.setdefault(v, [])
            hist.append((time.time(), st['position'][2], vz_ned))
            # the last 0.8 s, or the last 4 samples when the loop is slow (heavy observations: 3 robots + LiDAR)
            recent = [h for h in hist if time.time() - h[0] < 0.8]
            if len(recent) < 3 and len(hist) >= 4 and hist[-1][0] - hist[-4][0] < 3.0:
                recent = hist[-4:]
            # resting = the height stopped changing (some scenes report a small constant vertical velocity at rest)
            if len(hist) > 8 and len(recent) >= 3 and max(h[1] for h in recent) - min(h[1] for h in recent) < 0.015 \
                    and (all(abs(h[2]) < 0.05 for h in recent) or len(hist) > 30):
                self._touched[v] = True
                floor = st['position'][2] + 0.08
                self.floor_ned = floor if self.floor_ned is None else max(self.floor_ned, floor)
                self.log({'what': 'floor_by_touchdown', 'v': v, 'floor_ned': round(self.floor_ned, 3)})
            else:
                return {'type': 'MoveByVelocity', 'params': {'velocity': [0.0, 0.0, min(0.5, 0.98 * self.profiles.get(v, {}).get(
                    'max_speed_mps', 1e9))], 'frame': 'world_ned', 'duration_s': 0.6, 'yaw_rate_deg_s': 0.0}}
        p = self.to_harness(st['position'])
        vel = st.get('velocity') or [0, 0, 0]
        speed = math.hypot(vel[0], vel[1])
        heading = self.heading(st['orientation_xyzw'])
        phase = self.phase[v]
        if phase == 'grounding':
            if self.ground_height is not None:              # ground robot: fixed body height, never "airborne"
                self.phase[v], self.target_height[v] = 'ground_robot', self.ground_height
            else:
                self.phase[v] = 'grounded'
        if self.phase[v] == 'grounded':
            return self._velocity(v, 0, 0, -0.3, 0)
        if phase == 'landing':
            if p[2] < 0.12 and abs(vel[2]) < 0.05:
                self.phase[v] = 'grounded'
                self._finish_job(v, 'land')
                return {'type': 'Hover'}
            return self._velocity(v, 0, 0, -0.45, 0)
        if phase == 'takeoff':
            if abs(p[2] - self.target_height[v]) < 0.06 and abs(vel[2]) < 0.1:
                self.phase[v] = 'airborne'
                self._finish_job(v, 'takeoff')
            return self._velocity(v, 0, 0, max(-0.5, min(0.6, 1.2 * (self.target_height[v] - p[2]))), 0)
        if self.manual[v] is not None:
            vx, vy, vz, yr, until = self.manual[v]
            if time.time() < until:
                return self._velocity(v, vx, vy, vz, yr)
            self.manual[v] = None
        nav = self.nav[v]
        z_goal = nav.goal[2] if nav and self.ground_height is None else self.target_height[v]
        vz = max(-0.5, min(0.5, 1.2 * (z_goal - p[2])))
        if nav is None or nav.state in ('arrived', 'failed', 'cancelled'):
            if nav is not None and nav.state == 'arrived':
                yr = self._yaw_rate(nav.yaw - heading)
                return self._velocity(v, *self._hold_velocity(p, nav.goal), vz, yr)
            return self._velocity(v, 0, 0, vz, 0)
        yaw_err = math.remainder(nav.yaw - heading, math.tau)
        if nav.turn_only:
            nav.state = 'executing'
            if abs(yaw_err) < math.radians(5) and speed < 0.12:
                nav.state = 'arrived'
            return self._velocity(v, *self._hold_velocity(p, nav.goal), vz, self._yaw_rate(yaw_err))
        if time.time() - nav.started > 40:
            nav.state, nav.error = 'failed', 'goal not reached in 40 s'
            return self._velocity(v, 0, 0, vz, 0)
        blocked = self._slice(z_goal, nav.extra_margin)
        if nav.path is None or not self._path_clear(p, nav.path):
            if nav.path is not None:
                nav.replans += 1
                nav.brake_until = time.time() + 0.7         # stop first: the new route may bend sharply
                self.events.append({'what': 'replan', 'v': v, 'goal': nav.id, 'pos': [round(c, 2) for c in p], 't': time.time()})
            nav.path = self._checked_plan(p, nav.goal, blocked, goal_ok=~self._thin(p))
            if nav.path is not None:
                self.events.append({'what': 'path', 'v': v, 'goal': nav.id, 'path': [[round(c, 2) for c in q] for q in nav.path]})
            if nav.path is None:
                nav.state, nav.error = 'failed', 'no collision-free path in the live map'
                self.events.append({'what': 'no_path', 'v': v, 'goal': nav.id, 'pos': [round(c, 2) for c in p]})
                return self._velocity(v, 0, 0, vz, 0)
        nav.state = 'executing'
        if time.time() < nav.brake_until and speed > 0.15:
            return self._velocity(v, -0.6 * vel[0], 0.6 * vel[1], vz, 0)
        # stuck (pressed against something the slice under-represents): re-plan with a wider margin
        nav.progress.append((time.time(), p[:2]))
        while nav.progress and time.time() - nav.progress[0][0] > 3.0:
            nav.progress.pop(0)
        if (len(nav.progress) > 5 and time.time() - nav.progress[0][0] > 2.5 and math.dist(p[:2], nav.goal[:2]) > 0.3
                and math.dist(nav.progress[0][1], p[:2]) < 0.1 and nav.extra_margin < 0.3):
            nav.extra_margin += 0.15
            nav.progress.clear()
            nav.path = self._checked_plan(p, nav.goal, self._slice(z_goal, nav.extra_margin))
            self.events.append({'what': 'stuck_replan', 'v': v, 'goal': nav.id, 'pos': [round(c, 2) for c in p],
                                'margin': round(self.planner.radius + nav.extra_margin, 2)})
            if nav.path is None:                            # no wider corridor: keep the normal margin and go on
                nav.extra_margin = 0.0
                nav.path = self._checked_plan(p, nav.goal, self._slice(z_goal))
                if nav.path is None:
                    nav.state, nav.error = 'failed', 'stuck and no path'
                    return self._velocity(v, 0, 0, vz, 0)
        keep_corner = False
        while len(nav.path) > 1 and math.dist(p[:2], nav.path[0]) < 0.25:
            # A nearby point can be the only way out of the inflation margin.
            # The shortcut needs the same swept clearance as a planned segment.
            if self.inspection_grid and not self._path_clear(p, nav.path[1:2]):
                keep_corner = True
                break
            nav.path.pop(0)
        dist_goal = math.dist(p[:2], nav.goal[:2])
        if dist_goal < 0.08 and abs(yaw_err) < math.radians(8) and speed < 0.12 and abs(nav.goal[2] - p[2]) < 0.08 + (
                1.0 if self.ground_height is not None else 0.0):
            nav.state = 'arrived'
            return self._velocity(v, 0, 0, vz, 0)
        target = self._lookahead(p, nav.path, 0.4)
        if (self.inspection_grid and len(nav.path) > 1 and math.dist(p[:2], nav.path[0]) < 0.4
                and (keep_corner or not self._segment_clear(p, target))):
            # Lookahead itself can cut the bend even when the point is retained.
            keep_corner = True
            target = nav.path[0]
        dx, dy = target[0] - p[0], target[1] - p[1]
        d = math.hypot(dx, dy)
        # braking-distance profile (constant deceleration) with a proportional tail for the last decimetres:
        # proportional-only control spends most of a short leg creeping in
        # The velocity loop lags (~0.5-0.7 s): plan the profile from where the vehicle will be by then (its velocity
        # component toward the goal), otherwise it arrives at speed and overshoots by ~0.4 m
        gx, gy = nav.goal[0] - p[0], nav.goal[1] - p[1]
        toward = (vel[0] * gx - vel[1] * gy) / max(dist_goal, 1e-6)       # NED velocity -> harness y is -vel[1]
        ahead_d = max(0.0, dist_goal - max(0.0, toward) * self.lag_s)
        sp = min(self.max_speed, max(math.sqrt(2 * self.decel * max(0.0, ahead_d - 0.1)), 1.0 * ahead_d))
        near = self.planner.grid(*((0.08, 0.75) if self.ground_height is not None else (p[2] - 0.3, p[2] + 0.3)),
                                 radius=self.body_radius + 0.45)
        i, j = self.planner.ij(p)
        if 0 <= i < near.shape[0] and 0 <= j < near.shape[1] and near[i, j]:
            sp = min(sp, 0.35)                              # within ~0.45 m of a seen surface: slow
        if nav.replans:
            sp = min(sp, 0.8)                               # an obstacle appeared on this goal's route
        if keep_corner:
            sp = min(sp, d / (VELOCITY_COMMAND_S + self.lag_s + sp / (2 * self.decel)))
        if self.tracking_moving_target:
            # A new observation can replace the goal before the next tick. Allow
            # room to stop at the first bend even if the final slot is far away.
            leg_x, leg_y = nav.path[0][0] - p[0], nav.path[0][1] - p[1]
            leg = math.hypot(leg_x, leg_y)
            closing = (leg_x * vel[0] - leg_y * vel[1]) / max(leg, 1e-6)
            remaining = max(0.0, leg - self.lag_s * max(0.0, closing))
            sp = min(sp, remaining / (VELOCITY_COMMAND_S + sp / (2 * self.decel)))
        vx, vy = (dx / d * sp, dy / d * sp) if d > 1e-3 else (0.0, 0.0)
        # safeguard like the SDK's trajectory check: if the next second of motion (current velocity and command)
        # meets the newest map, brake and re-plan instead of flying on
        ahead_path = target if keep_corner else self._lookahead(p, nav.path, max(0.4, speed * 1.0))
        drift_s = 1.0
        if self.inspection_grid:
            # Both clocks dispatch the same velocity command. Pausing between ticks
            # does not cancel it or remove the vehicle's inertia when time resumes.
            drift_s = max(drift_s, VELOCITY_COMMAND_S + self.lag_s + speed / (2 * self.decel))
        momentum = (p[0] + vel[0] * drift_s, p[1] - vel[1] * drift_s)
        # Even a slow drift can use up the last few centimetres of body clearance.
        # On a sudden slot reversal, shed the old velocity before steering back.
        reversing = self.tracking_moving_target and vx * vel[0] - vy * vel[1] < 0
        brake = ((speed > 0.15 and (reversing or not self._segment_clear(p, ahead_path)))
                 or (speed > 0 and not self._segment_clear(p, momentum)))
        if not brake and self.inspection_grid:
            # On a turn the next command starts after the camera platform has drifted
            # along its old heading. Checking either vector from the current pose
            # alone misses obstacles on the displaced segment.
            coast = (p[0] + vel[0] * self.lag_s, p[1] - vel[1] * self.lag_s, p[2])
            while True:
                hold_and_stop = VELOCITY_COMMAND_S + math.hypot(vx, vy) / (2 * self.decel)
                end = (coast[0] + vx * hold_and_stop, coast[1] + vy * hold_and_stop)
                if self._segment_clear(coast, end):
                    break
                if speed > 0.15 or math.hypot(vx, vy) < 0.05:
                    brake = True
                    break
                # Starting from rest, a shorter command can stay clear at a bend.
                vx, vy = 0.5 * vx, 0.5 * vy
        if brake:
            nav.path = None
            self.events.append({'what': 'brake', 'v': v, 'goal': nav.id, 'pos': [round(c, 2) for c in p]})
            return self._velocity(v, -0.4 * vel[0], 0.4 * vel[1], vz, 0)
        return self._velocity(v, vx, vy, vz, self._yaw_rate(yaw_err))

    def _initialize_map(self, center):
        self.map = VoxelMap(center)
        cell = self.map.cell if self.inspection_grid else 0.2
        self.planner = GridPlanner(self.map, cell=cell, radius=self.body_radius + 0.25)

    def _thin(self, p) -> np.ndarray:
        band = (0.08, 0.75) if self.ground_height is not None else (p[2] - 0.3, p[2] + 0.3)
        voxel_margin = self.planner.cell / math.sqrt(2) if self.inspection_grid else 0
        return self.planner.grid(*band, radius=self.body_radius + 0.05 + voxel_margin)

    def _path_footprint(self, p) -> np.ndarray:
        grid = self._thin(p)
        if self.inspection_grid:
            i, j = self.planner.ij(p)
            if (0 <= i < grid.shape[0] and 0 <= j < grid.shape[1] and grid[i, j]
                    and self.planner.body_clear(p, p, self.body_radius + 0.05)):
                # Start at the measured pose within this cell. The continuous swept-body check
                # below still applies from that pose to the first waypoint.
                grid = grid.copy()
                grid[i, j] = False
        return grid

    def _segment_clear(self, p, q) -> bool:
        thin = self._path_footprint(p)
        if self.inspection_grid and not self.planner.body_clear(p, q, self.body_radius + 0.05):
            return False
        seg = math.dist(p[:2], q)
        if seg < 0.35:
            return True
        start = (p[0] + (q[0] - p[0]) * 0.3 / seg, p[1] + (q[1] - p[1]) * 0.3 / seg)
        return self.planner.line_free(start, q, thin)

    def _hold_velocity(self, p, goal) -> tuple[float, float]:
        dx, dy = goal[0] - p[0], goal[1] - p[1]
        return max(-0.3, min(0.3, 0.8 * dx)), max(-0.3, min(0.3, 0.8 * dy))

    def _yaw_rate(self, err: float) -> float:
        err = math.remainder(err, math.tau)
        limit = math.radians(self.yaw_rate)
        return max(-limit, min(limit, 2.5 * err))

    def _slice(self, z: float, extra: float = 0.0) -> np.ndarray:
        radius = self.planner.radius + extra
        if self.ground_height is not None:                  # whole body height: detours only
            return self.planner.grid(0.08, 0.75, radius=radius)
        return self.planner.grid(z - 0.3, z + 0.3, radius=radius)

    def _checked_plan(self, position, goal, blocked, goal_ok=None):
        # An inspection route may start inside the planning buffer. Keep the entire body clear
        # while A* chooses that route, including the cells relaxed around the start and end.
        footprint = self._path_footprint(position) if self.inspection_grid or self.camera_source == 'env' else None
        path = self.planner.plan(position, goal, blocked, goal_ok=goal_ok, footprint=footprint)
        if path and self._path_clear(position, path):
            return path
        if self.inspection_grid and path and len(path) > 1:
            # A new goal can arrive while crossing a corner cell. A* uses cell
            # centres, but plan() replaces the first one with the measured pose.
            # Try the original centre as an intermediate point, rechecking all legs.
            centre = self.planner.xy(self.planner.ij(position))
            via_centre = [centre, *path[1:]]
            if self._path_clear(position, via_centre):
                return via_centre
        return None

    def _path_clear(self, position, path) -> bool:
        """Check near-term path segments against the full body footprint on the latest map."""
        footprint = self._path_footprint(position)
        travelled, previous = 0.0, position[:2]
        for waypoint in path:
            if not self.planner.line_free(previous, waypoint, footprint):
                return False
            if self.inspection_grid and not self.planner.body_clear(previous, waypoint, self.body_radius + 0.05):
                return False
            travelled += math.dist(previous, waypoint)
            previous = waypoint
            if travelled > 2.0 and not self.inspection_grid:
                break
        return True

    @staticmethod
    def _lookahead(p, path, dist):
        prev = p[:2]
        for q in path:
            seg = math.dist(prev, q)
            if seg >= dist:
                t = dist / seg
                return prev[0] + t*(q[0]-prev[0]), prev[1] + t*(q[1]-prev[1])
            dist -= seg
            prev = q
        return path[-1]

    def _finish_job(self, v, op) -> None:
        for job in self.jobs.values():
            if job['vehicle'] == v and job['op'] == op and job['status'] == 'running':
                job['status'], job['result'] = 'done', {'ok': True}


class AirSimRobot:
    """RobotPort for one AirSim vehicle (System 0 contract used by RobotSkills)."""

    def __init__(self, world: AirSimWorld, vehicle: str):
        self.world, self.v = world, vehicle

    async def state(self) -> dict:
        w = self.world
        while (w.floor_ned is None or w.map is None or w.phase[self.v] == 'grounding') and not w.done:
            await asyncio.sleep(0.05)
        st = w.state_of(self.v)
        phase = w.phase[self.v]
        nav = w.nav[self.v]
        vel = st.get('velocity') or [0, 0, 0]
        return {'position': list(w.to_harness(st['position'])), 'heading': w.heading(st['orientation_xyzw']),
                'velocity': [vel[0], -vel[1], -vel[2]], 'airborne': phase in ('takeoff', 'airborne', 'landing'),
                'armed': phase in ('takeoff', 'airborne', 'landing'), 'grounded': phase in ('grounded', 'grounding'),
                'battery_fraction': 0.9, 'localisation_ok': True, 'mode': 'OFFBOARD', 'backend': 'ego_planner',
                'odom_epoch': 0, 'odom_frame': 'world', 'odom_stamp_s': time.time(),
                'planner': {'ready': w.map is not None and w.map.scans > 0},
                'navigation': {'id': nav.id, 'state': nav.state, 'error': nav.error} if nav else {},
                'gimbal_pitch': -math.radians(w.pitch_deg[self.v]), 'has_collided': st.get('has_collided'),
                'sim_time_s': w.obs.time_s}

    async def camera(self) -> tuple[bytes, dict]:
        w = self.world
        if w.camera_source == 'direct':
            return await asyncio.to_thread(w.direct_frame, self.v)
        w.image_ready.clear()
        w.image_request.set()
        await asyncio.wait_for(w.image_ready.wait(), 10)
        if w.done or self.v not in w.images:
            raise SkillError('simulation ended or no camera frame')
        return w.images[self.v]

    async def local_map(self) -> dict:
        w = self.world
        if w.map is None or not w.map.scans:
            return {'status': 'unavailable'}
        p = w.to_harness(w.state_of(self.v)['position'])
        occupied = await asyncio.to_thread(w.map.occupied_points, p, 14.0, 60000)
        free = await asyncio.to_thread(w.map.free_points, p, 8.0)
        return {'status': 'ready', 'frame_id': 'world', 'epoch': 0, 'stamp_s': w.map.stamp, 'voxel_m': w.map.cell,
                'planner_radius_m': w.planner.radius,
                'occupied': occupied, 'free': free, 'free_status': 'ready', 'free_voxel_m': 0.2,
                'free_stamp_s': w.map.stamp, 'position': list(p)}

    async def goal(self, position, yaw: float, *, turn_only: bool = False) -> dict:
        w = self.world
        if w.phase[self.v] not in ('airborne', 'ground_robot'):
            raise SkillError('waypoint requires established flight')
        id_ = uuid.uuid4().hex[:12]
        current = w.to_harness(w.state_of(self.v)['position'])
        w.nav[self.v] = Navigation(id_, tuple(current) if turn_only else tuple(position), yaw, turn_only=turn_only)
        return {'id': id_, 'state': 'planning'}

    async def replace_goal(self, position, yaw, observation, expected_goal_id: str) -> dict:
        nav = self.world.nav[self.v]
        if nav is None or nav.id != expected_goal_id:
            raise SkillError('the active goal changed')
        return await self.goal(position, yaw)

    async def stop_navigation(self, expected_goal_id: str) -> bool:
        nav = self.world.nav[self.v]
        if nav is None or nav.id != expected_goal_id:
            return False
        await self.hold()
        return True

    async def command(self, op: str, **params) -> dict:
        w = self.world
        id_ = uuid.uuid4().hex[:12]
        job = {'id': id_, 'op': op, 'vehicle': self.v, 'status': 'running'}
        if op == 'takeoff':
            w.target_height[self.v] = float(params.get('height_m', 1.0))
            w.phase[self.v] = 'takeoff'
        elif op == 'land':
            w.nav[self.v] = None
            w.phase[self.v] = 'landing'
        elif op == 'set_gimbal':
            target = -math.degrees(float(params['pitch']))      # harness: positive pitch looks down
            delta = target - w.pitch_deg[self.v]
            if abs(delta) > 0.5:
                result = await asyncio.to_thread(w.env.rotate_camera, self.v, 'up' if delta > 0 else 'down', abs(delta))
                w.pitch_deg[self.v] = result.get('pitch_deg', target)
            job.update(status='done', result={'pitch_deg': w.pitch_deg[self.v]})
        else:
            raise SkillError(f'unsupported operation {op}')
        w.jobs[id_] = job
        return job

    async def job(self, id_: str) -> dict:
        return self.world.jobs[id_]

    async def hold(self) -> None:
        w = self.world
        nav = w.nav[self.v]
        if nav is not None and nav.state in ('planning', 'executing'):
            current = w.to_harness(w.state_of(self.v)['position'])
            nav.state = 'cancelled'
            w.nav[self.v] = Navigation(nav.id + '_hold', tuple(current), w.heading(w.state_of(self.v)['orientation_xyzw']),
                                       state='arrived')

    async def velocity(self, vx, vy, vz, yaw_rate, duration) -> None:
        heading = self.world.heading(self.world.state_of(self.v)['orientation_xyzw'])
        c, s = math.cos(heading), math.sin(heading)
        self.world.manual[self.v] = (c*vx - s*vy, s*vx + c*vy, vz, yaw_rate, time.time() + duration)

    async def teleop(self, keys) -> None:
        raise SkillError('teleop is not simulated')
