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


def quat_rotation(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def ned_yaw(q) -> float:
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _grid(depth: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Depth image -> (rows, cols) grid covering the whole image: median of each cell's pixels (0 = invalid)."""
    gx, gy = grid
    h, w = depth.shape
    if h % gy == 0 and w % gx == 0:  # 540x960 into 90x160: whole 6x6 blocks
        out = np.median(depth.reshape(gy, h // gy, gx, w // gx), axis=(1, 3)).astype(np.float32)
        out[~np.isfinite(out) | (out <= 0.05) | (out > 40)] = 0
        return out
    rows = np.minimum(np.arange(h) * gy // h, gy - 1)
    cols = np.minimum(np.arange(w) * gx // w, gx - 1)
    out = np.zeros((gy, gx), np.float32)
    for r in range(gy):
        band = depth[rows == r]
        for c in range(gx):
            cell = band[:, cols == c]
            out[r, c] = np.median(cell) if cell.size else 0
    out[~np.isfinite(out) | (out <= 0.05) | (out > 40)] = 0
    return out


def _aligned_depth_mm(depth_m, grid=(160, 90)) -> list:
    """Convert simulator metres to the same integer millimetre grid as the OWL SDK."""
    return np.rint(_grid(np.asarray(depth_m), grid) * 1000).astype(int).tolist()


class VoxelMap:
    """Log-odds voxel grid in the harness frame, built from LiDAR scans only."""

    def __init__(self, center_xy, size_m=(30.0, 30.0, 5.0), cell=0.1):
        self.cell = cell
        self.shape = tuple(int(round(s / cell)) for s in size_m)
        self.origin = np.array([center_xy[0] - size_m[0] / 2, center_xy[1] - size_m[1] / 2, -0.5])
        self.logodds = np.zeros(self.shape, np.float32)
        self.seen = np.zeros(self.shape, bool)
        self.occ = np.zeros(self.shape, bool)  # logodds > 0.5, kept up to date per scan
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

    def integrate(
        self, sensor: np.ndarray, points: np.ndarray, max_range=14.0, free_step=0.12, free_range=10.0
    ) -> None:
        if not len(points):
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
        lo[free] = np.maximum(lo[free] - 0.5, -2.0)  # stale hits (a moving rover) clear in ~4 scans
        se[free] = True
        hits = self._flat(points)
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
        pts = pts[
            (np.linalg.norm(pts[:, :2] - np.asarray(center[:2]), axis=1) <= radius)
            & (pts[:, 2] >= z_band[0])
            & (pts[:, 2] <= z_band[1])
        ]
        if len(pts) > limit:
            pts = pts[np.argsort(np.linalg.norm(pts[:, :2] - np.asarray(center[:2]), axis=1))[:limit]]
        return np.round(pts, 3).tolist()

    def free_points(self, center, radius: float, voxel=0.2, z_band=(0.15, 2.6)) -> list:
        """Free voxels of size `voxel`: every fine cell observed, none occupied."""
        f = int(round(voxel / self.cell))
        nx, ny, nz = (s // f for s in self.shape)
        seen = self.seen[: nx * f, : ny * f, : nz * f].reshape(nx, f, ny, f, nz, f)
        occ = self.occupied()[: nx * f, : ny * f, : nz * f].reshape(nx, f, ny, f, nz, f)
        free = seen.any(axis=(1, 3, 5)) & ~occ.any(axis=(1, 3, 5))
        ijk = np.argwhere(free)
        pts = self.origin + (ijk + 0.5) * voxel
        keep = (
            (np.linalg.norm(pts[:, :2] - np.asarray(center[:2]), axis=1) <= radius)
            & (pts[:, 2] >= z_band[0])
            & (pts[:, 2] <= z_band[1])
        )
        return np.round(pts[keep], 3).tolist()


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj > r * r or (di == 0 and dj == 0):
                continue
            shifted = np.zeros_like(mask)
            src = mask[max(0, -di) : mask.shape[0] - max(0, di), max(0, -dj) : mask.shape[1] - max(0, dj)]
            shifted[max(0, di) : max(0, di) + src.shape[0], max(0, dj) : max(0, dj) + src.shape[1]] = src
            out |= shifted
    return out


class GridPlanner:
    """A* on a coarse 2-D slice of the voxel map (EGO-like role: the agent only sends the goal)."""

    def __init__(self, vmap: VoxelMap, cell=0.2, radius=0.45):
        self.vmap, self.cell, self.radius = vmap, cell, radius

    def grid(self, z_lo: float, z_hi: float, radius: float | None = None) -> np.ndarray:
        key = (
            round(z_lo, 1),
            round(z_hi, 1),
            round(self.radius if radius is None else radius, 2),
            self.vmap.version,
        )
        cache = getattr(self, '_cache', {})
        if key in cache:
            self.raw = cache[key][1]
            return cache[key][0]
        if cache and next(iter(cache))[3] != self.vmap.version:
            cache = {}
        fine, seen = self.vmap.blocked_2d(z_lo, z_hi)
        f = int(round(self.cell / self.vmap.cell))
        nx, ny = fine.shape[0] // f, fine.shape[1] // f
        coarse = fine[: nx * f, : ny * f].reshape(nx, f, ny, f).any(axis=(1, 3))
        observed = seen[: nx * f, : ny * f].reshape(nx, f, ny, f).any(axis=(1, 3))
        # occlusion shadow: unobserved cells right behind a seen surface are treated as part of the obstacle
        coarse = coarse | (~observed & dilate(coarse, int(round(0.4 / self.cell))))
        self.raw = coarse
        out = dilate(coarse, int(math.ceil((self.radius if radius is None else radius) / self.cell)))
        cache[key] = (out, coarse)
        self._cache = cache
        return out

    def ij(self, xy) -> tuple[int, int]:
        return (
            int((xy[0] - self.vmap.origin[0]) // self.cell),
            int((xy[1] - self.vmap.origin[1]) // self.cell),
        )

    def xy(self, ij) -> tuple[float, float]:
        return (
            self.vmap.origin[0] + (ij[0] + 0.5) * self.cell,
            self.vmap.origin[1] + (ij[1] + 0.5) * self.cell,
        )

    def plan(
        self, start, goal, blocked: np.ndarray, goal_ok: np.ndarray | None = None
    ) -> list[tuple[float, float]] | None:
        """`goal_ok`: cells where the body fits (smaller margin); a goal inside the planning margin may still be used."""
        s, g = self.ij(start), self.ij(goal)
        n = blocked.shape
        if not (0 <= g[0] < n[0] and 0 <= g[1] < n[1] and 0 <= s[0] < n[0] and 0 <= s[1] < n[1]):
            return None
        passable = ~blocked
        k = int(math.ceil(self.radius / self.cell)) + 1  # the robot may start inside the inflation margin
        raw = getattr(self, 'raw', np.zeros_like(blocked))
        passable[max(0, s[0] - k) : s[0] + k + 1, max(0, s[1] - k) : s[1] + k + 1] |= ~raw[
            max(0, s[0] - k) : s[0] + k + 1, max(0, s[1] - k) : s[1] + k + 1
        ]
        passable[s] = True
        if not passable[g] and goal_ok is not None and goal_ok[g]:
            passable[max(0, g[0] - k) : g[0] + k + 1, max(0, g[1] - k) : g[1] + k + 1] |= goal_ok[
                max(0, g[0] - k) : g[0] + k + 1, max(0, g[1] - k) : g[1] + k + 1
            ]
        if not passable[g]:
            return None

        def h(c):
            return math.hypot(c[0] - g[0], c[1] - g[1])

        openq, came, cost = [(h(s), 0.0, s)], {}, {s: 0.0}
        steps = [
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, 1.414),
            (1, -1, 1.414),
            (-1, 1, 1.414),
            (-1, -1, 1.414),
        ]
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
            i, j = self.ij((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if not (0 <= i < blocked.shape[0] and 0 <= j < blocked.shape[1]) or blocked[i, j]:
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

    def __init__(
        self,
        env,
        lidar_client,
        vehicles: list[str],
        *,
        ground_height_m: float | None = None,
        max_speed=1.1,
        yaw_rate_deg_s=44.0,
        log=None,
        body_radius_m=0.5,
        profiles: dict | None = None,
    ):
        self.env, self._client, self.vehicles = env, lidar_client, vehicles
        import threading

        self.client_lock = threading.Lock()  # the msgpack-rpc client is not thread-safe
        self.profiles = profiles or {}
        self.ground_height = ground_height_m
        self.max_speed, self.yaw_rate = max_speed, yaw_rate_deg_s
        self.decel = 1.2  # m/s^2 used for the approach speed profile
        self.lag_s = float(
            os.environ.get('AIRSIM_LAG_S', 0.7)
        )  # velocity-loop lag compensated for (measured)
        self.log = log or (lambda *_: None)
        self.obs = None
        self.floor_ned: float | None = None
        self.map: VoxelMap | None = None
        self.planner: GridPlanner | None = None
        self.nav: dict[str, Navigation | None] = {v: None for v in vehicles}
        self.manual: dict[str, tuple | None] = {v: None for v in vehicles}
        self.phase = {
            v: 'grounding' for v in vehicles
        }  # grounding -> grounded -> takeoff -> airborne -> landing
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
        self.error: str | None = None
        self.blind_until = -1.0  # state-only observations (no images) until this time
        self._touched: dict[str, bool] = {}
        # 'env': frames from the benchmark observation (the search evaluator scores those);
        # 'direct': synchronised colour + depth from one AirSim request (encirclement: no stalled observations)
        self.camera_source = 'env'
        self._local_offset: dict[str, np.ndarray] = {}
        self._descent: dict[str, list] = {}
        # the search map uses the stock AirSim quadrotor (~1 m span); the encirclement map scales it to 0.4 m
        self.body_radius = body_radius_m
        self.recorder = None  # airsim_record.Recorder for review videos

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
        except Exception as exc:  # noqa: BLE001
            import traceback

            self.error = traceback.format_exc()
            self.log({'what': 'world_loop_error', 'error': repr(exc)})
            raise
        finally:
            self.done = True
            self.image_ready.set()

    async def _run(self) -> None:
        self.obs = await asyncio.to_thread(self.env.observe, 30, include_images=True)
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
                except Exception as exc:  # noqa: BLE001  (review aid only: never stop the flight)
                    self.log({'what': 'recorder_error', 'error': repr(exc)})
                    self.recorder = None
            actions = {v: self._control(v) for v in self.vehicles}
            await asyncio.to_thread(self.env.act, {v: a for v, a in actions.items() if a})
            for_agent = self.image_request.is_set()
            # frames the recorder asks for are not handed to the agent (it gets only frames taken after its request)
            with_images = (
                for_agent or (self.recorder is not None and self.recorder.due())
            ) and time.time() >= self.blind_until
            if with_images and for_agent:
                self.image_request.clear()
            self.obs = await asyncio.to_thread(self.env.observe, 30, include_images=with_images)
            self.ticks += 1
            self.tick_times.append(round(time.time() - t0, 3))
            await asyncio.sleep(max(0.0, 0.12 - (time.time() - t0)))
        self.done = True
        self.image_ready.set()

    def _store_images(self, v) -> None:
        img = self.obs.vehicles[v].get('images') or {}
        if not img or self.floor_ned is None:
            return
        raw = next(iter(img.values()))
        st = self.state_of(v)
        pil = Image.open(io.BytesIO(raw['data'])).convert('RGB')
        buf = io.BytesIO()
        pil.save(buf, 'JPEG', quality=90)
        now = time.time()
        pose = {
            'position': list(self.to_harness(st['position'])),
            'heading': self.heading(st['orientation_xyzw']),
            'epoch': 0,
            'frame': 'world',
        }
        meta = {'stamp_s': now, 'stamp': now, 'capture_pose': pose, 'sim_time_s': self.obs.time_s}
        if 'depth_m' in raw:
            depth = _aligned_depth_mm(raw['depth_m'])
        else:
            depth = self._aligned_depth(v)
        if depth is not None:
            meta['aligned_depth_mm'] = depth
        self.images[v] = (buf.getvalue(), meta)

    def rgbd(self, v, grid=(160, 90)) -> tuple[bytes, dict]:
        st = self.state_of(v)
        pose = {
            'position': list(self.to_harness(st['position'])),
            'heading': self.heading(st['orientation_xyzw']),
            'epoch': 0,
            'frame': 'world',
        }
        if read_rgbd := getattr(self.env, 'read_rgbd', None):
            frame = read_rgbd(v)
            now = time.time()
            return frame['data'], {
                'stamp_s': now,
                'stamp': now,
                'capture_pose': pose,
                'sim_time_s': self.obs.time_s,
                'aligned_depth_mm': _aligned_depth_mm(frame['depth_m'], grid),
                'depth_full': frame['depth_m'],
            }
        import airsim

        with self.client_lock:
            scene, depth = self._client.simGetImages(
                [
                    airsim.ImageRequest('FrontCamera', airsim.ImageType.Scene, False, True),
                    airsim.ImageRequest('FrontCamera', airsim.ImageType.DepthPerspective, True, False),
                ],
                vehicle_name=v,
            )
        now = time.time()
        pil = Image.open(io.BytesIO(bytes(scene.image_data_uint8))).convert('RGB')
        buf = io.BytesIO()
        pil.save(buf, 'JPEG', quality=90)
        d = np.asarray(depth.image_data_float, np.float32).reshape(depth.height, depth.width)
        return buf.getvalue(), {
            'stamp_s': now,
            'stamp': now,
            'capture_pose': pose,
            'sim_time_s': self.obs.time_s,
            'aligned_depth_mm': _aligned_depth_mm(d, grid),
            'depth_full': d,
        }

    def _aligned_depth(self, v, grid=(160, 90)) -> list | None:
        """Depth from the same camera (the OWL gimbal camera's aligned range), as a coarse grid in millimetres."""
        import airsim

        try:
            with self.client_lock:
                response = self._client.simGetImages(
                    [airsim.ImageRequest('FrontCamera', airsim.ImageType.DepthPerspective, True, False)],
                    vehicle_name=v,
                )[0]
        except Exception:  # noqa: BLE001
            return None
        if not response.width:
            return None
        depth = np.asarray(response.image_data_float, np.float32).reshape(response.height, response.width)
        return _aligned_depth_mm(depth, grid)

    def _scan_all(self) -> None:
        for v in self.vehicles:
            st = self.state_of(v)
            try:
                with self.client_lock:
                    data = self._client.getLidarData(lidar_name='Lidar', vehicle_name=v)
            except Exception as exc:  # noqa: BLE001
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
            sensor_ned = local + self._local_offset[v] + R @ np.array([0.0, 0.0, -0.12])
            world_ned = pts @ R.T + sensor_ned
            if self.floor_ned is None:
                continue  # set by touch-down in the grounding phase
            if self.map is None:
                self.map = VoxelMap(self.to_harness(sensor_ned)[:2])
                self.planner = GridPlanner(self.map, radius=self.body_radius + 0.25)
            harness = np.column_stack([world_ned[:, 0], -world_ned[:, 1], self.floor_ned - world_ned[:, 2]])
            self.map.integrate(np.array(self.to_harness(sensor_ned)), harness)

    # ---------------------------------------------------------------- control
    def _velocity(self, v, vx, vy, vz, yaw_rate) -> dict:
        """Velocity command in the harness frame -> benchmark action (world NED), within the vehicle's limits."""
        profile = self.profiles.get(v, {})
        limit = 0.98 * profile.get('max_speed_mps', 1e9)
        norm = math.sqrt(vx * vx + vy * vy + vz * vz)
        if norm > limit:
            vx, vy, vz = (c * limit / norm for c in (vx, vy, vz))
        yaw_limit = math.radians(0.98 * profile.get('max_yaw_rate_deg_s', 45))
        yaw_rate = max(-yaw_limit, min(yaw_limit, yaw_rate))
        return {
            'type': 'MoveByVelocity',
            'params': {
                'velocity': [float(vx), float(-vy), float(-vz)],
                'frame': 'world_ned',
                'duration_s': 0.6,
                'yaw_rate_deg_s': float(-math.degrees(yaw_rate)),
            },
        }

    def _control(self, v) -> dict | None:
        st = self.state_of(v)
        if self.floor_ned is None or self.phase[v] == 'grounding' and not self._touched.get(v):
            # touch-down calibration: descend until the vehicle rests on the floor; the floor is 8 cm below its origin
            vz_ned = (st.get('velocity') or [0, 0, 0])[2]
            hist = self._descent.setdefault(v, [])
            hist.append((time.time(), st['position'][2], vz_ned))
            recent = [h for h in hist if time.time() - h[0] < 0.8]
            if (
                len(hist) > 8
                and len(recent) >= 3
                and max(h[1] for h in recent) - min(h[1] for h in recent) < 0.015
                and all(abs(h[2]) < 0.05 for h in recent)
            ):
                self._touched[v] = True
                floor = st['position'][2] + 0.08
                self.floor_ned = floor if self.floor_ned is None else max(self.floor_ned, floor)
                self.log({'what': 'floor_by_touchdown', 'v': v, 'floor_ned': round(self.floor_ned, 3)})
            else:
                return {
                    'type': 'MoveByVelocity',
                    'params': {
                        'velocity': [
                            0.0,
                            0.0,
                            min(0.5, 0.98 * self.profiles.get(v, {}).get('max_speed_mps', 1e9)),
                        ],
                        'frame': 'world_ned',
                        'duration_s': 0.6,
                        'yaw_rate_deg_s': 0.0,
                    },
                }
        p = self.to_harness(st['position'])
        vel = st.get('velocity') or [0, 0, 0]
        speed = math.hypot(vel[0], vel[1])
        heading = self.heading(st['orientation_xyzw'])
        phase = self.phase[v]
        if phase == 'grounding':
            if self.ground_height is not None:  # ground robot: fixed body height, never "airborne"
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
        if nav.path is None or not self._path_clear(p, nav.path, blocked):
            if nav.path is not None:
                nav.replans += 1
                nav.brake_until = time.time() + 0.7  # stop first: the new route may bend sharply
                self.events.append(
                    {
                        'what': 'replan',
                        'v': v,
                        'goal': nav.id,
                        'pos': [round(c, 2) for c in p],
                        't': time.time(),
                    }
                )
            nav.path = self.planner.plan(p, nav.goal, blocked, goal_ok=~self._thin(p))
            if nav.path is not None:
                self.events.append(
                    {
                        'what': 'path',
                        'v': v,
                        'goal': nav.id,
                        'path': [[round(c, 2) for c in q] for q in nav.path],
                    }
                )
            if nav.path is None:
                nav.state, nav.error = 'failed', 'no collision-free path in the live map'
                self.events.append(
                    {'what': 'no_path', 'v': v, 'goal': nav.id, 'pos': [round(c, 2) for c in p]}
                )
                return self._velocity(v, 0, 0, vz, 0)
        nav.state = 'executing'
        if time.time() < nav.brake_until and speed > 0.15:
            return self._velocity(v, -0.6 * vel[0], 0.6 * vel[1], vz, 0)
        # stuck (pressed against something the slice under-represents): re-plan with a wider margin
        nav.progress.append((time.time(), p[:2]))
        while nav.progress and time.time() - nav.progress[0][0] > 3.0:
            nav.progress.pop(0)
        if (
            len(nav.progress) > 5
            and time.time() - nav.progress[0][0] > 2.5
            and math.dist(p[:2], nav.goal[:2]) > 0.3
            and math.dist(nav.progress[0][1], p[:2]) < 0.1
            and nav.extra_margin < 0.3
        ):
            nav.extra_margin += 0.15
            nav.progress.clear()
            nav.path = self.planner.plan(p, nav.goal, self._slice(z_goal, nav.extra_margin))
            self.events.append(
                {
                    'what': 'stuck_replan',
                    'v': v,
                    'goal': nav.id,
                    'pos': [round(c, 2) for c in p],
                    'margin': round(self.planner.radius + nav.extra_margin, 2),
                }
            )
            if nav.path is None:  # no wider corridor: keep the normal margin and go on
                nav.extra_margin = 0.0
                nav.path = self.planner.plan(p, nav.goal, self._slice(z_goal))
                if nav.path is None:
                    nav.state, nav.error = 'failed', 'stuck and no path'
                    return self._velocity(v, 0, 0, vz, 0)
        while len(nav.path) > 1 and math.dist(p[:2], nav.path[0]) < 0.25:
            nav.path.pop(0)
        dist_goal = math.dist(p[:2], nav.goal[:2])
        if (
            dist_goal < 0.08
            and abs(yaw_err) < math.radians(8)
            and speed < 0.12
            and abs(nav.goal[2] - p[2]) < 0.08 + (1.0 if self.ground_height is not None else 0.0)
        ):
            nav.state = 'arrived'
            return self._velocity(v, 0, 0, vz, 0)
        target = self._lookahead(p, nav.path, 0.4)
        dx, dy = target[0] - p[0], target[1] - p[1]
        d = math.hypot(dx, dy)
        # braking-distance profile (constant deceleration) with a proportional tail for the last decimetres:
        # proportional-only control spends most of a short leg creeping in
        # The velocity loop lags (~0.5-0.7 s): plan the profile from where the vehicle will be by then (its velocity
        # component toward the goal), otherwise it arrives at speed and overshoots by ~0.4 m
        gx, gy = nav.goal[0] - p[0], nav.goal[1] - p[1]
        toward = (vel[0] * gx - vel[1] * gy) / max(dist_goal, 1e-6)  # NED velocity -> harness y is -vel[1]
        ahead_d = max(0.0, dist_goal - max(0.0, toward) * self.lag_s)
        sp = min(self.max_speed, max(math.sqrt(2 * self.decel * max(0.0, ahead_d - 0.1)), 1.0 * ahead_d))
        near = self.planner.grid(
            *((0.08, 0.75) if self.ground_height is not None else (p[2] - 0.3, p[2] + 0.3)),
            radius=self.body_radius + 0.45,
        )
        i, j = self.planner.ij(p)
        if 0 <= i < near.shape[0] and 0 <= j < near.shape[1] and near[i, j]:
            sp = min(sp, 0.35)  # within ~0.45 m of a seen surface: slow
        if nav.replans:
            sp = min(sp, 0.8)  # an obstacle appeared on this goal's route
        vx, vy = (dx / d * sp, dy / d * sp) if d > 1e-3 else (0.0, 0.0)
        # safeguard like the SDK's trajectory check: if the next second of motion (current velocity and command)
        # meets the newest map, brake and re-plan instead of flying on
        ahead_path = self._lookahead(p, nav.path, max(0.4, speed * 1.0))
        momentum = (p[0] + vel[0] * 1.0, p[1] - vel[1] * 1.0)
        for ahead, moving in ((ahead_path, speed > 0.15), (momentum, speed > 0.3)):
            if moving and not self._segment_clear(p, ahead):
                nav.path = None
                self.events.append({'what': 'brake', 'v': v, 'goal': nav.id, 'pos': [round(c, 2) for c in p]})
                return self._velocity(v, -0.4 * vel[0], 0.4 * vel[1], vz, 0)
        return self._velocity(v, vx, vy, vz, self._yaw_rate(yaw_err))

    def _thin(self, p) -> np.ndarray:
        band = (0.08, 0.75) if self.ground_height is not None else (p[2] - 0.3, p[2] + 0.3)
        return self.planner.grid(*band, radius=self.body_radius + 0.05)

    def _segment_clear(self, p, q) -> bool:
        thin = self._thin(p)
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
        if self.ground_height is not None:  # whole body height: detours only
            return self.planner.grid(0.08, 0.75, radius=radius)
        return self.planner.grid(z - 0.3, z + 0.3, radius=radius)

    def _path_clear(self, p, path, blocked) -> bool:
        """The next 2 m of the remaining path, against the newest map (with a slightly smaller margin)."""
        thin = self.planner.grid(
            *((0.08, 0.75) if self.ground_height is not None else (p[2] - 0.3, p[2] + 0.3)),
            radius=self.body_radius + 0.05,
        )
        travelled, prev = 0.0, p[:2]
        for q in path:
            seg = math.dist(prev, q)
            # skip the first 0.3 m: the robot itself may stand inside the margin of a nearby obstacle
            start = (
                prev
                if travelled >= 0.3 or seg < 1e-6
                else (
                    prev[0] + (q[0] - prev[0]) * min(1, (0.3 - travelled) / seg),
                    prev[1] + (q[1] - prev[1]) * min(1, (0.3 - travelled) / seg),
                )
            )
            if math.dist(start, q) > 0.05 and not self.planner.line_free(start, q, thin):
                return False
            travelled += math.dist(prev, q)
            prev = q
            if travelled > 2.0:
                break
        return True

    @staticmethod
    def _lookahead(p, path, dist):
        prev = p[:2]
        for q in path:
            seg = math.dist(prev, q)
            if seg >= dist:
                t = dist / seg
                return prev[0] + t * (q[0] - prev[0]), prev[1] + t * (q[1] - prev[1])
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
        return {
            'position': list(w.to_harness(st['position'])),
            'heading': w.heading(st['orientation_xyzw']),
            'velocity': [vel[0], -vel[1], -vel[2]],
            'airborne': phase in ('takeoff', 'airborne', 'landing'),
            'armed': phase in ('takeoff', 'airborne', 'landing'),
            'grounded': phase in ('grounded', 'grounding'),
            'battery_fraction': 0.9,
            'localisation_ok': True,
            'mode': 'OFFBOARD',
            'backend': 'ego_planner',
            'odom_epoch': 0,
            'odom_frame': 'world',
            'odom_stamp_s': time.time(),
            'planner': {'ready': w.map is not None and w.map.scans > 0},
            'navigation': {'id': nav.id, 'state': nav.state, 'error': nav.error} if nav else {},
            'gimbal_pitch': -math.radians(w.pitch_deg[self.v]),
            'has_collided': st.get('has_collided'),
            'sim_time_s': w.obs.time_s,
        }

    async def camera(self) -> tuple[bytes, dict]:
        w = self.world
        if w.camera_source == 'direct':
            return await asyncio.to_thread(w.rgbd, self.v)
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
        return {
            'status': 'ready',
            'frame_id': 'world',
            'epoch': 0,
            'stamp_s': w.map.stamp,
            'voxel_m': w.map.cell,
            'occupied': occupied,
            'free': free,
            'free_status': 'ready',
            'free_voxel_m': 0.2,
            'free_stamp_s': w.map.stamp,
            'position': list(p),
        }

    async def goal(self, position, yaw: float, *, turn_only: bool = False) -> dict:
        w = self.world
        if w.phase[self.v] not in ('airborne', 'ground_robot'):
            raise SkillError('waypoint requires established flight')
        id_ = uuid.uuid4().hex[:12]
        current = w.to_harness(w.state_of(self.v)['position'])
        w.nav[self.v] = Navigation(
            id_, tuple(current) if turn_only else tuple(position), yaw, turn_only=turn_only
        )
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
            target = -math.degrees(float(params['pitch']))  # harness: positive pitch looks down
            delta = target - w.pitch_deg[self.v]
            if abs(delta) > 0.5:
                result = await asyncio.to_thread(
                    w.env.rotate_camera, self.v, 'up' if delta > 0 else 'down', abs(delta)
                )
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
            w.nav[self.v] = Navigation(
                nav.id + '_hold',
                tuple(current),
                w.heading(w.state_of(self.v)['orientation_xyzw']),
                state='arrived',
            )

    async def velocity(self, vx, vy, vz, yaw_rate, duration) -> None:
        heading = self.world.heading(self.world.state_of(self.v)['orientation_xyzw'])
        c, s = math.cos(heading), math.sin(heading)
        self.world.manual[self.v] = (c * vx - s * vy, s * vx + c * vy, vz, yaw_rate, time.time() + duration)

    async def teleop(self, keys) -> None:
        raise SkillError('teleop is not simulated')
