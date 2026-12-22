from __future__ import annotations

import asyncio
import hashlib
import heapq
import io
import math
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from .map_skills import MapSkills
from .mission import InstructionMission, MissionFrame, SearchMission, point3
from .models import Detection
from .robot import Observation, RobotProfile, RobotSkills, SkillError


@dataclass(frozen=True)
class Obstacle:
    x0: float
    y0: float
    x1: float
    y1: float
    height: float

    def overlaps(self, x: float, y: float, z: float, margin: float) -> bool:
        return (
            z <= self.height + margin
            and self.x0 - margin <= x <= self.x1 + margin
            and self.y0 - margin <= y <= self.y1 + margin
        )

    def intersects(self, start: tuple, end: tuple, margin: float) -> bool:
        low, high = 0.0, 1.0
        bounds = (
            (self.x0 - margin, self.x1 + margin),
            (self.y0 - margin, self.y1 + margin),
            (-math.inf, self.height + margin),
        )
        for a, b, (lower, upper) in zip(start, end, bounds):
            delta = b - a
            if abs(delta) < 1e-10:
                if not lower <= a <= upper:
                    return False
                continue
            enter, leave = sorted(((lower - a) / delta, (upper - a) / delta))
            low, high = max(low, enter), min(high, leave)
            if low > high:
                return False
        return True


@dataclass(frozen=True)
class SceneObject:
    """A small two-colour object (body and carrying handle) standing on the floor or on a table."""

    name: str
    position: tuple[float, float, float]
    body: str
    handle: str | None = None
    size: tuple[float, float, float] = (0.45, 0.25, 0.25)


@dataclass(frozen=True)
class RoomScene:
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    obstacles: tuple[Obstacle, ...]
    target: tuple[float, float, float] | None
    visibility_m: float = 0.85
    map_radius_m: float = math.inf
    objects: tuple[SceneObject, ...] = ()
    target_name: str | None = None


ROOM = RoomScene((-1, -1.6, 0), (3.0, 1.6, 1.4), (Obstacle(0.65, -0.4, 1.2, 0.4, 1.25),), (2.6, 0.2, 0.95))
DENSE = RoomScene(
    (-0.4, -2.25, 0),
    (6.0, 2.25, 1.4),
    (
        Obstacle(0.65, -0.52, 1.50, 0.45, 1.40),
        Obstacle(1.00, -2.20, 1.60, -1.85, 1.4),
        Obstacle(1.75, 1.10, 2.15, 1.95, 1.30),
        Obstacle(2.35, -1.48, 2.85, 0.18, 1.40),
        Obstacle(3.45, 0.60, 3.85, 1.85, 1.30),
        Obstacle(4.25, -0.40, 4.90, 0.17, 1.40),
    ),
    (5.45, 0.55, 0.95),
    visibility_m=1.0,
    map_radius_m=2.5,
)
DOORWAY = RoomScene(
    (-0.6, -1.6, 0),
    (4.3, 2.3, 1.4),
    (
        Obstacle(1.40, -1.6, 1.62, 0.55, 1.40),
        Obstacle(1.40, 1.99, 1.62, 2.3, 1.40),
    ),
    (3.65, 1.3, 0.95),
    visibility_m=1.0,
    map_radius_m=2.2,
)
COLOURS = {
    'yellow': '#e8c21a',
    'black': '#1e1e1e',
    'blue': '#1f5fbf',
    'orange': '#e8761a',
    'brown': '#a8743e',
}


def toolbox_scene(layout: int) -> RoomScene:
    """Indoor search with look-alike distractors (WRP indoor_toolbox_search): the target is the yellow toolbox with a
    black handle; others share one of its two colours. `layout` rotates which spot holds which object."""
    spots = ((5.6, 2.1, 0.80), (6.4, -2.2, 0.15), (2.4, -2.4, 0.80), (3.2, 2.5, 0.15))
    kinds = (('yellow', 'black'), ('yellow', 'blue'), ('orange', 'black'), ('blue', 'black'))
    objects = []
    for index, (body, handle) in enumerate(kinds):
        x, y, z = spots[(index + layout) % len(spots)]
        objects.append(SceneObject(f'toolbox_{body}_{handle}', (x, y, z), body, handle))
    objects += [
        SceneObject('carton_1', (1.6, 1.9, 0.2), 'brown', None, (0.5, 0.4, 0.4)),
        SceneObject('carton_2', (4.6, -0.6, 0.2), 'brown', None, (0.5, 0.4, 0.4)),
    ]
    tables = (Obstacle(5.1, 1.7, 6.1, 2.5, 0.72), Obstacle(1.9, -2.8, 2.9, -2.0, 0.72))
    shelves = (
        Obstacle(3.6, -0.9, 4.0, 1.2, 1.40),
        Obstacle(0.9, -1.2, 1.3, 0.2, 1.40),
        Obstacle(5.0, -1.9, 5.8, -1.5, 1.40),
    )
    target = next(item for item in objects if item.body == 'yellow' and item.handle == 'black')
    return RoomScene(
        (-0.4, -3.0, 0),
        (7.6, 3.0, 1.4),
        tables + shelves,
        target.position,
        visibility_m=7.0,
        map_radius_m=3.0,
        objects=tuple(objects),
        target_name=target.name,
    )


SCENES = {
    'room': ROOM,
    'dense': DENSE,
    'dense-empty': RoomScene(
        DENSE.lower, DENSE.upper, DENSE.obstacles, None, DENSE.visibility_m, DENSE.map_radius_m
    ),
    'doorway': DOORWAY,
    **{f'toolbox-{key}': toolbox_scene(index) for index, key in enumerate('abcd')},
}


def sample_mission() -> SearchMission:
    return SearchMission.parse(
        {
            'target': 'a blue water bottle',
            'bounds': {'min_m': [-1, -1.6, 0], 'max_m': [3.0, 1.6, 1.4]},
            'takeoff_height_m': 0.95,
            'timeout_s': 120,
            'waypoints': [
                {'id': 'entrance', 'offset_m': [0.25, 0.0, 0.95]},
                {'id': 'side_aisle', 'offset_m': [1.5, 1.0, 0.95]},
                {'id': 'far_table', 'offset_m': [2.0, 0.2, 0.95]},
            ],
        }
    )


def simulation_skills(robot: RoomRobot, device: str, output: Path) -> RobotSkills:
    profile = RobotProfile(
        device, frozenset({'waypoint', 'camera', 'flight', 'map3d'}), frozenset({'room_sim'})
    )
    maps = (
        MapSkills(robot, device, output / 'maps') if isinstance(robot.mission, InstructionMission) else None
    )
    return RobotSkills(robot, profile, robot.mission, maps=maps)


class RoomRobot:
    """In-process System 0 double with obstacles, waypoint execution and a camera fixture."""

    CELL = 0.1
    OBSTACLES = ROOM.obstacles
    TARGET = ROOM.target

    def __init__(
        self,
        mission: SearchMission | InstructionMission,
        *,
        step_s: float = 0.027,
        start=(0.0, 0.0, 0.0),
        scene: RoomScene | None = None,
        motion_guard=None,
    ):
        self.mission, self.step_s = mission, step_s
        self.motion_guard = motion_guard
        self.scene = scene or ROOM
        if scene is not None:
            self.OBSTACLES, self.TARGET = scene.obstacles, scene.target
        self.home = point3(start, 'sim start')
        self.position = self.home
        self.heading = 0.0
        self.mission_frame = MissionFrame(self.home, self.heading, 1)
        self.airborne = False
        self.armed = False
        self.navigation: dict = {}
        self.jobs: dict[str, dict] = {}
        self.active: asyncio.Task | None = None
        self.frame = 0
        self.history = [self.position]
        self.routes: list[dict] = []
        self.visible_captures = 0
        self.object_views: dict[
            str, list[dict]
        ] = {}  # image id -> objects in that frame (ground truth, scoring only)
        self.localization_session = uuid.uuid4().hex
        self._surveying = False
        self._survey_stamp = 0.0

    def configure_mission(self, mission: InstructionMission) -> None:
        self.mission = mission
        self.mission_frame = MissionFrame(self.position, self.heading, 1)

    async def state(self) -> dict:
        return {
            'position': list(self.position),
            'heading': self.heading,
            'airborne': self.airborne,
            'armed': self.armed,
            'grounded': not self.armed,
            'battery_fraction': 1.0,
            'localisation_ok': True,
            'mode': 'sim',
            'backend': 'room_sim',
            'odom_epoch': 1,
            'odom_frame': 'world',
            'localization_session': self.localization_session,
            'odom_stamp_s': time.time(),
            'planner': {'ready': True},
            'navigation': self.navigation.copy(),
        }

    def clear(self, x: float, y: float, z: float) -> bool:
        point = x, y, z
        return (
            self._in_scene(point)
            and self.mission.contains(self.mission_frame.to_local(point))
            and not any(obstacle.overlaps(x, y, z, 0.28) for obstacle in self.OBSTACLES)
        )

    def _in_scene(self, point: tuple) -> bool:
        return all(
            lo <= value - origin <= hi
            for value, origin, lo, hi in zip(point, self.home, self.scene.lower, self.scene.upper)
        )

    @property
    def map_limited(self) -> bool:
        return isinstance(self.mission, InstructionMission) and self.mission.map_limited

    def _clear_segment(self, start: tuple, end: tuple) -> bool:
        return (
            self.clear(*start)
            and self.clear(*end)
            and not any(obstacle.intersects(start, end, 0.28) for obstacle in self.OBSTACLES)
        )

    def _path(
        self, destination: tuple[float, float, float], *, origin=None
    ) -> list[tuple[float, float, float]]:
        x, y, z = destination
        if not self.clear(*destination):
            raise SkillError('sim destination obstructed')
        origin = self.position if origin is None else origin
        if self._clear_segment(origin, destination):
            return [destination]
        start = tuple(round(v / self.CELL) for v in origin[:2])

        def position(cell: tuple[int, int]) -> tuple[float, float, float]:
            return cell[0] * self.CELL, cell[1] * self.CELL, z

        pending, distance, parent = [], {}, {}
        for i in range(start[0] - 1, start[0] + 2):
            for j in range(start[1] - 1, start[1] + 2):
                cell = i, j
                point = position(cell)
                if self._clear_segment(origin, point):
                    cost = math.dist(origin, point)
                    distance[cell], parent[cell] = cost, None
                    heapq.heappush(pending, (cost + math.dist(point, destination), cost, cell))
        while pending:
            _, cost, current = heapq.heappop(pending)
            point = position(current)
            if math.dist(point, destination) <= 1.5 * self.CELL and self._clear_segment(point, destination):
                path = [destination]
                while current is not None:
                    path.append(position(current))
                    current = parent[current]
                return path[::-1]
            if cost > distance[current]:
                continue
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nxt = current[0] + dx, current[1] + dy
                world = position(nxt)
                next_cost = cost + math.dist(point, world)
                if next_cost < distance.get(nxt, math.inf) and self._clear_segment(point, world):
                    distance[nxt], parent[nxt] = next_cost, current
                    heapq.heappush(pending, (next_cost + math.dist(world, destination), next_cost, nxt))
        raise SkillError('simulation found no collision-free waypoint path')

    async def _move(self, id_: str, position: tuple[float, float, float], yaw: float) -> None:
        try:
            origin = self.position
            path = self._path(position)
            direct = math.dist(origin, position)
            blocked = not self._clear_segment(origin, position)
            route = {
                'id': id_,
                'target': position,
                'yaw': yaw,
                'direct_m': direct,
                'direct_blocked': blocked,
                'path_m': 0.0,
                'state': 'executing',
            }
            self.routes.append(route)
            for endpoint in path:
                for point in self._segment_points(self.position, endpoint, self.CELL):
                    await asyncio.sleep(self.step_s)
                    if self.motion_guard:
                        self.motion_guard(self.position, point)
                    route['path_m'] += math.dist(self.position, point)
                    self.position = point
                    self.history.append(point)
            self.heading = yaw
            route['state'] = 'arrived'
            self.navigation = {'id': id_, 'state': 'arrived'}
        except asyncio.CancelledError:
            route['state'] = 'cancelled'
            raise
        except SkillError as exc:
            self.navigation = {'id': id_, 'state': 'failed', 'error': str(exc)}

    @staticmethod
    def _segment_points(start: tuple, end: tuple, sample_m: float = 0.04):
        count = max(1, math.ceil(math.dist(start, end) / sample_m))
        for index in range(1, count):
            yield tuple(a + (b - a) * index / count for a, b in zip(start, end))
        yield end

    def metrics(self) -> dict:
        segments = list(zip(self.history, self.history[1:]))
        return {
            'routes_arrived': sum(route['state'] == 'arrived' for route in self.routes),
            'detours': sum(route['direct_blocked'] and route['state'] == 'arrived' for route in self.routes),
            'distance_traveled_m': round(sum(math.dist(a, b) for a, b in segments), 3),
            'clearance_violations': sum(
                not self.clear(*p) for start, end in segments for p in self._segment_points(start, end)
            ),
            'target_visible_frames': self.visible_captures,
            'closest_target_approach_m': (
                round(min(math.dist(p, self.TARGET) for p in self.history), 3) if self.TARGET else None
            ),
        }

    async def goal(
        self,
        position: tuple[float, float, float],
        yaw: float,
        *,
        turn_only: bool = False,
        map_context: dict | None = None,
    ) -> dict:
        if map_context is not None:
            raise SkillError('this simulator does not expose registered survey scan sessions')
        await self.hold()
        id_ = uuid.uuid4().hex[:12]
        self.navigation = {'id': id_, 'state': 'executing'}
        self.active = asyncio.create_task(self._move(id_, self.position if turn_only else position, yaw))
        return self.navigation.copy()

    async def hold(self) -> None:
        if self.active and not self.active.done():
            self.active.cancel()
            await asyncio.gather(self.active, return_exceptions=True)
            self.navigation = {**self.navigation, 'state': 'cancelled'}

    async def command(self, op: str, **params) -> dict:
        id_ = uuid.uuid4().hex[:12]
        if op == 'takeoff':
            await asyncio.sleep(0.1)
            destination = (*self.position[:2], self.home[2] + params['height_m'])
            if self.motion_guard:
                self.motion_guard(self.position, destination)
            self.airborne = self.armed = True
            self.position = destination
            self.history.append(self.position)
        elif op == 'land':
            await self.hold()
            self.position = (*self.position[:2], self.home[2])
            self.airborne = self.armed = False
            self.history.append(self.position)
        else:
            raise SkillError(f'unsupported simulated operation {op}')
        self.jobs[id_] = {'id': id_, 'status': 'done', 'result': {'ok': True}}
        return self.jobs[id_]

    async def job(self, id_: str) -> dict:
        return self.jobs[id_]

    async def local_map(self) -> dict:
        radius = min(self.scene.map_radius_m, 2.5) if self.map_limited else self.scene.map_radius_m
        occupied = []
        for obstacle in self.OBSTACLES:
            for i in range(round(obstacle.x0 * 10), round(obstacle.x1 * 10) + 1):
                for j in range(round(obstacle.y0 * 10), round(obstacle.y1 * 10) + 1):
                    if math.hypot(i / 10 - self.position[0], j / 10 - self.position[1]) > radius:
                        continue
                    for k in range(round(obstacle.height * 10) + 1):
                        occupied.append([i / 10, j / 10, k / 10])
        if self._surveying:
            occupied.extend(self._survey_walls(radius))
        local = {'status': 'ready', 'frame_id': 'world', 'occupied': occupied}
        if isinstance(self.mission, InstructionMission) and self.mission.require_observed_free:
            voxel = 0.20
            local.update(
                free=self._visible_free_voxels(radius, voxel),
                free_status='ready',
                free_voxel_m=voxel,
                free_stamp_s=time.time(),
            )
        return local

    def _survey_walls(self, radius):
        voxel = 0.2
        lo = [math.ceil((v + origin) / voxel - 0.5) for v, origin in zip(self.scene.lower, self.home)]
        hi = [math.floor((v + origin) / voxel - 0.5) for v, origin in zip(self.scene.upper, self.home)]
        border = [(x, y) for x in range(lo[0] - 1, hi[0] + 2) for y in (lo[1] - 1, hi[1] + 1)] + [
            (x, y) for y in range(lo[1], hi[1] + 1) for x in (lo[0] - 1, hi[0] + 1)
        ]
        walls = []
        for x, y in border:
            px, py = (x + 0.5) * voxel, (y + 0.5) * voxel
            if math.hypot(px - self.position[0], py - self.position[1]) <= radius:
                walls.extend([px, py, (z + 0.5) * voxel] for z in range(lo[2], hi[2] + 1))
        return walls

    async def survey_scan(self) -> dict:
        self._surveying = True
        radius = min(3.0, self.scene.map_radius_m)
        occupied = (await self.local_map())['occupied']
        px, py, _ = self.position
        floor_z = self.home[2] + self.scene.lower[2]
        floor = [
            [x / 10, y / 10, floor_z]
            for x in range(math.floor(10 * (px - radius)), math.ceil(10 * (px + radius)))
            for y in range(math.floor(10 * (py - radius)), math.ceil(10 * (py + radius)))
            if math.hypot(x / 10 - px, y / 10 - py) <= radius and self._in_scene((x / 10, y / 10, floor_z))
        ]
        points = [
            point
            for point in (*occupied, *floor)
            if math.dist(self.position, point) <= radius
            and not any(
                obstacle.intersects(self.position, point, 0) and not obstacle.overlaps(*point, 0.001)
                for obstacle in self.OBSTACLES
            )
        ]
        self._survey_stamp = max(time.monotonic(), self._survey_stamp + 1e-6)
        return dict(
            status='ready',
            stamp_s=self._survey_stamp,
            context=dict(session=self.localization_session, frame='world', epoch=1),
            origin=self.position,
            position=self.position,
            heading=self.heading,
            points=points[:: max(1, math.ceil(len(points) / 8192))],
        )

    def _visible_free_voxels(self, radius: float, voxel: float) -> list[list[float]]:
        origin = self.position
        indices = [
            range(
                math.floor(max(value - radius, home + lower) / voxel),
                math.ceil(min(value + radius, home + upper) / voxel),
            )
            for value, home, lower, upper in zip(origin[:2], self.home, self.scene.lower, self.scene.upper)
        ]
        bottom = math.floor(self.home[2] / voxel)
        top = math.ceil((self.home[2] + self.scene.upper[2]) / voxel)
        free = []
        for i in indices[0]:
            for j in indices[1]:
                for k in range(bottom, top):
                    point = tuple(round((value + 0.5) * voxel, 5) for value in (i, j, k))
                    if (
                        math.dist(origin, point) <= radius
                        and self._in_scene(point)
                        and not any(
                            obstacle.intersects(origin, point, voxel / 2) for obstacle in self.OBSTACLES
                        )
                    ):
                        free.append(list(point))
        return free

    async def camera(self) -> tuple[bytes, dict]:
        self.frame += 1
        if self.scene.objects:
            jpeg, visible = self._render_objects()
            self.visible_captures += any(item['name'] == self.scene.target_name for item in visible)
            self.object_views[hashlib.sha256(jpeg).hexdigest()] = visible
            return jpeg, {'stamp': time.time()}
        self.visible_captures += self._visible_target() is not None
        return self.render_view(), {'stamp': time.time()}

    FOCAL_PX = 330.0  # 480 px wide, 72 degrees horizontal field of view
    PITCH = math.radians(15)  # camera tilted down

    def _project(self, point: tuple[float, float, float]) -> tuple[float, float, float] | None:
        dx, dy = point[0] - self.position[0], point[1] - self.position[1]
        forward = math.cos(self.heading) * dx + math.sin(self.heading) * dy
        left = -math.sin(self.heading) * dx + math.cos(self.heading) * dy
        down = self.position[2] - point[2]
        c, s = math.cos(self.PITCH), math.sin(self.PITCH)
        depth, below = c * forward + s * down, -s * forward + c * down
        if depth < 0.2:
            return None
        return 240 - self.FOCAL_PX * left / depth, 160 + self.FOCAL_PX * below / depth, depth

    def _render_objects(self) -> tuple[bytes, list[dict]]:
        """Pinhole rendering of the object scene; returns the JPEG and the objects in view (boxes in 0-1000)."""
        image = Image.new('RGB', (480, 320), '#d9d6cf')
        draw = ImageDraw.Draw(image)
        horizon = self._project(
            (
                self.position[0] + 50 * math.cos(self.heading),
                self.position[1] + 50 * math.sin(self.heading),
                self.home[2],
            )
        )
        floor_y = round(horizon[1]) if horizon else 100
        draw.rectangle((0, floor_y, 480, 320), fill='#b9b4aa')
        items = []
        for obstacle in self.OBSTACLES:
            corners = [
                (x, y, z)
                for x in (obstacle.x0, obstacle.x1)
                for y in (obstacle.y0, obstacle.y1)
                for z in (self.home[2], self.home[2] + obstacle.height)
            ]
            items.append(('obstacle', obstacle, corners))
        for item in self.scene.objects:
            x, y, z = item.position
            w, d, h = item.size
            corners = [
                (x + a, y + b, self.home[2] + z + c)
                for a in (-w / 2, w / 2)
                for b in (-d / 2, d / 2)
                for c in (-h / 2, h / 2)
            ]
            items.append(('object', item, corners))
        visible = []
        drawn = []
        for kind, item, corners in items:
            projected = [self._project(point) for point in corners]
            if any(point is None for point in projected):
                continue
            us, vs, depths = zip(*projected)
            box = min(us), min(vs), max(us), max(vs)
            if box[2] < 0 or box[0] > 480 or box[3] < 0 or box[1] > 320:
                continue
            drawn.append((sum(depths) / len(depths), kind, item, box))
        for depth, kind, item, box in sorted(drawn, key=lambda value: -value[0]):
            if kind == 'obstacle':
                draw.rectangle(
                    box, fill='#8f7458' if item.height > 1 else '#c9a77a', outline='#5f4533', width=2
                )
                continue
            center = item.position[0], item.position[1], self.home[2] + item.position[2]
            if depth > self.scene.visibility_m or any(
                obstacle.intersects(self.position, center, 0.0)
                for obstacle in self.OBSTACLES
                if obstacle.height + 0.02 >= item.position[2]
            ):
                continue
            x1, y1, x2, y2 = box
            height = y2 - y1
            draw.rectangle((x1, y1 + 0.25 * height, x2, y2), fill=COLOURS[item.body], outline='#333333')
            if item.handle:
                width = x2 - x1
                draw.rectangle(
                    (x1 + 0.25 * width, y1, x2 - 0.25 * width, y1 + 0.12 * height), fill=COLOURS[item.handle]
                )
                draw.rectangle(
                    (x1 + 0.25 * width, y1, x1 + 0.32 * width, y1 + 0.3 * height), fill=COLOURS[item.handle]
                )
                draw.rectangle(
                    (x2 - 0.32 * width, y1, x2 - 0.25 * width, y1 + 0.3 * height), fill=COLOURS[item.handle]
                )
            inside = x1 >= 0 and y1 >= 0 and x2 <= 480 and y2 <= 320
            visible.append(
                {
                    'name': item.name,
                    'distance_m': round(math.dist(self.position, center), 2),
                    'complete': inside,
                    'box_1000': [
                        round(max(0, x1) * 1000 / 480),
                        round(max(0, y1) * 1000 / 320),
                        round(min(480, x2) * 1000 / 480),
                        round(min(320, y2) * 1000 / 320),
                    ],
                }
            )
        draw.text((12, 300), f'Frame {self.frame}', fill='#302822')
        output = io.BytesIO()
        image.save(output, 'JPEG', quality=91)
        return output.getvalue(), visible

    def render_view(self) -> bytes:
        """Render the current camera view without acquiring an observation for the agent."""
        if self.scene.objects:
            return self._render_objects()[0]
        image = Image.new('RGB', (480, 320), '#ddd9d0')
        draw = ImageDraw.Draw(image)
        draw.polygon([(0, 205), (480, 205), (480, 320), (0, 320)], fill='#9d9282')
        draw.polygon([(75, 221), (405, 221), (470, 315), (10, 315)], fill='#b59e81')
        if self.scene is not ROOM:
            self._draw_obstacles(draw)
        bearing = self._visible_target()
        if bearing is not None:
            cx = 240 + round(160 * bearing)
            draw.rounded_rectangle(
                (cx - 30, 112, cx + 30, 244), radius=15, fill='#267dca', outline='#154279', width=3
            )
            draw.rounded_rectangle((cx - 15, 93, cx + 15, 123), radius=4, fill='#2876ba')
            draw.rectangle((cx - 17, 85, cx + 17, 97), fill='#153360')
            draw.rectangle((cx - 27, 164, cx + 27, 205), fill='#e5f0f9')
            draw.text((cx - 19, 177), 'WATER', fill='#153360')
            draw.line((cx - 19, 123, cx - 19, 158), fill='#83ceff', width=4)
        draw.text((12, 300), f'Frame {self.frame}', fill='#302822')
        output = io.BytesIO()
        image.save(output, 'JPEG', quality=91)
        return output.getvalue()

    def _visible_target(self) -> float | None:
        if self.TARGET is None:
            return None
        tx, ty, _ = self.TARGET
        dx, dy = tx - self.position[0], ty - self.position[1]
        bearing = math.remainder(math.atan2(dy, dx) - self.heading, 2 * math.pi)
        if abs(bearing) >= 0.65 or math.hypot(dx, dy) >= self.scene.visibility_m:
            return None
        if any(obstacle.intersects(self.position, self.TARGET, 0.0) for obstacle in self.OBSTACLES):
            return None
        return bearing

    def _draw_obstacles(self, draw: ImageDraw.ImageDraw) -> None:
        visible = []
        for obstacle in self.OBSTACLES:
            dx = (obstacle.x0 + obstacle.x1) / 2 - self.position[0]
            dy = (obstacle.y0 + obstacle.y1) / 2 - self.position[1]
            distance = math.hypot(dx, dy)
            bearing = math.remainder(math.atan2(dy, dx) - self.heading, 2 * math.pi)
            if 0.25 < distance < 5 and abs(bearing) < 0.78:
                visible.append((distance, bearing, obstacle))
        for distance, bearing, obstacle in sorted(visible, key=lambda item: -item[0]):
            cx = 240 + round(320 * bearing)
            width = round(28 + 48 / distance)
            floor = round(215 + 30 / distance)
            top = round(floor - min(210, 55 * obstacle.height / distance))
            draw.rectangle((cx - width, top, cx + width, floor), fill='#a28467', outline='#5f4533', width=3)
            draw.line((cx - width, top + 13, cx + width, top + 13), fill='#d8ba98', width=4)

    async def velocity(self, vx: float, vy: float, vz: float, yaw_rate: float, duration: float) -> None:
        raise SkillError('room simulation supports waypoint motion only')

    async def teleop(self, keys: list[str]) -> None:
        raise SkillError('room simulation supports waypoint motion only')


class Go2RoomRobot(RoomRobot):
    """Ground variant of the existing room. Keep the origin on the floor."""

    HEIGHT = 0.32
    PITCH = 0.0

    def __init__(self, mission, **kwargs):
        super().__init__(mission, **kwargs)
        self.position = (*self.home[:2], self.home[2] + self.HEIGHT)
        self.history = [self.position]

    def agent(self, memory, device='SIM-01'):
        from .go2 import Go2Agent, ground_profile

        return Go2Agent(
            self, ground_profile(device, 'go2_sim'), self.mission, memory, memory.directory / 'maps'
        )

    async def state(self):
        state = await super().state()
        state.update(
            kind='dog',
            backend='go2_sim',
            motion_ready=True,
            lidar_ok=True,
            motion_active=bool(self.active and not self.active.done()),
            avoidance_enabled=True,
            body_height_m=self.HEIGHT,
        )
        return state

    async def command(self, op, **params):
        from robot_sdk.go2.motion import target

        if op in ('stop', 'hover'):
            await self.hold()
            return dict(status='done')
        x, y, yaw = target(await self.state(), op, params)
        nav = await self.goal((x, y, self.position[2]), yaw)
        return {'id': nav['id'], 'status': 'running'}

    async def goal(self, position, yaw, **kwargs):
        if position[2] != self.position[2]:
            raise SkillError('Go2 cannot change altitude')
        return await super().goal(position, yaw, **kwargs)

    async def job(self, id_):
        if self.navigation.get('id') != id_:
            raise SkillError('Go2 simulation job replaced')
        status = {'executing': 'running', 'arrived': 'done', 'failed': 'error', 'cancelled': 'cancelled'}
        return dict(id=id_, status=status[self.navigation['state']], error=self.navigation.get('error'))


class FixtureModel:
    """Deterministic test oracle for the synthetic room's bottle, never used for live missions."""

    async def compile_instruction(self, instruction: str) -> dict:
        from .instructions import map_area_action

        action = map_area_action(instruction.strip().rstrip('。.!！?？').rstrip())
        if action is None:
            raise ValueError('instruction simulation requires --edge-model except for map_area')
        return {'steps': [action]}

    async def select(self, target: str, choices: list[dict], context: dict) -> str:
        return choices[0]['id']

    async def detect(self, target: str, observation: Observation) -> Detection:
        with Image.open(io.BytesIO(observation.jpeg)) as image:
            matches = [
                (x, y)
                for y in range(60, 260, 4)
                for x in range(60, 420, 4)
                if (rgb := image.getpixel((x, y)))[2] > 140 and rgb[0] < 75 and rgb[2] > rgb[1] + 50
            ]
        if len(matches) < 20:
            return Detection(False, detail='fixture color absent')
        xs, ys = zip(*matches)
        return Detection(
            True,
            (min(xs) * 1000 // 480, min(ys) * 1000 // 320, max(xs) * 1000 // 480, max(ys) * 1000 // 320),
            'fixture color visible',
        )
