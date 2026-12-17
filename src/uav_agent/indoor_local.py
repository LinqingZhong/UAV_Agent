"""CPU-only room for exercising the AirSim robot adapter without RPC, model weights or a simulator."""

from __future__ import annotations

import io
import math
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from .indoor_benchmark import SEARCH, project
from .models import Detection

OBJECT = 'yellow toolbox with a black handle'


class LocalScene:
    """Kinematic point bodies in a rectangular room. Sensor coordinates use AirSim's NED convention."""

    def __init__(self, command, pitch):
        self.command = command
        self.names = ['sim-a', 'sim-b'] if command == 'encircle' else ['sim-a']
        self.pitch = dict.fromkeys(self.names, math.degrees(pitch))
        self.positions = {name: [0.0, 0.0, -0.08] for name in self.names}
        self.yaw = dict.fromkeys(self.names, 0.0)
        if command == 'encircle':
            self.positions['sim-a'][1] = -2.9
            self.positions['sim-b'][1] = 2.9
            self.yaw.update({'sim-a': math.pi / 2, 'sim-b': -math.pi / 2})
        self.vel = {v: [0.0, 0.0, 0.0] for v in self.names}
        self.contact = ''
        self.cube = None
        self.sensor = self
        self.marker = None

    def start(self):
        if self.command == 'encircle':
            import cv2

            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            self.marker = Image.fromarray(cv2.aruco.generateImageMarker(dictionary, 7, 180))
        self.started = self.last = time.monotonic()

    def close(self):
        pass

    def target(self):
        if self.command == 'encircle':
            return (0.45 * math.sin((time.monotonic() - self.started) / 6), 0.0, -0.4)
        return (2.1, -0.17, -0.75)

    def state(self, v):
        a = self.yaw[v] / 2
        return dict(
            position=list(self.positions[v]),
            velocity=self.vel[v],
            orientation_xyzw=[0, 0, math.sin(a), math.cos(a)],
            has_collided=bool(self.contact),
        )

    def rotate_camera(self, v, direction, degrees):
        self.pitch[v] += degrees if direction == 'up' else -degrees
        return {'pitch_deg': self.pitch[v]}

    def act(self, actions):
        now = time.monotonic()
        dt, self.last = min(now - self.last, 0.2), now
        for v, action in actions.items():
            params = action.get('params', {})
            velocity = list(params.get('velocity', [0.0, 0.0, 0.0]))
            self.yaw[v] += math.radians(params.get('yaw_rate_deg_s', 0)) * dt
            p = [a + b * dt for a, b in zip(self.positions[v], velocity)]
            if p[2] >= -0.08:
                p[2], velocity[2] = -0.08, 0.0
            radius = 0.25 if self.marker else 0.65
            if not (-5 + radius <= p[0] <= 9 - radius and abs(p[1]) <= 5 - radius):
                self.contact = 'wall'
            if self.cube and math.dist(p[:2], self.cube) <= radius + 0.3:
                self.contact = 'wrp_obstacle'
            self.positions[v], self.vel[v] = p, velocity
        if len(self.names) == 2 and math.dist(*self.positions.values()) < 0.5:
            self.contact = 'peer'

    def getLidarData(self, lidar_name, vehicle_name):
        """Ray intersections with room walls and the optional temporary column, in sensor-local axes."""
        v = vehicle_name
        x, y, z = self.positions[v]
        angles = np.arange(360) * math.pi / 180 + self.yaw[v] + 0.001
        dx, dy = np.cos(angles), np.sin(angles)
        distance = np.minimum((np.where(dx > 0, 9.0, -5.0) - x) / dx, (np.where(dy > 0, 5.0, -5.0) - y) / dy)
        if self.cube:
            a, b = self.cube[0] - x, self.cube[1] - y
            near = np.maximum(a / dx - 0.3 / abs(dx), b / dy - 0.3 / abs(dy))
            far = np.minimum(a / dx + 0.3 / abs(dx), b / dy + 0.3 / abs(dy))
            distance = np.where((near > 0) & (near <= far), np.minimum(near, distance), distance)
        local = angles - self.yaw[v]
        points = np.column_stack(
            [distance * np.cos(local), distance * np.sin(local), np.zeros_like(distance)]
        )
        q = self.state(v)['orientation_xyzw']
        pose = SimpleNamespace(
            position=SimpleNamespace(x_val=x, y_val=y, z_val=z),
            orientation=SimpleNamespace(x_val=0, y_val=0, z_val=q[2], w_val=q[3]),
        )
        return SimpleNamespace(point_cloud=points, pose=pose)

    def simGetCollisionInfo(self, vehicle_name):
        return SimpleNamespace(object_name=self.contact, has_collided=bool(self.contact))

    def spawn_obstacle(self, x, y):
        self.cube = (x, y)
        return 'wrp_obstacle'

    def simGetObjectScale(self, name):
        return (0.6, 0.6, 2.2)

    def simDestroyObject(self, name):
        self.cube = None

    def image(self, v):
        width, height = 640, 360
        img = Image.new('RGB', (width, height), '#d7d5cc')
        draw = ImageDraw.Draw(img)
        depth = np.full((height, width), 8.0, dtype=np.float32)
        x, y, z = self.positions[v]
        items = [(self.target(), 'black')]
        if self.command == 'mission':
            items.append(((1.9, 1.0, -0.75), 'blue'))
        for (a, b, c), handle in items:
            uv = project((x, -y, -z), -self.yaw[v], -math.radians(self.pitch[v]), (a, -b, -c))
            if not uv:
                continue
            u, w, scale = uv
            px, py = round(u * width / 1000), round(w * height / 1000)
            half = min(600, round(0.22 * scale * width / 1000))
            tall = half if self.marker else round(0.65 * half)
            if half < 3 or px + half < 0 or py + tall < 0 or px - half >= width or py - tall >= height:
                continue
            if self.marker:
                draw.rectangle((px - half - 6, py - half - 6, px + half + 6, py + half + 6), fill='white')
                img.paste(
                    self.marker.resize((half * 2, half * 2), Image.Resampling.NEAREST), (px - half, py - half)
                )
            else:
                draw.rectangle((px - half, py - tall, px + half, py + tall), fill='#eebd12')
                draw.rectangle((px - half // 2, py - tall + 1, px + half // 2, py - tall // 3), fill=handle)
            depth[max(0, py - tall) : py + tall + 1, max(0, px - half) : px + half + 1] = math.dist(
                (x, y, z), (a, b, c)
            )
        stream = io.BytesIO()
        img.save(stream, 'JPEG', quality=95)
        return {'data': stream.getvalue(), 'depth_m': depth}


class LocalVision:
    """Deterministic fixture for the built-in toolbox scene. Uses RGB pixels only, never the scene state."""

    authoritative = True
    compact = False

    def __init__(self, ground=False):
        self.ground = ground
        self.detector_name = 'local_fixture'

    async def compile_instruction(self, instruction):
        if instruction != SEARCH:
            raise ValueError('supply --edge-model for custom instructions')
        steps = [dict(skill='photograph_object', object=OBJECT, approach=True), dict(skill='return_home')]
        if not self.ground:
            steps.append(dict(skill='land'))
        return {'steps': steps}

    async def select(self, target, choices, context):
        return choices[0]['id']

    async def survey(self, target, jpeg):
        if target != OBJECT:
            return []
        with Image.open(io.BytesIO(jpeg)) as img:
            rgb = np.asarray(img.convert('RGB'))
        r, g, b = rgb.transpose(2, 0, 1)
        mask = (r > 180) & (g > 130) & (b < 85)
        edges = np.flatnonzero(np.diff(np.r_[False, mask.any(axis=0), False]))
        items = []
        for x1, x2 in edges.reshape(-1, 2):
            if x2 - x1 < 10:
                continue
            ys = np.where(mask[:, x1:x2])[0]
            y1, y2 = ys.min(), ys.max() + 1
            patch = rgb[y1:y2, x1:x2]
            black = (patch.max(axis=2) < 55).mean() > 0.04
            box = [round(float(1000 * a / n)) for a, n in zip((x1, y1, x2, y2), (640, 360, 640, 360))]
            items.append(
                dict(
                    box_1000=box,
                    match=bool(black),
                    parts={'body': 'yellow', 'handle': 'black' if black else 'blue'},
                )
            )
        return items

    async def detect(self, target, observation):
        from .open_vocabulary import ObjectCandidate

        return tuple(
            ObjectCandidate(target, 0.9, tuple(item['box_1000']))
            for item in await self.survey(target, observation.jpeg)
            if item['match']
        )

    async def verify_closeup(self, target, jpeg, box):
        items = await self.survey(target, jpeg)
        return {
            'is_item': bool(items),
            'match': any(i['match'] and list(box) == i['box_1000'] for i in items),
        }

    async def frame_object(self, target, observation, *, require_full_outline=True, **kwargs):
        for item in await self.survey(target, observation.jpeg):
            box = tuple(item['box_1000'])
            if item['match'] and (not require_full_outline or (min(box) > 5 and max(box) < 995)):
                return Detection(True, box, 'yellow body and black handle')
        return Detection(False, detail='no complete toolbox with matching colours')
