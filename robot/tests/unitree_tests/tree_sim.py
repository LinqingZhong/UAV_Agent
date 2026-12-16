"""Synthetic Go2-only sensors and closed-loop plant. Never routes velocity to an SDK."""

import asyncio
import io
import math
from dataclasses import asdict

import numpy as np
from PIL import Image, ImageDraw

from uav_agent.instructions import Step
from uav_agent.mission import InstructionMission
from uav_agent.models import Detection
from uav_agent.simulation import Obstacle, RoomRobot, RoomScene
from uav_agent.unitree.approach import ProgressiveApproach
from uav_agent.unitree.fusion import Calibration, Frame, TargetFusion
from uav_agent.unitree.instruction_agent import Go2InstructionAgent

# Synthetic rectified camera 12 cm forward, 6 cm above the lidar.
CAL = Calibration(
    0.65,
    0.975,
    0.5,
    0.5,
    ((0, -1, 0, 0), (0, 0, -1, 0.06), (1, 0, 0, -0.12)),
    ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0)),
)
DT = 0.05
TASK = '寻找绿色假树，到达绿色假树，然后返回起点'


def green_box(image):
    rgb = np.asarray(image, dtype=np.int16)
    v, u = np.where((rgb[:, :, 1] > rgb[:, :, 0] + 35) & (rgb[:, :, 1] > rgb[:, :, 2] + 25))
    if len(u) < 32:
        return None
    return tuple(
        int(q)
        for q in (
            1000 * u.min() / image.width,
            1000 * v.min() / image.height,
            1000 * (u.max() + 1) / image.width,
            1000 * (v.max() + 1) / image.height,
        )
    )


def matches_detection(box, evidence):
    """Do not switch from the confirmed object to an unrelated green region."""
    if box is None or len(evidence) < 2:
        return False
    for sample in evidence[-2:]:
        other = sample.get('box_1000')
        if not other:
            return False
        dx = min(box[2], other[2]) - max(box[0], other[0])
        dy = min(box[3], other[3]) - max(box[1], other[1])
        union = sum(
            (box_right - box_left) * (box_bottom - box_top)
            for box_left, box_top, box_right, box_bottom in (box, other)
        ) - max(0, dx) * max(0, dy)
        if dx <= 0 or dy <= 0 or union <= 0 or dx * dy / union < 0.35:
            return False
    return True


class FixtureModel:
    """Repeatable detector for CI. It sees only JPEG pixels, never scene coordinates."""

    async def detect(self, target, observation):
        box = green_box(Image.open(io.BytesIO(observation.jpeg)))
        return Detection(box is not None, box)

    async def select(self, target, choices, context):
        return choices[0]['id']


class TreeRoom(RoomRobot):
    def __init__(self, instruction=TASK, *, target=(2.45, -0.75), seed=1, fault='', realtime=False):
        scene = RoomScene(
            (-2.0, -2.0, -0.3), (4.0, 2.0, 1.4), (Obstacle(0.8, 1.15, 1.2, 1.55, 1.0),), (*target, 0.45)
        )
        mission = InstructionMission.parse(
            dict(
                instruction=instruction,
                timeout_s=100,
                bounds=dict(min_m=scene.lower, max_m=scene.upper),
                exploration=dict(max_leg_m=3.0, max_actions=12),
            )
        )
        super().__init__(mission, scene=scene, start=(0.0, 0.0, 0.3), step_s=0.15 if realtime else 0.025)
        self.rng = np.random.default_rng(seed)
        self.fault, self.realtime = fault, realtime
        self.trace = []
        self.speed = 0.0

    def relative(self):
        dx, dy = (a - b for a, b in zip(self.TARGET[:2], self.position))
        c, s = math.cos(self.heading), math.sin(self.heading)
        return dx * c + dy * s, dy * c - dx * s

    def image(self):
        image = Image.new('RGB', (480, 320), '#ebe7dd')
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 180, 479, 319), fill='#b8b3a3')
        x, y = self.relative()
        if x > 0.14:
            scale = 312 / (x - 0.12)
            u = 240 - y * scale
            draw.rectangle(
                (u - 0.02 * scale, 160 - 0.05 * scale, u + 0.02 * scale, 160 + 0.36 * scale), fill='#735433'
            )
            draw.polygon(
                [
                    (u, 160 - 0.59 * scale),
                    (u - 0.15 * scale, 160 + 0.09 * scale),
                    (u + 0.15 * scale, 160 + 0.09 * scale),
                ],
                fill='#227448',
            )
        return image

    def render_view(self):
        out = io.BytesIO()
        image = self.image()
        ImageDraw.Draw(image).text((8, 295), f'Frame {self.frame}', fill='#302822')
        image.save(out, 'JPEG', quality=92)
        return out.getvalue()

    def scan(self, k):
        x, y = self.relative()
        n = 2 if self.fault in ('sparse', 'recover') and (k < 35 or self.fault == 'sparse') else 29
        h = np.linspace(-0.025, 0.59, n)
        points = np.column_stack(
            (x + self.rng.normal(0, 0.012, n), y + self.rng.uniform(-0.035, 0.035, n), h)
        )
        floor = self.rng.uniform([0.1, -2, -0.31], [4, 2, -0.29], (100, 3))
        # A nearby post beside the tree and unrelated background returns.
        post = np.column_stack((np.full(16, x - 0.22), np.full(16, y + 0.40), np.linspace(0, 0.5, 16)))
        if self.fault == 'layers':
            post = points * 0.72
        if self.fault == 'dropout' and 35 <= k < 39:
            points = points[:0]
        return np.vstack((floor, points, post))

    def sense(self, k):
        x, y, z = self.position
        now = (k + 1) * DT
        box = green_box(self.image())
        if self.fault == 'lost' and k >= 30:
            box = None
        # Independent collision oracle for the synthetic local planner, never a target range.
        free = 0.0
        for step in range(1, 31):
            ahead = step * 0.05
            p = x + ahead * math.cos(self.heading), y + ahead * math.sin(self.heading), z
            if not self._clear_segment(self.position, p) or math.dist(p[:2], self.TARGET[:2]) < 0.50:
                break
            free = ahead
        if self.fault == 'blocked' and k >= 34:
            free = 0.0
        return Frame(
            now,
            now,
            now - (0.2 if self.fault == 'stale' else 0.01),
            'room',
            (x, y, self.heading),
            box,
            self.scan(k),
            free,
        )

    async def approach(self, emit, check=None):
        controller = ProgressiveApproach(TargetFusion(CAL))
        previous = None
        try:
            for k in range(400):
                if check and k % 5 == 0:
                    await check()
                frame = self.sense(k)
                cmd = controller.update(frame)
                self.speed = cmd.speed
                self.trace.append(dict(t=frame.now, pose=frame.pose, box=frame.box, **asdict(cmd)))
                if previous != cmd.phase or k % 10 == 0:
                    emit(self.trace[-1])
                previous = cmd.phase
                if cmd.phase in ('arrived', 'blocked'):
                    return dict(
                        status='completed' if cmd.phase == 'arrived' else 'inconclusive',
                        reason=cmd.reason,
                        distance_m=cmd.distance,
                    )
                x, y, z = self.position
                mid = self.heading + 0.5 * cmd.yaw_rate * DT
                p = x + DT * self.speed * math.cos(mid), y + DT * self.speed * math.sin(mid), z
                if not self._clear_segment(self.position, p) or math.dist(p[:2], self.TARGET[:2]) < 0.50:
                    return dict(status='inconclusive', reason='blocked segment')
                self.heading += cmd.yaw_rate * DT
                self.position = p
                self.history.append(p)
                await asyncio.sleep(DT if self.realtime else 0)
            return dict(status='inconclusive', reason='approach deadline')
        finally:
            self.speed = 0.0


class TreeAgent(Go2InstructionAgent):
    """Opt-in fixture for this three-step mission only, never installed on a real robot."""

    async def compile(self):
        if self.mission.instruction.strip().rstrip('。') != TASK:
            raise ValueError('仅支持仿真任务：' + TASK)
        self.steps = (
            Step('find', text='a green artificial tree'),
            Step('approach_target'),
            Step('return_home'),
        )
        return self.steps

    async def _execute_step(self, plan, index, step):
        if step.skill != 'approach_target':
            return await super()._execute_step(plan, index, step)
        if self._return_reason or not self.results or self.results[-1]['status'] != 'found':
            return dict(status='inconclusive', reason='no confirmed target or return required')
        room = getattr(self.skills.robot, 'tree_room', None)
        if not isinstance(room, TreeRoom) or self.device != 'go2_sim':
            raise RuntimeError('simulation only')
        box = green_box(room.image())
        if not matches_detection(box, self.results[-1].get('evidence', [])):
            return dict(status='inconclusive', reason='visual track does not match confirmed target')

        def emit(sample):
            self.record('tree_approach', plan.revision, **sample)

        async def check():
            self.last_state = await self.skills._localized(moving=True)

        return await self._current(room.approach(emit, check), plan)
