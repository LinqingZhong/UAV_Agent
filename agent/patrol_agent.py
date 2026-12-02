"""Qwen3-VL agent for benchmark/cases/patrol_track.json via the public continuous API.

No map coordinates are built in: the agent only sees task text, event text, images and public state.
  - Commander role: task-level skills per drone (patrol toward a described landmark, goto, hold, track).
  - Landmark role: after every patrol leg, is the stop_at landmark visible in that drone's frame? (bbox)
  - Tracker role: grounds the described target in Drone_1's image (bbox, 0-1000 coords).
  - Executor (deterministic): bbox -> ground point via known camera mounting, constant-velocity fit,
    follow-behind controller; legs/goto via world_ned velocity setpoints from public positions.
One Qwen instance serves both roles serially; a tracker job never blocks two commander jobs in a row.
"""
import io
import json
import math
import re
import threading
import time
from pathlib import Path

from PIL import Image

# Camera mounting mirrors the scene config (FrontCamera, 640x360, FOV 90°, pitch -0.55 rad, 0.5 m forward).
CAM = {'w': 640, 'h': 360, 'fov_deg': 90.0, 'pitch_rad': -0.55, 'forward_m': 0.5}
DIRS = {'north': (1, 0), 'south': (-1, 0), 'east': (0, 1), 'west': (0, -1)}
LEG_M = 15            # patrol advances in legs; a landmark check runs on the frame taken at each leg end
MAX_LEGS = 20
MAX_LANDMARK_M = 45   # accept a landmark only if its ground projection is at most this far ahead

COMMANDER_SYSTEM_TEMPLATE = """你是双无人机巡检编队的指挥官。你只输出一个 JSON 对象，不输出其他文字。

坐标系：场景全局 NED，单位米。X 指向北，Y 指向东，Z 指向下（z=-15 表示高度 15 米）。
航向角：0°=北，90°=东，180°=南，-90°=西。前视相机朝向机头、向下倾斜约 31°。
你没有地图，只能根据相机画面、位置和任务文字判断道路、路口、桥等位置。
执行器会把技能转换为速度命令；飞行时机头自动朝向飞行方向。
重要：某架机应当继续执行当前技能时，calls 中不要出现它（不要用 stop_and_hover 表示"继续"或"保持"）。

可用技能（calls 中每一项）：
- {{"skill":"patrol","robot":<机号>,"direction":"north"|"south"|"east"|"west","stop_at":<到达即折返的地标描述>,"then":"return"|"hold"}}
  沿该方向分段前进；每段后系统会根据该机画面判断是否看到 stop_at，看到后飞到那里，
  then=return 时沿原路返回本次巡逻的出发点。完成或找不到地标时会通知你。
- {{"skill":"goto","robot":<机号>,"target":[x,y,z]}}  飞往坐标（例如返回已知的出发点）。
- {{"skill":"stop_and_hover","robot":<机号>}}  中止该机当前技能并原地悬停（仅在确实要停下时使用）。
- {{"skill":"track","robot":<机号>,"target":<目标的简短外观描述>}}  持续视觉跟踪地面目标并保持其在画面中，直到你给该机新技能。
  目标暂时丢失时 track 会自动原地转向搜索；除非通知另有要求，不要因为暂时丢失而放弃跟踪。
- {{"skill":"clarify","question":<字符串>}}
约束：z 在 [-60, -3]；同一批中同一架机只能有一个命令；只能使用存在的机号。

输出：{{"reason":<一句话>,"calls":[...]}}"""
COMMANDER_SYSTEM = COMMANDER_SYSTEM_TEMPLATE.format()

LANDMARK_PROMPT = ('这是 {robot} 的前视相机画面，机头朝{heading}，正在沿道路向{heading}巡查，'
                   '要在「{stop_at}」处折返。判断画面中是否已经能看到「{stop_at}」。只输出一行紧凑 JSON：'
                   '{{"visible":true,"bbox_2d":[x1,y1,x2,y2]}} 或 {{"visible":false}}，坐标为相对宽高的 0-1000 整数。')
CN_DIR = {'north': '北', 'south': '南', 'east': '东', 'west': '西'}

TRACKER_PROMPT = ('在这张无人机前视图中定位：{target}。只输出一行紧凑 JSON：'
                  '{{"found":true,"bbox_2d":[x1,y1,x2,y2]}} 或 {{"found":false}}，坐标为相对宽高的 0-1000 整数。')


class PlanError(ValueError):
    pass


def parse_json(text):
    text = text.strip()
    try:
        return json.loads(text), 'raw'
    except json.JSONDecodeError:
        pass
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.S)
    if m:
        return json.loads(m.group(1)), 'fenced'
    i, j = text.find('{'), text.rfind('}')
    if i >= 0 and j > i:
        return json.loads(text[i:j + 1]), 'braces'
    raise json.JSONDecodeError('no JSON object found', text, 0)


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate(calls, vehicles):
    if not isinstance(calls, list):
        raise PlanError('calls must be a list')
    skills, clarify = {}, []
    for c in calls:
        if not isinstance(c, dict) or c.get('skill') not in ('patrol', 'goto', 'stop_and_hover', 'track', 'clarify'):
            raise PlanError(f'unknown skill in {c}')
        if c['skill'] == 'clarify':
            clarify.append(str(c.get('question')))
            continue
        robot = c.get('robot')
        if robot not in vehicles:
            raise PlanError(f'unknown robot {robot}')
        if robot in skills:
            raise PlanError(f'two commands for {robot}')
        kind = c['skill']
        if kind == 'patrol':
            if c.get('direction') not in DIRS:
                raise PlanError('direction must be north/south/east/west')
            if not isinstance(c.get('stop_at'), str) or not c['stop_at'].strip():
                raise PlanError('patrol needs stop_at')
            if c.get('then', 'return') not in ('return', 'hold'):
                raise PlanError('then must be return or hold')
            skills[robot] = {'skill': 'patrol', 'direction': c['direction'], 'stop_at': c['stop_at'].strip(),
                             'then': c.get('then', 'return')}
        elif kind == 'goto':
            t = c.get('target')
            if not (isinstance(t, list) and len(t) == 3 and all(finite(x) for x in t)) or not -60 <= t[2] <= -3:
                raise PlanError('goto target must be finite [x, y, z] with z in [-60, -3]')
            skills[robot] = {'skill': 'goto', 'target': [float(x) for x in t]}
        elif kind == 'track':
            if not isinstance(c.get('target'), str) or not c['target'].strip():
                raise PlanError('track needs a target description')
            skills[robot] = {'skill': 'track', 'target': c['target'].strip()}
        else:
            skills[robot] = {'skill': 'hold'}
    return skills, clarify


def yaw_of(q):
    qx, qy, qz, qw = q
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def r1(v):
    return [round(x, 1) for x in v]


def quat_rotate(q, v):
    """Rotate body-frame vector v by orientation quaternion q = (x, y, z, w), body -> world NED."""
    x, y, z, w = q
    return [(1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y - w * z) * v[1] + 2 * (x * z + w * y) * v[2],
            2 * (x * y + w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + 2 * (y * z - w * x) * v[2],
            2 * (x * z - w * y) * v[0] + 2 * (y * z + w * x) * v[1] + (1 - 2 * (x * x + y * y)) * v[2]]


def pixel_to_ground(u, v, position, q, ground_z=0.0):
    """Ray through pixel (u, v) from the front camera, intersected with the plane z=ground_z (NED).
    Uses the full body attitude q, so forward/backward tilt while accelerating is accounted for."""
    f = (CAM['w'] / 2) / math.tan(math.radians(CAM['fov_deg'] / 2))
    dx, dy, dz = 1.0, (u - CAM['w'] / 2) / f, (v - CAM['h'] / 2) / f
    th = CAM['pitch_rad']
    ray = quat_rotate(q, [math.cos(th) * dx + math.sin(th) * dz, dy, -math.sin(th) * dx + math.cos(th) * dz])
    if ray[2] <= 1e-3:
        return None  # ray at or above the horizon
    off = quat_rotate(q, [CAM['forward_m'], 0.0, 0.0])
    cam = [position[i] + off[i] for i in range(3)]
    t = (ground_z - cam[2]) / ray[2]
    return [cam[0] + t * ray[0], cam[1] + t * ray[1]]


class TargetEstimate:
    """Constant-velocity fit over recent ground detections."""
    def __init__(self, window_s=6.0, max_speed=5.0, max_extrapolate_s=3.0, min_points=3):
        self.min_points = min_points
        self.max_extrapolate_s = max_extrapolate_s
        self.window_s, self.max_speed = window_s, max_speed
        self.points = []

    def add(self, t, xy):
        self.points.append((t, xy))
        self.points = [p for p in self.points if t - p[0] <= self.window_s]

    @property
    def last_t(self):
        return self.points[-1][0] if self.points else None

    def velocity(self):
        if len(self.points) < self.min_points or self.points[-1][0] - self.points[0][0] < 1.0:
            return [0.0, 0.0]
        ts = [p[0] for p in self.points]
        tm = sum(ts) / len(ts)
        den = sum((t - tm) ** 2 for t in ts)
        vel = []
        for k in range(2):
            xs = [p[1][k] for p in self.points]
            xm = sum(xs) / len(xs)
            vel.append(sum((t - tm) * (x - xm) for t, x in zip(ts, xs)) / den)
        s = math.hypot(*vel)
        return [c * self.max_speed / s for c in vel] if s > self.max_speed else vel

    def predict(self, t):
        if not self.points:
            return None
        t0, xy = self.points[-1]
        v = self.velocity()
        dt = min(max(0.0, t - t0), self.max_extrapolate_s)
        return [xy[0] + v[0] * dt, xy[1] + v[1] * dt]


class Executor:
    def __init__(self, vehicles, patrol_speed=4.0, track_speed=7.0, standoff_m=18.0, arrive_m=1.0):
        self.vehicles = vehicles
        self.patrol_speed, self.track_speed = patrol_speed, track_speed
        self.standoff_m, self.arrive_m = standoff_m, arrive_m
        self.lost_after_s = 3.0
        self.skills = {v: {'skill': 'hold'} for v in vehicles}
        self.hovering = set()
        self.targets = {}  # vehicle -> TargetEstimate while tracking

    def set(self, skills, obs):
        for v, s in skills.items():
            s = dict(s)
            p = obs.vehicles[v]['state']['position']
            prev = self.skills[v]
            same = prev.get('skill') == 'patrol' and all(prev.get(k) == s.get(k) for k in ('direction', 'stop_at', 'then'))
            if s['skill'] == 'patrol' and same:
                continue  # re-issued unchanged patrol: keep origin, phase and leg count
            if s['skill'] == 'patrol':
                s.update(phase='search', origin=list(p), legs=0, goal=None)
            elif s['skill'] == 'goto':
                s['goal'] = s['target']
            elif s['skill'] == 'track':
                prev = self.skills[v]
                keep = prev.get('skill') == 'track' and v in self.targets
                self.targets[v] = self.targets[v] if keep else TargetEstimate()
                s['altitude'] = p[2]
            if s['skill'] != 'track':
                self.targets.pop(v, None)
            self.skills[v] = s
            self.hovering.discard(v)

    def landmark_result(self, v, ground_xy, position):
        """Accept a landmark seen ahead within range; returns a note for the log."""
        s = self.skills[v]
        if s.get('skill') != 'patrol' or s['phase'] != 'search' or ground_xy is None:
            return 'ignored'
        dx, dy = DIRS[s['direction']]
        along = (ground_xy[0] - position[0]) * dx + (ground_xy[1] - position[1]) * dy
        if not 0 < along <= MAX_LANDMARK_M:
            return f'rejected: along={along:.1f} m'
        # Roads here are axis-aligned, so keep the lateral offset and move along the patrol axis only.
        s['phase'], s['goal'] = 'approach', [position[0] + dx * along, position[1] + dy * along, s['origin'][2]]
        return f'accepted: along={along:.1f} m'

    def describe(self, v):
        s = self.skills[v]
        if s['skill'] == 'patrol':
            phase = {'search': lambda: f"向{CN_DIR[s['direction']]}搜索「{s['stop_at']}」（第 {s['legs']} 段）",
                     'approach': lambda: f"飞向「{s['stop_at']}」{r1(s['goal'])}",
                     'return': lambda: f"返回出发点 {r1(s['origin'])}",
                     'done': lambda: '巡逻完成，悬停',
                     'gave_up': lambda: f"{MAX_LEGS} 段内未找到「{s['stop_at']}」，悬停"}[s['phase']]
            return 'patrol：' + phase()
        if s['skill'] == 'goto':
            return f"goto -> {r1(s['goal'])}" + ('（已完成，悬停）' if s.get('done') else '')
        if s['skill'] == 'track':
            est = self.targets.get(v)
            return f"track「{s['target']}」" + (f"，最近检测 t={est.last_t:.1f}s" if est and est.last_t else '，尚未检测到')
        return 'stop_and_hover（悬停）'

    def _toward(self, st, goal, speed):
        p = st['position']
        d = math.dist(p, goal)
        sp = speed * min(1.0, max(0.25, d / 4.0))
        params = {'velocity': [(b - a) * sp / d for a, b in zip(p, goal)], 'frame': 'world_ned', 'duration_s': 1.0}
        if math.hypot(goal[0] - p[0], goal[1] - p[1]) > 3:
            params['yaw_rate_deg_s'] = self._yaw_rate(st, goal)
        return {'type': 'MoveByVelocity', 'params': params}

    @staticmethod
    def _yaw_rate(st, look_at):
        p = st['position']
        err = (math.degrees(math.atan2(look_at[1] - p[1], look_at[0] - p[0]))
               - math.degrees(yaw_of(st['orientation_xyzw'])) + 180) % 360 - 180
        return max(-90.0, min(90.0, 2.0 * err))

    def _track(self, v, st, t):
        est = self.targets[v]
        car = est.predict(t)
        if car is None:
            return None
        if t - est.last_t > self.lost_after_s:
            # Lost: stop translating, hold altitude, sweep yaw starting toward the last estimate.
            p = st['position']
            bearing = math.degrees(math.atan2(car[1] - p[1], car[0] - p[0]))
            err = (bearing - math.degrees(yaw_of(st['orientation_xyzw'])) + 180) % 360 - 180
            lost_for = t - est.last_t - self.lost_after_s
            rate = max(-60.0, min(60.0, 2 * err)) if lost_for < 3 or abs(err) > 20 else 40.0
            vz = max(-1.0, min(1.0, 0.8 * (self.skills[v]['altitude'] - p[2])))
            return {'type': 'MoveByVelocity', 'params': {'velocity': [0.0, 0.0, vz], 'frame': 'world_ned',
                                                         'duration_s': 1.0, 'yaw_rate_deg_s': rate}}
        p = st['position']
        vel = est.velocity()
        speed = math.hypot(*vel)
        if speed > 0.5:   # stay behind the target along its motion
            ux, uy = -vel[0] / speed, -vel[1] / speed
        else:
            d = math.hypot(p[0] - car[0], p[1] - car[1]) or 1.0
            ux, uy = (p[0] - car[0]) / d, (p[1] - car[1]) / d
        desired = [car[0] + ux * self.standoff_m, car[1] + uy * self.standoff_m]
        cmd = [vel[0] + 0.6 * (desired[0] - p[0]), vel[1] + 0.6 * (desired[1] - p[1])]
        n = math.hypot(*cmd)
        if n > self.track_speed:
            cmd = [c * self.track_speed / n for c in cmd]
        vz = max(-1.0, min(1.0, 0.8 * (self.skills[v]['altitude'] - p[2])))
        return {'type': 'MoveByVelocity', 'params': {
            'velocity': [cmd[0], cmd[1], vz], 'frame': 'world_ned', 'duration_s': 1.0,
            'yaw_rate_deg_s': self._yaw_rate(st, car + [0.0])}}

    def _patrol(self, v, s, st, finished, checks):
        p = st['position']
        if s['phase'] == 'search':
            if s['goal'] is None or math.dist(p, s['goal']) <= 2.0:
                if s['goal'] is not None:
                    checks.append(v)          # leg finished: check this frame for the landmark
                if s['legs'] >= MAX_LEGS:
                    s['phase'] = 'gave_up'
                    finished.append(v)
                    return None
                dx, dy = DIRS[s['direction']]
                base = s['goal'] or p
                s['goal'] = [base[0] + dx * LEG_M, base[1] + dy * LEG_M, s['origin'][2]]
                s['legs'] += 1
            return self._toward(st, s['goal'], self.patrol_speed)
        if s['phase'] in ('approach', 'return'):
            if math.dist(p, s['goal']) <= self.arrive_m * 2:
                if s['phase'] == 'approach' and s['then'] == 'return':
                    s['phase'], s['goal'] = 'return', s['origin']
                    finished.append(v)    # tell the commander the turn-around happened
                else:
                    s['phase'] = 'done'
                    finished.append(v)
                    return None
            return self._toward(st, s['goal'], self.patrol_speed)
        return None

    def actions(self, obs):
        """Returns (actions, vehicles whose skill reached a milestone, vehicles needing a landmark check)."""
        acts, finished, checks = {}, [], []
        for v in self.vehicles:
            s, st = self.skills[v], obs.vehicles[v]['state']
            a = None
            if s['skill'] == 'patrol':
                a = self._patrol(v, s, st, finished, checks)
            elif s['skill'] == 'goto' and not s.get('done'):
                if math.dist(st['position'], s['goal']) <= self.arrive_m:
                    s['done'] = True
                    finished.append(v)
                else:
                    a = self._toward(st, s['goal'], self.patrol_speed)
            elif s['skill'] == 'track':
                a = self._track(v, st, obs.time_s)
            if a is not None:
                acts[v] = a
                self.hovering.discard(v)
            elif v not in self.hovering:
                acts[v] = {'type': 'Hover'}
                self.hovering.add(v)
        return acts, finished, checks

    def idle(self, v):
        s = self.skills[v]
        return s['skill'] == 'hold' or s.get('done') or s.get('phase') in ('done', 'gave_up')


class QwenBackend:
    def __init__(self, model_path, device='cuda:0'):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map=device).eval()

    def chat(self, messages, max_new_tokens):
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors='pt').to(self.model.device)
        t = time.time()
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, inputs['input_ids'].shape[1]:]
        return self.processor.decode(new, skip_special_tokens=True), {
            'latency_s': round(time.time() - t, 3), 'input_tokens': int(inputs['input_ids'].shape[1]),
            'output_tokens': int(new.shape[0])}


def pil(data):
    return Image.open(io.BytesIO(data)).convert('RGB')


class QwenWorker:
    """Serial inference for commander and tracker jobs; results are polled by the main loop."""
    def __init__(self, backend, vehicles, out_dir):
        self.backend, self.vehicles = backend, vehicles
        self.out = Path(out_dir)
        (self.out / 'decision_inputs').mkdir(parents=True, exist_ok=True)
        self.lock = threading.Condition()
        self.jobs, self.inflight = {}, {}
        self.results = []
        self.order = []           # round-robin over job kinds, e.g. commander / tracker / landmark:Drone_2
        self.n = {'commander': 0, 'tracker': 0, 'landmark': 0}
        self.stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def idle(self, kind):
        with self.lock:
            return self.jobs.get(kind) is None and not self.inflight.get(kind)

    def submit(self, kind, job):
        with self.lock:
            self.jobs[kind] = job
            self.lock.notify()

    def poll(self):
        with self.lock:
            out, self.results = self.results, []
        return out

    def close(self):
        with self.lock:
            self.stop = True
            self.lock.notify()
        self.thread.join(timeout=120)

    def _next(self):
        with self.lock:
            while not self.stop and not any(self.jobs.values()):
                self.lock.wait()
            if self.stop:
                return None, None
            ready = [k for k, j in self.jobs.items() if j]
            if 'tracker' in ready and self.order and self.order[-1] != 'tracker':
                kind = 'tracker'     # tracking is time-critical: never two non-tracker jobs in a row
            else:
                kind = min(ready, key=lambda k: self.order.index(k) if k in self.order else -1)
            job, self.jobs[kind] = self.jobs[kind], None
            if kind in self.order:
                self.order.remove(kind)
            self.order.append(kind)   # served kinds go to the back of the line
            self.inflight[kind] = True
            return kind, job

    def _loop(self):
        while True:
            kind, job = self._next()
            if kind is None:
                return
            base = kind.split(':')[0]
            rec = {'commander': self._commander, 'tracker': self._tracker, 'landmark': self._landmark}[base](job)
            with self.lock:
                self.results.append((base, rec))
                self.inflight[kind] = False

    def _commander(self, s):
        k = self.n['commander']
        self.n['commander'] += 1
        images = {}
        for v, data in s['images'].items():
            path = self.out / 'decision_inputs' / f'c{k:03d}_{v}.png'
            path.write_bytes(data)
            images[v] = str(path.relative_to(self.out))
        lines = [f"当前任务时间 t={s['time_s']:.1f}s。本次决策触发：{s['trigger']}。",
                 '初始任务：' + json.dumps(s['initial'], ensure_ascii=False)]
        if s['events']:
            lines.append('已收到的通知（按时间）：' + json.dumps(s['events'], ensure_ascii=False))
        for v in self.vehicles:
            st = s['states'][v]
            lines.append(f"{v}: 位置 {r1(st['position'])}，航向 {math.degrees(yaw_of(st['orientation_xyzw'])):.0f}°，"
                         f"出发点 {r1(s['home'][v])}，已飞行程 {s['odometer'][v]:.0f} m，当前技能 {s['skills'][v]}")
        if s['history']:
            lines.append('你此前的决策（最近在后）：' + json.dumps(s['history'][-8:], ensure_ascii=False))
        system = COMMANDER_SYSTEM
        rec = {'decision': k, 'trigger': s['trigger'], 'request_task_time_s': round(s['time_s'], 2),
               'images': images, 'attempts': []}
        error, skills, clarify = None, {}, []
        for _ in range(2):
            content = []
            for v in self.vehicles:
                content += [{'type': 'text', 'text': f'{v} 前视相机：'}, {'type': 'image', 'image': pil(s['images'][v])}]
            content.append({'type': 'text', 'text': '\n'.join(lines + ([f'你上一次的输出无法执行：{error}。请重新输出完整 JSON。'] if error else []))})
            text, meta = self.backend.chat([{'role': 'system', 'content': [{'type': 'text', 'text': system}]},
                                            {'role': 'user', 'content': content}], max_new_tokens=400)
            attempt = {'prompt_text': lines, 'raw_output': text, **meta}
            rec['attempts'].append(attempt)
            try:
                parsed, mode = parse_json(text)
                skills, clarify = validate(parsed.get('calls') if isinstance(parsed, dict) else None, self.vehicles)
                attempt.update(ok=True, parse_mode=mode, reason=parsed.get('reason'), calls=parsed['calls'])
                break
            except (json.JSONDecodeError, PlanError) as e:
                error = f'{type(e).__name__}: {e}'
                attempt.update(ok=False, error=error)
                skills, clarify = {}, []
        rec.update(skills=skills, clarify=clarify, ok=rec['attempts'][-1]['ok'], reason=rec['attempts'][-1].get('reason'))
        return rec

    def _landmark(self, s):
        k = self.n['landmark']
        self.n['landmark'] += 1
        path = self.out / 'decision_inputs' / f"l{k:03d}_{s['vehicle']}.png"
        path.write_bytes(s['image'])
        prompt = LANDMARK_PROMPT.format(robot=s['vehicle'], heading=CN_DIR[s['direction']], stop_at=s['stop_at'])
        text, meta = self.backend.chat([{'role': 'user', 'content': [
            {'type': 'image', 'image': pil(s['image'])}, {'type': 'text', 'text': prompt}]}], max_new_tokens=48)
        rec = {'call': k, 'vehicle': s['vehicle'], 'capture_task_time_s': round(s['time_s'], 2),
               'stop_at': s['stop_at'], 'image': str(path.relative_to(self.out)), 'prompt': prompt,
               'raw_output': text, **meta, 'visible': False, 'state_position': r1(s['state']['position'])}
        try:
            j, _ = parse_json(text)
            box = j.get('bbox_2d') if j.get('visible') else None
            if box and len(box) == 4 and all(finite(x) for x in box):
                x1, y1, x2, y2 = box
                bb = [x1 * CAM['w'] / 1000, y1 * CAM['h'] / 1000, x2 * CAM['w'] / 1000, y2 * CAM['h'] / 1000]
                ground = pixel_to_ground((bb[0] + bb[2]) / 2, bb[3], s['state']['position'],
                                         s['state']['orientation_xyzw'])
                rec.update(visible=True, bbox_px=[round(x, 1) for x in bb],
                           ground_xy=[round(x, 2) for x in ground] if ground else None)
        except (json.JSONDecodeError, AttributeError, TypeError, ValueError) as e:
            rec['error'] = str(e)
        return rec

    def _tracker(self, s):
        k = self.n['tracker']
        self.n['tracker'] += 1
        text, meta = self.backend.chat([{'role': 'user', 'content': [
            {'type': 'image', 'image': pil(s['image'])},
            {'type': 'text', 'text': TRACKER_PROMPT.format(target=s['target'])}]}], max_new_tokens=48)
        rec = {'call': k, 'vehicle': s['vehicle'], 'capture_task_time_s': round(s['time_s'], 2),
               'target': s['target'], 'raw_output': text, **meta, 'found': False}
        try:
            j, _ = parse_json(text)
            box = j.get('bbox_2d') if j.get('found') else None
            if box and len(box) == 4 and all(finite(x) for x in box):
                x1, y1, x2, y2 = box
                bb = [x1 * CAM['w'] / 1000, y1 * CAM['h'] / 1000, x2 * CAM['w'] / 1000, y2 * CAM['h'] / 1000]
                ground = pixel_to_ground((bb[0] + bb[2]) / 2, bb[3] - 0.25 * (bb[3] - bb[1]),
                                         s['state']['position'], s['state']['orientation_xyzw'])
                rec.update(found=ground is not None, bbox_px=[round(x, 1) for x in bb],
                           ground_xy=[round(x, 2) for x in ground] if ground else None)
        except (json.JSONDecodeError, AttributeError, TypeError, ValueError) as e:
            rec['error'] = str(e)
        return rec
