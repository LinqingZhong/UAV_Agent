"""v5: agent4 generalised to the new benchmark tasks (11-23 snapshot) without task-specific logic.

Additions (all task-agnostic skills / executor behaviour):
  * N drones; per-drone transit altitude layers so crossing drones do not collide; per-drone speed caps from
    the public vehicle capabilities.
  * observe  - fly above a known ground point, settle at a fixed camera height, keep imaging (photo / observe tasks)
  * deliver  - a payload drone flies to a known point, descends near it and performs the Deliver interaction
  * cover    - boustrophedon over a rectangle at a height that satisfies the stated imaging limits, then report
  * reports carry battery, health, payload and capabilities; events from the environment trigger re-planning.
The cloud prompt describes these generic skills only; the case text supplies all task knowledge.
"""
import math

import numpy as np

import agent3
import agent4
from agent3 import PlanError, finite, lawnmower, point3, r1, yaw_of
from agent4 import Executor4

agent3.COL.update({'Drone_3': (40, 160, 70), 'Drone_4': (150, 60, 190), 'Car_1': (90, 90, 90)})

SYSTEM5 = """你是多无人机编队的云端指挥官。你只输出一个 JSON 对象，不输出其他文字。

坐标系：场景全局 NED，单位米。X 指向北，Y 指向东，Z 指向下（z 越小越高）。航向 0°=北，90°=东。
你看不到相机画面。每架机上报 JSON：位置、航向、离地高度、当前技能及进度、剩余续航 remaining_s、是否健康 operational、
载荷 payload、能力 capabilities（角色、最高速度、相机），以及物体表 objects（经复核的候选：描述、估计位置 xy、状态）。
环境会通过"通知"告诉你任务完成、设备故障、新增任务等情况；收到通知后要重新检查分工。
{map_desc}
分工：
- 边缘端小模型按类别找候选（look_for_en，英文类别名），具体外观由你根据 look_for（完整中文描述）复核。
- 执行器负责飞行、避障、贴地、分层高度防撞；任务要求返航且续航只够返航时会自动返航。

可用技能（calls 中每一项）：
- {{"skill":"observe","robot":<机号>,"target":[x,y]}}  飞到地面点正上方附近、下视相机对准并悬停持续取证，直到你给新命令。
  拍照或连续观察已知坐标的目标都用它。
  如果目标只用相对位置描述（"某任务点沿道路向某方向走若干米"），不要自己算坐标，把 target 写成
  {{"from":<作为起点的任务字母，如 "A">,"dir":"北"|"南"|"东"|"西","dist":<米数>}}，执行器会精确换算（北=+x，东=+y）。
  "朝基地一侧"等说法请先结合道路走向换成东南西北之一。observe / deliver / goto 的 target 都可以这样写。
- {{"skill":"search","robot":<机号>,"look_for":<完整中文描述>,"look_for_en":<英文类别名>,"on_found":"approach"|"photograph"|"report",
   "region":[[x_min,x_max],[y_min,y_max]](可选),"priority":[[x,y],...](可选)}}  在区域内持续搜索未知位置的目标。
  approach = 发现后抵近确认并悬停；photograph = 下降拍照后继续搜索；report = 只记录位置。
- {{"skill":"deliver","robot":<机号>,"target":[x,y]}}  带载荷的机飞到该点附近并执行投送。只有带载荷的机能用。
- {{"skill":"cover","robot":<机号>,"region":[[x_min,x_max],[y_min,y_max]]}}  对矩形区域做往返扫描覆盖拍摄，飞完会通知你。
  多机覆盖同一区域时请把区域切成互不重叠的几块分给各机。
- {{"skill":"goto","robot":<机号>,"target":[x,y,z]}}  飞到该点并悬停。
- {{"skill":"return_home","robot":<机号>}}  返回出发点并悬停。
- {{"skill":"stop_and_hover","robot":<机号>}}  中止并悬停。
规则：
- 已知坐标的目标用 observe / deliver，未知位置的目标用 search，大面积拍摄用 cover。
- 故障（operational=false）的机不能再用；已完成的任务不要重复派。
- 正在执行且不需要改变的机不要发命令；空闲的健康机要及时安排。
- 任务全部完成后，按任务要求让健康机 return_home（任务说无需返航则不必）。
- 同一批中同一架机只能有一个命令；只能使用存在的机号。

输出紧凑的单行 JSON（不要换行和缩进）：{{"reason":<30 字以内的一句话>,"calls":[...]}}"""


TASK_POINTS = {}           # task letter -> [x, y], filled by the runner from the public task text
ROADS = None               # hca.RoadMap, loaded on first use
TASK_Z = {}                # task letter -> published object z (NED); the road surface is ~0.25 m below a parked car
DIRS = {'北': (1, 0), '南': (-1, 0), '东': (0, 1), '西': (0, -1),
        'N': (1, 0), 'S': (-1, 0), 'E': (0, 1), 'W': (0, -1)}


def resolve_relative(p):
    """{"from": "A" | [x, y], "dir": "南", "dist": 20} -> [x, y]; the 8B names the anchor, code does the arithmetic."""
    if not isinstance(p, dict):
        return p
    a = p.get('from')
    if isinstance(a, str):
        key = a.strip().replace('任务', '').replace('点', '').upper()[:1]
        if key not in TASK_POINTS:
            raise PlanError(f'相对位置的起点 {a!r} 不是已知任务，可用 {sorted(TASK_POINTS)}')
        a = TASK_POINTS[key]
    a = _xy(a, 'from')
    d = str(p.get('dir', '')).strip()
    d = d[1:] if d.startswith('向') else d
    if d[:1] not in DIRS:
        raise PlanError('dir 必须是 北/南/东/西 之一')
    if not finite(p.get('dist')):
        raise PlanError('dist 必须是米数')
    ux, uy = DIRS[d[:1]]
    return [a[0] + ux * float(p['dist']), a[1] + uy * float(p['dist'])]


def _xy(p, name):
    p = resolve_relative(p)
    if not (isinstance(p, (list, tuple)) and len(p) >= 2 and all(finite(c) for c in p[:2])):
        raise PlanError(f'{name} 必须是 [x, y]')
    return [float(p[0]), float(p[1])]


def _region(reg):
    if not (isinstance(reg, list) and len(reg) == 2 and all(isinstance(r, list) and len(r) == 2 and all(finite(v) for v in r) for r in reg)):
        raise PlanError('region 必须是 [[x_min,x_max],[y_min,y_max]]')
    (a, b), (c, d) = reg
    if abs(b - a) < 5 or abs(d - c) < 5:
        raise PlanError('region 的 x、y 范围宽度都要 ≥5 m')
    return [sorted([float(a), float(b)]), sorted([float(c), float(d)])]


_validate4 = agent4.validate4


def validate5(calls, vehicles):
    if not isinstance(calls, list):
        raise PlanError('calls 必须是列表')
    new, rest = {}, []
    for c in calls:
        k = c.get('skill') if isinstance(c, dict) else None
        if k == 'locate':                                   # HCA: readings only, no drone; the executor allocates
            import hca
            if '__locate__' in new:
                raise PlanError('同一批只能有一个 locate')
            rd = c.get('readings')
            if not (isinstance(rd, list) and rd and all(isinstance(h, dict) for h in rd)):
                raise PlanError('locate 需要 readings 列表，每项为 {"from","dir","dist","along","p"}')
            if not isinstance(c.get('desc'), str) or not c['desc'].strip():
                raise PlanError('locate 需要 desc（要找的东西）')
            global ROADS
            ROADS = ROADS or hca.RoadMap()
            hca.resolve_readings(rd, TASK_POINTS, ROADS)       # raises PlanError -> fed back to the model
            new['__locate__'] = {'skill': 'locate', 'readings': rd[:6], 'desc': c['desc'].strip(), 'task': c.get('task'),
                                 'duration_s': c.get('duration_s', 3), 'deadline_s': c.get('deadline_s')}
            continue
        if k in ('observe', 'deliver', 'cover'):
            robot = c.get('robot')
            if robot not in vehicles:
                raise PlanError(f'未知机号 {robot!r}，只能用 {vehicles}')
            if robot in new:
                raise PlanError(f'{robot} 在同一批中有两个命令')
            if k == 'cover':
                new[robot] = {'skill': 'cover', 'region': _region(c.get('region'))}
            else:
                new[robot] = {'skill': k, 'target': _xy(c.get('target'), 'target')}
        else:
            if k == 'goto' and isinstance(c.get('target'), (dict, list)):
                t = resolve_relative(c['target'])
                c = dict(c, target=list(t) + [-20.0] if len(t) == 2 else t)     # 2-D goto: default 20 m up
            rest.append(c)
    skills, clarify = _validate4(rest, vehicles)
    try:
        from hca import BUSY                              # conflict arbitration: drones serving a locate job are reserved
    except ImportError:
        BUSY = {}
    for v, sk in list(skills.items()) + [(k, x) for k, x in new.items() if k != '__locate__']:
        if v in BUSY and sk.get('skill') not in ('return_home', 'stop_and_hover'):
            raise PlanError(f'{v} 正在执行突发任务 {BUSY[v]} 的定位（执行器自动调度），请改派其他机，或等它完成')
    dup = set(skills) & set(new)
    if dup:
        raise PlanError(f'{sorted(dup)} 在同一批中有两个命令')
    skills.update(new)
    return skills, clarify


_skill_text4 = agent4.skill_text4


def skill_text5(s):
    k = s.get('skill')
    if k == 'observe':
        return f"观测 {r1(s['target'])}"
    if k == 'deliver':
        return f"投送到 {r1(s['target'])}"
    if k == 'cover':
        return f"覆盖区域 {s['region']}"
    if k == 'locate':
        return f"定位「{s['desc']}」：{len(s['readings'])} 种解读"
    return _skill_text4(s)


def enable_hca():
    """Add the locate skill to the cloud prompt (must run before the Cloud4 object is built)."""
    import hca
    marker = '- {{"skill":"goto"'
    rule_old = '- 已知坐标的目标用 observe / deliver，未知位置的目标用 search，大面积拍摄用 cover。'
    rule_new = ('- 已知坐标的目标用 observe / deliver；用"某任务点沿道路走若干米"等相对描述给出的目标，即使参照点或距离不确定，'
                '也用 locate（把可能的解读都列出来）；完全没有位置线索的目标才用 search；大面积拍摄用 cover。')
    assert marker in SYSTEM5 and rule_old in SYSTEM5
    agent4.SYSTEM4 = SYSTEM5.replace(marker, hca.SKILL_TEXT + '\n' + marker, 1).replace(rule_old, rule_new)


# the cloud (agent4.Cloud4) reads these module globals
agent4.SYSTEM4 = SYSTEM5
agent4.validate4 = validate5
agent4.skill_text4 = skill_text5


class Executor5(Executor4):
    OBS_H = 18.0               # camera height above ground when observing (below ~15 m the target box leaves the frame)
    DELIVER_H = 4.0            # height above ground when delivering

    def __init__(self, vehicles, homes, cruise_speed, cov, vmax=None, imaging=None, **kw):
        super().__init__(vehicles, homes, cruise_speed, cov, **kw)
        self.vmax = vmax or {}
        self.index = {v: i for i, v in enumerate(vehicles)}
        self.imaging = imaging or {}             # cover: max_range_m / max_angle_deg / max_gsd_m
        self.deliver_requests = set()

    # --- helpers
    def transit_z(self, v):
        return self.ground_ref - (28.0 + 3.0 * self.index[v])

    def _fly_layered(self, v, st, goal, speed, s=None):
        """Climb to this drone's own layer, cross at that height, descend over the goal (with hysteresis)."""
        s = s if s is not None else {}
        p = st['position']
        hd = math.hypot(goal[0] - p[0], goal[1] - p[1])
        zt = min(self.transit_z(v), goal[2])
        if hd < 45.0 and not s.get('layered'):              # short hop: no climb to the transit layer
            zt = min(p[2], goal[2])
        elif hd >= 45.0:
            s['layered'] = True
        if s.get('low') and hd > 12.0:
            s['low'] = False
        if not s.get('low') and hd < 5.0:
            s['low'] = True
        if s.get('low'):
            tgt = goal
        elif p[2] > zt + 2.0 and hd > 6.0:                      # climb first (mostly vertical)
            tgt = [p[0] + (goal[0] - p[0]) * 0.05, p[1] + (goal[1] - p[1]) * 0.05, zt]
        else:
            tgt = [goal[0], goal[1], zt]
        a, d = self._toward(st, tgt, speed)
        a = self._terrain(p, tgt, a, None)
        if a and a['type'] == 'MoveByVelocity':
            vel = a['params']['velocity']
            vel[2] = max(-2.5, min(2.5, vel[2]))
            vh, cap = math.hypot(vel[0], vel[1]), max(0.5, 0.4 * hd)    # brake early: ~1.3 s control latency
            if vh > cap:
                vel[0] *= cap / vh; vel[1] *= cap / vh
            a['params']['duration_s'] = 2.0                     # outlasts one control period (~1.3 s with 4 cameras)
        return a, hd, math.dist(p, goal)

    def set(self, skills, obs):
        rest = {}
        for v, s in skills.items():
            if s['skill'] in ('observe', 'deliver', 'cover'):
                s = dict(s)
                s.update(done=False, phase='go', since=obs.time_s)
                if s['skill'] == 'cover':
                    p = obs.vehicles[v]['state']['position']
                    rng = self.imaging.get('max_range_m', 45.0)
                    ang = math.radians(self.imaging.get('max_angle_deg', 35.0))
                    gsd = self.imaging.get('max_gsd_m', 0.18)
                    h = max(10.0, min(0.8 * rng, 0.85 * gsd * 640 / 2, 32.0))
                    spacing = max(8.0, 2 * h * math.tan(ang) * 0.8)
                    s['h'], s['spacing'] = round(h, 1), round(spacing, 1)
                    s['waypoints'] = lawnmower(s['region'], spacing, self.ground_ref - h, p[:2])
                    s['i'] = 0
                self.skills[v] = s
                self.hovering.discard(v)
            else:
                rest[v] = s
        if rest:
            super().set(rest, obs)

    def describe(self, v):
        s = self.skills[v]
        k = s['skill']
        if k == 'observe':
            return f"观测 {r1(s['target'])}：" + ('已在目标上方取证' if s['phase'] == 'hold' else '前往中')
        if k == 'deliver':
            return f"投送到 {r1(s['target'])}：" + {'go': '前往中', 'drop': '投送中', 'done': '已执行投送'}.get(s['phase'], s['phase'])
        if k == 'cover':
            return f"覆盖 {s['region']}：第 {min(s['i'] + 1, len(s['waypoints']))}/{len(s['waypoints'])} 点" + ('（已飞完）' if s['done'] else '')
        return super().describe(v)

    def idle(self, v):
        s = self.skills[v]
        if s['skill'] in ('observe', 'deliver', 'cover'):
            return s.get('done', False) or (s['skill'] == 'deliver' and s['phase'] == 'done')
        return super().idle(v)

    def _new_skill(self, v, s, st, t, events):
        k = s['skill']
        p = st['position']
        sp = self.cruise
        if k == 'observe':
            tx, ty = s['target']
            off = [(-3.0, 0.0), (0.0, -3.0), (3.0, 0.0), (0.0, 3.0)][self.index[v] % 4]
            if s.get('hca') is not None:                    # HCA point: one drone per point, hover exactly over it
                off = (0.0, 0.0)
            base = min(self.ground_z(tx, ty), self.ground_ref)       # DSM ground can read a few metres low on roads
            near = [k for k, q in TASK_POINTS.items() if k in TASK_Z and math.dist(q, (tx, ty)) < 60.0]
            if near:                                                 # published elevation beats the DSM (it read 1.9 m low)
                k = min(near, key=lambda k: math.dist(TASK_POINTS[k], (tx, ty)))
                base = TASK_Z[k] + 0.25
            h = s.get('h') or self.OBS_H
            goal = [tx + off[0], ty + off[1], base - h]
            lo, hi = h - 3.0, h + 1.5 if s.get('h') else 23.0
            if s['phase'] == 'hold':
                if math.hypot(p[0] - goal[0], p[1] - goal[1]) < 4.0 and lo <= base - p[2] <= hi:
                    return {'type': 'Hover'}
                s['phase'] = 'go'
            a, hd, d3 = self._fly_layered(v, st, goal, sp, s)
            # in position: right above the point, 15-22 m up (trees/roofs may stop the full descent)
            if d3 < 1.8 or (hd < 3.0 and lo <= base - p[2] <= min(hi, h + 1.0 if s.get('h') else 22.0) and s.get('low')):
                s['phase'] = 'hold'
                s['hold_since'] = t
                events.append((v, f'已到达 {r1(s["target"])} 上方，下视取证中'))
                return {'type': 'Hover'}
            return a
        if k == 'deliver':
            tx, ty = s['target']
            goal = [tx, ty, self.ground_z(tx, ty) - self.DELIVER_H]
            if s['phase'] == 'done':
                return {'type': 'Hover'}
            a, hd, d3 = self._fly_layered(v, st, goal, sp, s)
            if hd < 2.5 and abs(p[2] - goal[2]) < 2.0:
                s['phase'] = 'done'
                self.deliver_requests.add(v)
                events.append((v, f'已在 {r1(s["target"])} 执行投送'))
                return {'type': 'Deliver'}
            return a
        if k == 'cover':
            if s['done']:
                return {'type': 'Hover'}
            goal = s['waypoints'][s['i']]
            a, hd, d3 = self._fly_layered(v, st, goal, min(sp, 4.0), s)
            if hd < 2.0:
                s['i'] += 1
                if s['i'] >= len(s['waypoints']):
                    s['done'] = True
                    events.append((v, '覆盖航线已飞完'))
                    return {'type': 'Hover'}
            return a
        return None

    def actions(self, obs, detections=None):
        mine = {v: s for v, s in self.skills.items() if s['skill'] in ('observe', 'deliver', 'cover')}
        layered = {v: s for v, s in self.skills.items() if s['skill'] in ('goto', 'return_home') and not s.get('done')}
        everyone, self.vehicles = self.vehicles, [v for v in self.vehicles if v not in mine and v not in layered]
        try:
            acts, events = super().actions(obs, detections)
        finally:
            self.vehicles = everyone
        for v, s in layered.items():                        # goto / return_home through the drone's own height layer
            st = obs.vehicles[v]['state']
            a, hd, d3 = self._fly_layered(v, st, s['goal'], self.cruise if s['skill'] == 'goto' or hd_far(st, s) else 4.0, s)
            if d3 <= (1.0 if s['skill'] == 'return_home' else 1.5):
                s['done'] = True
                events.append((v, '已到达' if s['skill'] == 'goto' else '已返回出发点'))
                a = {'type': 'Hover'}
            acts[v] = a
        for v, s in mine.items():
            st = obs.vehicles[v]['state']
            acts[v] = self._new_skill(v, s, st, obs.time_s, events) or {'type': 'Hover'}
        for v, a in list(acts.items()):
            if a is None:
                acts.pop(v); continue
            if v in mine or v in layered:
                if a['type'] == 'Hover' and v in self.hovering:
                    acts.pop(v); continue
                if a['type'] == 'Hover':
                    self.hovering.add(v)
                else:
                    self.hovering.discard(v)
            if a['type'] == 'MoveByVelocity':                # respect the vehicle's published speed limit
                vel = a['params']['velocity']
                cap = self.vmax.get(v)
                n = math.sqrt(sum(c * c for c in vel))
                if cap and n > cap - 0.3:
                    a['params']['velocity'] = [c * (cap - 0.3) / n for c in vel]
                a['params']['yaw_rate_deg_s'] = max(-40.0, min(40.0, a['params'].get('yaw_rate_deg_s', 0.0)))
        self._slew({v: a for v, a in acts.items() if v in mine or v in layered}, obs.time_s)
        return acts, events


def hd_far(st, s):
    return math.dist(st['position'][:2], s['goal'][:2]) > 15
