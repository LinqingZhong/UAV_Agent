"""v4 edge-cloud agent: the cloud says *what* to look for, the edge/executor own *where and how*.

Architecture changes over agent3 (all task-agnostic):
  1. `search` skill backed by a shared coverage map: every frame the edge 1B actually processed marks the ground cells
     inside that camera's frustum (within detection range) as examined for that object category. Each searching drone
     greedily picks the next unexamined cell (travel + turn cost, split with the other drone, priority places first,
     deadline-feasible). Coverage persists across cloud decisions; the skill never goes idle.
  2. Category-level detection: the 1B grounds the category (look_for_en, e.g. "a person"); the cloud reviews the full
     description (look_for) on the crop. All candidate crops are kept, so a new description can be re-checked against
     memory (recall, done by the runner) before flying anywhere.
  3. Photograph = fly over the target, descend to a fixed height above the ground with image-centring servo, hold, climb,
     resume the previous skill.
"""
import io
import json
import math

import numpy as np
from PIL import Image

from agent3 import (MAP_DESC, Cloud, Executor3, PlanError, finite, parse_json, point3, r1, yaw_of)  # noqa: F401

SYSTEM4 = """你是双无人机编队的云端指挥官。你只输出一个 JSON 对象，不输出其他文字。

坐标系：场景全局 NED，单位米。X 指向北，Y 指向东，Z 指向下（z 越小越高；z=-12 表示比基准面高 12 米）。航向 0°=北，90°=东。
你看不到相机画面。每架机的边缘端上报 JSON：位置、航向、离地高度、当前技能及进度（搜索时含已看过区域的比例）、
物体表 objects（经你复核过的候选：描述、估计位置 xy、状态 confirmed 确认 / rejected 否定 / photographed 已拍照）。
{map_desc}
分工：
- 边缘端小模型只按类别找候选（look_for_en，英文类别名，例如 "a person"、"a tiger"、"a red car"），
  具体外观由你根据 look_for（完整的中文外观描述）逐个复核候选裁剪图。所有候选都会被记住。
- 执行器负责飞行、避障、贴地和电量保护（剩余时间只够返航时自动返航）。
- 执行器负责搜索覆盖：记住两机相机已经看过哪些地面，自动给两机分工、不重复，优先去 priority 地点，按剩余时间安排。
- 发现并经复核通过的目标由执行器按 on_found 处理：approach = 抵近到几米外对准并悬停确认；photograph = 降到目标上方低空拍照，拍完自动继续搜索；report = 只记录。
- 目标描述改变时，执行器会先用新描述复核记忆里的候选，通过就直接派最近的机去处理，同时继续搜索。

可用技能（calls 中每一项）：
- {{"skill":"search","robot":<机号>,"look_for":<完整中文描述>,"look_for_en":<英文类别名>,"on_found":"approach"|"photograph"|"report",
   "region":[[x_min,x_max],[y_min,y_max]](可选，默认任务区域),"priority":[[x,y],...](可选，优先搜索的地点),"z":<高度>(可选)}}
  在区域内持续搜索，直到你给新命令。两机可以用同一个 region，执行器会自动分工。区域全部看过后会通知你。
- {{"skill":"goto","robot":<机号>,"target":[x,y,z]}}  飞到该点并悬停。
- {{"skill":"route","robot":<机号>,"waypoints":[[x,y,z],...]}}  依次飞过航点（最多 8 个）后悬停。
- {{"skill":"return_home","robot":<机号>}}  返回出发点并悬停。
- {{"skill":"stop_and_hover","robot":<机号>}}  中止并悬停。
- {{"skill":"clarify","question":<字符串>}}
规则：
- 需要寻找目标时一律用 search，不要自己规划扫描航线。去已知坐标用 goto。
- 不需要改变的无人机不要发命令；正在 search 的机会一直搜下去。
- 目标描述改变时，给两机重新下发 search，look_for 换成新描述。
- 任务要求找到或拍到 N 个目标时，物体表里够数之后让两机 return_home。
- 约束：同一批中同一架机只能有一个命令；只能使用存在的机号。

输出：{{"reason":<30 字以内的一句话>,"calls":[...]}}"""

REVIEW_LENIENT4 = ('这是 {robot} 相机画面中，边缘端小模型框出的候选（已放大裁剪；它在原画面中很小、离得较远，细节可能看不清）。任务要找的是：{desc}。'
                   '下一步无人机会飞近再用清楚的画面严格确认，所以这里只需判断它有没有可能是要找的目标：'
                   '类别对、而且能看出来的特征（例如人的性别、衣服颜色和类型，动物的种类和花色）都不与描述矛盾，就输出 true；'
                   '类别不对，或任何一个能看出来的特征与描述矛盾，就输出 false。'
                   '只输出一行 JSON：{{"match":true}} 或 {{"match":false}}')

MAP_DESC4 = ('另附一张俯视地图（北(x)向上、东(y)向右，网格与坐标标注为 {grid} m 间距），图上标出了两机位置与朝向、轨迹、出发点、'
             '当前搜索目标点和已复核的物体。')


def _region(reg, name='region'):
    if not (isinstance(reg, list) and len(reg) == 2 and all(isinstance(r, list) and len(r) == 2 and all(finite(v) for v in r) for r in reg)):
        raise PlanError(f'{name} 必须是 [[x_min,x_max],[y_min,y_max]]')
    (a, b), (c, d) = reg
    if abs(b - a) < 10 or abs(d - c) < 10:
        raise PlanError(f'{name} 的 x、y 范围宽度都要 ≥10 m')
    return [sorted([float(a), float(b)]), sorted([float(c), float(d)])]


def validate4(calls, vehicles):
    if not isinstance(calls, list):
        raise PlanError('calls 必须是列表')
    skills, clarify = {}, []
    for c in calls:
        k = c.get('skill') if isinstance(c, dict) else None
        if k not in ('search', 'goto', 'route', 'return_home', 'stop_and_hover', 'clarify'):
            raise PlanError(f'未知技能：{c}')
        if k == 'clarify':
            clarify.append(str(c.get('question')))
            continue
        robot = c.get('robot')
        if robot not in vehicles:
            raise PlanError(f'未知机号 {robot!r}，只能用 {vehicles}')
        if robot in skills:
            raise PlanError(f'{robot} 在同一批中有两个命令')
        if k == 'search':
            lf, lfe, of = c.get('look_for'), c.get('look_for_en'), c.get('on_found', 'report')
            if not isinstance(lf, str) or not lf.strip():
                raise PlanError('search 需要 look_for（完整中文描述）')
            if not isinstance(lfe, str) or not lfe.strip() or not lfe.isascii() or len(lfe.split()) > 3:
                raise PlanError(f'look_for_en={lfe!r} 必须是不超过 3 个词的英文类别名，例如 "a person"、"a tiger"；外观细节只写在 look_for 里')
            if of not in ('approach', 'photograph', 'report'):
                raise PlanError('on_found 必须是 approach / photograph / report')
            s = {'skill': 'search', 'look_for': lf.strip(), 'look_for_en': lfe.strip(), 'on_found': of}
            if c.get('region') is not None:
                s['region'] = _region(c['region'])
            pr = c.get('priority')
            if pr is not None:
                if not (isinstance(pr, list) and all(isinstance(q, list) and len(q) >= 2 and all(finite(v) for v in q[:2]) for q in pr)):
                    raise PlanError('priority 必须是 [[x,y],...]')
                s['priority'] = [[float(q[0]), float(q[1])] for q in pr[:12]]
            for key in ('z', 'agl'):
                if c.get(key) is not None:
                    if not finite(c[key]):
                        raise PlanError(f'{key} 必须是数')
                    s[key] = float(c[key])
            skills[robot] = s
        elif k == 'goto':
            skills[robot] = {'skill': 'goto', 'target': point3(c.get('target'), 'target')}
        elif k == 'route':
            wps = c.get('waypoints')
            if not isinstance(wps, list) or not 1 <= len(wps) <= 8:
                raise PlanError('waypoints 必须是 1–8 个 [x, y, z]')
            skills[robot] = {'skill': 'route', 'waypoints': [point3(list(p) + [-12.0] if isinstance(p, list) and len(p) == 2 else p, 'waypoint') for p in wps],
                             'look_for': None, 'look_for_en': None, 'on_found': 'report'}
        else:
            skills[robot] = {'skill': k}
    return skills, clarify


def skill_text4(s):
    k = s.get('skill')
    if k == 'search':
        extra = (f"，区域 {s['region']}" if s.get('region') else '') + (f"，优先 {len(s['priority'])} 处" if s.get('priority') else '')
        return f"搜索「{s['look_for']}」（{s['look_for_en']}），发现后 {s['on_found']}" + extra
    if k == 'goto':
        return f"前往 {r1(s['target'])}"
    if k == 'route':
        return f"航线 {len(s['waypoints'])} 点 {r1(s['waypoints'][0])}→{r1(s['waypoints'][-1])}"
    return {'return_home': '返航并悬停', 'stop_and_hover': '悬停', 'hold': '悬停'}.get(k, str(k))


def quat_matrix(q):
    """Body -> world rotation for quaternion (x, y, z, w)."""
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------- map data
class Terrain:
    """Surface model (DSM, incl. buildings and canopy) on a regular grid, probed once per map (dem_probe.py). NED z."""

    def __init__(self, grid):
        self.x0, self.y0, self.step = grid['x0'], grid['y0'], grid['step']
        self.z = np.array([[np.nan if v is None else v for v in r] for r in grid['z']], dtype=float)
        self.nx, self.ny = self.z.shape
        # canopy / roof cells: more than 4 m above the lowest surface within one grid step (the ground is hidden there)
        zp = np.pad(self.z, 1, mode='edge')
        low = np.nanmax(np.stack([zp[1 + di:1 + di + self.nx, 1 + dj:1 + dj + self.ny] for di in (-1, 0, 1) for dj in (-1, 0, 1)]), axis=0)
        self.covered = (low - self.z) > 4.0
        self.low = low                                   # lowest surface within one step: a ground estimate under canopy

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path)))

    def surface(self, x, y):
        """Vectorised nearest-cell lookup; NaN outside the grid."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        i, j = np.rint((x - self.x0) / self.step).astype(int), np.rint((y - self.y0) / self.step).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        out = np.full(x.shape, np.nan)
        out[ok] = self.z[i[ok], j[ok]]
        return out

    def ground(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        i, j = np.rint((x - self.x0) / self.step).astype(int), np.rint((y - self.y0) / self.step).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        out = np.full(x.shape, np.nan)
        out[ok] = self.low[i[ok], j[ok]]
        return out

    def hidden(self, x, y):
        """True where the ground is hidden under canopy/roofs (vectorised, nearest cell)."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        i = np.clip(np.rint((x - self.x0) / self.step).astype(int), 0, self.nx - 1)
        j = np.clip(np.rint((y - self.y0) / self.step).astype(int), 0, self.ny - 1)
        return self.covered[i, j]

    def __call__(self, x, y):                         # scalar interface used by Executor3._terrain / reports
        v = float(self.surface(x, y))
        return None if math.isnan(v) else v

    def visible(self, cam, pts, samples=12, margin=1.0):
        """For points pts (3, N), True where the straight line from cam (3,) is not blocked by the surface."""
        f = np.linspace(0.08, 0.92, samples)[:, None]
        xs = cam[0] + f * (pts[0] - cam[0]); ys = cam[1] + f * (pts[1] - cam[1]); zs = cam[2] + f * (pts[2] - cam[2])
        surf = self.surface(xs, ys)
        blocked = np.nan_to_num(surf, nan=1e9) < zs - margin            # surface higher (smaller z) than the line
        return ~blocked.any(axis=0)

    def raycast(self, origin, ray, max_range=150.0, step=0.5):
        """First point where the ray goes below the surface, or None."""
        n = int(max_range / step)
        t = np.arange(1, n + 1) * step
        pts = origin[:, None] + ray[:, None] * t
        surf = self.surface(pts[0], pts[1])
        hit = np.nonzero(np.nan_to_num(surf, nan=-1e9) <= pts[2])[0]
        return None if not len(hit) else pts[:, hit[0]]


# ---------------------------------------------------------------- coverage map
class CoverageMap:
    """Ground cells over the mission area; per object category, the last time an edge-processed frame examined each cell.

    Nadir camera: cells lie on the surface model. Forward camera: cells lie on the ground reference plane and a cell only
    counts if the line of sight to it is not blocked by buildings/trees in the surface model."""

    def __init__(self, area, cell=10.0, terrain=None, ground_ref=0.0, cam_pitch=-0.55, img_w=640, img_h=360, hfov_deg=90.0,
                 front_range=24.0):
        (x0, x1), (y0, y1) = area
        self.x0, self.y0, self.cell = x0, y0, cell
        nx, ny = int(math.ceil((x1 - x0) / cell)), int(math.ceil((y1 - y0) / cell))
        xs, ys = x0 + (np.arange(nx) + 0.5) * cell, y0 + (np.arange(ny) + 0.5) * cell
        self.cx, self.cy = np.meshgrid(xs, ys, indexing='ij')
        self.terrain = terrain
        self.down = cam_pitch < -1.2
        if terrain is not None and self.down:
            gz = terrain.surface(self.cx, self.cy)
        else:
            gz = np.full(self.cx.shape, float(ground_ref))
        self.gz = gz
        self.valid = ~np.isnan(gz)
        if terrain is not None and self.down:
            self.valid &= ~terrain.hidden(self.cx, self.cy)     # a nadir camera cannot see the ground under canopy
        self.pitch, self.w, self.h = cam_pitch, img_w, img_h
        self.f = (img_w / 2) / math.tan(math.radians(hfov_deg / 2))
        self.front_range = front_range
        self.looks = 1                                  # a cell counts as examined after this many processed frames
        self.frames_per_cell = 1.5                      # ...but search speed is set so a cell stays in view ~1.5 frames (1B recall ~55 %)
        self.seen, self.count = {}, {}

    def _arr(self, cat):
        if cat not in self.seen:
            self.seen[cat] = np.full(self.cx.shape, np.nan)
        return self.seen[cat]

    def footprint(self, state):
        """Boolean mask of cells inside the camera frustum and within detection range."""
        p = np.array(state['position'])
        rng = (np.nanmax(self.gz) - p[2] + 5) if self.down else self.front_range      # down: whole visible frame
        near = self.valid & (np.hypot(self.cx - p[0], self.cy - p[1]) <= rng * 1.6 + self.cell)
        if not near.any():
            return near
        idx = np.nonzero(near)
        wv = np.stack([self.cx[idx] - p[0], self.cy[idx] - p[1], self.gz[idx] - p[2]])
        b = quat_matrix(state['orientation_xyzw']).T @ wv                                  # world -> body
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        cam = np.stack([c * b[0] - s * b[2], b[1], s * b[0] + c * b[2]])                 # body -> camera (x fwd, y right, z down)
        ok = cam[0] > 0.5
        u = self.f * cam[1] / np.where(ok, cam[0], 1)
        v = self.f * cam[2] / np.where(ok, cam[0], 1)
        ok &= (np.abs(u) < self.w / 2 * 0.9) & (np.abs(v) < self.h / 2 * 0.9)
        if not self.down:
            ok &= np.hypot(wv[0], wv[1]) <= self.front_range
            if self.terrain is not None and ok.any():
                k = np.nonzero(ok)[0]
                pts = np.stack([self.cx[idx][k], self.cy[idx][k], self.gz[idx][k] - 1.0])      # ~person height above ground
                ok[k[~self.terrain.visible(p, pts)]] = False
        out = np.zeros_like(near)
        out[idx[0][ok], idx[1][ok]] = True
        return out

    def mark(self, cat, state, t):
        m = self.footprint(state)
        a, c = self._arr(cat), self.count.setdefault(cat, np.zeros(self.cx.shape, int))
        c[m] += 1
        done = m & (c >= self.looks) & np.isnan(a)
        a[done] = t
        return int(m.sum())

    def depth(self, height):
        """Along-track depth (m) of the usable footprint for a camera `height` m above the ground."""
        vfov = 2 * math.atan(self.h / 2 / self.f)
        if self.down:
            return 2 * height * math.tan(vfov / 2) * 0.9
        near = height / math.tan(min(1.5, -self.pitch + vfov / 2))
        return max(5.0, self.front_range - near)

    def region_mask(self, region):
        if not region:
            return self.valid.copy()
        (a, b), (c, d) = region
        return self.valid & (self.cx >= a) & (self.cx <= b) & (self.cy >= c) & (self.cy <= d)

    def coverage(self, cat, region=None):
        m = self.region_mask(region)
        return float((~np.isnan(self._arr(cat)) & m).sum() / max(1, m.sum()))

    def is_seen(self, cat, xy):
        i, j = int((xy[0] - self.x0) // self.cell), int((xy[1] - self.y0) // self.cell)
        a = self._arr(cat)
        return not (0 <= i < a.shape[0] and 0 <= j < a.shape[1]) or not np.isnan(a[i, j])

    def give_up(self, cat, xy, t):
        i, j = int((xy[0] - self.x0) // self.cell), int((xy[1] - self.y0) // self.cell)
        a = self._arr(cat)
        if 0 <= i < a.shape[0] and 0 <= j < a.shape[1]:
            a[i, j] = t
            self.given_up = getattr(self, 'given_up', 0) + 1

    def reset(self, cat, region=None):
        m = self.region_mask(region)
        self._arr(cat)[m] = np.nan
        if cat in self.count:
            self.count[cat][m] = 0


# ---------------------------------------------------------------- executor
class Executor4(Executor3):
    def __init__(self, vehicles, homes, cruise_speed, cov, area=None, deadline_s=None, terrain=None, ground_ref=0.0,
                 photo_agl=6.0, front_agl=13.5, down_agl=22.0):
        super().__init__(vehicles, homes, cruise_speed=cruise_speed, dsm=terrain)
        self.cov, self.area, self.deadline = cov, area, deadline_s
        # flight height follows the sensor: a forward camera wants a constant height above the ground reference (it looks
        # ahead), a nadir camera wants a constant height above the surface below it. Obstacles ahead are cleared either way.
        self.photo_agl, self.ground_ref, self.approach_agl = photo_agl, ground_ref, 4.5
        self.default_z, self.default_agl = (None, down_agl) if cov.down else (ground_ref - front_agl, None)
        self.positions = {v: list(h) for v, h in homes.items()}
        self.edge_rate = {v: 0.5 for v in vehicles}         # processed frames / s per drone, updated by the runner
        self.hold_until = {}                                # vehicle -> time: stop while a candidate it reported is reviewed
        self.search_pattern = 'greedy'                      # 'greedy' (coverage-map planner) | 'sweep' (fixed boustrophedon)
        self.suspects = []                                  # experience memory: places worth a second look
        self.memory_log = []                                # (t, event, suspect) for the runner's log

    def set(self, skills, obs):
        rest = {}
        for v, s in skills.items():
            if s['skill'] != 'search':
                rest[v] = s
                continue
            s = dict(s)
            s.setdefault('region', self.area)
            if self.default_agl and self.dsm:
                s.setdefault('agl', self.default_agl)
            else:
                s.pop('agl', None)
                s.setdefault('z', self.default_z if self.default_z is not None else -12.0)
            s.update(goal=None, goal_t=-1e9, done_priority=[], complete=False)
            self.skills[v] = s
            self.hovering.discard(v)
        if rest:
            super().set(rest, obs)

    def found(self, v, target, obs):
        s = self.skills[v]
        if s.get('skill') not in ('route', 'search'):
            return 'ignored (not searching)'
        mode = s['on_found']
        if mode == 'report':
            return 'reported'
        if mode == 'approach':
            self.skills[v] = {'skill': 'approach', 'target': list(target), 'route': s, 'reached': False, 'phase': 'transit',
                              'bad': [], 'stand': None, 'since': obs.time_s, 'fixes': [(30.0, target[0], target[1])]}
            return 'approach'
        p = obs.vehicles[v]['state']['position']
        self.skills[v] = {'skill': 'photograph', 'target': list(target), 'route': s, 'phase': 'over', 'cruise_z': p[2],
                          'since': obs.time_s, 'box': None}
        return 'photograph'

    def describe(self, v):
        s = self.skills[v]
        if s['skill'] == 'search':
            cov = self.cov.coverage(s['look_for_en'], s.get('region'))
            g = f"，当前前往 [{s['goal'][0]:.0f}, {s['goal'][1]:.0f}]" if s.get('goal') else ''
            return f"搜索「{s['look_for']}」：区域已看过 {cov * 100:.0f}%{g}" + ('（区域已全部看过一遍，继续复查）' if s['complete'] else '')
        return super().describe(v)

    def idle(self, v):
        return False if self.skills[v]['skill'] in ('search', 'approach', 'photograph') else super().idle(v)

    def _unstick(self, v, s, st, t, a, events):
        """Blocked (commanded > 1.5 m/s in 3D but moved < 0.6 m in 3 s, e.g. under a canopy): back off the way we came, climb."""
        tr = self.trail[v]
        tr.append((t, list(st['position']), math.sqrt(sum(c * c for c in self.last_cmd[v][1]))))
        while tr and t - tr[0][0] > 3.0:
            tr.pop(0)
        if v in self.recover:
            until, back = self.recover[v]
            if t < until:
                return {'type': 'MoveByVelocity', 'params': {'velocity': [back[0], back[1], -1.0], 'frame': 'world_ned', 'duration_s': 1.0}}
            del self.recover[v]; tr.clear()
        if a is None or a['type'] != 'MoveByVelocity' or s['skill'] == 'photograph' or len(tr) < 3 or t - tr[0][0] < 2.5:
            return a
        if min(c for _, _, c in tr) > 1.5 and math.dist(tr[0][1], tr[-1][1]) < 0.6:
            cmd = self.last_cmd[v][1]
            n = math.hypot(cmd[0], cmd[1])
            yaw = yaw_of(st['orientation_xyzw'])
            back = [-2.5 * cmd[0] / n, -2.5 * cmd[1] / n] if n > 0.3 else [-2.5 * math.cos(yaw), -2.5 * math.sin(yaw)]
            self.recover[v] = (t + 3.0, back)
            for wp in s.get('waypoints', []):
                wp[2] -= 3.0
            if isinstance(s.get('goal'), list) and len(s['goal']) == 3:
                s['goal'][2] -= 3.0
            self.notes.append((t, v, f'在 [{st["position"][0]:.1f}, {st["position"][1]:.1f}] 被挡住，后退并爬升后继续'))
            self.last_cmd[v] = (t, [0.0, 0.0, 0.0])
            return {'type': 'MoveByVelocity', 'params': {'velocity': [back[0], back[1], -1.0], 'frame': 'world_ned', 'duration_s': 1.0}}
        return a

    def _terrain(self, p, goal, a, agl, clearance=None, look=20.0):
        """Nadir mode: hold agl above the surface ahead. Otherwise keep the commanded height but stay `clearance` above
        any surface (roof, tree) within `look` m ahead."""
        if self.dsm is None or a is None or a['type'] != 'MoveByVelocity':
            return a
        if agl:
            # hold `agl` above the ground ahead (not the canopy), but stay 5 m above any canopy/roof ahead
            dx, dy = goal[0] - p[0], goal[1] - p[1]
            dh = math.hypot(dx, dy)
            ux, uy = (dx / dh, dy / dh) if dh > 1e-3 else (0.0, 0.0)
            r = np.arange(0.0, min(15.0, dh) + 3.0, 3.0)
            gx, gy = p[0] + ux * r, p[1] + uy * r
            g, top = self.dsm.ground(gx, gy), self.dsm.surface(gx, gy)
            if np.all(np.isnan(g)):
                return a
            zt = min(float(np.nanmin(g)) - agl, float(np.nanmin(top)) - 5.0)
            vel = a['params']['velocity']
            vel[2] = max(-3.0, min(3.0, 0.8 * (zt - p[2])))
            if p[2] > float(np.nanmin(top)) - 2.0:              # about to touch the canopy: mostly climb
                vel[0] *= 0.3; vel[1] *= 0.3
            return a
        clearance = 3.0 if clearance is None else clearance
        dx, dy = goal[0] - p[0], goal[1] - p[1]
        dh = math.hypot(dx, dy)
        ux, uy = (dx / dh, dy / dh) if dh > 1e-3 else (0.0, 0.0)
        r = np.arange(0.0, min(look, dh) + 4.0, 2.0)
        zs = self.dsm.surface(p[0] + ux * r, p[1] + uy * r)
        zs = zs[~np.isnan(zs)]
        if not len(zs):
            return a
        floor = float(zs.min()) - clearance                    # highest obstacle ahead, minus clearance
        if goal[2] <= floor:
            return a
        vel = a['params']['velocity']
        vel[2] = max(-3.0, min(vel[2], 0.8 * (floor - p[2])))
        if p[2] > floor + 1.0:                                  # not yet above the obstacle: mostly climb
            vel[0] *= 0.3; vel[1] *= 0.3
        return a

    def ground_z(self, x, y):
        if self.dsm:
            z = self.dsm(x, y)
            return z if z is not None else self.ground_ref
        return self.ground_ref

    # --- search
    def add_suspect(self, cat, xy, t, why, radius=10.0, max_visits=2):
        """Remember a place where something like the target was seen but not settled (too far / unclear / old
        description). Its cells are re-opened in the coverage map so the search comes back for a closer second look."""
        for q in self.suspects:
            if q['cat'] == cat and math.dist(q['xy'], xy) < radius:
                if q['open'] or q['visits'] >= max_visits:
                    return None
                q.update(open=True, t=t, why=why)
                break
        else:
            q = {'cat': cat, 'xy': list(xy[:2]), 'visits': 0, 'open': True, 't': t, 'why': why}
            self.suspects.append(q)
        m = (np.hypot(self.cov.cx - xy[0], self.cov.cy - xy[1]) <= radius) & self.cov.valid
        self.cov._arr(cat)[m] = np.nan
        if cat in self.cov.count:
            self.cov.count[cat][m] = 0
        self.memory_log.append((t, 'open', dict(q)))
        return q

    def _update_suspects(self, t):
        for q in self.suspects:
            if q['open'] and self.cov.is_seen(q['cat'], q['xy']):
                q['open'] = False; q['visits'] += 1
                self.memory_log.append((t, 'revisited', dict(q)))

    def _pick_goal(self, v, s, p, yaw, t, obs):
        cov, cat = self.cov, s['look_for_en']
        seen = cov._arr(cat)
        cand = cov.region_mask(s.get('region')) & np.isnan(seen)
        if not cand.any():
            if not s['complete']:
                s['complete'] = True
                self.notes_cloud.append((v, f"搜索区域已全部看过一遍（{s['look_for']}），执行器继续复查最早看过的地方"))
            cov.reset(cat, s.get('region'))
            cand = cov.region_mask(s.get('region'))
        dx, dy = cov.cx - p[0], cov.cy - p[1]
        d = np.hypot(dx, dy)
        cost = d / max(2.5, s.get('speed', self.cruise))
        turn = np.abs((np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi)
        cost += turn / np.pi * 8.0
        if not cov.down:
            cost += np.where(d < 12, 15.0, 0.0)               # cells under/behind a forward camera are hard to see
        for o in self.vehicles:
            so = self.skills[o]
            if o == v or so['skill'] not in ('search', 'photograph', 'approach'):
                continue
            q = self.positions[o]
            cost += np.where(np.hypot(cov.cx - q[0], cov.cy - q[1]) < d * 0.8, 25.0, 0.0)      # the other drone is closer: leave it
            if so['skill'] == 'search' and so.get('goal'):
                cost += np.where(np.hypot(cov.cx - so['goal'][0], cov.cy - so['goal'][1]) < 40, 40.0, 0.0)
        for q in self.suspects:                              # experience memory: go back to open suspects first
            if q['open'] and q['cat'] == cat:
                cost -= np.where(np.hypot(cov.cx - q['xy'][0], cov.cy - q['xy'][1]) < 12, 40.0, 0.0)
        for k, pr in enumerate(s.get('priority') or []):
            if k in s['done_priority']:
                continue
            if cov.is_seen(cat, pr):
                s['done_priority'].append(k)
                continue
            cost -= np.where(np.hypot(cov.cx - pr[0], cov.cy - pr[1]) < 35, 35.0, 0.0)
        if self.deadline:
            home = self.homes[v]
            back = np.hypot(cov.cx - home[0], cov.cy - home[1])
            cand &= d / max(2.5, s.get('speed', self.cruise)) + back / self.cruise < (self.deadline - t) - 30
            if not cand.any():
                return None
        cost = np.where(cand, cost, np.inf)
        i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
        return [float(cov.cx[i, j]), float(cov.cy[i, j])]

    def swath(self, h):
        """Usable cross-track width (m) of the camera footprint at height h above the ground."""
        if self.cov.down:
            return 2 * h * math.tan(math.radians(45)) * 0.9
        mid = 0.5 * (self.cov.front_range + h / math.tan(min(1.5, -self.cov.pitch + math.atan(self.cov.h / 2 / self.cov.f))))
        return 2 * mid * math.tan(math.radians(45)) * 0.9

    def _sweep_goal(self, v, s, p):
        """Fixed boustrophedon over this drone's band of the region; strips along the long axis, spacing = swath."""
        if not s.get('sweep_wps'):
            (x0, x1), (y0, y1) = s['region']
            team = [w for w in self.vehicles if self.skills[w]['skill'] in ('search', 'approach', 'photograph')] or [v]
            k, n = (team.index(v) if v in team else 0), len(team)
            along_x = (x1 - x0) >= (y1 - y0)
            a0, a1, b0, b1 = (x0, x1, y0, y1) if along_x else (y0, y1, x0, x1)
            bw = (b1 - b0) / n
            b0, b1 = b0 + k * bw, b0 + (k + 1) * bw
            h = s['agl'] if s.get('agl') else (self.ground_ref - s['z'])
            sp = self.swath(h)
            m = max(1, int(math.ceil((b1 - b0) / sp)))
            bs = [b0 + (b1 - b0) * (i + 0.5) / m for i in range(m)]
            sa, sb = (p[0], p[1]) if along_x else (p[1], p[0])
            if abs(sb - bs[-1]) < abs(sb - bs[0]):
                bs = bs[::-1]
            flip = abs(sa - a1) < abs(sa - a0)
            pts = []
            for i, b in enumerate(bs):
                ends = (a1, a0) if (i % 2 == 1) != flip else (a0, a1)
                pts += [(e, b) for e in ends]
            s['sweep_wps'] = [[a, b] if along_x else [b, a] for a, b in pts]
            s['sweep_i'] = 0
            s['sweep_spacing'] = round(sp, 1)
        wps = s['sweep_wps']
        if math.hypot(wps[s['sweep_i']][0] - p[0], wps[s['sweep_i']][1] - p[1]) < 4.0:
            s['sweep_i'] += 1
            if s['sweep_i'] >= len(wps):                  # pattern finished: fly it again in reverse
                s['sweep_wps'] = wps[::-1]; s['sweep_i'] = 1
                s['complete'] = True
        s['goal'] = list(s['sweep_wps'][s['sweep_i']])

    def _search(self, v, s, st, t, obs):
        self._update_suspects(t)
        p = st['position']
        yaw = yaw_of(st['orientation_xyzw'])
        if self.search_pattern == 'sweep':
            self._sweep_goal(v, s, p)
        g = s['goal']
        if self.search_pattern == 'sweep':
            pass
        elif g is not None and t - s['goal_t'] > 1.0 and not self.cov.is_seen(s['look_for_en'], g) \
                and (math.hypot(g[0] - p[0], g[1] - p[1]) < 8 or t - s['goal_t'] > 25):
            self.cov.give_up(s['look_for_en'], g, t)          # occluded / unreachable from here: do not keep circling it
        if self.search_pattern != 'sweep' and (g is None or (t - s['goal_t'] > 1.0 and self.cov.is_seen(s['look_for_en'], g))):
            s['goal'], s['goal_t'] = self._pick_goal(v, s, p, yaw, t, obs), t
        if s['goal'] is None:
            return None
        # search speed from the sensing budget: each ground cell should get `looks` processed frames while in view
        h = s['agl'] if s.get('agl') else (self.ground_ref - s['z'])
        speed = max(2.5, min(self.cruise, self.cov.depth(h) * self.edge_rate[v] / self.cov.frames_per_cell))
        s['speed'] = round(speed, 1)
        if s.get('agl') and self.dsm:
            goal = [s['goal'][0], s['goal'][1], p[2]]
            a, _ = self._toward(st, goal, speed)
            return self._terrain(p, goal, a, s['agl'])
        goal = [s['goal'][0], s['goal'][1], s['z']]
        a, _ = self._toward(st, goal, speed)
        if p[2] > goal[2] + 2.0:                                  # below search height (after an approach): climb first
            vel = a['params']['velocity']
            vel[0] *= 0.25; vel[1] *= 0.25; vel[2] = min(vel[2], -2.0)
        return self._terrain(p, goal, a, None)

    def actions(self, obs, detections=None):
        self.notes_cloud = []
        for v in self.vehicles:
            self.positions[v] = list(obs.vehicles[v]['state']['position'])
        searching = {v: s for v, s in self.skills.items() if s['skill'] in ('search', 'approach')}
        everyone, self.vehicles = self.vehicles, [v for v in self.vehicles if v not in searching]
        try:                                                      # base class runs the non-search skills
            acts, events = super().actions(obs, detections)
        finally:
            self.vehicles = everyone
        for v, s in searching.items():
            st = obs.vehicles[v]['state']
            if s['skill'] == 'search' and obs.time_s < self.hold_until.get(v, -1):
                a = {'type': 'MoveByVelocity', 'params': {'velocity': [0.0, 0.0, 0.0], 'frame': 'world_ned', 'duration_s': 1.0}}
            elif s['skill'] == 'search':
                a = self._search(v, s, st, obs.time_s, obs)
            else:
                a = self._approach(v, s, st, obs.time_s, events, (detections or {}).get(v))
            was = v in self.recover
            a = self._unstick(v, {'skill': s['skill']}, st, obs.time_s, a, events)
            if not was and v in self.recover:
                if s['skill'] == 'search' and 'z' in s:
                    s['z'] -= 3.0                                 # blocked at this height: search 3 m higher
                elif s['skill'] == 'approach' and s.get('stand'):
                    s['bad'].append(s['stand']); s['stand'] = None; s['phase'] = 'transit'   # try another stand-off point
            if a is not None:
                acts[v] = a; self.hovering.discard(v)
            elif v not in self.hovering:
                acts[v] = {'type': 'Hover'}; self.hovering.add(v)
        self._slew({v: acts[v] for v in searching if v in acts}, obs.time_s)
        events += self.notes_cloud
        return acts, events

    # --- approach: pick a clear stand-off point with line of sight, go there above the obstacles, descend vertically
    def _stand_off(self, s, p):
        tx, ty = s['target'][:2]
        g = self.ground_z(tx, ty)
        zt = g - self.approach_agl
        best = None
        for r in (2.5, 3.5, 4.5):
            for k in range(16):
                a = 2 * math.pi * k / 16
                q = [tx + r * math.cos(a), ty + r * math.sin(a)]
                if any(math.dist(q, b[:2]) < 1.5 for b in s['bad']):
                    continue
                if self.dsm is not None:
                    ring = self.dsm.surface(q[0] + np.array([0, 2.5, -2.5, 0, 0]), q[1] + np.array([0, 0, 0, 2.5, -2.5]))
                    if np.any(np.nan_to_num(ring, nan=g) < zt + 2.0):        # something within 2 m of our hover height
                        continue
                    if not self.dsm.visible(np.array([q[0], q[1], zt]), np.array([[tx], [ty], [g - 1.0]]))[0]:
                        continue
                d = math.dist(q, p[:2])
                if best is None or d < best[0]:
                    best = (d, q)
            if best:
                break
        return (best[1] + [zt]) if best else [tx + 4.0, ty, zt]

    def refine(self, v, xy, rng, t):
        """Fresh edge fix of the target being approached: blend it in (closer fixes weigh more), re-plan the stand-off."""
        s = self.skills[v]
        if s.get('skill') != 'approach' or rng > 25 or math.dist(xy, s['target'][:2]) > 8:
            return
        fixes = s.setdefault('fixes', [])                        # (range, x, y); keep the 5 closest views
        fixes.append((rng, xy[0], xy[1]))
        fixes.sort()
        del fixes[5:]
        old = s['target'][:2]
        s['target'] = [float(np.median([f[1] for f in fixes])), float(np.median([f[2] for f in fixes]))]
        s['last_fix'] = t
        if s.get('orbit') is not None and math.dist(old, s['target']) > 1.5:
            s['orbit'] = None                                    # re-centre the inspection orbit
        if not s['reached'] and s['stand'] is not None and math.dist(old, s['target']) > 1.5:
            s['stand'] = None                                    # recompute around the corrected position
            if s['phase'] == 'descend' and not s['reached']:
                s['phase'] = 'transit'

    def confirmed(self, v, xy):
        s = self.skills[v]
        if s.get('skill') == 'approach':
            s['confirmed'] = True
            s['target'] = list(xy[:2]) if math.dist(xy[:2], s['target'][:2]) < 4 else s['target']

    def _orbit_points(self, s, r=4.5, n=24):
        """Clear points on a circle around the target at approach height (inspection orbit)."""
        tx, ty = s['target'][:2]
        g = self.ground_z(tx, ty)
        zt = g - self.approach_agl
        pts = []
        for k in range(n):
            a = 2 * math.pi * k / n
            q = [tx + r * math.cos(a), ty + r * math.sin(a)]
            if self.dsm is not None:
                ring = self.dsm.surface(q[0] + np.array([0, 2.0, -2.0, 0, 0]), q[1] + np.array([0, 0, 0, 2.0, -2.0]))
                if np.any(np.nan_to_num(ring, nan=g) < zt + 2.0):
                    continue
            pts.append((a, q + [zt]))
        return pts

    def _face(self, st, s, det, t):
        """Yaw command: centre the latest edge box of the target if fresh, else face the position estimate."""
        if det is not None and t - det['t'] < 2.5:
            f = (det['w'] / 2) / math.tan(math.radians(45))
            err = math.degrees(math.atan(((det['bbox'][0] + det['bbox'][2]) / 2 - det['w'] / 2) / f))
            return 0.0 if abs(err) < 4 else max(-30.0, min(30.0, 1.0 * err))
        return self._yaw_rate(st, s['target'][:2])

    def _approach(self, v, s, st, t, events, det=None):
        p = st['position']
        tx, ty = s['target'][:2]
        if not s['reached'] and t - s['since'] > 50:
            self.skills[v] = s['route']
            if s['route']['skill'] == 'search':
                s['route']['goal'] = None
            events.append((v, f'50 s 内没能抵近 [{tx:.1f}, {ty:.1f}]，放弃这个候选，继续搜索'))
            return None
        s.setdefault('z0', p[2])
        fresh = det is not None and t - det['t'] < 2.5 and det.get('xy') is not None and math.dist(det['xy'], s['target'][:2]) < 10
        if fresh and not s.get('confirmed'):
            # visual approach: the bearing to the box is accurate, the range is not -> close in along the line of sight,
            # keep the box centred, descend progressively, stop at inspection range
            gx, gy = det['xy']
            dx, dy = gx - p[0], gy - p[1]
            dh = math.hypot(dx, dy) or 1e-6
            zt = self.ground_z(gx, gy) - self.approach_agl
            if dh > 5.0:
                frac = max(0.0, min(1.0, (dh - 5.0) / 15.0))
                want_z = zt + frac * (s['z0'] - zt)
                sp = max(0.6, min(3.0, 0.5 * (dh - 4.5)))
                a = {'type': 'MoveByVelocity', 'params': {'velocity': [dx / dh * sp, dy / dh * sp, max(-1.5, min(1.5, 0.8 * (want_z - p[2])))],
                                                          'frame': 'world_ned', 'duration_s': 1.0, 'yaw_rate_deg_s': self._face(st, s, det, t)}}
                return self._terrain(p, [gx, gy, want_z], a, None)
            a = {'type': 'MoveByVelocity', 'params': {'velocity': [0.0, 0.0, max(-1.5, min(1.5, 0.8 * (zt - p[2])))],
                                                      'frame': 'world_ned', 'duration_s': 1.0, 'yaw_rate_deg_s': self._face(st, s, det, t)}}
            if not s['reached'] and abs(zt - p[2]) < 1.5:
                s['reached'] = True; s['stand'] = list(p)
                events.append((v, f'已抵近目标 [{gx:.1f}, {gy:.1f}] 并对准，持续确认中'))
            return a
        if s['stand'] is None:
            s['stand'] = self._stand_off(s, p)
        q = s['stand']
        hd = math.hypot(q[0] - p[0], q[1] - p[1])
        if s['phase'] == 'transit':
            cruise_z = min(p[2], q[2])
            goal = [q[0], q[1], cruise_z]
            a, _ = self._toward(st, goal, min(self.cruise, 4.0))
            a = self._terrain(p, goal, a, None)
            if hd < 1.5:
                s['phase'] = 'descend'
            return a
        if s['reached'] and not s.get('confirmed'):
            # inspection scan: the estimate can be off by several metres, so hold close to it and turn slowly; the target
            # comes into view at some heading, then the box-centring yaw takes over
            a, d = self._toward(st, q, 1.0, face=False)
            a['params']['yaw_rate_deg_s'] = self._face(st, s, det, t) if (det is not None and t - det['t'] < 2.5) else 20.0
            return a
        a, d = self._toward(st, q, 2.0, face=False)
        a['params']['yaw_rate_deg_s'] = self._face(st, s, det, t)
        if d <= 1.0 and not s['reached']:
            s['reached'] = True
            events.append((v, f'已抵近目标 [{tx:.1f}, {ty:.1f}] 并对准，持续确认中'))
        return a

    # --- photograph: over the target -> descend to photo_agl with centring -> hold -> climb -> resume
    def _photograph(self, v, s, st, t, det, events):
        p = st['position']
        tx, ty = s['target'][:2]
        zt = self.ground_z(tx, ty) - self.photo_agl
        if t - s['since'] > 40 and s['phase'] in ('over', 'descend'):
            s['phase'] = 'climb'
            events.append((v, f'40 s 内没能在 [{tx:.1f}, {ty:.1f}] 拍到，放弃并继续搜索'))
        if st.get('has_collided') and s['phase'] == 'descend':
            s['phase'] = 'climb'
            events.append((v, '下降拍照时发生碰撞，放弃这个目标，继续搜索'))
        if s['phase'] == 'over':
            goal = [tx, ty, p[2]]
            a, d = self._toward(st, goal, self.cruise, face=False)
            if math.hypot(tx - p[0], ty - p[1]) < 2.5:
                s['phase'] = 'descend'
            return self._terrain(p, goal, a, None)
        if s['phase'] == 'descend':
            vx = vy = 0.0
            fresh = det is not None and t - det['t'] < 2.5
            if fresh:                                             # image-centring servo (image up = body forward)
                u = (det['bbox'][0] + det['bbox'][2]) / 2 / det['w'] - 0.5
                vv = (det['bbox'][1] + det['bbox'][3]) / 2 / det['h'] - 0.5
                yaw = yaw_of(st['orientation_xyzw'])
                fwd, right = -vv * 3.0, u * 3.0
                vx = fwd * math.cos(yaw) - right * math.sin(yaw)
                vy = fwd * math.sin(yaw) + right * math.cos(yaw)
                s['box'] = det
            else:                                                 # hold over the estimated position
                vx, vy = 0.6 * (tx - p[0]), 0.6 * (ty - p[1])
            vz = max(-1.5, min(3.0, 0.5 * (zt - p[2])))
            if abs(zt - p[2]) < 0.8:
                s['phase'], s['since_hold'] = 'capture', t
            return {'type': 'MoveByVelocity', 'params': {'velocity': [vx, vy, vz], 'frame': 'world_ned', 'duration_s': 1.0}}
        if s['phase'] == 'capture':
            if t - s['since_hold'] >= self.photo_cfg['hold_s']:
                s['phase'] = 'climb'
                s['photographed'] = True
                events.append((v, f"已在目标 [{tx:.1f}, {ty:.1f}] 上方拍照"))
            return {'type': 'Hover'}
        if s['phase'] == 'climb':
            rt = s['route']
            want = (self.ground_z(p[0], p[1]) - rt['agl']) if rt.get('agl') and self.dsm else s['cruise_z']
            if p[2] <= want + 0.8:
                self.skills[v] = rt
                if rt['skill'] == 'search':
                    rt['goal'] = None
                return None
            return {'type': 'MoveByVelocity', 'params': {'velocity': [0.0, 0.0, -4.0], 'frame': 'world_ned', 'duration_s': 1.0}}
        return None


# ---------------------------------------------------------------- cloud
class Cloud4(Cloud):
    def __init__(self, backend, vehicles, variant, grid):
        super().__init__(backend, vehicles, variant, grid)
        self.system = SYSTEM4.format(map_desc=MAP_DESC4.format(grid=grid) if variant == 'json+map' else '')

    def _review(self, s):
        if s.get('hca') is not None:                              # HCA confirmation: whole nadir frame, yes / no
            from hca import LOCATE_PROMPT
            prompt = LOCATE_PROMPT.format(desc=s['desc'])
            im = Image.open(io.BytesIO(s['jpg'])).convert('RGB')     # centre 70 %, enlarged: every reading lies there
            W, H = im.size
            im = im.crop((int(W * .15), int(H * .15), int(W * .85), int(H * .85))).resize((int(W * 1.4), int(H * 1.4)), Image.LANCZOS)
            text, meta = self.backend.chat([{'role': 'user', 'content': [
                {'type': 'image', 'image': im}, {'type': 'text', 'text': prompt}]}], 16)
            return {'type': 'review', 'robot': s['robot'], 'desc': s['desc'], 'request_task_time_s': round(s['time_s'], 2),
                    'candidate': s['candidate'], 'keyframe_bytes': len(s['jpg']), 'prompt': prompt, 'raw': text, **meta,
                    'accept': '"match":true' in text.replace(' ', '')}
        if s.get('lenient'):
            from agent3 import REVIEW_LENIENT                     # nadir-camera wording (tiny target seen from above, with shadow)
            prompt = (REVIEW_LENIENT if s.get('down') else REVIEW_LENIENT4).format(robot=s['robot'], desc=s['desc'])
            text, meta = self.backend.chat([{'role': 'user', 'content': [
                {'type': 'image', 'image': Image.open(io.BytesIO(s['jpg'])).convert('RGB')}, {'type': 'text', 'text': prompt}]}], 24)
            return {'type': 'review', 'robot': s['robot'], 'desc': s['desc'], 'request_task_time_s': round(s['time_s'], 2),
                    'candidate': s['candidate'], 'keyframe_bytes': len(s['jpg']), 'prompt': prompt, 'lenient': True, 'raw': text, **meta,
                    'accept': '"match":true' in text.replace(' ', '')}
        return super()._review(s)

    def _loop(self):
        """As Cloud._loop, plus one deferred map reading (json+map) run right after the first plan, so the first
        decision is not delayed by it."""
        while True:
            with self.cv:
                while not self.stop and self.job is None and not self.reviews and getattr(self, 'map_job', None) is None:
                    self.cv.wait()
                if self.stop:
                    return
                urgent = self.job is not None and '收到新通知' in self.job['trigger']
                if self.reviews and not urgent:
                    s, kind = self.reviews.pop(0), 'review'
                elif self.job is not None:
                    s, self.job, kind = self.job, None, 'plan'
                else:
                    s, self.map_job, kind = self.map_job, None, 'map'
                self.inflight = True
            if kind == 'review':
                rec = self._review(s)
            elif kind == 'plan':
                rec = self._plan(s)
            else:
                rec = {'type': 'map_read', 'request_task_time_s': round(s['time_s'], 2), **self._read_map(s)}
            with self.cv:
                self.results.append(rec); self.inflight = False

    def _plan(self, s):
        k, self.n = self.n, self.n + 1
        map_read = None

        lines = [f"当前任务时间 t={s['time_s']:.1f}s。本次决策触发：{s['trigger']}。",
                 '初始任务：' + json.dumps(s['initial'], ensure_ascii=False)]
        if s['events']:
            lines.append('已收到的通知（按时间）：' + json.dumps(s['events'], ensure_ascii=False))
        if s.get('area'):
            (x0, x1), (y0, y1) = s['area']
            lines.append(f'任务区域：x∈[{x0}, {x1}]，y∈[{y0}, {y1}]（米）。')
        if s.get('terrain'):
            lines.append('本场景地形起伏，执行器按地表高度自动贴地飞行，search 不需要给 z。')
        if self.map_points:
            lines.append('地图解读（你此前在地图上标出的地点，已换算成场景坐标；执行器会自动把它们作为 search 的优先地点）：'
                         + json.dumps([{'label': q['label'], 'xy': q['xy']} for q in self.map_points], ensure_ascii=False))
        if s.get('tally'):
            lines.append('目标统计：' + json.dumps(s['tally'], ensure_ascii=False))
        lines.append('各机出发点：' + json.dumps({v: r1(p) for v, p in s['homes'].items()}, ensure_ascii=False))
        lines.append('边缘端感知报告：')
        lines += [json.dumps(r, ensure_ascii=False) for r in s['reports']]
        if s['history']:
            lines.append('你此前的决策（最近在后）：' + json.dumps(s['history'][-6:], ensure_ascii=False))
        rec = {'decision': k, 'trigger': s['trigger'], 'request_task_time_s': round(s['time_s'], 2), 'variant': self.variant,
               'uplink_bytes': s['uplink_bytes'], 'map_bytes': len(s['map_jpg']) if s.get('map_jpg') else 0, 'attempts': []}
        if map_read:
            rec['map_read'] = map_read
        error, skills = None, {}
        for _ in range(3):
            content = []
            if s.get('map_jpg'):
                content += [{'type': 'text', 'text': '俯视地图：'}, {'type': 'image', 'image': Image.open(io.BytesIO(s['map_jpg'])).convert('RGB')}]
            content.append({'type': 'text', 'text': '\n'.join(lines + ([f'你上一次的输出无法执行：{error}。请重新输出完整 JSON。'] if error else []))})
            text, meta = self.backend.chat([{'role': 'system', 'content': [{'type': 'text', 'text': self.system}]},
                                            {'role': 'user', 'content': content}], 500)
            att = {'prompt_text': lines, 'raw_output': text, **meta}
            rec['attempts'].append(att)
            try:
                parsed, _ = parse_json(text)
                calls = parsed.get('calls') if isinstance(parsed, dict) else None
                skills, clarify = validate4(calls, self.vehicles)
                if not skills and not clarify and '任务开始' in s['trigger']:
                    raise PlanError('任务刚开始、两机都在悬停，calls 不能为空。请按任务给两机下发命令，例如需要找东西时：'
                                    '{"skill":"search","robot":"Drone_1","look_for":<中文描述>,"look_for_en":<英文类别>,"on_found":<处理方式>}，'
                                    'Drone_2 同样；需要去指定坐标时用 goto')
                att.update(ok=True, calls=calls, reason=parsed.get('reason'), clarify=clarify)
                break
            except (json.JSONDecodeError, PlanError) as e:
                error = f'{type(e).__name__}: {e}'
                att.update(ok=False, error=error)
                skills = {}
        rec.update(skills=skills, ok=rec['attempts'][-1]['ok'], reason=rec['attempts'][-1].get('reason'))
        if s.get('map_jpg') and s.get('map_cam') is not None and any(k['skill'] == 'search' for k in skills.values()) \
                and self.map_points is None and not getattr(self, 'map_queued', False):
            self.map_job, self.map_queued = s, True                # a search started: read the map for priorities next
        return rec
