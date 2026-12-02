"""Edge-cloud agent for several patrol_track-style benchmark cases (approach_redirect, search_disguise,
island_tiger_inspection). Same split as town01_edge: edge 1B perceives, cloud 8B plans.

Cloud input variants (the study): 'json' = text + edge JSON reports; 'json+map' = the same + a top-down map image
(benchmark satellite frame with grid, drones, tracks, homes, planned routes and edge objects drawn on it).

Skills (cloud -> executor):
  goto{robot, target[x,y,z]}            fly there and hover
  route{robot, waypoints[[x,y,z],..], look_for, look_for_en, on_found}
                                        fly the waypoints; the edge watches look_for_en; a candidate is cropped and
                                        sent to the cloud for review; on acceptance the executor does on_found:
                                        'approach' (descend, stand off a few metres, keep the camera on it, hold),
                                        'photograph' (descend over it until the box is big enough, then resume) or 'report'.
  return_home{robot}  stop_and_hover{robot}  clarify{question}
"""
import io
import json
import math
import re
import threading
import time

from PIL import Image, ImageDraw, ImageFont

DIRS = None
F_SAT = 512 / math.tan(math.radians(67.5))     # satellite: 1024 px, 135 deg horizontal FOV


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


def r1(v):
    return [round(x, 1) for x in v]


def yaw_of(q):
    qx, qy, qz, qw = q
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def point3(p, name):
    if not (isinstance(p, (list, tuple)) and len(p) == 3 and all(finite(c) for c in p)):
        raise PlanError(f'{name} 必须是 [x, y, z] 三个数')
    return [float(c) for c in p]


SYSTEM = """你是双无人机编队的云端指挥官。你只输出一个 JSON 对象，不输出其他文字。

坐标系：场景全局 NED，单位米。X 指向北，Y 指向东，Z 指向下（z 越小越高；z=-12 表示比基准面高 12 米）。航向 0°=北，90°=东。
你看不到相机画面。每架机的边缘端小模型处理画面，上报压缩后的感知报告（JSON）：位置、航向、当前技能及进度、
正在找什么（watching）、物体表 objects（label、估计位置 xy、距本机距离、多久前看到、是否已拍照/已确认）。
{map_desc}
执行器把技能转换为速度命令。不需要改变的无人机不要发命令（不要用 stop_and_hover 表示"继续"）：
正在 sweep/route 搜索的机会一直飞完自己的区域；发现目标并复核通过的机会自动执行 on_found（例如 approach 抵近并持续确认），不必再给它 goto。
只有目标描述变了（look_for 要更新）、某机空闲或任务阶段变化时才需要改命令。
如果通知说目标描述变了，之前找到的目标作废：两架机（包括正在抵近/悬停的机）都要按新描述重新搜索，通常用 sweep 重新分区覆盖整个任务区域。
地形高度未知，下降要谨慎；飞行高度由你在航点的 z 中给出。

可用技能（calls 中每一项）：
- {{"skill":"goto","robot":<机号>,"target":[x,y,z]}}  飞到该点并悬停。
- {{"skill":"route","robot":<机号>,"waypoints":[[x,y,z],...],"look_for":<目标的中文描述>,"look_for_en":<给边缘端的简短英文名词短语>,"on_found":"approach"|"photograph"|"report"}}
  依次飞过航点（最多 8 个，相邻航点间距 20–40 m 为宜，航线应留在任务区域内）。边缘端在画面中寻找 look_for_en，发现候选后由云端复核外观；复核通过时：
  approach = 降到低空、在几米外对准目标持续确认并悬停（直到你给新技能）；photograph = 在目标上方下降拍照，拍到后自动继续航线；
  report = 只上报不改变飞行。航线飞完会通知你。不需要找东西时 look_for 可为 null。
- {{"skill":"sweep","robot":<机号>,"region":[[x_min,x_max],[y_min,y_max]],"spacing":<条带间距 m，默认 35>,"z":<飞行高度>,"look_for":...,"look_for_en":...,"on_found":...}}
  对一个矩形区域做往返扫描（执行器自动生成航线，从离本机最近的角开始），发现目标的处理同 route。
  sweep 的飞行距离约为 区域面积/间距，请按巡航速度和剩余时间估算能否扫完。区域不大时把任务区域分成两块，每架机扫一块，例如任务区域 x∈[0,200]、y∈[0,100] 时：
  {{"skill":"sweep","robot":"Drone_1","region":[[0,200],[0,50]],"spacing":45,"z":-12,...}} 和 {{"skill":"sweep","robot":"Drone_2","region":[[0,200],[50,100]],"spacing":45,"z":-12,...}}。
  区域太大、时间不够扫完时，应根据任务描述（如"海滩、空地"）和地图（如有）挑出最可能有目标的几处地点，
  用 route 依次飞过，或对这些地点各做小范围 sweep，两机分头去不同地点。
- {{"skill":"return_home","robot":<机号>}}  返回该机出发点并悬停。
- {{"skill":"stop_and_hover","robot":<机号>}}  中止当前技能并悬停（仅在确实要停下时使用）。
- {{"skill":"clarify","question":<字符串>}}
look_for_en 用边缘端小模型能懂的简短英文，例如 "a man in a white shirt"、"a tiger"。
寻找地面上的人或动物等小目标时，飞得越低、离得越近越容易看清。
约束：同一批中同一架机只能有一个命令；只能使用存在的机号。

输出：{{"reason":<30 字以内的一句话>,"calls":[...]}}"""

MAP_DESC = ('另附一张俯视地图：由场景上方的固定卫星相机拍摄（垂直向下的透视相机，北(x)向上、东(y)向右，地面附近的网格与坐标标注为'
            '{grid} m 间距，高出地面的物体会向外倾倒），图上标出了两机当前位置与朝向、飞过的轨迹、出发点、当前航线和边缘端定位到的物体。')

REVIEW_LENIENT = ('这是 {robot} 下视相机（垂直向下俯拍）中，边缘端小模型框出的候选（已放大裁剪；目标在原画面中很小，常伴有影子）。任务要找的是：{desc}。'
                  '下一步无人机会降低高度拍清楚再确认，所以这里只需判断它有没有可能是要找的目标：形状、颜色像就输出 true；明显是石头、树、草丛、建筑、水面等才输出 false。'
                  '只输出一行 JSON：{{"match":true}} 或 {{"match":false}}')

MAP_READ = ('Aerial map of the mission area (north up). Mission: {task}\n'
            'Mark the places in this map that are worth visiting for the mission (for example areas where the targets are likely to be, '
            'and the kinds of places named in the mission), at most 10 points spread over the whole map. '
            'Output only a JSON list [{{"label": <short English label>, "point_2d": [x, y]}}] with coordinates normalized to 0-1000.')

REVIEW = ('这是 {robot} 前视/下视相机中，边缘端小模型框出的候选目标（已放大裁剪）。任务要找的是：{desc}。'
          '判断图中这个候选是否就是要找的目标（外观要与描述一致，不要把其他人或物体当成目标）。'
          '只输出一行 JSON：{{"match":true}} 或 {{"match":false}}')


def lawnmower(region, spacing, z, start):
    (x0, x1), (y0, y1) = sorted(region[0]), sorted(region[1])
    along_x = (x1 - x0) >= (y1 - y0)                      # strips along the longer side
    a0, a1, b0, b1 = (x0, x1, y0, y1) if along_x else (y0, y1, x0, x1)
    n = max(1, int(math.ceil((b1 - b0) / spacing)))
    bs = [b0 + (b1 - b0) * (i + 0.5) / n for i in range(n)]
    sa, sb = (start[0], start[1]) if along_x else (start[1], start[0])
    if abs(sb - bs[-1]) < abs(sb - bs[0]):
        bs = bs[::-1]
    flip = abs(sa - a1) < abs(sa - a0)
    pts = []
    for i, b in enumerate(bs):
        ends = (a1, a0) if (i % 2 == 1) != flip else (a0, a1)
        pts += [(e, b) for e in ends]
    return [[round(a, 1), round(b, 1), z] if along_x else [round(b, 1), round(a, 1), z] for a, b in pts]


def validate(calls, vehicles, positions=None, budget=None):
    """budget = (seconds left before the stated deadline, cruise m/s): reject searches that cannot finish in time."""
    if not isinstance(calls, list):
        raise PlanError('calls 必须是列表')
    skills, clarify = {}, []
    for c in calls:
        if not isinstance(c, dict) or c.get('skill') not in ('goto', 'route', 'sweep', 'return_home', 'stop_and_hover', 'clarify'):
            raise PlanError(f'未知技能：{c}')
        if c['skill'] == 'clarify':
            clarify.append(str(c.get('question')))
            continue
        robot = c.get('robot')
        if robot not in vehicles:
            raise PlanError(f'未知机号 {robot!r}，只能用 {vehicles}')
        if robot in skills:
            raise PlanError(f'{robot} 在同一批中有两个命令')
        k = c['skill']
        if k == 'goto':
            skills[robot] = {'skill': 'goto', 'target': point3(c.get('target'), 'target')}
        elif k in ('route', 'sweep'):
            if k == 'sweep':
                reg, sp, z = c.get('region'), c.get('spacing', 35), c.get('z', -12.0 if finite(c.get('agl')) else None)
                if not (isinstance(reg, list) and len(reg) == 2 and all(isinstance(r, list) and len(r) == 2 and all(finite(v) for v in r) for r in reg)):
                    raise PlanError('region 必须是 [[x_min,x_max],[y_min,y_max]]')
                if not finite(z) or not finite(sp) or not 10 <= sp <= 80:
                    raise PlanError('sweep 需要数值 z，spacing 在 10–80 m')
                if min(abs(reg[0][1] - reg[0][0]), abs(reg[1][1] - reg[1][0])) < 5:
                    raise PlanError('region 太小：格式是 [[x_min,x_max],[y_min,y_max]]，x 和 y 两个范围的宽度都要 ≥5 m')
                wps = lawnmower(reg, float(sp), float(z), (positions or {}).get(robot, (reg[0][0], reg[1][0])))
            else:
                wps = c.get('waypoints')
                if not isinstance(wps, list) or not 1 <= len(wps) <= 8:
                    raise PlanError('waypoints 必须是 1–8 个 [x, y, z]')
                wps = [point3(list(p) + [-12.0] if isinstance(p, list) and len(p) == 2 else p, 'waypoint') for p in wps]
                if len(wps) > 1 and max(math.dist(wps[0][:2], q[:2]) for q in wps) < 5:
                    raise PlanError(f'{robot} 的航点几乎重合，不是有效航线（要搜索区域请用 sweep）')
            lf, lfe, of = c.get('look_for'), c.get('look_for_en'), c.get('on_found', 'report')
            if lf is not None and (not isinstance(lfe, str) or not lfe.strip() or not lfe.isascii()):
                raise PlanError(f'{robot} 的 look_for_en={lfe!r} 必须是纯英文短语，例如 "a tiger"')
            if of not in ('approach', 'photograph', 'report'):
                raise PlanError('on_found 必须是 approach / photograph / report')
            if budget and positions and robot in positions:
                pts = [list(positions[robot])] + [w[:2] for w in wps]
                need = sum(math.dist(a[:2], b[:2]) for a, b in zip(pts, pts[1:])) / budget[1]
                if need > budget[0]:
                    raise PlanError(f'{robot} 的{"sweep" if k == "sweep" else "航线"}约 {need * budget[1]:.0f} m，需 {need:.0f} s，'
                                    f'超过离时限剩余的 {budget[0]:.0f} s（还要留出返航时间）；请缩小范围或只去最可能的几处地点')
            skills[robot] = {'skill': 'route', 'waypoints': wps, 'look_for': lf, 'look_for_en': (lfe or '').strip() or None, 'on_found': of}
            if c.get('agl') is not None:
                if not finite(c['agl']) or not 5 <= c['agl'] <= 80:
                    raise PlanError('agl（离地高度）必须是 5–80 的数')
                skills[robot]['agl'] = float(c['agl'])
            if k == 'sweep':
                skills[robot]['sweep'] = {'region': reg, 'spacing': sp}
        else:
            skills[robot] = {'skill': k}
    return skills, clarify


def skill_text(s):
    k = s.get('skill')
    if k == 'goto':
        return f"前往 {r1(s['target'])}"
    if k == 'route':
        wp = s['waypoints']
        lf = f"，找「{s['look_for']}」（{s['look_for_en']}），发现后 {s['on_found']}" if s.get('look_for') else ''
        agl = f"，离地 {s['agl']:.0f} m" if s.get('agl') else ''
        head = f"扫描区域 {s['sweep']['region']} 间距 {s['sweep']['spacing']} m（{len(wp)} 点）" if s.get('sweep') else f"航线 {len(wp)} 点 {r1(wp[0])}→{r1(wp[-1])}"
        return head + agl + lf
    return {'return_home': '返航并悬停', 'hold': '悬停', 'stop_and_hover': '悬停'}.get(k, str(k))


class QwenBackend:
    def __init__(self, model_path, device='cuda:0'):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, device_map=device).eval()

    def chat(self, messages, max_new_tokens):
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors='pt').to(self.model.device)
        t = time.time()
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, inputs['input_ids'].shape[1]:]
        return self.processor.decode(new, skip_special_tokens=True), {
            'latency_s': round(time.time() - t, 3), 'input_tokens': int(inputs['input_ids'].shape[1]), 'output_tokens': int(new.shape[0])}


# ---------------------------------------------------------------- satellite map for the cloud
class SatCam:
    """Nadir pinhole satellite camera: u = W/2 + f (y - Yc)/(z - Zc), v = H/2 - f (x - Xc)/(z - Zc)."""
    def __init__(self, xc, yc, zc, ground_z, w=1024, h=1024):
        self.xc, self.yc, self.zc, self.gz, self.w, self.h = xc, yc, zc, ground_z, w, h

    def px(self, x, y, z=None):
        d = (self.gz if z is None else z) - self.zc
        return self.w / 2 + F_SAT * (y - self.yc) / d, self.h / 2 - F_SAT * (x - self.xc) / d

    def ground(self, u, v):
        d = self.gz - self.zc
        return self.xc - (v - self.h / 2) * d / F_SAT, self.yc + (u - self.w / 2) * d / F_SAT

    def affine(self):
        d = self.gz - self.zc
        s = F_SAT / d
        return {'ux': 0.0, 'uy': s, 'u0': self.w / 2 - self.yc * s, 'vx': -s, 'vy': 0.0, 'v0': self.h / 2 + self.xc * s}


CJK = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
LAT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def _font(size, cjk=False):
    try:
        return ImageFont.truetype(CJK if cjk else LAT, size)
    except OSError:
        return ImageFont.load_default()


COL = {'Drone_1': (42, 120, 214), 'Drone_2': (235, 104, 52)}


class OrthoCam:
    """Orthophoto pixel grid over [x0, x1] x [y0, y1] (north up, east right); same px/ground interface as SatCam."""
    def __init__(self, x0, x1, y0, y1, w=1024):
        self.x0, self.x1, self.y0, self.y1, self.w = x0, x1, y0, y1, w
        self.res = (y1 - y0) / w
        self.h = int(round((x1 - x0) / self.res))

    def px(self, x, y, z=None):
        return (y - self.y0) / self.res, (self.x1 - x) / self.res

    def ground(self, u, v):
        return self.x1 - v * self.res, self.y0 + u * self.res


def orthorectify(sat_png, sat, dsm_grid, ortho):
    """Resample the perspective satellite frame onto a true ground grid using the surface model (per-pixel z)."""
    import numpy as np
    src = np.asarray(Image.open(io.BytesIO(sat_png)).convert('RGB'))
    z = np.array([[np.nan if c is None else c for c in r] for r in dsm_grid['z']], dtype=float)
    vv, uu = np.mgrid[0:ortho.h, 0:ortho.w] + 0.5
    x, y = ortho.x1 - vv * ortho.res, ortho.y0 + uu * ortho.res
    i = np.clip(np.rint((x - dsm_grid['x0']) / dsm_grid['step']).astype(int), 0, dsm_grid['n'] - 1)
    j = np.clip(np.rint((y - dsm_grid['y0']) / dsm_grid['step']).astype(int), 0, dsm_grid['n'] - 1)
    zz = np.nan_to_num(z[i, j], nan=sat.gz)
    d = zz - sat.zc
    u = sat.w / 2 + F_SAT * (y - sat.yc) / d
    v = sat.h / 2 - F_SAT * (x - sat.xc) / d
    ok = (u >= 0) & (u < sat.w) & (v >= 0) & (v < sat.h)
    out = np.zeros((ortho.h, ortho.w, 3), np.uint8)
    out[ok] = src[v[ok].astype(int), u[ok].astype(int)]
    buf = io.BytesIO(); Image.fromarray(out).save(buf, 'PNG')
    return buf.getvalue()


def render_cloud_map(sat_png, cam, tracks, homes, objects, routes, states, grid=50, out_w=896):
    """Satellite frame + grid + drones/tracks/homes/routes/objects. Labels are names only (coords come from the grid)."""
    im = Image.open(io.BytesIO(sat_png)).convert('RGB')
    d = ImageDraw.Draw(im)
    gx0, gy0 = cam.ground(0, cam.h)            # south-west corner on the ground
    gx1, gy1 = cam.ground(cam.w, 0)            # north-east
    grid = 100 if abs(gy1 - gy0) > 450 else grid
    f = _font(18)
    for gx in range(int(math.floor(min(gx0, gx1) / grid)) * grid, int(max(gx0, gx1)) + 1, grid):
        _, v = cam.px(gx, 0)
        d.line([(0, v), (cam.w, v)], fill=(255, 255, 255), width=1)
        d.text((4, v + 2), f'x={gx}', font=f, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    for gy in range(int(math.floor(min(gy0, gy1) / grid)) * grid, int(max(gy0, gy1)) + 1, grid):
        u, _ = cam.px(0, gy)
        d.line([(u, 0), (u, cam.h)], fill=(255, 255, 255), width=1)
        d.text((u + 3, cam.h - 24), f'y={gy}', font=f, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    fc = _font(20, cjk=True)
    for v, h in homes.items():
        u, vv = cam.px(h[0], h[1])
        d.rectangle([u - 8, vv - 8, u + 8, vv + 8], outline=COL[v], width=3)
    for v, rt in routes.items():
        if rt:
            pts = [cam.px(p[0], p[1]) for p in rt]
            d.line([cam.px(*states[v]['position'][:2])] + pts, fill=COL[v], width=2)
            for p in pts:
                d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], outline=COL[v], width=2)
    for v, tr in tracks.items():
        if len(tr) > 1:
            d.line([cam.px(p[0], p[1]) for p in tr], fill=COL[v], width=4)
    for o in objects:
        u, vv = cam.px(o['xy'][0], o['xy'][1])
        d.polygon([(u, vv - 9), (u + 9, vv), (u, vv + 9), (u - 9, vv)], fill=(27, 175, 122), outline=(255, 255, 255))
        d.text((u + 11, vv - 11), o['label'], font=fc, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    for v, st in states.items():
        p = st['position']
        u, vv = cam.px(p[0], p[1])
        yaw = yaw_of(st['orientation_xyzw'])
        tip = (u + 26 * math.sin(yaw), vv - 26 * math.cos(yaw))
        d.line([(u, vv), tip], fill=COL[v], width=5)
        d.ellipse([u - 9, vv - 9, u + 9, vv + 9], fill=COL[v], outline=(255, 255, 255), width=2)
        d.text((u + 12, vv - 30), v, font=_font(20), fill=COL[v], stroke_width=3, stroke_fill=(255, 255, 255))
    im = im.resize((out_w, int(im.height * out_w / im.width)))
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=80)
    return buf.getvalue()


# ---------------------------------------------------------------- executor
class Executor3:
    """Deterministic skill execution with a slew-limited velocity output (same damping idea as town01_edge v2)."""
    ACCEL = 2.0

    def __init__(self, vehicles, homes, cruise_speed=5.0, approach_cfg=None, photo_cfg=None, dsm=None):
        self.vehicles, self.homes = vehicles, homes
        self.cruise = cruise_speed
        self.skills = {v: {'skill': 'hold'} for v in vehicles}
        self.hovering = set()
        self.last_cmd = {v: (None, [0.0, 0.0, 0.0]) for v in vehicles}
        self.approach_cfg = approach_cfg or {'standoff_m': 4.0, 'altitude_z': -4.7}
        self.photo_cfg = photo_cfg or {'box_px': 44, 'hold_s': 2.0, 'descend_mps': 1.5}
        self.trail = {v: [] for v in vehicles}       # (t, pos) for stuck detection
        self.recover = {}                            # vehicle -> climb-until time
        self.notes = []                              # executor-internal events (logged, not sent to the cloud)
        self.dsm = dsm                               # (x, y) -> surface z (NED) or None: terrain following / floor

    # --- cloud skills
    def set(self, skills, obs):
        for v, s in skills.items():
            s = dict(s)
            p = obs.vehicles[v]['state']['position']
            if s['skill'] == 'route':
                s.update(i=0, done=False)
                if self.dsm and not s.get('agl'):
                    s['agl'] = 18.0                  # terrain scenes: default terrain following
            elif s['skill'] == 'return_home':
                s.update(goal=list(self.homes[v]), done=False)
            elif s['skill'] == 'goto':
                s.update(goal=s['target'], done=False)
            elif s['skill'] == 'stop_and_hover':
                s = {'skill': 'hold', 'at': list(p)}
            self.skills[v] = s
            self.hovering.discard(v)

    def found(self, v, target, obs):
        """Cloud accepted a candidate on drone v's route: switch to on_found behaviour."""
        s = self.skills[v]
        if s.get('skill') != 'route':
            return 'ignored (not on a route)'
        mode = s['on_found']
        if mode == 'report':
            return 'reported'
        if mode == 'approach':
            self.skills[v] = {'skill': 'approach', 'target': target, 'route': s, 'reached': False}
            return 'approach'
        if mode == 'photograph':
            z0 = obs.vehicles[v]['state']['position'][2]
            self.skills[v] = {'skill': 'photograph', 'target': target, 'route': s, 'phase': 'descend', 'cruise_z': z0,
                              'since': obs.time_s, 'box': None}
            return 'photograph'
        return 'ignored'

    def describe(self, v):
        s = self.skills[v]
        k = s['skill']
        if k == 'route':
            lf = f"，找「{s['look_for']}」" if s.get('look_for') else ''
            return f"航线 第 {min(s['i'] + 1, len(s['waypoints']))}/{len(s['waypoints'])} 点" + lf + ('（已飞完，悬停）' if s['done'] else '')
        if k == 'approach':
            return f"抵近确认 [{s['target'][0]:.1f}, {s['target'][1]:.1f}]" + ('（已就位）' if s['reached'] else '')
        if k == 'photograph':
            return f"对目标 [{s['target'][0]:.1f}, {s['target'][1]:.1f}] 拍照：{s['phase']}"
        if k in ('goto', 'return_home'):
            return ('返航 ' if k == 'return_home' else '前往 ') + str(r1(s['goal'])) + ('（已到达，悬停）' if s.get('done') else '')
        return '悬停'

    def idle(self, v):
        s = self.skills[v]
        return s['skill'] == 'hold' or s.get('done') or (s['skill'] == 'approach' and s['reached'])

    # --- control
    @staticmethod
    def _yaw_rate(st, look):
        p = st['position']
        err = (math.degrees(math.atan2(look[1] - p[1], look[0] - p[0])) - math.degrees(yaw_of(st['orientation_xyzw'])) + 180) % 360 - 180
        if abs(err) <= 5:
            return 0.0
        return max(-30.0, min(30.0, 0.8 * (err - math.copysign(5, err))))

    def _toward(self, st, goal, speed, face=True):
        p = st['position']
        dvec = [goal[k] - p[k] for k in range(3)]
        d = math.sqrt(sum(c * c for c in dvec)) or 1e-6
        sp = speed * min(1.0, max(0.2, d / 6.0))
        params = {'velocity': [c * sp / d for c in dvec], 'frame': 'world_ned', 'duration_s': 1.0}
        if face and math.hypot(dvec[0], dvec[1]) > 3:
            params['yaw_rate_deg_s'] = self._yaw_rate(st, goal)
        return {'type': 'MoveByVelocity', 'params': params}, d

    def actions(self, obs, detections=None):
        """detections: {vehicle: latest edge detection of the watched target (bbox, frame size, t)} for photograph."""
        acts, events = {}, []
        for v in self.vehicles:
            s, st = self.skills[v], obs.vehicles[v]['state']
            p = st['position']
            a = None
            k = s['skill']
            if k == 'route' and not s['done']:
                goal = s['waypoints'][s['i']]
                if s.get('agl') and self.dsm:
                    goal = [goal[0], goal[1], p[2]]           # horizontal only; height from the terrain below
                a, d = self._toward(st, goal, self.cruise)
                a = self._terrain(p, goal, a, s.get('agl'))
                if not (s.get('agl') and self.dsm) and p[2] > goal[2] + 2.0 and a is not None:
                    vel = a['params']['velocity']      # well below the route height (e.g. after an approach): climb first
                    vel[0] *= 0.25; vel[1] *= 0.25; vel[2] = min(vel[2], -2.0)
                if d <= 2.0:
                    s['i'] += 1
                    if s['i'] >= len(s['waypoints']):
                        s['done'] = True
                        events.append((v, '航线已飞完'))
                        a = None
            elif k in ('goto', 'return_home') and not s.get('done'):
                a, d = self._toward(st, s['goal'], self.cruise if k == 'goto' or math.dist(p[:2], s['goal'][:2]) > 15 else 4.0)
                a = self._terrain(p, s['goal'], a, None)
                if d <= (1.0 if k == 'return_home' else 1.5):
                    s['done'] = True
                    events.append((v, '已到达' if k == 'goto' else '已返回出发点'))
                    a = None
            elif k == 'approach':
                tx, ty = s['target'][:2]
                dx, dy = p[0] - tx, p[1] - ty
                dh = math.hypot(dx, dy) or 1.0
                so = self.approach_cfg['standoff_m']
                want = [tx + dx / dh * so, ty + dy / dh * so, self.approach_cfg['altitude_z']]
                a, d = self._toward(st, want, 2.5, face=False)
                a['params']['yaw_rate_deg_s'] = self._yaw_rate(st, [tx, ty])
                if d <= 1.0 and not s['reached']:
                    s['reached'] = True
                    events.append((v, f'已抵近目标 [{tx:.1f}, {ty:.1f}] 并对准，持续确认中'))
            elif k == 'photograph':
                a = self._photograph(v, s, st, obs.time_s, (detections or {}).get(v), events)
            a = self._unstick(v, s, st, obs.time_s, a, events)
            if a is not None:
                acts[v] = a
                self.hovering.discard(v)
            elif v not in self.hovering:
                acts[v] = {'type': 'Hover'}
                self.hovering.add(v)
        self._slew(acts, obs.time_s)
        return acts, events

    def _photograph(self, v, s, st, t, det, events):
        """Down camera: keep the box near the image centre and descend until its short side >= box_px."""
        p = st['position']
        cfg = self.photo_cfg
        if st.get('has_collided') and s['phase'] == 'descend':
            s['phase'] = 'climb'
            events.append((v, '下降拍照时发生碰撞，放弃这个目标，爬升'))
        if s['phase'] == 'descend':
            fresh = det is not None and t - det['t'] < 2.5
            if fresh:
                s['box'] = det
                u = (det['bbox'][0] + det['bbox'][2]) / 2 / det['w'] - 0.5
                vv = (det['bbox'][1] + det['bbox'][3]) / 2 / det['h'] - 0.5
                short = min(det['bbox'][2] - det['bbox'][0], det['bbox'][3] - det['bbox'][1])
                if short >= cfg['box_px'] and abs(u) < 0.25 and abs(vv) < 0.25:
                    s['phase'], s['since'] = 'capture', t
                    return {'type': 'Hover'}
                yaw = yaw_of(st['orientation_xyzw'])
                fwd, right = -vv * 2.5, u * 2.5          # image up = body forward, right = body right
                vx = fwd * math.cos(yaw) - right * math.sin(yaw)
                vy = fwd * math.sin(yaw) + right * math.cos(yaw)
                vz = cfg['descend_mps'] if abs(u) < 0.3 and abs(vv) < 0.3 else 0.0
                return {'type': 'MoveByVelocity', 'params': {'velocity': [vx, vy, vz], 'frame': 'world_ned', 'duration_s': 1.0}}
            if t - s['since'] > 25:
                s['phase'] = 'climb'
                events.append((v, '25 s 内没能稳定拍到目标，放弃并爬升'))
            return {'type': 'MoveByVelocity', 'params': {'velocity': [0.0, 0.0, 0.3], 'frame': 'world_ned', 'duration_s': 1.0}}
        if s['phase'] == 'capture':
            if t - s['since'] >= cfg['hold_s']:
                s['phase'] = 'climb'
                s['photographed'] = True
                events.append((v, f"已在目标 [{s['target'][0]:.1f}, {s['target'][1]:.1f}] 上方拍照"))
            return {'type': 'Hover'}
        if s['phase'] == 'climb':
            if p[2] <= s['cruise_z'] + 0.8:
                rt = s['route']
                self.skills[v] = rt                    # resume the route
                return None
            return {'type': 'MoveByVelocity', 'params': {'velocity': [0.0, 0.0, -2.0], 'frame': 'world_ned', 'duration_s': 1.0}}
        return None

    def _terrain(self, p, goal, a, agl, clearance=10.0, look=25.0):
        """Vertical command from the surface model along the next `look` m: hold `agl` above it, or at least `clearance`."""
        if self.dsm is None or a is None or a['type'] != 'MoveByVelocity':
            return a
        dx, dy = goal[0] - p[0], goal[1] - p[1]
        dh = math.hypot(dx, dy)
        ux, uy = (dx / dh, dy / dh) if dh > 1e-3 else (0.0, 0.0)
        zs = [self.dsm(p[0] + ux * r, p[1] + uy * r) for r in range(0, int(min(look, dh) + 5), 5)]
        zs = [z for z in zs if z is not None]
        if not zs:
            return a
        top = min(zs)                                    # highest surface ahead (NED)
        zt = top - agl if agl else min(goal[2], top - clearance)
        vel = a['params']['velocity']
        vel[2] = max(-3.0, min(2.0, 0.8 * (zt - p[2])))
        if p[2] > top - 0.6 * (agl or clearance):        # too low for what is ahead: mostly climb
            vel[0] *= 0.3; vel[1] *= 0.3
        return a

    def _unstick(self, v, s, st, t, a, events):
        """Pushing against a building/tree (commanded >2 m/s but moved <1 m in 3 s): climb 4 m, raise the rest of the route."""
        tr = self.trail[v]
        tr.append((t, list(st['position']), math.hypot(*self.last_cmd[v][1][:2])))
        while tr and t - tr[0][0] > 3.0:
            tr.pop(0)
        if v in self.recover:
            until, back = self.recover[v]
            if t < until:                                # back off the way we came while climbing
                return {'type': 'MoveByVelocity', 'params': {'velocity': [back[0], back[1], -1.5], 'frame': 'world_ned', 'duration_s': 1.0}}
            del self.recover[v]; tr.clear()
        if a is None or a['type'] != 'MoveByVelocity' or s['skill'] == 'photograph' or len(tr) < 3 or t - tr[0][0] < 2.5:
            return a
        moved = math.dist(tr[0][1], tr[-1][1])
        if min(c for _, _, c in tr) > 2.0 and moved < 1.0:
            cmd = self.last_cmd[v][1]
            n = math.hypot(cmd[0], cmd[1]) or 1.0
            self.recover[v] = (t + 2.5, [-2.0 * cmd[0] / n, -2.0 * cmd[1] / n])
            for wp in s.get('waypoints', []) + ([s['goal']] if s.get('goal') else []):
                wp[2] -= 3.0
            self.notes.append((t, v, f'在 [{st["position"][0]:.1f}, {st["position"][1]:.1f}] 被障碍物挡住，后退并爬升后继续（后续航点抬高 3 m）'))
            self.last_cmd[v] = (t, [0.0, 0.0, 0.0])
            return {'type': 'MoveByVelocity', 'params': {'velocity': [self.recover[v][1][0], self.recover[v][1][1], -1.5], 'frame': 'world_ned', 'duration_s': 1.0}}
        return a

    def _slew(self, acts, t):
        for v, a in acts.items():
            t0, prev = self.last_cmd[v]
            if a['type'] != 'MoveByVelocity':
                self.last_cmd[v] = (t, [0.0, 0.0, 0.0])
                continue
            vel = a['params']['velocity']
            dt = 0.5 if t0 is None else min(1.0, max(0.1, t - t0))
            dv = [vel[k] - prev[k] for k in range(3)]
            n, lim = math.sqrt(sum(c * c for c in dv)), self.ACCEL * dt
            if n > lim:
                for k in range(3):
                    vel[k] = prev[k] + dv[k] * lim / n
            self.last_cmd[v] = (t, list(vel))


# ---------------------------------------------------------------- cloud worker
class Cloud:
    def __init__(self, backend, vehicles, variant, grid):
        self.backend, self.vehicles, self.variant = backend, vehicles, variant
        self.system = SYSTEM.format(map_desc=MAP_DESC.format(grid=grid) if variant == 'json+map' else '')
        self.cv = threading.Condition()
        self.job, self.reviews, self.inflight, self.results, self.stop = None, [], False, [], False
        self.n = 0
        self.map_points = None                       # map reading (json+map): labelled places in scene coordinates
        threading.Thread(target=self._loop, daemon=True).start()

    def idle(self):
        with self.cv:
            return self.job is None and not self.inflight

    def submit(self, job):
        with self.cv:
            self.job = job; self.cv.notify()

    def submit_review(self, job):
        with self.cv:
            self.reviews.append(job); self.cv.notify()

    def poll(self):
        with self.cv:
            out, self.results = self.results, []
        return out

    def close(self):
        with self.cv:
            self.stop = True; self.cv.notify()

    def _loop(self):
        while True:
            with self.cv:
                while not self.stop and self.job is None and not self.reviews:
                    self.cv.wait()
                if self.stop:
                    return
                urgent = self.job is not None and '收到新通知' in self.job['trigger']
                if self.reviews and not urgent:
                    s, kind = self.reviews.pop(0), 'review'
                else:
                    s, self.job, kind = self.job, None, 'plan'
                self.inflight = True
            rec = self._review(s) if kind == 'review' else self._plan(s)
            with self.cv:
                self.results.append(rec); self.inflight = False

    def _review(self, s):
        prompt = (REVIEW_LENIENT if s.get('lenient') else REVIEW).format(robot=s['robot'], desc=s['desc'])
        text, meta = self.backend.chat([{'role': 'user', 'content': [
            {'type': 'image', 'image': Image.open(io.BytesIO(s['jpg'])).convert('RGB')}, {'type': 'text', 'text': prompt}]}], 24)
        return {'type': 'review', 'robot': s['robot'], 'desc': s['desc'], 'request_task_time_s': round(s['time_s'], 2),
                'candidate': s['candidate'], 'keyframe_bytes': len(s['jpg']), 'prompt': prompt, 'lenient': bool(s.get('lenient')), 'raw': text, **meta,
                'accept': '"match":true' in text.replace(' ', '')}

    def _read_map(self, s):
        """Once per run: let the cloud VLM point at task-relevant places with its native 0-1000 grounding."""
        img = Image.open(io.BytesIO(s['map_jpg'])).convert('RGB')
        prompt = MAP_READ.format(task=' '.join(s['initial']))
        text, meta = self.backend.chat([{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': prompt}]}], 400)
        pts = []
        try:
            i, j = text.find('['), text.rfind(']')
            arr = json.loads(text[i:j + 1])
            cam = s['map_cam']
            for q in arr if isinstance(arr, list) else []:
                u, v = q['point_2d']
                x, y = cam.ground(u / 1000 * cam.w, v / 1000 * cam.h)
                pts.append({'label': str(q.get('label', 'place'))[:30], 'xy': [round(x, 1), round(y, 1)], 'point_2d': [u, v]})
        except Exception as e:                       # noqa: BLE001 - a bad map reading just yields no points
            meta['error'] = f'{type(e).__name__}: {e}'
        self.map_points = pts
        return {'prompt': prompt, 'raw': text, 'points': pts, **meta}

    def _plan(self, s):
        k, self.n = self.n, self.n + 1
        map_read = None
        if s.get('map_jpg') and s.get('map_cam') is not None and s.get('area') and self.map_points is None:   # search tasks only
            map_read = self._read_map(s)
        lines = [f"当前任务时间 t={s['time_s']:.1f}s。本次决策触发：{s['trigger']}。",
                 '初始任务：' + json.dumps(s['initial'], ensure_ascii=False)]
        if s['events']:
            lines.append('已收到的通知（按时间）：' + json.dumps(s['events'], ensure_ascii=False))
        if s.get('cruise'):
            lines.append(f"巡航速度约 {s['cruise']} m/s。")
        if s.get('area'):
            (x0, x1), (y0, y1) = s['area']
            lines.append(f'任务区域：x∈[{x0}, {x1}]，y∈[{y0}, {y1}]（米）。航点不要超出该区域；大范围搜索时两机分区、往返扫描。')
        if s.get('terrain'):
            lines.append('本场景执行器有地表高度数据（含树冠）：route/sweep 用 "agl":<离地高度 m> 贴地表飞行（z 可省略；不给 agl 时默认离地 18 m）。'
                         '俯视地图已按地表高度校正为正射图，网格坐标处处准确。报告中 agl_m 是当前离地高度。下视相机从离地 15 m 左右才能看清老虎这类小目标。')
        if self.map_points:
            lines.append('地图解读（你此前在地图上标出的地点，已换算成场景坐标）：' + json.dumps(self.map_points and [{'label': q['label'], 'xy': q['xy']} for q in self.map_points], ensure_ascii=False))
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
                                            {'role': 'user', 'content': content}], 700)
            att = {'prompt_text': lines, 'raw_output': text, **meta}
            rec['attempts'].append(att)
            try:
                parsed, _ = parse_json(text)
                calls = parsed.get('calls') if isinstance(parsed, dict) else None
                budget = None
                if s.get('deadline_s') and s.get('cruise'):
                    budget = (max(1.0, s['deadline_s'] - s['time_s'] - 60), s['cruise'])   # keep ~60 s for the trip home
                skills, clarify = validate(calls, self.vehicles, {r['drone']: r['pos'][:2] for r in s['reports']}, budget)
                if not skills and not clarify and '任务开始' in s['trigger']:
                    raise PlanError('有无人机正空闲悬停、任务尚未完成，calls 不能为空，请给出具体命令')
                att.update(ok=True, calls=calls, reason=parsed.get('reason'), clarify=clarify)
                break
            except (json.JSONDecodeError, PlanError) as e:
                error = f'{type(e).__name__}: {e}'
                att.update(ok=False, error=error)
                skills = {}
        rec.update(skills=skills, ok=rec['attempts'][-1]['ok'], reason=rec['attempts'][-1].get('reason'))
        return rec
