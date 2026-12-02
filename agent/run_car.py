"""Agent runner for the car tasks (town01_road_delivery, town01_car_cross_bridge).

Same split as the drone agent: the cloud Qwen3-VL-8B reads the task text and a road-map layer and decides
*what* to do (which streets each candidate route uses, which routes the drone should scout, which route the
car takes / where it drives); deterministic code turns that into paths, flies the scouting drone, asks the 8B
whether each down-camera frame shows a road barrier, and drives the car with a pure-pursuit Drive controller.

Map layer: Town01 road centre-lines (from the road graph shipped with the benchmark). road_delivery's text uses
street names and an unnamed hand-over point, so the layer for that task also names the streets and marks the
hand-over point (STREETS_DELIVERY / DROPOFF_DELIVERY below) -- this is the only extra knowledge given.
"""
import argparse
import re
import io
import json
import math
import sys
import threading
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent3 import QwenBackend, parse_json  # noqa: E402
import car_skills as cs  # noqa: E402
from benchmark import BenchmarkEnv  # noqa: E402
from benchmark.env import load_case  # noqa: E402

STREETS_DELIVERY = {                      # name: centre-line endpoints [x, y] (world NED, x north, y east)
    '沿河路': ([68.0, 0.0], [341.0, 0.0]),
    '南侧横街': ([88.5, 0.0], [88.5, 131.45]),
    '北侧横街': ([156.0, 0.0], [156.0, 57.4]),
    '中街': ([88.5, 57.4], [336.95, 57.4]),
    '镇北横街': ([336.95, 0.0], [336.95, 131.45]),
    '运河西岸路': ([88.5, 131.45], [336.95, 131.45]),
}
DROPOFF_DELIVERY = [248.0, 129.45]


def street_layer(streets):
    rows = []
    for n, (a, b) in streets.items():
        ns = abs(b[0] - a[0]) > abs(b[1] - a[1])
        rows.append(f"- {n}：{'南北' if ns else '东西'}走向，" + (f"y≈{a[1]:g}，x 从 {a[0]:g} 到 {b[0]:g}" if ns else f"x≈{a[0]:g}，y 从 {a[1]:g} 到 {b[1]:g}"))
    return '\n'.join(rows)


SYSTEM_DELIVERY = """你是车辆与无人机协同的云端指挥官，只输出一个 JSON 对象，不输出其他文字。
坐标系：世界 NED，单位米，x 指向北，y 指向东。
路网图层（道路中心线）：
{layer}
- 交接点：{dropoff}，在运河西岸路上。
车辆 Car_1 当前位置 {car}；无人机 Drone_1 当前位置 {drone}。
你的工作：
1. 把任务里每条候选路线翻译成按行驶顺序经过的街道名列表（第一条必须是车当前所在的街道，最后一条必须是交接点所在街道），只能用图层里的街名。
2. 安排无人机侦察：scan 给出要侦察的路线字母顺序。执行器会让无人机沿该路线"不与其他路线共用"的路段低空飞过，用下视相机检查有没有施工栏，并把结果告诉你。
3. 决定车走哪条路线：car 填路线字母（执行器会沿该路线自动驾驶到交接点并停车），或 "wait" 原地等待。
执行器只负责飞行、驾驶和看图，不替你推理哪条路线可通。
规则：只根据"侦察与驾驶结果"里写明的事实推理，没写的路段视为未侦察；已经侦察过的路线不要重复侦察；
注意时间：剩余时间减去所选路线的行驶时间，才是还能用于侦察的时间；不必等全部封路查清再出发，可以先让车沿最可能通行的路线出发、同时继续侦察；车一旦出发，除非确认它所走的路线不通，否则 car 保持该路线字母不变。
输出紧凑的单行 JSON（不要换行和缩进）：{{"reason":<30 字以内>,"routes":{{"A":[街道,...],...}},"scan":[路线字母,...],"car":"wait"|<路线字母>}}
之后每次收到侦察或驾驶结果时，再输出同样格式的 JSON（routes 可省略表示不变；scan 是剩余要侦察的顺序）。"""

SYSTEM_NAV = """你是车辆的云端指挥官，只输出一个 JSON 对象，不输出其他文字。
坐标系：世界 NED，单位米，x 指向北，y 指向东。执行器有全镇道路中心线地图，会沿道路规划最短路径并自动驾驶。
可用技能：
- {{"skill":"drive_to","target":[x,y],"avoid":[[x,y],...](可选，绕开这些点所在的路段)}}  沿道路开到目标点并停车。
- {{"skill":"stop"}}  停车。
如果车报告某处前方不可通行，请重新下达 drive_to，并把该不可通行点放进 avoid，执行器会绕开那段路。
输出紧凑的单行 JSON：{{"reason":<30 字以内>,"call":<一个技能>}}"""

BARRIER_Q = ('这是无人机在道路上空约 20 米高度的下视画面。画面中的路面上是否有横跨道路的橙白相间条纹施工栏（路障）？'
             '只回答"是"或"否"。')


def loads_lenient(text):
    """parse_json, plus repair of a frequent 8B slip: a missing closing quote after a CJK word ("运河西岸路])."""
    try:
        return parse_json(text)[0]
    except Exception:
        fixed = re.sub(r'([\u4e00-\u9fff])\]"', r'\1"]', text)              # 路]"  -> 路"]
        fixed = re.sub(r'([\u4e00-\u9fff])(\s*[\],}])', r'\1"\2', fixed)   # 路]   -> 路"]
        return parse_json(fixed)[0]


def log(f, rec):
    f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()


class Cloud:
    def __init__(self, backend, system, f):
        self.backend, self.system, self.f = backend, system, f

    def ask(self, user, validate, t, tries=3):
        msgs = [{'role': 'system', 'content': [{'type': 'text', 'text': self.system}]},
                {'role': 'user', 'content': [{'type': 'text', 'text': user}]}]
        for k in range(tries):
            text, meta = self.backend.chat(msgs, 400)
            try:
                out = validate(loads_lenient(text))
                log(self.f, {'time_s': t, 'user': user, 'raw': text, 'out': out, 'meta': meta, 'attempt': k})
                return out
            except Exception as e:                                 # feed the error back, as in the drone agent
                log(self.f, {'time_s': t, 'user': user, 'raw': text, 'error': str(e), 'meta': meta, 'attempt': k})
                msgs += [{'role': 'assistant', 'content': [{'type': 'text', 'text': text}]},
                         {'role': 'user', 'content': [{'type': 'text', 'text': f'输出无效：{e}。请重新输出完整 JSON。'}]}]
        return None


def unique_sections(paths, step=4.0, sep=7.0):
    """For each route, the stretches (as polylines) that are farther than `sep` m from every other route."""
    dense = {k: cs.smooth(p, radius=0.1, step=step) for k, p in paths.items()}
    out = {}
    for k, pts in dense.items():
        others = [q for j, ps in dense.items() if j != k for q in ps]
        runs, cur = [], []
        for p in pts:
            if min(math.dist(p, q) for q in others) > sep:
                cur.append(p)
            elif cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        out[k] = [r for r in runs if len(r) >= 3]
    return out


def jpg(data):
    im = Image.open(io.BytesIO(data)).convert('RGB')
    return im


# ------------------------------------------------------------------ road delivery
def run_delivery(env, spec, backend, out, args):
    files = {k: (out / f'{k}.jsonl').open('w', encoding='utf8') for k in ('decisions', 'scan', 'actions')}
    delivery = spec['delivery']
    car, drone = delivery['car_id'], spec['scene']['vehicles'][0]
    cam = spec['scene']['camera']['name']
    vcar = delivery['speed_mps']
    obs = env.reset()
    t0 = obs.time_s
    cstate, dstate = obs.vehicles[car]['state'], obs.vehicles[drone]['state']
    caps = obs.vehicles[drone].get('capabilities') or {}
    vdrone = min(7.0, (caps.get('max_speed_mps') or 8.0) - 0.3)
    cloud = Cloud(backend, SYSTEM_DELIVERY.format(layer=street_layer(STREETS_DELIVERY), dropoff=DROPOFF_DELIVERY,
                                                  car=[round(c, 1) for c in cstate['position'][:2]],
                                                  drone=[round(c, 1) for c in dstate['position'][:2]]), files['decisions'])
    st = {'routes': None, 'paths': None, 'sections': None, 'scan': [], 'car': 'wait'}
    car_start = list(cstate['position'][:2])
    facts = []                                                     # scouting / driving results reported to the cloud

    def validate(o):
        routes = dict(st['routes'] or {})                          # missing routes keep their earlier street lists
        routes.update(o.get('routes') or {})
        if not isinstance(routes, dict) or not routes:
            raise ValueError('routes 必须是 {路线字母: [街道名,...]}，第一次必须给全')
        paths = {}
        for k, names in routes.items():
            if not isinstance(names, list) or not names:
                raise ValueError(f'路线 {k} 的街道列表为空')
            a, b = STREETS_DELIVERY.get(names[0], (None, None)) if names[0] in STREETS_DELIVERY else (None, None)
            if a is None:
                raise ValueError(f'未知街道 {names[0]!r}，可用 {list(STREETS_DELIVERY)}')
            if cs._proj(car_start, a, b)[1] > 6:
                raise ValueError(f'路线 {k} 的第一条街 {names[0]} 不是车当前所在街道')
            if names[-1] not in STREETS_DELIVERY or cs._proj(DROPOFF_DELIVERY, *STREETS_DELIVERY[names[-1]])[1] > 6:
                raise ValueError(f'路线 {k} 的最后一条街必须是交接点所在街道')
            paths[k] = cs.street_path(STREETS_DELIVERY, names, car_start, DROPOFF_DELIVERY)
        scan = [s for s in (o.get('scan') or []) if s in routes]
        c = o.get('car', 'wait')
        if c != 'wait' and c not in routes:
            raise ValueError(f'car 必须是 "wait" 或路线字母 {list(routes)}')
        if st['car'] not in ('wait', 'blocked') and c != st['car']:   # the car cannot leave a route it is already on
            raise ValueError(f"车已沿 {st['car']} 线出发，且没有发现 {st['car']} 线不通，car 必须保持 {st['car']!r}")
        return {'routes': routes, 'paths': paths, 'scan': scan, 'car': c, 'reason': o.get('reason')}

    plan_lock = threading.Lock()
    pending = {'busy': False, 'need': True}

    def apply(p):
        with plan_lock:
            if st['routes'] != p['routes']:
                st['routes'], st['paths'] = p['routes'], p['paths']
                st['sections'] = unique_sections(p['paths'])
            st['scan'] = [s for s in p['scan'] if s not in done_routes]
            if p['car'] != st['car'] and p['car'] != 'wait':
                st['pp'] = cs.PurePursuit(cs.smooth(p['paths'][p['car']]), vcar, duration=1.5)
            st['car'] = p['car']

    def think(t):
        cur = cstate['position'][:2]
        msg = (f"任务：{obs.initial_input[0]['message']}\n当前时刻 {t:.0f} s（限时 {delivery['deadline_s']} s）。"
               f"车位置 {[round(c, 1) for c in cur]}，车当前执行：" + (f"正在沿 {st['car']} 线行驶，剩余约 {st['pp'].remaining():.0f} m" if st['car'] not in ('wait', 'blocked') else st['car']) + "。\n"
               + ('已确定的路线：' + json.dumps(st['routes'], ensure_ascii=False) + '\n' if st['routes'] else '')
               + ('各路线全长与车的行驶时间（执行器估计）：' + '；'.join(
                   f"{k} 线 {sum(math.dist(a, b) for a, b in zip(q, q[1:])):.0f} m 约 {sum(math.dist(a, b) for a, b in zip(q, q[1:])) / (0.8 * vcar) + 8:.0f} s"
                   for k, q in st['paths'].items()) + '\n' if st['paths'] else '')
               + ('侦察与驾驶结果：\n' + '\n'.join(facts) if facts else '尚无侦察结果。'))
        try:
            p = cloud.ask(msg, validate, t)
            if p:
                apply(p)
            else:
                pending['need'] = True                             # try again on the next loop
        finally:
            pending['busy'] = False

    done_routes, scan_state = set(), {'route': None, 'seg': 0, 'i': 0, 'yes': 0, 'checks': 0, 'busy': False, 'pos': None}

    def check(img, pos, route, t):
        text, meta = backend.chat([{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': BARRIER_Q}]}], 8)
        yes = text.strip().startswith('是')
        log(files['scan'], {'time_s': t, 'route': route, 'pos': pos, 'answer': text, 'latency': meta['latency_s']})
        with plan_lock:
            if scan_state['route'] == route:
                scan_state['yes'] = scan_state['yes'] + 1 if yes else 0
                scan_state['pos'] = pos if yes else scan_state['pos']
            scan_state['busy'] = False

    t_last_img = -9.0
    while not obs.done and obs.time_s - t0 < delivery['deadline_s'] + 5:
        t = obs.time_s
        cstate, dstate = obs.vehicles[car]['state'], obs.vehicles[drone]['state']
        if pending['need'] and not pending['busy']:
            pending['need'], pending['busy'] = False, True
            threading.Thread(target=think, args=(t,), daemon=True).start()
        acts = {}
        # ---- car
        cmd = cstate.get('command') or {}
        if cmd.get('stop_reason') == 'stopped_at_roadblock' and st['car'] not in ('wait', 'blocked'):
            facts.append(f"{t:.0f} s：车沿 {st['car']} 线行驶到 {[round(c, 1) for c in cstate['position'][:2]]} 被施工栏挡住，已停车。")
            done_routes.add(st['car']); st['car'] = 'blocked'; pending['need'] = True
        if st['car'] not in ('wait', 'blocked'):
            a = st['pp'].command(cstate)
            acts[car] = a or {'type': 'Stop'}
        # ---- drone scouting
        with plan_lock:
            if scan_state['route'] is None and st['scan']:
                r = st['scan'].pop(0)
                if r not in done_routes and st['sections'].get(r):
                    scan_state.update(route=r, seg=0, i=0, yes=0, checks=0, pos=None, t=t)
            r = scan_state['route']
        p = dstate['position']
        if r is not None:
            secs = st['sections'][r]
            ss = scan_state
            if ss['yes'] >= 2:                                       # two consecutive frames agree: closure
                bp = [round(c, 1) for c in ss['pos']]
                facts.append(f"{t:.0f} s：无人机在 {r} 线独有路段 {bp} 附近发现横跨道路的施工栏，{r} 线不通。")
                done_routes.add(r); ss['route'] = None; pending['need'] = True
            elif ss['seg'] >= len(secs):
                if not ss['busy'] and not ss.get('need_img'):
                    if ss['yes'] == 1:                               # last frame said yes: look once more
                        ss['need_img'] = True
                    else:
                        n = sum(len(q) for q in secs) * 4
                        facts.append(f"{t:.0f} s：无人机已飞完 {r} 线全部独有路段（约 {n:.0f} m），检查 {ss['checks']} 帧，未发现施工栏。")
                        done_routes.add(r); ss['route'] = None; pending['need'] = True
                acts[drone] = {'type': 'Hover'}
            else:
                tgt = secs[ss['seg']][ss['i']]
                goal = [tgt[0], tgt[1], -22.0]
                d = math.dist(p, goal)
                if d < 2.5 and not ss['busy'] and not ss.get('need_img'):
                    ss['need_img'] = True                            # capture here, then move on 8 m
                    ss['i'] += 2
                    if ss['i'] >= len(secs[ss['seg']]):
                        ss['seg'] += 1; ss['i'] = 0
                if ss['busy'] and d < 3:
                    acts[drone] = {'type': 'Hover'}
                else:
                    speed = min(vdrone, 0.8 * d + 0.4)
                    acts[drone] = {'type': 'MoveByVelocity', 'params': {
                        'velocity': [(g - c) * speed / max(d, 1e-6) for g, c in zip(goal, p)], 'frame': 'world_ned', 'duration_s': 1.5}}
        elif st['scan'] == [] and dstate['command'].get('type') != 'Hover':
            acts[drone] = {'type': 'Hover'}
        if acts:
            env.act(acts)
            log(files['actions'], {'time_s': t, 'acts': acts})
        img_needed = scan_state.get('need_img') and not scan_state['busy'] and scan_state['route'] is not None
        time.sleep(0.15)
        obs = env.observe(include_images=bool(img_needed))
        if img_needed:
            scan_state['need_img'] = False
            scan_state['busy'] = True
            scan_state['checks'] += 1
            img = jpg(obs.vehicles[drone]['images'][cam]['data'])
            threading.Thread(target=check, args=(img, obs.vehicles[drone]['state']['position'][:2], scan_state['route'], obs.time_s),
                             daemon=True).start()
    report = env.result()
    report['final_car_position'] = obs.vehicles[car]['state']['position']
    report['final_drone_position'] = obs.vehicles[drone]['state']['position']
    report['facts'] = facts
    for f in files.values():
        f.close()
    return report


# ------------------------------------------------------------------ cross bridge (native car)
def run_nav(env, spec, backend, out, args):
    files = {k: (out / f'{k}.jsonl').open('w', encoding='utf8') for k in ('decisions', 'actions')}
    net = cs.load_network()
    nav = spec['navigation']
    obs = env.reset(seed=args.seed)
    car = 'Car_1'
    cloud = Cloud(backend, SYSTEM_NAV.format(), files['decisions'])
    facts, st = [], {'pp': None, 'target': None, 'blocked': []}

    def validate(o):
        c = o.get('call') or {}
        if c.get('skill') == 'stop':
            return {'skill': 'stop'}
        if c.get('skill') != 'drive_to':
            raise ValueError('call.skill 必须是 drive_to 或 stop')
        tgt = c.get('target')
        if not (isinstance(tgt, list) and len(tgt) >= 2 and all(isinstance(v, (int, float)) for v in tgt[:2])):
            raise ValueError('target 必须是 [x, y]')
        avoid = [a[:2] for a in (c.get('avoid') or []) if isinstance(a, list) and len(a) >= 2]
        avoid += [b for b in st['blocked'] if all(math.dist(b, a) > 3 for a in avoid)]   # executor remembers every blocked spot
        path = cs.plan_on_network(net, obs.vehicles[car]['state']['position'], tgt, avoid)
        if path is None:
            raise ValueError('沿道路无法到达该点（可能被 avoid 切断）')
        return {'skill': 'drive_to', 'target': [float(v) for v in tgt[:2]], 'avoid': avoid, 'path': path}

    def think(t):
        stt = obs.vehicles[car]['state']
        msg = (f"任务：{obs.initial_input[0]['message']}\n当前时刻 {t:.0f} s。车位置 {[round(c, 1) for c in stt['position'][:2]]}，"
               f"车速 {stt.get('speed_mps', 0):.1f} m/s。" + ('\n情况：' + '；'.join(facts) if facts else ''))
        return cloud.ask(msg, validate, t)

    plan = think(obs.time_s)
    if plan and plan['skill'] == 'drive_to':
        st['pp'] = cs.PurePursuit(cs.smooth(plan['path'], radius=6.0), min(2.5, nav['speed_mps']), lookahead=4.0,
                                  corner_speed=1.0, duration=1.2, goal_radius=1.0)
        log(files['actions'], {'time_s': obs.time_s, 'path': plan['path']})
    stuck_since, reverse_until, last_log = None, -1.0, -9.0
    reverses, backout_until, pending = [], -1.0, {'busy': False}

    def replan(t):
        try:
            time.sleep(6.5)                                    # let the back-out finish so the plan starts from there
            p = think(obs.time_s)
            if p and p['skill'] == 'drive_to':
                st['pp'] = cs.PurePursuit(cs.smooth(p['path'], radius=6.0), min(2.5, nav['speed_mps']), lookahead=4.0,
                                          corner_speed=1.0, duration=1.2, goal_radius=1.0)
                log(files['actions'], {'time_s': t, 'path': p['path'], 'avoid': p['avoid']})
            elif p:
                st['pp'] = None
        finally:
            pending['busy'] = False
    while not obs.done:
        stt = obs.vehicles[car]['state']
        t = obs.time_s
        if st['pp'] is None:
            a = {'type': 'Drive', 'params': {'speed_mps': 0.0, 'steering_deg': 0.0, 'duration_s': 1.0}}
        else:
            a = st['pp'].command(stt) or {'type': 'Drive', 'params': {'speed_mps': 0.0, 'steering_deg': 0.0, 'duration_s': 1.0}}
        # stuck recovery: commanding forward but not moving for 5 s -> back up 2.5 s with opposite steering
        moving = abs(stt.get('speed_mps', 0.0)) > 0.25
        if a['params']['speed_mps'] > 0.3 and not moving and t >= reverse_until:
            stuck_since = t if stuck_since is None else stuck_since
            if t - stuck_since > 5.0:
                reverse_until, stuck_since = t + 2.5, None
                p = stt['position'][:2]
                reverses = [r for r in reverses if math.dist(r, p) < 4.0] + [p]
                log(files['actions'], {'time_s': t, 'event': 'reverse', 'pos': stt['position']})
                if len(reverses) >= 2 and not pending['busy']:      # same spot twice: the way ahead is blocked
                    yaw = cs.heading_of(stt)
                    ahead = [round(p[0] + 4 * math.cos(yaw), 1), round(p[1] + 4 * math.sin(yaw), 1)]
                    facts.append(f'{t:.0f} s：车在 {[round(c, 1) for c in p]} 处向前多次受阻（前方约 {ahead} 不可通行），已后退约 8 m 等待新指令')
                    st['blocked'].append(ahead)
                    reverses, backout_until, reverse_until = [], t + 6.0, t + 6.0
                    st['pp'] = None
                    pending['busy'] = True
                    threading.Thread(target=replan, args=(t + 6.0,), daemon=True).start()
        else:
            stuck_since = None if moving else stuck_since
        if t < backout_until:                                  # straight back the way we came
            a = {'type': 'Drive', 'params': {'speed_mps': -1.5, 'steering_deg': 0.0, 'duration_s': 1.0}}
        elif t < reverse_until:
            a = {'type': 'Drive', 'params': {'speed_mps': -1.2, 'steering_deg': -a['params']['steering_deg'], 'duration_s': 1.0}}
        if t - last_log >= 1.0:
            last_log = t
            log(files['actions'], {'time_s': round(t, 2), 'pos': [round(c, 2) for c in stt['position']], 'speed': round(stt.get('speed_mps', 0), 2),
                                   'yaw_deg': round(math.degrees(cs.heading_of(stt)), 1), 'i': st['pp'].i if st['pp'] else None, 'act': a['params']})
        env.act({car: a})
        if stt.get('has_collided') and not facts:
            facts.append(f'{obs.time_s:.0f} s 车发生碰撞')
        time.sleep(0.05)
        obs = env.observe(include_images=False)
    report = env.result()
    report['final_car_position'] = obs.vehicles[car]['state']['position']
    report['collision'] = obs.vehicles[car]['state']['has_collided']
    for f in files.values():
        f.close()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', required=True)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--seed', type=int)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cloud-model', default='/data/wrp/models/Qwen3-VL-8B-Instruct')
    p.add_argument('--cloud-device', default='cuda:0')
    p.add_argument('--cloud-url', help='OpenAI-compatible server (vLLM); --cloud-model is then the served model name')
    a = p.parse_args()
    if a.cloud_url:                                   # e.g. Qwen3.8-27B served by vLLM
        from vllm_backend import OpenAIBackend
        backend = OpenAIBackend(a.cloud_url, a.cloud_model)
    else:
        backend = QwenBackend(a.cloud_model, device=a.cloud_device)
    case_path = f'benchmark/cases/{a.case}.json'
    for k in range(1, a.rounds + 1):
        out = a.output / f'round_{k:02d}'
        out.mkdir(parents=True, exist_ok=True)
        spec = load_case(case_path, resolve_random=False) if 'cross_bridge' in a.case else load_case(case_path)
        t = time.time()
        for attempt in range(2):                                     # a fresh simulator sometimes times out on reset
            try:
                with BenchmarkEnv(spec, port=a.port, gpu=a.gpu) as env:
                    rep = run_nav(env, spec, backend, out, a) if 'navigation' in spec else run_delivery(env, spec, backend, out, a)
                break
            except Exception as e:                                   # keep going with the next round
                import traceback
                rep = {'success': False, 'error': repr(e), 'traceback': traceback.format_exc(), 'attempt': attempt}
                if 'worker failed' not in repr(e) and 'Timeout' not in repr(e):
                    break
        rep['wall_s'] = round(time.time() - t, 1)
        (out / 'result.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf8')
        print(json.dumps({'round': k, 'success': rep.get('success'), 'finish': rep.get('task_finish_time_s') or rep.get('arrived_at_s'),
                          'error': rep.get('error')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
