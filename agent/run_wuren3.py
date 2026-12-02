"""Reproduction of the wuren3 "livemap" LLM-planning pipeline, adapted to our benchmark (four-UAV Town01 tasks).

Their pipeline (wuren3-livemap-sim-livemap-db-interface/pipeline/orchestrator.py), kept as is:
    structured commands -> per command: A* pairwise cost matrix on an occupancy grid (their C++ library)
    -> preliminary assignment (one goal: every agent shares it; n agents = n goals: best permutation,
       choose_best_assignment) -> Qwen2.5-3B review with their exact prompt (may only re-map agent -> target,
       their _select_final_plan rules) -> waypoints at the agent's current altitude, arrival action "hover" for
       INSPECT / SEARCH (their _resolve_arrival_action).
Their code does not contain the natural-language -> command step (an upstream "semantic model" sends the
commands); here that step is Qwen3.8-27B (the same cloud model as our agent) prompted with their command schema,
re-invoked on every environment notification (their system is operator / notification driven).

Adaptations required by the benchmark (each switchable or documented):
  * map: our DSM -> their npz (map_data int16, 0 = free, -1 = obstacle where the surface is above flight
    altitude - 3 m; their UAV rule treats < 0 as blocked), 2 m cells;
  * INSPECT / SEARCH corner append (fly on to two map corners): site-specific, off by default (--corners);
  * velocity: their waypoint speed is the telemetry ground speed at planning time (a hovering or braking drone
    reports 0-2 m/s and would crawl); a 5 m/s cruise floor is applied (our agent cruises at 6 m/s);
  * waypoint arrival: the stand-in autopilot brakes before each waypoint and holds the final one (re-approaching if it
    drifts > 1.5 m), as a mission-mode autopilot would -- without this, control latency overshoots the point;
  * RETURN "land": the benchmark's home is the airborne start point, so RETURN flies there and hovers;
  * targets that are not in their database (a new task E given only by description) are created by the parser
    with coordinates it computes itself (their schema only references database IDs).
"""
import argparse
import json
import os
import math
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import requests

REF = Path(os.environ.get('WUREN3_REF', '/shared2/wrp_uav/wuren3_ref'))      # their unpacked repository
sys.path.insert(0, str(REF))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from astar.pairwise_path_planner import pairwise_path_plan  # noqa: E402  (their A* + assignment)
from agent4 import Terrain  # noqa: E402
from benchmark import BenchmarkEnv  # noqa: E402
from vllm_backend import OpenAIBackend  # noqa: E402

PARSER_SYSTEM = """你是无人集群指控系统的语义解析模块：把操作员/系统通知翻译成标准任务指令 JSON，交给下游路径规划流水线。
只输出一个 JSON 对象，不输出其他文字（紧凑单行）。

指令集（每条指令一个原子命令）：
- DEPART  起飞/出发：params {"agent":[机号,...]}
- MOVE    前往目标或区域：params {"agent":[...],"target":[目标编号,...]}
- INSPECT 前往目标上空悬停侦察/拍照/持续观察：params {"agent":[...],"target":[目标编号,...]}
- SEARCH  区域搜索：params {"agent":[...],"area":[区域编号,...]}
- RETURN  返航：params {"agent":[...]}
约束（下游规划器的规则）：
- 一条指令里只有 1 个目标时，所有 agent 都去该目标；有多个目标时，agent 数必须等于目标数，规划器按 A* 路径长度自动求最优一一分配。
- 机号用数字字符串："1" 表示 Drone_1，依此类推。目标编号用任务里的字母（"A"、"B" ...）。
- 目标必须在目标库中；通知里出现目标库中没有的新地点时，在 newTargets 里新建：{"id":<新编号>,"x":<北向米>,"y":<东向米>}
  （坐标系：世界 NED，x 指向北，y 指向东，单位米）。
- 只为需要改变行动的机下发指令；已在执行且无需改变的机不要重复下发；故障（operational=false）的机不能使用。

输出：{"reason":<30 字以内>,"commands":[{"index":0,"command":...,"params":{...}},...],"newTargets":[...]}"""


def log(f, rec):
    f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()


def loads_lenient(text):
    t = text.strip()
    m = re.search(r'\{.*\}', t, re.S)
    return json.loads(m.group(0) if m else t)


# ------------------------------------------------------------------ map: DSM -> their npz
def build_map(dsm, flight_z, out, x0=-40.0, x1=160.0, y0=-40.0, y1=200.0, res=2.0):
    xs = np.arange(x0, x1, res) + res / 2
    ys = np.arange(y0, y1, res) + res / 2
    surf = dsm.surface(xs[:, None], ys[None, :])
    grid = np.where(np.isnan(surf) | (surf > flight_z + 3.0), 0, -1).astype(np.int16)   # NED: surface z < flight_z+3 -> too high
    np.savez(out, map_data=grid, origin=np.array([y0, x0]), resolution=np.array([res]))
    return {'x0': x0, 'y0': y0, 'res': res, 'rows': len(xs), 'cols': len(ys), 'blocked': float((grid < 0).mean())}


def to_grid(m, xy):
    r = int((xy[0] - m['x0']) // m['res']); c = int((xy[1] - m['y0']) // m['res'])
    return min(max(r, 0), m['rows'] - 1), min(max(c, 0), m['cols'] - 1)


def to_world(m, rc):
    return [m['x0'] + (rc[0] + 0.5) * m['res'], m['y0'] + (rc[1] + 0.5) * m['res']]


# ------------------------------------------------------------------ their review step (prompt copied from pipeline/qwen_client.py)
def json_text(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2)


def review_plan(url, command_name, upstream_task, astar_summary, preliminary_plan):
    prompt = "\n".join([
        f"Command: {command_name}",
        "请审阅候选分配方案对该指令是否合理。",
        "不得改变路径几何，只可保留或在必要时微调 agent->target 的映射。",
        "必须严格按以下两部分作答：",
        "第一部分 - 以“思考：”开头的一行，用不超过两句简短中文概述规划依据："
        "结合指令目标与各平台能力说明设备分工，并确认方案可行（agent 均有分配、A* 判定可达）。",
        "第二部分 - 另起一行给出最终 JSON 对象，形状严格如下，其后不得再有任何内容：",
        '{"plan_id": "...", "agents": {"agent_id": {"target": "target_id"}}}',
        "", "上游指令：", json_text(upstream_task), "", "A* 摘要：", json_text(astar_summary), "", "候选方案：", json_text(preliminary_plan)])
    payload = {"system": "你是无人机任务协同规划审阅器。先输出一小段简短中文思考链（不超过两句），说明本次规划的依据（任务目标、平台分工与协同思路），再另起一行给出最终 JSON 方案，除此之外不输出任何内容。",
               "user_prompt": prompt, "generation": {"max_new_tokens": 128, "temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.03}}
    t = time.time()
    body = requests.post(url, json=payload, timeout=120).json()
    text = str(body.get('text', ''))
    parsed = None
    for cand in re.findall(r"```json\s*(\{.*?\})\s*```", text, flags=re.S) or re.findall(r"(\{.*\})", text, flags=re.S):
        try:
            parsed = json.loads(cand); break
        except Exception:
            continue
    return text, parsed, round(time.time() - t, 2)


def select_final_plan(agent_ids, goal_ids, preliminary, reviewed):
    """Their PipelineOrchestrator._select_final_plan: accept the review only if every agent maps to a valid goal."""
    if not reviewed or not isinstance(reviewed.get('agents'), dict):
        return preliminary, 'preliminary'
    out = {}
    for a in agent_ids:
        it = reviewed['agents'].get(a)
        if not isinstance(it, dict) or str(it.get('target')) not in goal_ids:
            return preliminary, 'preliminary'
        out[a] = {'target': str(it['target'])}
    return {'plan_id': reviewed.get('plan_id', preliminary['plan_id']), 'agents': out}, 'reviewed'


# ------------------------------------------------------------------ pipeline for one command batch
class Pipeline:
    def __init__(self, mapinfo, npz, targets, homes, review_url, logf, corners=False, obs_alt=None):
        self.m, self.npz, self.targets, self.homes = mapinfo, npz, targets, homes
        self.obs_alt = obs_alt                                        # ablation: final INSPECT waypoint at this height above ground
        self.review_url, self.logf, self.corners = review_url, logf, corners

    def run(self, cmd, states, t):
        name = cmd['command']
        p = cmd.get('params') or {}
        agents = [str(a).replace('Drone_', '') for a in p.get('agent', [])]
        agents = [a for a in agents if f'Drone_{a}' in states and states[f'Drone_{a}']['state'].get('operational', True)]
        if not agents:
            return {}, {'error': 'no usable agent'}
        if name in ('DEPART', 'RETURN'):                           # skip_planning commands, direct assignment
            plans = {}
            for a in agents:
                st = states[f'Drone_{a}']['state']
                goal = self.homes[f'Drone_{a}'] if name == 'RETURN' else st['position']
                plans[f'Drone_{a}'] = {'waypoints': [list(goal)], 'arrival': 'hover', 'goal': name}
            return plans, {'command': name, 'direct': True}
        goal_ids = [str(g) for g in (p.get('target') or p.get('area') or [])]
        goal_ids = [g for g in goal_ids if g in self.targets]
        if not goal_ids:
            return {}, {'error': f'unknown targets {p.get("target") or p.get("area")}'}
        starts = [[a, *reversed(to_grid(self.m, states[f'Drone_{a}']['state']['position'][:2]))] for a in agents]   # [id, col, row]
        goals = [[f'target:{g}', *reversed(to_grid(self.m, self.targets[g]))] for g in goal_ids]
        t0 = time.time()
        res = pairwise_path_plan({'map': str(self.npz), 'coord_mode': 'grid', 'native_lib': str(REF / 'astar/native/libastar_matrix.so'),
                                  'stretch': True, 'allow_unknown': False, 'unknown_cost': 3.0, 'obstacle_penalty': 0.08,
                                  'inflation_radius': 0, 'no_diagonal': False, 'snap_radius': 3, 'fallback_python': True,
                                  'threshold': 2, 'classification_threshold': 1, 'starts': starts, 'goals': goals,
                                  'out_prefix': str(self.npz.with_name(f'cmd_{int(t*10)}')), 'show': False, 'no_image': True})
        astar_s = round(time.time() - t0, 3)
        results = res['results']
        if len(goal_ids) == 1:
            assign = {a: goal_ids[0] for a in agents}
        elif len(goal_ids) == len(agents):
            assign = {r.start_id: r.goal_id.split(':', 1)[1] for r in results if r.assigned}
        else:
            return {}, {'error': 'unsupported_multi_goal (agent count != goal count)', 'agents': agents, 'goals': goal_ids}
        if len(assign) != len(agents):
            return {}, {'error': 'A* produced no full assignment', 'assign': assign}
        preliminary = {'plan_id': f'command-{cmd.get("index", 0)}', 'agents': {a: {'target': g} for a, g in assign.items()}}
        summary = {'atomicCommandId': cmd.get('index', 0), 'command': name, 'agent_types': {a: 'uav' for a in agents},
                   'algorithm': res.get('algorithm'), 'astar_seconds': astar_s,
                   'pairs': [{'start_id': r.start_id, 'goal_id': r.goal_id, 'reachable': bool(r.reachable),
                              'path_length_meters': None if not math.isfinite(r.path_length_meters) else round(r.path_length_meters, 1)} for r in results]}
        text, parsed, review_s = review_plan(self.review_url, name, cmd, summary, preliminary)
        final, used = select_final_plan(agents, goal_ids, preliminary, parsed)
        plans = {}
        for a, it in final['agents'].items():
            g = it['target']
            r = next(r for r in results if r.start_id == a and r.goal_id == f'target:{g}')
            pts = [to_world(self.m, rc) for rc in r.path] or [self.targets[g]]
            pts[-1] = list(self.targets[g])                          # last cell -> the exact target point
            wps = [q + [None] for q in pts[1:] or pts]
            if self.obs_alt and name in ('INSPECT', 'SEARCH'):
                wps[-1][2] = -float(self.obs_alt)
            plans[f'Drone_{a}'] = {'waypoints': wps, 'arrival': 'hover' if name in ('INSPECT', 'SEARCH') else 'continue', 'goal': g}
            if self.corners and name in ('INSPECT', 'SEARCH'):     # their corner append (map bbox shrunk to 1/4 area)
                cx, cy = (self.m['x0'] + self.m['rows'] * self.m['res'] / 2, self.m['y0'] + self.m['cols'] * self.m['res'] / 2)
                hx, hy = self.m['rows'] * self.m['res'] / 4, self.m['cols'] * self.m['res'] / 4
                plans[f'Drone_{a}']['waypoints'] += [[cx - hx, cy - hy, None], [cx + hx, cy + hy, None]]
        return plans, {'command': name, 'assign': assign, 'final': final, 'review_used': used, 'review_text': text,
                       'astar_s': astar_s, 'review_s': review_s, 'algorithm': res.get('algorithm')}


# ------------------------------------------------------------------ waypoint follower (downstream autopilot stand-in)
class Follower:
    def __init__(self, speed_default=5.0):
        self.plans, self.i, self.alt, self.speed, self.default = {}, {}, {}, {}, speed_default

    def set(self, v, plan, st):
        self.plans[v], self.i[v] = plan, 0
        self.alt[v] = st['position'][2]                              # their waypoints: agent's current altitude
        gs = math.hypot(*st['velocity'][:2])
        self.speed[v] = max(gs, self.default)

    def act(self, v, st):
        if v not in self.plans:
            return None
        wps = self.plans[v]['waypoints']
        if self.i[v] >= len(wps):                              # position hold at the final waypoint
            w = wps[-1]
            goal = [w[0], w[1], self.alt[v] if (len(w) < 3 or w[2] is None) else w[2]]
            d = math.dist(st['position'], goal)
            if d > 1.5:
                self.plans[v]['hovering'] = False
                sp = max(0.3, 0.4 * d)
                return {'type': 'MoveByVelocity', 'params': {'velocity': [(g - c) * sp / d for g, c in zip(goal, st['position'])],
                                                              'frame': 'world_ned', 'duration_s': 2.0}}
            if not self.plans[v].get('hovering'):
                self.plans[v]['hovering'] = True
                return {'type': 'Hover'}
            return None
        w = wps[self.i[v]]
        goal = [w[0], w[1], self.alt[v] if (len(w) < 3 or w[2] is None) else w[2]]
        p = st['position']
        d = math.dist(p, goal)
        if d < 1.5:
            self.i[v] += 1
            if self.i[v] >= len(wps):
                self.plans[v]['hovering'] = True
                return {'type': 'Hover'}
            return self.act(v, st)
        last = self.i[v] == len(wps) - 1
        sp = min(self.speed[v], max(0.5, 0.4 * d)) if last else self.speed[v]   # brake only into the final point
        return {'type': 'MoveByVelocity', 'params': {'velocity': [(g - c) * sp / d for g, c in zip(goal, p)],
                                                      'frame': 'world_ned', 'duration_s': 2.0}}


def status_text(v, st, follower, assigned):
    p = st['position']
    pl = follower.plans.get(v)
    doing = '空闲' if not pl else (f"{assigned.get(v, '')}：" + ('已到达并悬停' if pl.get('hovering') else '前往中'))
    return {'drone': v, 'pos': [round(c, 1) for c in p], 'operational': st.get('operational', True),
            'remaining_s': round(st['remaining_flight_time_s']) if st.get('remaining_flight_time_s') is not None else None,
            'doing': doing}


def run_round(args, parser, out):
    out.mkdir(parents=True, exist_ok=True)
    files = {k: (out / f'{k}.jsonl').open('w', encoding='utf8') for k in ('decisions', 'actions')}
    case_path = f'benchmark/cases/{args.case}.json'
    env = BenchmarkEnv(case=case_path, port=args.port, gpu=args.gpu)
    summary = {'case': args.case, 'method': 'wuren3', 'corners': args.corners, 'obs_alt': args.obs_alt}
    with env:
        obs = env.reset()
        vehicles = list(obs.vehicles)
        homes = {v: list(obs.vehicles[v]['state']['position']) for v in vehicles}
        targets = {}
        for i in obs.initial_input:                                # their target database: the explicit task coordinates
            for m in re.finditer(r'任务\s*([A-Z])\s*[：:][^（(\n]*?坐标\s*[（(]\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)', i['message']):
                targets[m.group(1)] = [float(m.group(2)), float(m.group(3))]
        dsm = Terrain.load(str(Path(__file__).resolve().parent / 'Town01_dsm5_wide.json'))
        flight_z = float(np.median([h[2] for h in homes.values()]))
        npz = out / 'livemap.npz'
        mapinfo = build_map(dsm, flight_z, npz)
        pipe = Pipeline(mapinfo, npz, targets, homes, args.review_url, files['decisions'], corners=args.corners, obs_alt=args.obs_alt)
        fol = Follower()
        assigned, events, pending = {}, [], ['任务开始']
        state = {'busy': False, 'result': None}

        def think(trigger, snap, t):
            try:
                user = (f"当前时刻 {t:.1f} s。触发：{trigger}\n初始任务：{json.dumps([i['message'] for i in obs.initial_input], ensure_ascii=False)}\n"
                        f"已收到的通知：{json.dumps(events, ensure_ascii=False)}\n目标库：{json.dumps(targets, ensure_ascii=False)}\n"
                        f"各机状态：{json.dumps(snap, ensure_ascii=False)}")
                t0 = time.time()
                text, meta = parser.chat([{'role': 'system', 'content': [{'type': 'text', 'text': PARSER_SYSTEM}]},
                                          {'role': 'user', 'content': [{'type': 'text', 'text': user}]}], 600)
                try:
                    o = loads_lenient(text)
                except Exception as e:
                    o = {'commands': [], 'error': f'parse: {e}'}
                state['result'] = {'t': t, 'trigger': trigger, 'raw': text, 'out': o, 'parse_s': round(time.time() - t0, 2)}
            except Exception as e:
                state['result'] = {'t': t, 'trigger': trigger, 'error': repr(e), 'out': {'commands': []}}
            finally:
                state['busy'] = False

        t_end = None
        while not obs.done:
            t = obs.time_s
            for e in obs.events:
                events.append({'time_s': round(t, 1), 'message': e['message']})
                pending.append('收到新通知：' + e['message'])
            if pending and not state['busy']:
                state['busy'] = True
                snap = [status_text(v, obs.vehicles[v]['state'], fol, assigned) for v in vehicles]
                threading.Thread(target=think, args=('；'.join(pending), snap, t), daemon=True).start()
                pending = []
            if state['result'] is not None:                       # run their pipeline on the new command batch
                r, state['result'] = state['result'], None
                for nt in r['out'].get('newTargets') or []:
                    try:
                        targets[str(nt['id'])] = [float(nt['x']), float(nt['y'])]
                    except Exception:
                        pass
                runs = []
                for cmd in r['out'].get('commands') or []:
                    try:
                        plans, info = pipe.run(cmd, obs.vehicles, t)
                    except Exception as e:
                        plans, info = {}, {'error': repr(e), 'tb': traceback.format_exc()[-600:]}
                    for v, pl in plans.items():
                        fol.set(v, pl, obs.vehicles[v]['state'])
                        assigned[v] = f"{cmd['command']} {pl['goal']}"
                    runs.append({'cmd': cmd, **info})
                r.update(applied_s=round(t, 2), pipeline=runs, targets=dict(targets))
                log(files['decisions'], r)
                print(f"[t={t:6.1f}] parse {r.get('parse_s')}s -> {[(x['cmd']['command'], x.get('assign') or x.get('error')) for x in runs]}", flush=True)
            acts = {}
            for v in vehicles:
                st = obs.vehicles[v]['state']
                if not st.get('operational', True):
                    continue
                a = fol.act(v, st)
                if a is not None:
                    acts[v] = a
            if acts:
                env.act(acts)
                log(files['actions'], {'t': round(t, 2), 'acts': acts})
            time.sleep(0.15)
            obs = env.observe(timeout=20)
        rep = env.result()
        summary.update(success=bool(rep.get('success')), task_time_s=round(obs.time_s, 2), evaluator_report=rep, map=mapinfo)
    for f in files.values():
        f.close()
    (out / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', required=True)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--cloud-url', default='http://127.0.0.1:18000')
    p.add_argument('--cloud-model', default='qwen3.8-27b')
    p.add_argument('--review-url', default='http://127.0.0.1:5014/infer')
    p.add_argument('--corners', action='store_true', help='keep their INSPECT/SEARCH corner append')
    p.add_argument('--obs-alt', type=float, help='ablation: hover the final INSPECT waypoint at this height above ground (m)')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    parser = OpenAIBackend(a.cloud_url, a.cloud_model)
    for k in range(1, a.rounds + 1):
        for attempt in range(2):
            try:
                s = run_round(a, parser, a.output / f'round_{k:02d}')
                break
            except Exception as e:                                # simulator start-up glitches: retry once
                s = {'success': False, 'error': repr(e), 'tb': traceback.format_exc()[-800:]}
                (a.output / f'round_{k:02d}').mkdir(parents=True, exist_ok=True)
                (a.output / f'round_{k:02d}' / 'result.json').write_text(json.dumps(s, ensure_ascii=False, indent=2))
        print(json.dumps({'case': a.case, 'round': k, 'success': s.get('success'), 'task_time_s': s.get('task_time_s'),
                          'error': s.get('error')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
