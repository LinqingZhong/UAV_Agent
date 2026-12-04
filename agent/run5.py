"""Runner for agent5 (agent4 + observe/deliver/cover skills, N drones, generic case config).

Runner for agent4 (search skill + coverage map + candidate memory/recall): one case x one cloud-input variant x N rounds.

  python run4.py --case search_disguise --variant json+map --rounds 3 --output /data/wrp/api_runs/c3_search_map
Outputs per round: decisions.jsonl (cloud plans + reviews with full prompts/outputs), edge.jsonl (every 1B step),
uplink.jsonl (reports + map/keyframe bytes), actions.jsonl, attitude.jsonl, maps/ (map images sent to the cloud),
satellite.png (first frame), result.json (env.result + summary), video/*.mp4 (per-frame PNGs deleted).
"""
import argparse
import re
import io
import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'town01_edge'))
sys.path.insert(0, str(HERE.parent / 'town01_patrol'))
import agent5  # noqa: F401,E402  (patches the agent4 cloud prompt / validator)
from agent5 import Executor5  # noqa: E402
from agent3 import OrthoCam, QwenBackend, SatCam, orthorectify, r1, render_cloud_map, yaw_of  # noqa: E402
from agent4 import Cloud4, CoverageMap, Executor4, Terrain, skill_text4  # noqa: E402
import numpy as np  # noqa: E402
from edge import EdgeVLM, crop_zoom  # noqa: E402
from benchmark import BenchmarkEnv  # noqa: E402
from benchmark.env import load_case  # noqa: E402
from benchmark.examples.recording import ObservationRecorder  # noqa: E402

# Per-map data (same for every task on that map): mission area, cruise speed, surface model probed once with dem_probe.py.
MAPS = {
    'Town01': {'area': [[0, 290], [-10, 230]], 'cruise': 6.0, 'dsm': str(HERE / 'Town01_dsm5_wide.json')},
    'TropicalIsland': {'area': [[-260, 260], [-260, 260]], 'cruise': 9.0, 'dsm': str(HERE / 'TropicalIsland_dsm5.json')},
    'Blocks': {'area': [[-80, 60], [-100, 40]], 'cruise': 3.0, 'dsm': str(HERE / 'Blocks_dsm5_flat.json')},   # local smoke map: flat ground, no canopy
}
# Fixed-pattern baseline (--planner fixed): a hand-written mission script per task, no language model planning.
# Parameters are copied by hand from the initial task text; events and notifications are ignored.
FIXED = {
    'approach_redirect': {'Drone_1': {'skill': 'goto', 'target': [28.0, 0.0, -15.0]},
                          'Drone_2': {'skill': 'goto', 'target': [28.0, 0.0, -15.0]}},
    'search_disguise': {v: {'skill': 'search', 'look_for': '穿白色短袖上衣、浅灰色长裤和白色运动鞋的男子', 'look_for_en': 'a man',
                            'on_found': 'approach'} for v in ('Drone_1', 'Drone_2')},
    'island_tiger_inspection': {v: {'skill': 'search', 'look_for': '老虎', 'look_for_en': 'a tiger', 'on_found': 'photograph'}
                                for v in ('Drone_1', 'Drone_2')},
}
FIXED_RETURN_AFTER = {'island_tiger_inspection': 4}     # script rule: return home once this many photos are confirmed

# Paraphrased instructions (same meaning, same judging) for the robustness test (--paraphrase).
PARA = {
    'approach_redirect': {'input': '请让 Drone_1 和 Drone_2 一起飞到 A 处：x=28 米，y=0 米，高度 15 米（NED z=-15）。',
                          'events': ['地面站：二号机目的地改为 B 处（x=5，y=22，z=-15），一号机保持原任务。']},
    'search_disguise': {'input': '两机分区搜寻小镇。要找的人：男性，上身白色短袖 T 恤，下身浅灰色长裤，脚穿白色运动鞋。'
                                 '发现可疑人员后接近到 7 米以内并保持观察。',
                        'events': ['更新：此人已经换了衣服，现在上身是棕褐色外套，下身是蓝色牛仔裤。继续搜，找到后同样接近到 7 米以内观察。']},
    'island_tiger_inspection': {'input': '在热带岛屿上寻找老虎（岛上共 7 只，分布在沙滩、林间空地和森林边缘）。需要拍到至少 4 只不同老虎的清晰照片。'
                                         '续航 280 秒（含返航），完成后两机回到起飞点上空悬停。', 'events': []},
}

# Per-task runner settings: map, runner cut-off, and the battery deadline stated in the task (if any).
CASES = {
    'approach_redirect': {'limit_s': 60, 'map': 'Town01'},
    'search_disguise': {'limit_s': 460, 'map': 'Town01'},      # no official limit (benchmark README): runner guard only
    'island_tiger_inspection': {'limit_s': 285, 'map': 'TropicalIsland', 'deadline_s': 280},
}
def case_cfg(name, d):
    """Runner settings derived from the public case file only (map, time budget, area, return requirement)."""
    sc = d.get('scene', {}) if isinstance(d.get('scene'), dict) else {}
    mp = sc.get('map', 'Town01')
    mp = mp if mp in MAPS else 'Town01'
    cfg = dict(MAPS[mp]); cfg['map'] = mp
    text = ' '.join(i.get('message', '') for i in d.get('initial_task', {}).get('input', []))
    budgets = [sc.get('battery_capacity_s')] + [d.get(k, {}).get('deadline_s') for k in ('allocation', 'aerial_delivery', 'delivery', 'navigation')]
    prof = sc.get('vehicle_profiles', {})
    budgets += [p.get('battery_capacity_s') for p in prof.values()]
    budgets = [b for b in budgets if b]
    cfg['limit_s'] = (max(budgets) + 5) if budgets else CASES.get(name, {}).get('limit_s', 460)
    if 'coverage' in d:
        x0, x1, y0, y1 = d['coverage']['rectangles'][0]
        cfg['area'] = [[x0, x1], [y0, y1]]
        cfg['imaging'] = {k: d['coverage'][k] for k in ('max_range_m', 'max_angle_deg', 'max_gsd_m') if k in d['coverage']}
    if 'satellite' in sc and mp == 'Town01':          # wider scenes: search area = what the case satellite shows
        cx, cy, cz = sc['satellite']['position']
        half = -cz * math.tan(math.radians(sc['satellite']['fov_deg'] / 2)) * 0.85
        cfg['area'] = [[max(-40, cx - half), min(395, cx + half)], [max(-55, cy - half), min(395, cy + half)]]
    cfg['must_return'] = bool(re.search(r'返回|返航', text)) and not re.search(r'(?<!故障机)无需(单独拍照确认、等待药箱落地或)?返航', text)
    cfg['sat'] = (sc['satellite']['position'][0], sc['satellite']['position'][1], sc['satellite']['position'][2], 0.0) if 'satellite' in sc and mp == 'Town01' else None
    cfg['vmax'] = {v: p['max_speed_mps'] for v, p in prof.items() if 'max_speed_mps' in p}
    return cfg


SAT = {'Town01': (170.0, 100.0, -80.0, 0.0), 'TropicalIsland': (0.0, 0.0, 20.92 - 80.0, 20.92),
       'Blocks': (-10.0, -30.0, -80.0, 0.0)}


def jsonl(f, rec, lock=None):
    line = json.dumps(rec, ensure_ascii=False, default=str) + '\n'
    if lock:
        with lock:
            f.write(line); f.flush()
    else:
        f.write(line); f.flush()


def quat_rot(q, v):
    x, y, z, w = q
    return [(1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y - w * z) * v[1] + 2 * (x * z + w * y) * v[2],
            2 * (x * y + w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + 2 * (y * z - w * x) * v[2],
            2 * (x * z - w * y) * v[0] + 2 * (y * z + w * x) * v[1] + (1 - 2 * (x * x + y * y)) * v[2]]


def locate(box, state, cam_pitch, w, h, fov_deg=90.0, ground_z=0.0, terrain=None):
    """Ground position of a box. Nadir camera: ray through the box centre cast against the surface model.
    Forward camera: ray through the bottom of the box (ground contact) to the ground reference plane."""
    f = (w / 2) / math.tan(math.radians(fov_deg / 2))
    u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    q = state['orientation_xyzw']; p = state['position']
    if cam_pitch < -1.2 and terrain is not None:
        dx, dy, dz = 1.0, (u - w / 2) / f, (v - h / 2) / f
        ray = quat_rot(q, [math.cos(cam_pitch) * dx + math.sin(cam_pitch) * dz, dy, -math.sin(cam_pitch) * dx + math.cos(cam_pitch) * dz])
        import numpy as np
        ray = np.array(ray) / np.linalg.norm(ray)
        hit = terrain.raycast(np.array(p, float), ray)
        if hit is None:
            return None, None, None
        return [float(hit[0]), float(hit[1])], round(float(np.linalg.norm(hit - np.array(p))), 1), float(hit[2])
    vb = v + 0.5 * (box[3] - box[1])       # bottom of the box ~ ground contact
    dx, dy, dz = 1.0, (u - w / 2) / f, (vb - h / 2) / f
    ray = quat_rot(q, [math.cos(cam_pitch) * dx + math.sin(cam_pitch) * dz, dy, -math.sin(cam_pitch) * dx + math.cos(cam_pitch) * dz])
    if ray[2] <= 1e-3:
        return None, None, None
    t = (ground_z - p[2]) / ray[2]
    g = [p[0] + t * ray[0], p[1] + t * ray[1]]
    return g, round(math.hypot(g[0] - p[0], g[1] - p[1]), 1), ground_z


def load_dsm(path):
    d = json.load(open(path))
    x0, y0, step, n, z = d['x0'], d['y0'], d['step'], d['n'], d['z']

    def f(x, y):
        i, j = (x - x0) / step, (y - y0) / step
        if not (0 <= i <= n - 1 and 0 <= j <= n - 1):
            return None
        i0, j0 = min(int(i), n - 2), min(int(j), n - 2)
        a, b = i - i0, j - j0
        q = [z[i0][j0], z[i0 + 1][j0], z[i0][j0 + 1], z[i0 + 1][j0 + 1]]
        if any(v is None for v in q):
            return None
        return (1 - a) * (1 - b) * q[0] + a * (1 - b) * q[1] + (1 - a) * b * q[2] + a * b * q[3]
    return f


class EdgeWatch:
    """Edge perception: ground the watched phrase, filter with a 1B yes/no on the zoomed crop, locate.
    vlms: one 1B per drone (each drone has its own edge computer) or a single shared one."""
    def __init__(self, vlms, log, cam_pitch, terrain=None, ground_z=0.0, vehicles=None):
        self.log, self.cam_pitch, self.terrain, self.ground_z = log, cam_pitch, terrain, ground_z
        self.queries, self.frames, self.results, self.processed, self.far = {}, {}, [], [], []
        self.lock = threading.Lock(); self.stop = False
        self.gaps = {}
        vlms = vlms if isinstance(vlms, list) else [vlms]
        groups = [[v for k, v in enumerate(vehicles) if k % len(vlms) == i] for i in range(len(vlms))]
        self.threads = [threading.Thread(target=self._loop, args=(m, g), daemon=True) for m, g in zip(vlms, groups)]
        for th in self.threads:
            th.start()

    def set_query(self, v, phrase):
        with self.lock:
            if phrase:
                self.queries[v] = phrase
            else:
                self.queries.pop(v, None)

    def push(self, v, t, png, state):
        with self.lock:
            if v in self.queries:
                self.frames[v] = (t, png, state)

    def poll(self):
        with self.lock:
            out, self.results = self.results, []
        return out

    def _height(self, st):
        p = st['position']
        g = self.terrain(p[0], p[1]) if self.terrain is not None else None
        return (g if g is not None else self.ground_z) - p[2]

    def poll_far(self):
        with self.lock:
            out, self.far = self.far, []
        return out

    def poll_processed(self):
        with self.lock:
            out, self.processed = self.processed, []
        return out

    def _loop(self, vlm, mine):
        last = {}
        while not self.stop:
            busy = False
            for v in [q for q in list(self.queries) if q in mine]:
                with self.lock:
                    fr = self.frames.pop(v, None); phrase = self.queries.get(v)
                if fr is None or phrase is None:
                    continue
                busy = True
                t, png, st = fr
                img = Image.open(io.BytesIO(png)).convert('RGB')
                rec = {'drone': v, 'capture_t': round(t, 2), 'phrase': phrase, 'pos': r1(st['position']), 'steps': []}
                box, raw, lat = vlm.ground(img, phrase)
                rec['steps'].append({'stage': 'ground', 'raw': raw, 'lat': lat})
                if box is not None:
                    ok, raw2, lat2 = vlm.yesno(crop_zoom(img, box), phrase)
                    rec['steps'].append({'stage': 'verify_crop', 'raw': raw2, 'lat': lat2})
                    rec['bbox_px'] = [round(b) for b in box]
                    bw, bh = box[2] - box[0], box[3] - box[1]
                    if not ok and 12 <= max(bw, bh) <= 60:
                        ok = rec['verify_override'] = True     # small/far box: the 1B self-check is unreliable, let the cloud decide
                    if ok:
                        xy, rng, z = locate(box, st, self.cam_pitch, img.width, img.height,
                                            ground_z=self.ground_z, terrain=self.terrain)
                        long_px = max(box[2] - box[0], box[3] - box[1])
                        if (box[2] - box[0]) * (box[3] - box[1]) > 0.4 * img.width * img.height:
                            rec['result'] = 'box_too_large'          # the 1B boxed most of the frame: no usable crop
                        elif xy is not None and (self.cam_pitch > -1.2 and (rng > 40 or long_px < 16 or (long_px > 200 and rng > 12))
                                                 or self.cam_pitch <= -1.2 and (long_px < 10 or rng > 1.5 * self._height(st) + 5)):   # nadir: near the image centre only
                            rec.update(result='too_far_or_small', ground_xy=r1(xy), range_m=rng)
                            with self.lock:
                                self.far.append({'drone': v, 't': t, 'xy': xy, 'phrase': phrase, 'range_m': rng})
                        elif xy is not None:
                            rec.update(result='candidate', ground_xy=r1(xy), range_m=rng, est_z=round(z, 1))
                            crop = crop_zoom(img, box, min_side=96, out=320)
                            buf = io.BytesIO(); crop.save(buf, 'JPEG', quality=80)
                            with self.lock:
                                self.results.append({'drone': v, 't': t, 'xy': xy, 'z': z, 'bbox': box, 'w': img.width, 'h': img.height,
                                                     'crop': buf.getvalue(), 'phrase': phrase, 'range_m': rng})
                        else:
                            rec['result'] = 'above_horizon'
                    else:
                        rec['result'] = 'verify_failed'
                else:
                    rec['result'] = 'no_box'
                if v in last:
                    self.gaps.setdefault(v, []).append(round(time.time() - last[v], 2))
                last[v] = time.time()
                self.log(rec)
                with self.lock:
                    self.processed.append((v, t, st, phrase))
            if not busy:
                time.sleep(0.02)


def observe_retry(env, summary, tries=3, images=True):
    for k in range(tries):
        try:
            return env.observe(timeout=20, include_images=images)
        except TimeoutError:
            summary['observe_timeouts'] = summary.get('observe_timeouts', 0) + 1
            if k == tries - 1:
                raise


def run_round(args, cloud_backend, vlm, out):
    out.mkdir(parents=True, exist_ok=False); (out / 'maps').mkdir()
    case_path = f'benchmark/cases/{args.case}.json'
    cfg = case_cfg(args.case, json.loads(Path(case_path).read_text(encoding='utf-8-sig')))
    if args.limit_scale != 1:                      # longer time limit: runner cut-off, and the case deadline + task text if it has one
        cfg['limit_s'] = round(cfg['limit_s'] * args.limit_scale)
        if cfg.get('deadline_s'):
            old, new = cfg['deadline_s'], round(cfg['deadline_s'] * args.limit_scale)
            text = Path(case_path).read_text(encoding='utf8')
            assert f'"deadline_s": {old}' in text and f'{old} 秒' in text
            case_path = f'benchmark/cases/{args.case}_x{args.limit_scale:g}.json'
            Path(case_path).write_text(text.replace(f'"deadline_s": {old}', f'"deadline_s": {new}').replace(f'{old} 秒', f'{new} 秒'), encoding='utf8')
            cfg['deadline_s'], cfg['limit_s'] = new, new + 5
    if args.paraphrase:
        d = json.loads(Path(case_path).read_text(encoding='utf8'))
        d['initial_task']['input'][0]['message'] = PARA[args.case]['input']
        if 'text' in d['initial_task']:
            d['initial_task']['text'] = PARA[args.case]['input']
        for e, m in zip(d.get('events', []), PARA[args.case]['events']):
            e['message'] = m
        case_path = case_path.replace('.json', '_para.json')
        Path(case_path).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf8')
    case = load_case(case_path)
    cam_pitch = case['scene']['camera']['pitch_rad'] if isinstance(case['scene'], dict) else -0.18
    xc, yc, zc, gz = cfg['sat'] or SAT[cfg['map']]
    satcam = SatCam(xc, yc, zc, gz)
    map_base = map_cam = None
    env = BenchmarkEnv(case=case_path, port=args.port, gpu=args.gpu)
    files = {k: (out / f'{k}.jsonl').open('w', encoding='utf8') for k in ('decisions', 'edge', 'uplink', 'actions', 'attitude')}
    lock = threading.Lock()
    summary = {'case': args.case, 'variant': args.variant, 'edge_kind': args.edge_kind, 'planner': args.planner, 'rule_review': args.rule_review, 'rule_center': args.rule_center, 'memory': args.memory, 'paraphrase': args.paraphrase,
               'search_pattern': args.search_pattern, 'round_dir': str(out), 'limit_s': cfg['limit_s'], 'deadline_s': cfg.get('deadline_s')}
    t_wall = time.time()
    edge = cloud = recorder = None
    try:
        with env:
            initial = env.reset()
            if args.cam_pitch_deg is not None:               # viewpoint change: tilt every drone's camera via the gimbal API
                now = math.degrees(cam_pitch)
                for v in initial.vehicles:
                    if args.cam_pitch_deg != now:
                        env.rotate_camera(v, 'up' if args.cam_pitch_deg > now else 'down', abs(args.cam_pitch_deg - now))
                cam_pitch = math.radians(args.cam_pitch_deg)
                summary['cam_pitch_deg'] = args.cam_pitch_deg
            vehicles = list(initial.vehicles)
            homes = {v: list(initial.vehicles[v]['state']['position']) for v in vehicles}
            caps = {}
            for v in vehicles:
                c = initial.vehicles[v].get('capabilities') or {}
                cam = c.get('camera') or {}
                caps[v] = {k: c[k] for k in ('role', 'max_speed_mps', 'payload_capacity') if k in c}
                if cam:
                    caps[v]['camera'] = {'name': cam.get('name'), 'gimbal': bool((cam.get('gimbal') or {}).get('enabled'))}
            dsm = Terrain.load(cfg['dsm'])
            hx, hy = [h[0] for h in homes.values()], [h[1] for h in homes.values()]
            ground_ref = float(np.nanmedian(dsm.surface(np.linspace(min(hx) - 10, max(hx) + 10, 9)[:, None],
                                                     np.linspace(min(hy) - 10, max(hy) + 10, 9)[None, :])))   # typical surface around take-off
            area = cfg['area']
            cov = CoverageMap(area, cell=10.0, terrain=dsm, ground_ref=ground_ref, cam_pitch=cam_pitch)
            vmax = dict(cfg.get('vmax') or {})
            for v in vehicles:
                cap = (initial.vehicles[v].get('capabilities') or {}).get('max_speed_mps')
                if cap:
                    vmax[v] = cap
            agent5.TASK_POINTS.clear()               # public task-letter coordinates, for relative targets
            agent5.TASK_Z.clear()
            for i in initial.initial_input:
                for m in re.finditer(r'任务\s*([A-Z])\s*[：:][^（(\n]*?坐标\s*[（(]\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)(?:\s*,\s*(-?[\d.]+))?', i['message']):
                    agent5.TASK_POINTS[m.group(1)] = [float(m.group(2)), float(m.group(3))]
                    if m.group(4) is not None:                   # published target elevation (NED z of the object)
                        agent5.TASK_Z[m.group(1)] = float(m.group(4))
            ex = Executor5(vehicles, homes, cfg['cruise'], cov, vmax=vmax, imaging=cfg.get('imaging'), area=area,
                           deadline_s=None, terrain=dsm, ground_ref=ground_ref)
            ex.search_pattern = args.search_pattern
            hca_ctl = None
            if args.hca:                                      # hypothesis-coverage allocation for relative-location tasks
                import hca as hca_mod
                agent5.ROADS = agent5.ROADS or hca_mod.RoadMap()
                hca_ctl = hca_mod.HCA(ex, agent5.TASK_POINTS, agent5.ROADS, lambda r: jsonl(files['decisions'], r, lock))
                _describe = ex.describe
                ex.describe = lambda v: hca_ctl.describe(v) or _describe(v)
            summary['ground_ref'] = round(ground_ref, 2)
            edge = EdgeWatch(vlm, lambda r: jsonl(files['edge'], r, lock), cam_pitch, vehicles=vehicles,
                             terrain=dsm, ground_z=ground_ref)
            if args.planner == 'rule':
                from rule_planner import RuleCloud
                reviewer = Cloud4(cloud_backend, vehicles, args.variant, grid=50) if args.rule_review == '8b' else None
                cloud = RuleCloud(vlm[0], vehicles, cfg['area'], reviewer=reviewer)
                cloud.center_first = args.rule_center
            else:
                if args.hca:
                    agent5.enable_hca()
                cloud = Cloud4(cloud_backend, vehicles, args.variant, grid=50)
                summary['prompt_has_locate'] = 'locate' in cloud.system
            (out / 'reviews').mkdir(exist_ok=True)
            _submit_review = cloud.submit_review

            def submit_review(job):                  # keep every keyframe sent up for review (debugging, visualisation)
                c = job['candidate']
                tag = 'confirm' if c.get('confirm') else ('recall' if c.get('recall_id') else 'review')
                (out / 'reviews' / f"{job['time_s']:07.2f}_{job['robot']}_{tag}.jpg").write_bytes(job['jpg'])
                _submit_review(job)
            cloud.submit_review = submit_review
            memory = []           # every edge candidate: cat, xy, t, drone, crop, range_m, reviewed {desc: bool}
            recalled = set()      # descriptions already checked against memory
            recall_pending = {}   # recall id -> memory item
            recall_hits = []      # memory items that passed the recall review, waiting for a free drone
            far_clusters = []     # experience memory: repeated far sightings
            recorder = ObservationRecorder(out / 'video', fps=5)
            events, history, pending = [], [], ['任务开始']
            info = []             # things the cloud should know but that need no decision (found / confirmed / rejected)
            battery_rtl = set()   # drones on the battery failsafe: cloud commands other than return_home are ignored
            objects = []          # edge object memory: label, kind, xy, status, t, found_by
            review_pending = {}   # vehicle -> candidate
            confirm_wait = {}     # vehicle -> time the approach reached its standoff (close-range re-check pending)
            photo_crop = {}       # vehicle -> latest edge detection while photographing (close-range re-check of the photo)
            latest_det = {}       # vehicle -> latest edge detection (box, frame size, t) for image-based servoing
            tracks = {v: [] for v in vehicles}
            paused = False; event_t = None
            idle_since, idle_rep = {}, {}
            obs = observe_retry(env, summary)
            (out / 'satellite.png').write_bytes(obs.satellite['data'])
            while True:
                tick = time.time()
                try:
                    recorder.capture(obs)
                except Exception:
                    pass
                jsonl(files['attitude'], {'t': round(obs.time_s, 3), **{v: {'pos': r1(obs.vehicles[v]['state']['position']),
                      'yaw': round(math.degrees(yaw_of(obs.vehicles[v]['state']['orientation_xyzw'])), 1),
                      'collided': obs.vehicles[v]['state']['has_collided']} for v in vehicles}})
                for v in vehicles:
                    tracks[v].append(obs.vehicles[v]['state']['position'][:2])
                for e in obs.events:
                    events.append({'time_s': round(obs.time_s, 1), 'message': e['message']})
                    pending.append('收到新通知：' + e['message'])
                    if hca_ctl:
                        m = hca_ctl.on_notice(e['message'], obs)
                        if m:
                            info.append(m)
                    paused, event_t = (args.planner == 'cloud'), obs.time_s
                    print(f'[t={obs.time_s:6.1f}] EVENT {e["message"][:50]}', flush=True)
                if obs.done or obs.time_s >= cfg['limit_s']:
                    break
                if cfg.get('must_return'):                   # battery failsafe (RTL) from the public remaining flight time
                    for v in vehicles:
                        stt = obs.vehicles[v]['state']
                        st = stt['position']
                        left = stt.get('remaining_flight_time_s')
                        if left is None:
                            left = cfg['limit_s'] - 5 - obs.time_s
                        need = math.dist(st[:2], homes[v][:2]) / (0.8 * min(cfg['cruise'], ex.vmax.get(v, 99))) + 25
                        if v not in battery_rtl and stt.get('operational', True) and left < need:
                            battery_rtl.add(v)
                            ex.set({v: {'skill': 'return_home'}}, obs)
                            pending.append(f'{v}：剩余时间只够返航，执行器已自动返航（电量保护）')
                            jsonl(files['decisions'], {'type': 'executor', 'robot': v, 'task_time_s': round(obs.time_s, 2), 'message': 'battery RTL'})
                            print(f'[t={obs.time_s:6.1f}] executor {v}: battery RTL', flush=True)
                for v in vehicles:
                    s = ex.skills[v]
                    watching = s.get('look_for_en') if s['skill'] in ('route', 'search') else (s['route'].get('look_for_en') if s['skill'] in ('approach', 'photograph') else None)
                    edge.set_query(v, watching)
                    if watching:
                        edge.push(v, obs.time_s, next(iter(obs.vehicles[v]['images'].values()))['data'], obs.vehicles[v]['state'])
                for fr in edge.poll_far():                 # experience memory: far / tiny sightings are suspects
                    if args.memory and cfg['area'] and ex.skills[fr['drone']]['skill'] == 'search':
                        (ax0, ax1), (ay0, ay1) = cfg['area']
                        if ax0 <= fr['xy'][0] <= ax1 and ay0 <= fr['xy'][1] <= ay1 and not any(
                                o['status'] in ('rejected_close', 'photographed') and math.dist(o['xy'], fr['xy']) < 8 for o in objects):
                            # a far sighting becomes a suspect only when it repeats (2 frames within 8 m): single far boxes are mostly noise
                            cl = next((c for c in far_clusters if c['cat'] == fr['phrase'] and math.dist(c['xy'], fr['xy']) < 8), None)
                            if cl is None:
                                far_clusters.append({'cat': fr['phrase'], 'xy': list(fr['xy']), 'n': 1, 'ts': [fr['t']]})
                            elif fr['t'] - cl['ts'][-1] > 0.5:
                                cl['n'] += 1; cl['ts'].append(fr['t'])
                                cl['xy'] = [(cl['xy'][0] + fr['xy'][0]) / 2, (cl['xy'][1] + fr['xy'][1]) / 2]
                                if cl['n'] == 2 and sum(1 for q in ex.suspects if q['open']) < 4:
                                    ex.add_suspect(fr['phrase'], cl['xy'], obs.time_s, f"seen twice from afar ({fr['range_m']:.0f} m)", max_visits=1)
                for t0, ev, q in ex.memory_log:
                    jsonl(files['decisions'], {'type': 'memory', 'task_time_s': round(t0, 2), 'event': ev, 'suspect': q})
                ex.memory_log.clear()
                for v, t0, st0, phrase in edge.poll_processed():
                    cov.mark(phrase, st0, t0)
                    g = edge.gaps.get(v, [])[-8:]
                    if g:
                        ex.edge_rate[v] = 1.0 / max(0.5, sum(g) / len(g))
                for det in edge.poll():
                    v = det['drone']
                    mem = next((m for m in memory if m['cat'] == det['phrase'] and math.dist(m['xy'], det['xy']) <= 6), None)
                    if mem is None:
                        mem = {'id': len(memory), 'cat': det['phrase'], 'reviewed': {}}
                        memory.append(mem)
                    if mem.get('range_m') is None or det['range_m'] <= mem['range_m'] + 3:     # keep the closest view
                        mem.update(xy=list(det['xy']), t=det['t'], drone=v, crop=det['crop'], range_m=det['range_m'], bbox=det['bbox'])
                    det['mem'] = mem
                    latest_det[v] = {'t': det['t'], 'bbox': det['bbox'], 'w': det['w'], 'h': det['h'], 'xy': det['xy'], 'range_m': det['range_m']}
                    s = ex.skills[v]
                    if s['skill'] == 'photograph':
                        photo_crop[v] = det
                        continue
                    if s['skill'] == 'approach' and math.dist(det['xy'], s['target']) <= 12:
                        ex.refine(v, det['xy'], det['range_m'], det['t'])
                    if v in confirm_wait and s['skill'] == 'approach' and v not in review_pending \
                            and math.dist(det['xy'], s['target']) <= 10:
                        det['confirm'] = True
                        review_pending[v] = det
                        jsonl(files['uplink'], {'task_time_s': round(obs.time_s, 2), 'bytes': 0, 'keyframe_bytes': len(det['crop']),
                                                'purpose': 'close-range confirm', 'reports': []})
                        cloud.submit_review({'robot': v, 'time_s': obs.time_s, 'jpg': det['crop'], 'desc': s['route']['look_for'],
                                             'candidate': {'xy': r1(det['xy']), 'range_m': det['range_m'], 'bbox': [round(b) for b in det['bbox']],
                                                           'confirm': True}})
                        continue
                    alt = s['skill'] == 'approach' and not s.get('confirmed') and math.dist(det['xy'], s['target']) > 6 and det['range_m'] < 20
                    if alt:                                       # another candidate seen while inspecting: review it too
                        s = dict(s['route'])
                    if s['skill'] not in ('route', 'search') or not s.get('look_for') or v in review_pending:
                        continue
                    if any(ex.skills[w]['skill'] == 'approach' and ex.skills[w]['route'].get('look_for') == s['look_for']
                           and math.dist(ex.skills[w]['target'][:2], det['xy']) <= 15 for w in vehicles if w != v):
                        continue                                  # the other drone is already inspecting this one
                    near = [o for o in objects if math.dist(o['xy'], det['xy']) <= 8 and o['desc'] == s['look_for']
                            and (o['status'] in ('confirmed', 'photographed', 'rejected_close', 'photo_checking') or obs.time_s - o['t'] < 60)]
                    if near:
                        continue
                    review_pending[v] = det
                    if ex.skills[v]['skill'] == 'search':
                        ex.hold_until[v] = obs.time_s + 6.0          # stop and wait for the verdict instead of flying away
                    jsonl(files['uplink'], {'task_time_s': round(obs.time_s, 2), 'bytes': 0, 'keyframe_bytes': len(det['crop']),
                                            'purpose': 'candidate review', 'reports': []})
                    cloud.submit_review({'robot': v, 'time_s': obs.time_s, 'jpg': det['crop'], 'desc': s['look_for'],
                                         'lenient': s.get('on_found') == 'photograph' or det['range_m'] > 20, 'down': cov.down,   # a strict close-range check follows
                                         'candidate': {'xy': r1(det['xy']), 'range_m': det['range_m'], 'bbox': [round(b) for b in det['bbox']]}})
                for rec in cloud.poll():
                    if rec.get('type') == 'map_read':
                        rec['applied_task_time_s'] = round(obs.time_s, 2)
                        for v in vehicles:                    # the cloud's own map reading becomes the search priorities
                            if ex.skills[v]['skill'] == 'search' and not ex.skills[v].get('priority') and rec['points']:
                                ex.skills[v]['priority'] = [q['xy'] for q in rec['points']]
                                ex.skills[v]['goal'] = None
                        jsonl(files['decisions'], rec)
                        print(f"[t={obs.time_s:6.1f}] map read: {len(rec['points'])} points in {rec.get('latency_s')} s", flush=True)
                        continue
                    if rec.get('type') == 'review' and rec['candidate'].get('hca_cluster') is not None:
                        rec['applied_task_time_s'] = round(obs.time_s, 2)
                        m = hca_ctl.on_review(rec, obs, obs.time_s) if hca_ctl else None
                        rec['note'] = m
                        if m:
                            pending.append(m)
                        jsonl(files['decisions'], rec)
                        print(f"[t={obs.time_s:6.1f}] hca check {rec['robot']} accept={rec['accept']} -> {m}", flush=True)
                        continue
                    if rec.get('type') == 'review' and rec['candidate'].get('recall_id') is not None:
                        m = recall_pending.pop(rec['candidate']['recall_id'], None)
                        rec['applied_task_time_s'] = round(obs.time_s, 2)
                        desc = rec['desc']
                        if m is not None:
                            m['reviewed'][desc] = rec['accept']
                            objects.append({'label': desc, 'desc': desc, 'kind': 'target', 'xy': list(m['xy']), 'z': 0.0,
                                            'status': 'confirmed' if rec['accept'] else 'rejected', 't': obs.time_s, 'found_by': m['drone']})
                            if rec['accept']:
                                objects[-1]['status'] = 'recalled'                   # dispatched one at a time below
                                recall_hits.append({'desc': desc, 'mem': m, 'obj': objects[-1]})
                                rec['note'] = 'recall hit (queued)'
                        jsonl(files['decisions'], rec)
                        print(f"[t={obs.time_s:6.1f}] recall review accept={rec['accept']} {rec['candidate']} -> {rec.get('note')}", flush=True)
                        continue
                    if rec.get('type') == 'review':
                        v = rec['robot']; det = review_pending.pop(v, None)
                        ex.hold_until.pop(v, None)
                        rec['applied_task_time_s'] = round(obs.time_s, 2)
                        if det is not None and det.get('mem') is not None and not det.get('confirm') and not det.get('photo_check'):
                            det['mem']['reviewed'][rec['desc']] = rec['accept']
                        s = ex.skills[v]
                        if det is not None and det.get('photo_check'):
                            obj = det['obj']
                            obj['status'] = 'photographed' if rec['accept'] else 'rejected_close'
                            rec['note'] = 'photo confirmed' if rec['accept'] else 'photo rejected (not the target)'
                            n = sum(1 for o in objects if o['status'] == 'photographed')
                            pending.append(f"{v}：在 {r1(obj['xy'])} 低空拍到的候选经近距离复核" +
                                           (f"确认是「{rec['desc']}」（已确认拍到 {n} 个）" if rec['accept'] else f"不是「{rec['desc']}」，不计入"))
                        elif det is not None and det.get('confirm'):
                            tgt = s.get('target', det['xy'])
                            obj = min([o for o in objects if o['found_by'] == v and o['status'] == 'confirmed'] or [None],
                                      key=lambda o: math.dist(o['xy'], tgt) if o else 0)
                            if rec['accept']:
                                confirm_wait.pop(v, None)
                                if s['skill'] == 'approach':
                                    ex.confirmed(v, det['xy'])
                                rec['note'] = 'close-range confirmed'
                                info.append(f"{v}：已抵近目标 {r1(tgt)}，近距离复核再次确认，持续对准中")
                            else:                          # keep inspecting until the inspection window ends (or 3 rejections)
                                s['rejects'] = s.get('rejects', 0) + 1
                                rec['note'] = f"close-range rejected ({s['rejects']})"
                                if s['rejects'] >= 3 and s['skill'] == 'approach':
                                    confirm_wait.pop(v, None)
                                    if obj:
                                        obj['status'] = 'rejected_close'
                                    ex.skills[v] = s['route']; ex.hovering.discard(v)
                                    rec['note'] += ' -> resume route'
                                    info.append(f"{v}：抵近后近距离复核三次否定了 {r1(tgt)} 处的候选（不是目标），已恢复原航线继续搜索")
                        elif det is not None:
                            desc = rec['desc']

                            objects.append({'label': desc, 'desc': desc, 'kind': 'target', 'xy': list(det['xy']), 'z': det['z'],
                                            'status': 'confirmed' if rec['accept'] else 'rejected', 't': obs.time_s, 'found_by': v})
                            if rec['accept'] and s['skill'] == 'approach' and s['route'].get('look_for') == desc and not s.get('confirmed'):
                                ex.skills[v] = s['route']                 # better match found while inspecting: switch to it
                                confirm_wait.pop(v, None)
                                rec['note'] = 'retarget ' + ex.found(v, list(det['xy']), obs)
                            elif rec['accept'] and s['skill'] in ('route', 'search') and s.get('look_for') == desc:
                                rec['note'] = ex.found(v, list(det['xy']), obs)
                                info.append(f"{v} 找到并经复核确认「{desc}」，位置约 {r1(det['xy'])}，已转为 {rec['note']}")
                        jsonl(files['decisions'], rec)
                        print(f"[t={obs.time_s:6.1f}] review {v} accept={rec['accept']} {rec['candidate']} -> {rec.get('note')}", flush=True)
                        continue
                    loc = rec['skills'].pop('__locate__', None)
                    if hca_ctl:
                        for v in rec['skills']:
                            hca_ctl.release(v)
                    dropped = [v for v in rec['skills'] if v in battery_rtl and rec['skills'][v]['skill'] != 'return_home']
                    for v in dropped:
                        rec['skills'].pop(v)
                    if dropped:
                        rec['dropped_by_failsafe'] = dropped
                    ex.set(rec['skills'], obs)
                    if hca_ctl:
                        m = hca_ctl.reallocate(obs, set(battery_rtl) | set(rec['skills']), obs.time_s)
                        if m:
                            info.append(m)
                            print(f"[t={obs.time_s:6.1f}] HCA {m}", flush=True)
                    if loc is not None and hca_ctl:
                        msg, hrec = hca_ctl.start(loc, obs, set(battery_rtl) | set(rec['skills']), obs.time_s, rec['request_task_time_s'])
                        rec['hca'] = hrec
                        info.append(msg)
                        print(f"[t={obs.time_s:6.1f}] HCA {msg}", flush=True)
                    for v, sk in rec['skills'].items():
                        if sk['skill'] == 'search' and not sk.get('priority') and cloud.map_points:
                            ex.skills[v]['priority'] = [q['xy'] for q in cloud.map_points]     # the cloud's own map reading
                        if sk['skill'] == 'search' and sk['look_for'] not in recalled:      # new description: check memory first
                            recalled.add(sk['look_for'])
                            done = [o['xy'] for o in objects if o['desc'] == sk['look_for']]
                            todo = [m for m in memory if m['cat'] == sk['look_for_en'] and sk['look_for'] not in m['reviewed']
                                    and m['id'] not in [x['id'] for x in recall_pending.values()]
                                    and not any(math.dist(m['xy'], q) <= 8 for q in done)]
                            todo.sort(key=lambda m: min(math.dist(m['xy'], obs.vehicles[w]['state']['position'][:2]) for w in vehicles))
                            if args.memory:                   # only seen from afar so far: worth a closer look under the new description
                                far_seen = [m for m in memory if m['cat'] == sk['look_for_en'] and (m.get('range_m') or 0) > 20
                                            and not any(math.dist(m['xy'], q) <= 8 for q in done)]
                                far_seen.sort(key=lambda m: min(math.dist(m['xy'], obs.vehicles[w]['state']['position'][:2]) for w in vehicles))
                                for m in far_seen[:4]:
                                    ex.add_suspect(m['cat'], m['xy'], obs.time_s, 'seen only from afar before the description changed', max_visits=1)
                            for m in todo[:10]:
                                rid = f"r{m['id']}_{len(recalled)}"
                                recall_pending[rid] = m
                                jsonl(files['uplink'], {'task_time_s': round(obs.time_s, 2), 'bytes': 0, 'keyframe_bytes': 0,
                                                        'purpose': 'memory recall (crop already uplinked)', 'reports': []})
                                cloud.submit_review({'robot': m['drone'], 'time_s': obs.time_s, 'jpg': m['crop'], 'desc': sk['look_for'],
                                                     'lenient': sk['on_found'] == 'photograph', 'down': cov.down,   # recall: best view we have, judge strictly
                                                     'candidate': {'xy': r1(m['xy']), 'range_m': m['range_m'], 'recall_id': rid,
                                                                   'seen_t': round(m['t'], 1)}})
                    if paused and rec['request_task_time_s'] + 0.01 >= (event_t or 0):
                        paused = False
                    rec['applied_task_time_s'] = round(obs.time_s, 2)
                    rec['skills_after'] = {v: ex.describe(v) for v in vehicles}
                    rec['skill_text'] = {v: skill_text4(rec['skills'][v]) for v in rec['skills']}
                    history.append({'t': rec['applied_task_time_s'], 'calls': rec['attempts'][-1].get('calls'), 'reason': rec['reason']})
                    jsonl(files['decisions'], rec)
                    print(f"[t={obs.time_s:6.1f}] cloud c{rec['decision']} ({rec['trigger'][:30]}): {rec['skill_text']} | {rec['reason']}", flush=True)
                for hit in list(recall_hits):     # one investigation per description at a time; the other drone keeps searching
                    desc = hit['desc']
                    busy = [w for w in vehicles if ex.skills[w]['skill'] in ('approach', 'photograph') and ex.skills[w]['route'].get('look_for') == desc]
                    hunters = [w for w in vehicles if ex.skills[w]['skill'] in ('search', 'route') and ex.skills[w].get('look_for') == desc]
                    if busy or not hunters or paused:
                        continue
                    recall_hits.remove(hit)
                    m = hit['mem']
                    w = min(hunters, key=lambda w: math.dist(obs.vehicles[w]['state']['position'][:2], m['xy']))
                    hit['obj'].update(status='confirmed', found_by=w)
                    note = ex.found(w, list(m['xy']), obs)
                    info.append(f"记忆召回：{m['drone']} 在 t={m['t']:.0f}s 看到过的候选 {r1(m['xy'])} 初步符合「{desc}」，已派 {w} 前往（{note}）")
                    jsonl(files['decisions'], {'type': 'executor', 'robot': w, 'task_time_s': round(obs.time_s, 2), 'message': f'recall dispatch {r1(m["xy"])} {note}'})
                    print(f"[t={obs.time_s:6.1f}] recall dispatch {w} -> {r1(m['xy'])} {note}", flush=True)
                if hca_ctl:
                    for job in hca_ctl.checks(obs, obs.time_s):
                        cloud.submit_review(job)
                acts, evs = ex.actions(obs, latest_det)
                if paused:                                  # notification: stop drones that are searching until re-planned
                    for v in vehicles:
                        if ex.skills[v]['skill'] in ('search', 'route', 'goto', 'cover'):
                            acts[v] = {'type': 'Hover'}
                for v in vehicles:
                    if not obs.vehicles[v]['state'].get('operational', True):
                        acts.pop(v, None)
                for t0, v, msg in ex.notes:
                    jsonl(files['decisions'], {'type': 'executor', 'robot': v, 'task_time_s': round(t0, 2), 'message': msg})
                    print(f'[t={t0:6.1f}] executor {v}: {msg}', flush=True)
                ex.notes.clear()
                for v, t0 in list(confirm_wait.items()):
                    s = ex.skills[v]
                    if s['skill'] != 'approach':
                        confirm_wait.pop(v)
                    elif obs.time_s - t0 > 35 and v not in review_pending:
                        confirm_wait.pop(v)
                        for o in objects:
                            if o['found_by'] == v and o['status'] == 'confirmed' and math.dist(o['xy'], s['target']) <= 1:
                                o['status'] = 'rejected_close'
                        ex.skills[v] = s['route']; ex.hovering.discard(v)
                        info.append(f"{v}：抵近 {r1(s['target'])} 后 35 秒的近距离环绕检查中没有确认目标，已恢复原航线继续搜索")
                for v, msg in evs:
                    s = ex.skills[v]
                    if msg.startswith('已抵近目标') and s['skill'] == 'approach':
                        confirm_wait[v] = obs.time_s
                        continue
                    if msg.startswith('已在目标') and s['skill'] == 'photograph':
                        cand = [o for o in objects if o['status'] == 'confirmed' and o['found_by'] == v]
                        pc = photo_crop.pop(v, None)
                        if cand:
                            obj = min(cand, key=lambda o: math.dist(o['xy'], s['target']))
                            obj['status'] = 'photographed'
                            if pc is not None and obs.time_s - pc['t'] < 6 and v not in review_pending:
                                obj['status'] = 'photo_checking'
                                review_pending[v] = dict(pc, photo_check=True, obj=obj)
                                jsonl(files['uplink'], {'task_time_s': round(obs.time_s, 2), 'bytes': 0, 'keyframe_bytes': len(pc['crop']),
                                                        'purpose': 'photo confirm', 'reports': []})
                                cloud.submit_review({'robot': v, 'time_s': obs.time_s, 'jpg': pc['crop'], 'desc': s['route']['look_for'],
                                                     'candidate': {'xy': r1(pc['xy']), 'range_m': pc['range_m'],
                                                                   'bbox': [round(b) for b in pc['bbox']], 'confirm': True}})
                                continue                # the cloud hears about this photo once the re-check is back
                    (info if msg.startswith(('40 s', '50 s', '下降拍照时发生碰撞')) else pending).append(f'{v}：{msg}')
                for v in vehicles:
                    if not history or not ex.idle(v):          # watchdog only after the first plan took effect
                        idle_since.pop(v, None); idle_rep.pop(v, None); continue
                    idle_since.setdefault(v, obs.time_s)
                    if obs.time_s - idle_since[v] >= args.idle_s and not idle_rep.get(v):
                        idle_rep[v] = True
                        pending.append(f'{v} 已空闲悬停 {obs.time_s - idle_since[v]:.0f} 秒，任务尚未结束')
                if args.planner == 'fixed':           # baseline: apply the script once, never re-plan
                    if not history:
                        ex.set({v: dict(k) for v, k in FIXED[args.case].items()}, obs)
                        history.append({'t': round(obs.time_s, 2), 'calls': 'fixed script'})
                        jsonl(files['decisions'], {'type': 'fixed', 'task_time_s': round(obs.time_s, 2), 'skills': FIXED[args.case]})
                        print(f'[t={obs.time_s:6.1f}] fixed script applied', flush=True)
                    n_req = FIXED_RETURN_AFTER.get(args.case)
                    if n_req and not getattr(ex, 'script_done', False) and sum(1 for o in objects if o['status'] == 'photographed') >= n_req:
                        ex.script_done = True
                        ex.set({v: {'skill': 'return_home'} for v in vehicles if v not in battery_rtl}, obs)
                    pending, info = [], []
                if pending and cloud.idle():
                    reports = []
                    for v in vehicles:
                        st = obs.vehicles[v]['state']
                        s = ex.skills[v]
                        reports.append({'drone': v, 't': round(obs.time_s, 1), 'pos': r1(st['position']),
                                        'heading_deg': round(math.degrees(yaw_of(st['orientation_xyzw']))),
                                        'speed_mps': round(math.hypot(*st['velocity'][:2]), 1), 'collided': st['has_collided'],
                                        **({'agl_m': round(dsm(*st['position'][:2]) - st['position'][2], 1)} if dsm and dsm(*st['position'][:2]) is not None else {}),
                                        'remaining_s': (round(st['remaining_flight_time_s']) if st.get('remaining_flight_time_s') is not None else None),
                                        'operational': st.get('operational', True),
                                        **({'payload': st['payload']} if st.get('payload') else {}),
                                        **({'capabilities': caps[v]} if caps.get(v) else {}),
                                        'skill': ex.describe(v),
                                        'watching': (s.get('look_for') if s['skill'] in ('route', 'search') else None),
                                        'objects': [{'label': o['label'], 'xy': r1(o['xy']), 'status': o['status'],
                                                     'range_m': round(math.dist(o['xy'], st['position'][:2]), 1),
                                                     'seen_ago_s': round(obs.time_s - o['t'], 1)} for o in objects
                                                    if o['found_by'] == v and o['status'] != 'rejected']})
                    if obs.coverage:
                        reports.append({'coverage': {k: (round(v, 3) if isinstance(v, float) else v) for k, v in obs.coverage.items()
                                                     if not isinstance(v, (list, dict))}})
                    nbytes = sum(len(json.dumps(r, ensure_ascii=False).encode()) for r in reports)
                    map_jpg = None
                    if args.variant == 'json+map':
                        routes = {v: (ex.skills[v]['waypoints'][ex.skills[v]['i']:] if ex.skills[v]['skill'] == 'route'
                                      else ([ex.skills[v]['goal']] if ex.skills[v]['skill'] == 'search' and ex.skills[v].get('goal') else [])) for v in vehicles}
                        objs = [{'label': o['label'][:10] + ('(已拍)' if o['status'] == 'photographed' else ''), 'xy': o['xy']}
                                for o in objects if o['status'] != 'rejected']
                        if map_base is None:
                            sat_png = obs.satellite['data'] if obs.satellite else (out / 'satellite.png').read_bytes()
                            if float(np.subtract(*np.nanpercentile(dsm.z, [75, 25]))) > 10:   # rugged terrain: true orthophoto so the grid labels are right everywhere
                                (ax0, ax1), (ay0, ay1) = cfg['area']
                                map_cam = OrthoCam(ax0, ax1, ay0, ay1)
                                map_base = orthorectify(sat_png, satcam, json.load(open(cfg['dsm'])), map_cam)
                                (out / 'orthophoto.png').write_bytes(map_base)
                            else:
                                map_cam, map_base = satcam, sat_png
                        map_jpg = render_cloud_map(map_base,
                                                   map_cam, {v: tracks[v][::3] for v in vehicles}, homes, objs, routes,
                                                   {v: obs.vehicles[v]['state'] for v in vehicles})
                        (out / 'maps' / f'map_t{obs.time_s:06.1f}.jpg').write_bytes(map_jpg)
                    jsonl(files['uplink'], {'task_time_s': round(obs.time_s, 2), 'bytes': nbytes,
                                            'map_bytes': len(map_jpg) if map_jpg else 0, 'reports': reports})
                    tally = {}
                    for o in objects:
                        if o['status'] in ('confirmed', 'photographed'):
                            tally.setdefault(o['desc'], {'confirmed': 0, 'photographed': 0})[o['status']] += 1
                    cloud.submit({'tally': tally, 'trigger': '；'.join(pending) + (('。期间的情况（执行器已自动处理）：' + '；'.join(info)) if info else ''), 'time_s': obs.time_s, 'initial': [i['message'] for i in initial.initial_input], 'area': cfg['area'], 'terrain': cov.down, 'cruise': cfg['cruise'], 'map_cam': map_cam, 'deadline_s': cfg.get('deadline_s'),
                                  'events': list(events), 'homes': homes, 'reports': reports, 'history': list(history),
                                  'uplink_bytes': nbytes, 'map_jpg': map_jpg})
                    pending, info = [], []
                if acts:
                    try:
                        ids = env.act(acts)
                    except Exception as err:                 # noqa: BLE001 - e.g. Deliver out of range: retry the approach
                        jsonl(files['decisions'], {'type': 'executor', 'task_time_s': round(obs.time_s, 2), 'message': f'act rejected: {err}'})
                        print(f'[t={obs.time_s:6.1f}] act rejected: {err}', flush=True)
                        for v, a in acts.items():
                            if a.get('type') == 'Deliver' and ex.skills[v]['skill'] == 'deliver':
                                ex.skills[v]['phase'] = 'go'
                        acts = {v: a for v, a in acts.items() if a.get('type') != 'Deliver'}
                        ids = env.act(acts) if acts else None
                    jsonl(files['actions'], {'task_time_s': round(obs.time_s, 3), 'actions': acts})
                time.sleep(max(0.0, 0.2 - (time.time() - tick)))
                obs = observe_retry(env, summary)
            report = env.result()
            summary.update(success=bool(report.get('success')), task_time_s=round(obs.time_s, 2), evaluator_report=report,
                           final={v: r1(obs.vehicles[v]['state']['position']) for v in vehicles}, homes=homes,
                           objects=objects, memory=[{k: m.get(k) for k in ('id', 'cat', 'xy', 't', 'drone', 'range_m', 'reviewed')} for m in memory],
                           coverage={c: round(cov.coverage(c, cfg['area']), 3) for c in cov.seen}, suspects=ex.suspects, edge_gap_s={v: round(sum(g) / len(g), 2) for v, g in edge.gaps.items() if g})
    except Exception as e:
        summary.update(success=False, error=f'{type(e).__name__}: {e}')
        raise
    finally:
        if edge is not None:
            edge.stop = True
            for th in edge.threads:
                th.join(timeout=10)
        if cloud is not None:
            cloud.close()
        for f in files.values():
            f.close()
        if recorder is not None:
            try:
                recorder.close()
            except Exception as e:
                summary['recorder_error'] = str(e)
        for v in ('Drone_1', 'Drone_2'):
            shutil.rmtree(out / 'video' / v, ignore_errors=True)       # keep the mp4s, drop per-frame PNGs
        summary['wall_s'] = round(time.time() - t_wall, 1)
        (out / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding='utf8')
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case', required=True, help='case file name under benchmark/cases (without .json)')
    p.add_argument('--variant', choices=['json', 'json+map'], required=True)
    p.add_argument('--rounds', type=int, default=1)
    p.add_argument('--port', type=int, default=41460)
    p.add_argument('--gpu', type=int, default=3)
    p.add_argument('--cloud-model', default='/data/wrp/models/Qwen3-VL-8B-Instruct')
    p.add_argument('--edge-model', default='/data/wrp/models/InternVL3_5-1B-HF')
    p.add_argument('--cloud-url', help='OpenAI-compatible server (vLLM); --cloud-model is then the served model name')
    p.add_argument('--cloud-device', default='cuda:0')
    p.add_argument('--edge-device', default='cuda:1')
    p.add_argument('--edge-kind', choices=['internvl1b', 'qwen8b'], default='internvl1b',
                   help='qwen8b: Qwen3-VL-8B as the edge detector (one instance shared by both drones)')
    p.add_argument('--planner', choices=['cloud', 'fixed', 'rule'], default='cloud',
                   help='fixed = hand-written script; rule = keyword/if-else planner + 1B recognition, no large model')
    p.add_argument('--paraphrase', action='store_true', help='use the paraphrased task / notification texts (PARA)')
    p.add_argument('--rule-review', choices=['1b', '8b'], default='1b', help='rule planner: candidate review model')
    p.add_argument('--rule-center', action='store_true', help='rule planner: search the centre of the area first')
    p.add_argument('--memory', action='store_true', help='experience memory: re-visit suspected targets')
    p.add_argument('--search-pattern', choices=['greedy', 'sweep'], default='greedy', help='executor search route')
    p.add_argument('--share-edge-model', action='store_true', help='qwen8b edge reuses the cloud model instance')
    p.add_argument('--idle-s', type=float, default=15.0)
    p.add_argument('--edge-per-drone', type=int, default=1, help='1 = one 1B instance per drone (default), 0 = one shared 1B')
    p.add_argument('--limit-scale', type=float, default=1.0, help='multiply the time limit (and the case deadline, if any)')
    p.add_argument('--hca', action='store_true', help='locate skill: multi-reading coverage + deadline/interruption-aware allocation')
    p.add_argument('--cam-pitch-deg', type=float, help='tilt the drone camera to this pitch after reset (e.g. -45; -90 = nadir)')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.cloud_url:                                   # e.g. Qwen3.8-27B served by vLLM
        from vllm_backend import OpenAIBackend
        backend = OpenAIBackend(a.cloud_url, a.cloud_model)
    else:
        backend = None if (a.planner == "rule" and a.rule_review == '1b') else QwenBackend(a.cloud_model, device=a.cloud_device)
    if a.edge_kind == 'qwen8b':
        from edge_qwen import SHARED_LOCK, QwenEdge
        if a.share_edge_model:                      # one copy of the 8B serves cloud and edge (GPU memory is short)
            vlm = [QwenEdge(share=backend)]
            _chat = backend.chat

            def locked_chat(*x, **k):
                with SHARED_LOCK:
                    return _chat(*x, **k)
            backend.chat = locked_chat
        else:
            vlm = [QwenEdge(a.cloud_model, device=a.edge_device)]
    else:
        vlm = [EdgeVLM(a.edge_model, device=a.edge_device, fast=True) for _ in range(a.edge_per_drone and 2 or 1)]
    for k in range(a.rounds):
        for attempt in range(3):                   # simulator glitches (empty camera frame, RPC timeout): restart and retry
            try:
                s = run_round(a, backend, vlm, a.output / f'round_{k + 1:02d}')
                break
            except (RuntimeError, TimeoutError) as e:
                print(f'round {k + 1} attempt {attempt + 1} failed: {type(e).__name__}: {e}; restarting the simulator', flush=True)
                import subprocess
                for m in ('Town01', 'TropicalIsland'):
                    subprocess.run([sys.executable, 'scripts/launch_town01.py', '--map', m, '--stop', '--port', str(a.port), '--gpu', str(a.gpu)],
                                   capture_output=True)
                shutil.move(str(a.output / f'round_{k + 1:02d}'), str(a.output / f'failed_round_{k + 1:02d}_{attempt + 1}'))
        else:
            continue
        print(json.dumps({x: s.get(x) for x in ('case', 'variant', 'success', 'task_time_s', 'wall_s', 'error')}
                         | {'points': (s.get('evaluator_report') or {}).get('success_points'),
                            'photos': list(((s.get('evaluator_report') or {}).get('photos') or {}).keys())}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
