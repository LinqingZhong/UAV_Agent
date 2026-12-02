"""HCA: hypothesis-coverage allocation for language-described, time-critical observation tasks.

The cloud model only translates the description into a few candidate readings
    {"from": <task letter>, "dir": 北|南|东|西, "dist": m, "along": "road"|"straight", "p": prob}
and the executor does the rest deterministically:
  1. resolve   - each reading is walked along the road network from the anchor task point; a reading whose walk
                 cannot follow a road in the stated direction, or ends off-road, is down-weighted (map consistency);
  2. cover     - observation points are chosen so that one nadir hover images every reading within COVER_R
                 (inside the frame and the imaging-range limit), merging nearby readings into one cluster;
  3. allocate  - drones x clusters are enumerated; a cluster counts only if the drone arrives with dwell time left
                 before the deadline (and keeps a battery reserve); interrupting a drone costs the observation progress
                 it would lose; the best total covered probability minus interruption cost wins;
  4. confirm   - each hovering drone's frame (centre crop, enlarged) is checked by the cloud VLM ("is <desc> visible?").
                 Answers update a posterior over clusters with a calibrated sensor model (TPR / FPR measured from logs):
                 posterior >= CONFIRM_P -> confirmed, the other drones are released and their interrupted skills restored;
                 posterior < LEAVE_P and a reachable cluster with a higher posterior exists -> the drone moves on;
                 otherwise it keeps observing (leaving would gain nothing).
"""
import copy
import itertools
import json
import math
import re
from pathlib import Path

from agent3 import PlanError, finite, r1

COVER_R = 4.5              # m: at the normal 18 m hover, readings within this radius stay well inside the frame
COVER_R_HIGH, H_HIGH = 7.0, 22.0
TPR, FPR = 0.48, 0.03      # P(VLM says yes | target in view), P(yes | not there): measured on 61 logged checks
CONFIRM_P, LEAVE_P = 0.9, 0.15   # wider cluster: hover at 22 m (slant range 23 m < 25 m limit) to keep every reading in view
DIRS = {'北': (1.0, 0.0), '南': (-1.0, 0.0), '东': (0.0, 1.0), '西': (0.0, -1.0)}
NET_FILE = 'benchmark/cases/town01_car_cross_bridge.json'      # Town01 road centre-lines (map layer)


# ------------------------------------------------------------------ 1. resolve readings on the road map
class RoadMap:
    def __init__(self, path=NET_FILE):
        self.segs = []
        try:
            net = json.loads(Path(path).read_text(encoding='utf8'))['navigation']['road_network']
        except (OSError, KeyError, ValueError):
            return
        for e in net['edges']:
            pts = [net['nodes'][e['a']][:2], *[p[:2] for p in e.get('via', [])], net['nodes'][e['b']][:2]]
            self.segs += [(tuple(a), tuple(b)) for a, b in zip(pts, pts[1:])]

    @staticmethod
    def _proj(p, a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
        q = (a[0] + t * dx, a[1] + t * dy)
        return q, math.dist(p, q)

    def nearest(self, p):
        best = min(((self._proj(p, a, b), (a, b)) for a, b in self.segs), key=lambda x: x[0][1], default=None)
        return (best[0][0], best[0][1], best[1]) if best else (None, math.inf, None)

    def walk(self, start, u, dist, snap=10.0, min_cos=0.8):
        """Follow the road from `start` in compass direction u for `dist` m.
        Returns (point, followed_road, on_road_at_end)."""
        q, d0, seg = self.nearest(start)
        if seg is None or d0 > snap:
            return None, False, False
        cur, rem, prev = q, dist, None
        while rem > 1e-6:
            options = []
            for a, b in self.segs:                         # segments touching the current point, oriented away from it
                for s, e in ((a, b), (b, a)):
                    if self._proj(cur, s, e)[1] < 0.5 and math.dist(cur, e) > 0.5:
                        L = math.dist(cur, e)
                        c = ((e[0] - cur[0]) * u[0] + (e[1] - cur[1]) * u[1]) / L
                        options.append((c, e, L))
            options = [o for o in options if prev is None or math.dist(o[1], prev) > 0.5]
            if not options:
                break
            c, e, L = max(options, key=lambda o: o[0])
            if c < min_cos:
                return None, False, False                  # no road in that direction from here
            step = min(rem, L)
            prev, cur = cur, (cur[0] + (e[0] - cur[0]) * step / L, cur[1] + (e[1] - cur[1]) * step / L)
            rem -= step
        end_d = self.nearest(cur)[1]
        off = (start[0] - q[0], start[1] - q[1])             # keep the anchor's offset from the centre-line (kerb side)
        return [round(cur[0] + off[0], 2), round(cur[1] + off[1], 2)], rem <= 1e-6, end_d < 4.5


def resolve_readings(readings, anchors, roads):
    """-> list of {xy, w, src, note}; weights renormalised after map-consistency penalties."""
    out = []
    for h in readings:
        a = str(h.get('from', '')).strip().replace('任务', '').replace('点', '').upper()[:1]
        if a not in anchors:
            raise PlanError(f'解读的起点 {h.get("from")!r} 不是已知任务，可用 {sorted(anchors)}')
        d = str(h.get('dir', '')).strip().lstrip('向')[:1]
        if d not in DIRS:
            raise PlanError('dir 必须是 北/南/东/西 之一')
        if not finite(h.get('dist')) or h['dist'] < 0:
            raise PlanError('dist 必须是非负米数')
        p = float(h.get('p', 1.0)) if finite(h.get('p', 1.0)) else 1.0
        ax, ay = anchors[a]
        u = DIRS[d]
        straight = [ax + u[0] * h['dist'], ay + u[1] * h['dist']]
        note, w = '', max(p, 0.0)
        if str(h.get('along', 'road')).startswith('road') and roads.segs:
            xy, followed, on_road = roads.walk((ax, ay), u, float(h['dist']))
            if xy is None:
                xy, w, note = straight, w * 0.3, '沿该方向没有道路（地图不一致，降权）'
            elif not followed or not on_road:
                note, w = '沿路走不满该距离或终点不在路上（降权）', w * 0.5
            else:
                note = '沿路网解算'
        else:
            xy, note = straight, '直线换算'
        out.append({'xy': [round(xy[0], 1), round(xy[1], 1)], 'w': w, 'src': f'{a}{d}{h["dist"]:g}m', 'note': note})
    tot = sum(o['w'] for o in out) or 1.0
    for o in out:
        o['w'] = round(o['w'] / tot, 3)
    return out


# ------------------------------------------------------------------ 2. observation points covering several readings
def cover_points(hyps, r=COVER_R_HIGH):
    left = list(range(len(hyps)))
    clusters = []
    while left:
        cands = [hyps[i]['xy'] for i in left]
        cands += [[(hyps[i]['xy'][0] + hyps[j]['xy'][0]) / 2, (hyps[i]['xy'][1] + hyps[j]['xy'][1]) / 2]
                  for i, j in itertools.combinations(left, 2) if math.dist(hyps[i]['xy'], hyps[j]['xy']) <= 2 * r]
        best = max(cands, key=lambda c: (sum(hyps[i]['w'] for i in left if math.dist(hyps[i]['xy'], c) <= r + 1e-6),
                                         -sum(math.dist(hyps[i]['xy'], c) for i in left)))
        members = [i for i in left if math.dist(hyps[i]['xy'], best) <= r + 1e-6]
        spread = max(math.dist(hyps[i]['xy'], best) for i in members)
        clusters.append({'id': len(clusters), 'xy': [round(best[0], 1), round(best[1], 1)], 'members': members,
                         'w': round(sum(hyps[i]['w'] for i in members), 3), 'state': 'open',
                         'h': None if spread <= COVER_R else H_HIGH})
        left = [i for i in left if i not in members]
    clusters.sort(key=lambda c: -c['w'])
    for k, c in enumerate(clusters):
        c['id'] = k
    return clusters


# ------------------------------------------------------------------ 3. deadline / interruption-aware allocation
def interrupt_cost(skill, t, finished_xy=()):
    """Seconds of work lost if this drone is pulled off its current skill.
    finished_xy: task points already reported complete -- hovering over one of them is no work at all."""
    k = skill.get('skill')
    if k in (None, 'hover', 'stop_and_hover') or skill.get('done'):
        return 0.0
    if k == 'observe' and any(math.dist(skill['target'], q) < 3.0 for q in finished_xy):
        return 0.0
    if k == 'observe':
        return (t - skill.get('hold_since', t)) + 8.0 if skill.get('phase') == 'hold' else 3.0
    if k == 'return_home':
        return 1.0
    if k in ('cover', 'search', 'route'):
        return 12.0
    return 4.0


def allocate(clusters, drones, time_left, dwell, lam=0.004):
    """drones: [{id, eta: {cluster_id: s}, cost, ok: {cluster_id: bool}}]. Each drone <= 1 cluster, each cluster <= 1 drone.
    Score = covered probability on time - lam * interruption cost; ties -> earlier arrival."""
    open_c = [c for c in clusters if c['state'] == 'open']
    best, best_key = {}, None
    for combo in itertools.product([None] + [c['id'] for c in open_c], repeat=len(drones)):
        used = [c for c in combo if c is not None]
        if len(used) != len(set(used)):
            continue
        cov = cost = eta = 0.0
        for d, cid in zip(drones, combo):
            if cid is None:
                continue
            if not d['ok'].get(cid):
                cov -= 1.0                                  # battery cannot afford it: never choose
                continue
            on_time = d['eta'][cid] + dwell <= time_left
            cov += next(c['w'] for c in open_c if c['id'] == cid) * (1.0 if on_time else 0.15)   # late still beats nothing
            cost += d['cost']
            eta += d['eta'][cid]
        key = (round(cov - lam * cost, 6), -eta)
        if best_key is None or key > best_key:
            best_key, best = key, {d['id']: cid for d, cid in zip(drones, combo) if cid is not None}
    return best, best_key


# ------------------------------------------------------------------ 4. runtime controller
BUSY = {}                  # drone -> task letter while it is serving a locate job (read by the plan validator)

class HCA:
    def __init__(self, ex, anchors, roads, log):
        self.ex, self.anchors, self.roads, self.log = ex, anchors, roads, log
        self.job = None                  # current locate job
        self.preempted = {}              # drone -> skill dict to restore
        self.assign = {}                 # drone -> cluster id
        self.votes = {}                  # drone -> [yes, no]
        self.last_check = {}
        self.inflight = set()
        self.finished = set()            # task letters reported complete by the environment
        BUSY.clear()

    # ETA model of the executor's own flight pattern (layered transit beyond 45 m)
    def eta(self, v, st, xy):
        p = st['position']
        vcap = min(self.ex.cruise, self.ex.vmax.get(v, 99) - 0.3)
        d = math.dist(p[:2], xy)
        z_obs = self.ex.ground_ref - self.ex.OBS_H
        if d >= 45.0:
            zl = self.ex.transit_z(v)
            return abs(p[2] - zl) / 2.5 + d / (0.85 * vcap) + abs(zl - z_obs) / 2.5 + 4.0
        return d / (0.7 * vcap) + abs(p[2] - z_obs) / 2.5 + 4.0

    def start(self, call, obs, excluded, t, t_request=None):
        hyps = resolve_readings(call['readings'], self.anchors, self.roads)
        clusters = cover_points(hyps)
        deadline = call.get('deadline_s')
        time_left = float(deadline) if finite(deadline) else 45.0
        if t_request is not None:                         # the deadline runs from the notification, not from now
            time_left -= max(0.0, t - t_request)
        dwell = float(call.get('duration_s', 3.0)) + 3.0
        drones = []
        for v in self.ex.vehicles:
            st = obs.vehicles[v]['state']
            if v in excluded or not st.get('operational', True):
                continue
            left = st.get('remaining_flight_time_s')
            home = math.dist(st['position'][:2], self.ex.homes[v][:2]) / max(1.0, 0.8 * self.ex.cruise)
            eta = {c['id']: self.eta(v, st, c['xy']) for c in clusters}
            ok = {cid: left is None or left > e + dwell + home + 20.0 for cid, e in eta.items()}
            done_xy = [self.anchors[k] for k in self.finished if k in self.anchors]
            drones.append({'id': v, 'eta': eta, 'ok': ok, 'cost': interrupt_cost(self.ex.skills[v], t, done_xy)})
        plan, key = allocate(clusters, drones, time_left, dwell)
        self.job = {'desc': call['desc'], 'hyps': hyps, 'clusters': clusters, 't0': t, 'deadline': t + time_left,
                    'dwell': dwell, 'confirmed': None, 'task': call.get('task'),
                    'post': {c['id']: c['w'] for c in clusters}}
        lines = []
        for v, cid in plan.items():
            self._send(v, cid, obs, t)
            c = clusters[cid]
            lines.append(f"{v}→{c['xy']}（覆盖解读 {','.join(hyps[i]['src'] for i in c['members'])}，p={c['w']:.2f}，"
                         f"预计 {next(d for d in drones if d['id'] == v)['eta'][cid]:.0f} s 到）")
        rec = {'type': 'hca_start', 'task_time_s': round(t, 2), 'readings': call['readings'], 'hyps': hyps, 'clusters': clusters,
               'drones': [{k: d[k] for k in ('id', 'cost')} | {'eta': {str(c): round(e, 1) for c, e in d['eta'].items()}} for d in drones],
               'plan': plan, 'score': key, 'time_left': time_left}
        self.log(rec)
        msg = (f"执行器按 {len(hyps)} 种解读、{len(clusters)} 个观测点派机：" + '；'.join(lines) +
               (f"。被打断的 {', '.join(self.preempted)} 将在确认后自动恢复原任务" if self.preempted else ''))
        return msg, rec

    def _send(self, v, cid, obs, t):
        if v not in self.preempted:
            self.preempted[v] = copy.deepcopy(self.ex.skills[v])
        c = self.job['clusters'][cid]
        sk = {'skill': 'observe', 'target': c['xy'], 'hca': cid}
        if c.get('h'):
            sk['h'] = c['h']
        self.ex.set({v: sk}, obs)
        self._update_busy()
        self.assign[v], self.votes[v], self.last_check[v] = cid, [0, 0], -9.0

    def _update_busy(self):
        """Conflict arbitration: only the drone on the most probable open cluster is reserved; the others stay
        available to the cloud (taking one triggers re-allocation of its cluster)."""
        BUSY.clear()
        if not self.job or self.job['confirmed'] is not None or not self.assign:
            return
        post = self.job.get('post') or {c['id']: c['w'] for c in self.job['clusters']}
        v = max(self.assign, key=lambda w: post.get(self.assign[w], 0.0))
        BUSY[v] = self.job.get('task') or '突发'

    def _restore(self, v, obs):
        s = self.preempted.pop(v, None)
        self.assign.pop(v, None)
        BUSY.pop(v, None)
        self._update_busy()
        if s is None:
            return None
        if s.get('skill') == 'observe' and any(math.dist(s['target'], self.anchors[k]) < 3.0
                                               for k in self.finished if k in self.anchors):
            self.ex.set({v: {'skill': 'stop_and_hover'}}, obs)
            return None                                   # its old task was finished meanwhile: leave it free for the cloud
        if s.get('skill') == 'observe' and any(o.get('skill') == 'observe' and o is not s and math.dist(o.get('target', (1e9, 1e9)), s['target']) < 3.0
                                               for w, o in self.ex.skills.items() if w != v):
            self.ex.set({v: {'skill': 'stop_and_hover'}}, obs)
            return None                                   # another drone took that point over
        s = copy.deepcopy(s)
        if s.get('skill') == 'observe':
            s.update(phase='go', done=False, low=False)
        if s.get('skill') in ('goto', 'return_home'):
            s.update(done=False, low=False)
        self.ex.skills[v] = s
        self.ex.hovering.discard(v)
        return s

    def release(self, v):
        """The cloud gave this drone a new command: stop tracking it (no restore); its cluster is re-allocated."""
        self.preempted.pop(v, None)
        if self.assign.pop(v, None) is not None:
            self.realloc = True
        self._update_busy()

    def reallocate(self, obs, excluded, t):
        """Clusters left uncovered (their drone was re-tasked by the cloud) go to the best remaining drone."""
        if not getattr(self, 'realloc', False) or not self.job or self.job['confirmed'] is not None:
            return None
        self.realloc = False
        taken = set(self.assign.values())
        open_c = [c for c in self.job['clusters'] if c['state'] == 'open' and c['id'] not in taken]
        if not open_c:
            return None
        drones = []
        done_xy = [self.anchors[k] for k in self.finished if k in self.anchors]
        for v in self.ex.vehicles:
            st = obs.vehicles[v]['state']
            if v in excluded or v in self.assign or not st.get('operational', True):
                continue
            eta = {c['id']: self.eta(v, st, c['xy']) for c in open_c}
            left = st.get('remaining_flight_time_s')
            home = math.dist(st['position'][:2], self.ex.homes[v][:2]) / max(1.0, 0.8 * self.ex.cruise)
            ok = {cid: left is None or left > e + self.job['dwell'] + home + 20.0 for cid, e in eta.items()}
            drones.append({'id': v, 'eta': eta, 'ok': ok, 'cost': interrupt_cost(self.ex.skills[v], t, done_xy)})
        sub = [dict(c) for c in open_c]
        plan, key = allocate(sub, drones, self.job['deadline'] - t, self.job['dwell'])
        for v, cid in plan.items():
            self._send(v, cid, obs, t)
        self.log({'type': 'hca_realloc', 'task_time_s': round(t, 2), 'plan': plan, 'score': key})
        return ('执行器补派：' + '；'.join(f"{v}→{self.job['clusters'][cid]['xy']}" for v, cid in plan.items())) if plan else None

    def checks(self, obs, t):
        """Frames to send for confirmation: drones hovering over their cluster, one check per 2 s, one in flight each."""
        out = []
        if not self.job or self.job['confirmed'] is not None:
            return out
        for v, cid in self.assign.items():
            s = self.ex.skills.get(v, {})
            if s.get('hca') != cid or s.get('phase') != 'hold' or v in self.inflight or t - self.last_check[v] < 2.0:
                continue
            img = next(iter(obs.vehicles[v]['images'].values()), None) if obs.vehicles[v].get('images') else None
            if not img:
                continue
            self.last_check[v] = t
            self.inflight.add(v)
            out.append({'robot': v, 'time_s': t, 'jpg': img['data'], 'desc': self.job['desc'], 'hca': cid,
                        'candidate': {'xy': self.job['clusters'][cid]['xy'], 'hca_cluster': cid}})
        return out

    def on_review(self, rec, obs, t):
        v = rec['robot']
        self.inflight.discard(v)
        if not self.job or self.assign.get(v) != rec['candidate'].get('hca_cluster') or self.job['confirmed'] is not None:
            return None
        cid = self.assign[v]
        c = self.job['clusters'][cid]
        self.votes[v][0 if rec['accept'] else 1] += 1
        post = self.job['post']                           # Bayes update: the answer is evidence about cluster cid only
        for k in post:
            if k == cid:
                post[k] *= TPR if rec['accept'] else 1 - TPR
            else:
                post[k] *= FPR if rec['accept'] else 1 - FPR
        z = sum(post.values()) or 1.0
        for k in post:
            post[k] /= z
        self._update_busy()
        if post[cid] >= CONFIRM_P:
            self.job['confirmed'] = cid
            c['state'] = 'confirmed'
            restored = []
            for w in list(self.assign):
                if w != v and self._restore(w, obs) is not None:
                    restored.append(w)
            self.preempted.pop(v, None)                   # the confirming drone keeps observing; the cloud decides next
            self.assign.pop(v, None)
            BUSY.pop(v, None)
            self.log({'type': 'hca_confirm', 'task_time_s': round(t, 2), 'robot': v, 'cluster': c, 'restored': restored,
                      'post': {k: round(x, 3) for k, x in post.items()}})
            return (f"{v} 在 {c['xy']} 的下视画面中确认看到「{self.job['desc']}」（后验 {post[cid]:.2f}，"
                    f"对应解读 {','.join(self.job['hyps'][i]['src'] for i in c['members'])}），持续取证中"
                    + (f"；{', '.join(restored)} 已自动恢复原任务" if restored else ''))
        if post[cid] < LEAVE_P:
            st = obs.vehicles[v]['state']
            nxt = [k for k in self.job['clusters'] if k['state'] == 'open' and k['id'] not in self.assign.values()
                   and post[k['id']] > post[cid] and t + self.eta(v, st, k['xy']) + self.job['dwell'] <= self.job['deadline']]
            if nxt:
                c['state'] = 'rejected'
                k = max(nxt, key=lambda k: post[k['id']])
                self.log({'type': 'hca_move', 'task_time_s': round(t, 2), 'robot': v, 'from': c, 'to': k,
                          'post': {q: round(x, 3) for q, x in post.items()}})
                self._send(v, k['id'], obs, t)
                return f"{v} 在 {c['xy']} 未看到「{self.job['desc']}」（后验 {post[cid]:.2f}），改去观测点 {k['xy']}（后验 {post[k['id']]:.2f}）"
        return None

    def on_notice(self, msg, obs):
        """'任务 E 已完成' for the job's task ends it: drones still parked on other clusters go back to their work."""
        for m in re.finditer(r'任务\s*([A-Z])\s*已完成', msg):
            self.finished.add(m.group(1))
        if not self.job:
            return None
        task = self.job.get('task')
        if task and re.search(rf'任务\s*{task}\s*已完成', msg):
            restored = [w for w in list(self.assign) if self._restore(w, obs) is not None]
            self.preempted.clear()
            BUSY.clear()
            self.job = None
            return f"突发任务 {task} 已完成，{', '.join(restored)} 已恢复原任务" if restored else None
        return None

    def describe(self, v):
        if v in self.assign and self.job:
            c = self.job['clusters'][self.assign[v]]
            return f"定位「{self.job['desc']}」：观测点 {c['xy']}（p={c['w']:.2f}），" + \
                   ('已在上方确认中' if self.ex.skills[v].get('phase') == 'hold' else '前往中')
        return None


LOCATE_PROMPT = ('这是无人机在约 18 米高度向正下方拍摄的画面。画面中能否看到「{desc}」？只看画面本身，'
                 '只输出 JSON：{{"match":true}} 或 {{"match":false}}')

SKILL_TEXT = """- {{"skill":"locate","task":<任务字母，如 "E">,"desc":<要找的东西，中文，如 "新落石">,"duration_s":<需连续拍摄秒数>,
   "deadline_s":<从现在起的剩余时限秒数>,"readings":[{{"from":<任务字母>,"dir":"北"|"南"|"东"|"西","dist":<米>,"along":"road"|"straight","p":<0~1>}}, ...]}}
  位置只用相对描述给出（"某任务点沿道路向南走 20 米"）的新任务用它，不要指定机号、不要自己算坐标。
  把描述的每种可能解读都列进 readings（锚点不确定就列多个任务点；距离是范围就列两端），p 是你认为该解读正确的概率。
  执行器会按路网解算、选覆盖这些解读的观测点、按到达时间和打断代价选机、看图确认，并在确认后让被打断的机自动恢复原任务。"""
