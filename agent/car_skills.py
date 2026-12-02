"""Car driving skills for the 8B agent: a road map, path planning and a pure-pursuit Drive controller.

The cloud only names where to go (a street sequence or a target point); this module turns that into a
smooth centreline path and issues Drive(speed, steering, duration) commands from the observed car pose.
"""
import heapq
import json
import math
from pathlib import Path

WHEELBASE = 2.65
TOWN01_NET = 'benchmark/cases/town01_car_cross_bridge.json'     # Town01 road graph (map layer, no task info)


def load_network(path=TOWN01_NET):
    return json.loads(Path(path).read_text(encoding='utf8'))['navigation']['road_network']


def edge_points(net, e):
    return [net['nodes'][e['a']][:2], *[p[:2] for p in e.get('via', [])], net['nodes'][e['b']][:2]]


def _proj(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx * dx + dy * dy < 1e-12:
        return list(a[:2]), math.dist(p[:2], a[:2]), 0.0
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    q = [a[0] + t * dx, a[1] + t * dy]
    return q, math.dist(p[:2], q), t


def plan_on_network(net, start, goal, blocked=()):
    """Shortest centreline path start -> goal; edges passing within 6 m of a blocked point are removed."""
    segs = []
    for e in net['edges']:
        pts = edge_points(net, e)
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            segs.append((e['id'], i, a, b))
    graph, pos = {}, {}

    def link(u, v):
        if any(_proj(bp, pos[u], pos[v])[1] < 6.0 for bp in blocked):
            return
        w = math.dist(pos[u], pos[v])
        graph.setdefault(u, []).append((w, v))
        graph.setdefault(v, []).append((w, u))

    def snap(p):
        return min(((sid, _proj(p, a, b)) for sid, (*_, a, b) in enumerate(segs)), key=lambda x: x[1][1])
    ends = {'S': snap(start), 'G': snap(goal)}
    for sid, (eid, i, a, b) in enumerate(segs):
        ka, kb = (eid, i), (eid, i + 1)
        pos.setdefault(ka, a); pos.setdefault(kb, b)
        # graph nodes are shared by coordinates so edges meet at junctions
        ka, kb = tuple(round(c, 2) for c in a), tuple(round(c, 2) for c in b)
        pos[ka], pos[kb] = a, b
        chain = [(0.0, ka), (1.0, kb)]
        for name, (s, (q, _, t)) in ends.items():
            if s == sid:
                pos[name] = q
                chain.append((t, name))
        chain.sort(key=lambda c: c[0])
        for (_, u), (_, v) in zip(chain, chain[1:]):
            link(u, v)
    dist, prev, q = {'S': 0.0}, {}, [(0.0, 0, 'S')]
    n = 0
    while q:
        d, _, u = heapq.heappop(q)
        if u == 'G':
            break
        if d > dist[u]:
            continue
        for w, v in graph.get(u, []):
            if d + w < dist.get(v, math.inf):
                dist[v], prev[v] = d + w, u
                n += 1
                heapq.heappush(q, (d + w, n, v))
    if 'G' not in dist:
        return None
    path, u = ['G'], 'G'
    while u != 'S':
        u = prev[u]
        path.append(u)
    pts = [list(start[:2])] + [pos[u] for u in reversed(path)] + [list(goal[:2])]
    # drop the sideways projections onto the centre-line at both ends (merge over the first/last leg instead)
    if len(pts) > 3 and math.dist(pts[0], pts[1]) < 4.0:
        pts.pop(1)
    if len(pts) > 3 and math.dist(pts[-1], pts[-2]) < 4.0:
        pts.pop(-2)
    return simplify(pts)


def simplify(pts, tol=0.3):
    out = [list(pts[0])]
    for p in pts[1:]:
        if math.dist(out[-1], p) < 0.5:
            continue
        if len(out) >= 2:
            a, b = out[-2], out[-1]
            cross = (b[0] - a[0]) * (p[1] - b[1]) - (b[1] - a[1]) * (p[0] - b[0])
            if abs(cross) / max(math.dist(a, b), 1e-6) < tol and (b[0] - a[0]) * (p[0] - b[0]) + (b[1] - a[1]) * (p[1] - b[1]) > 0:
                out[-1] = list(p)
                continue
        out.append(list(p))
    return out


def street_path(streets, names, start, goal):
    """Polyline that follows the named streets in order: start -> corners (centreline crossings) -> goal."""
    lines = []
    for n in names:
        if n not in streets:
            raise ValueError(f'未知街道 {n!r}，可用 {list(streets)}')
        lines.append(streets[n])
    pts = [list(start[:2])]
    for (a1, b1), (a2, b2) in zip(lines, lines[1:]):
        c = _cross(a1, b1, a2, b2)
        if c is None:
            i = len(pts) - 1
            via = [n for n, (a, b) in streets.items() if _cross(a1, b1, a, b) and _cross(a, b, a2, b2)]
            raise ValueError(f'{names[i]} 与 {names[i + 1]} 不相交，不能直接转入'
                             + (f'；能连接两者的街道有 {via}' if via else ''))
        pts.append(c)
    pts.append(list(goal[:2]))
    return simplify(pts)


def _cross(a1, b1, a2, b2, slack=3.0):
    d1, d2 = (b1[0] - a1[0], b1[1] - a1[1]), (b2[0] - a2[0], b2[1] - a2[1])
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((a2[0] - a1[0]) * d2[1] - (a2[1] - a1[1]) * d2[0]) / den
    u = ((a2[0] - a1[0]) * d1[1] - (a2[1] - a1[1]) * d1[0]) / den
    l1, l2 = math.hypot(*d1), math.hypot(*d2)
    if not (-slack / l1 <= t <= 1 + slack / l1 and -slack / l2 <= u <= 1 + slack / l2):
        return None
    return [a1[0] + t * d1[0], a1[1] + t * d1[1]]


def smooth(pts, radius=5.0, step=0.5):
    """Round each corner with a circular fillet, then resample every `step` metres."""
    curve = [list(pts[0])]
    for a, c, b in zip(pts, pts[1:], pts[2:]):
        u = [(a[0] - c[0]) / math.dist(a, c), (a[1] - c[1]) / math.dist(a, c)]
        v = [(b[0] - c[0]) / math.dist(b, c), (b[1] - c[1]) / math.dist(b, c)]
        ang = math.acos(max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1])))
        if ang > math.pi - 0.02:
            curve.append(list(c)); continue
        cut = min(radius / math.tan(ang / 2), 0.45 * math.dist(a, c), 0.45 * math.dist(b, c))
        p0, p1 = [c[0] + u[0] * cut, c[1] + u[1] * cut], [c[0] + v[0] * cut, c[1] + v[1] * cut]
        for i in range(13):                                 # quadratic Bezier ~ fillet
            t = i / 12
            curve.append([(1 - t) ** 2 * p0[k] + 2 * t * (1 - t) * c[k] + t * t * p1[k] for k in (0, 1)])
    curve.append(list(pts[-1]))
    dense = [curve[0]]
    for a, b in zip(curve, curve[1:]):
        n = max(1, math.ceil(math.dist(a, b) / step))
        dense += [[a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n] for i in range(1, n + 1)]
    return dense


def heading_of(state):
    q = state['orientation_xyzw']
    return math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))


class PurePursuit:
    """Follow a dense path; slow down before bends and near the end."""

    def __init__(self, path, vmax, lookahead=4.0, corner_speed=1.6, duration=1.0, goal_radius=1.0):
        self.path, self.vmax, self.la = path, vmax, lookahead
        self.corner, self.duration, self.goal_radius = corner_speed, duration, goal_radius
        self.i = 0
        self.cum = [0.0]
        for a, b in zip(path, path[1:]):
            self.cum.append(self.cum[-1] + math.dist(a, b))

    def remaining(self):
        return self.cum[-1] - self.cum[self.i]

    def _bend_ahead(self, i, span):
        """Largest heading change in the next `span` metres of path."""
        j = i
        while j < len(self.path) - 2 and self.cum[j] - self.cum[i] < span:
            j += 1
        h0 = math.atan2(self.path[min(i + 2, len(self.path) - 1)][1] - self.path[i][1],
                        self.path[min(i + 2, len(self.path) - 1)][0] - self.path[i][0])
        best = 0.0
        for k in range(i + 2, j + 1, 2):
            a, b = self.path[k - 1], self.path[k]
            h = math.atan2(b[1] - a[1], b[0] - a[0])
            best = max(best, abs((h - h0 + math.pi) % (2 * math.pi) - math.pi))
        return best

    def command(self, state):
        p = state['position'][:2]
        hi = min(len(self.path), self.i + 60)
        self.i += min(range(hi - self.i), key=lambda k: math.dist(self.path[self.i + k], p))
        if math.dist(p, self.path[-1]) < self.goal_radius or (self.i >= len(self.path) - 2 and self.remaining() < 1.5):
            return None
        yaw = heading_of(state)
        j = self.i
        v_now = math.hypot(*state.get('velocity', [0, 0])[:2])
        la = max(self.la, 1.6 * v_now)                      # longer look-ahead at speed: control period ~0.3-1 s
        while j < len(self.path) - 1 and math.dist(self.path[j], p) < la:
            j += 1
        tx, ty = self.path[j]
        alpha = (math.atan2(ty - p[1], tx - p[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        ld = max(math.dist(p, (tx, ty)), 1.0)
        steer = math.degrees(math.atan2(2 * WHEELBASE * math.sin(alpha), ld))
        steer = max(-30.0, min(30.0, steer))
        v = self.vmax
        # brake so that the speed at the next bend is the corner speed (decel 2.0 m/s^2 with margin)
        for span in (4, 8, 14, 22, 32):
            if self._bend_ahead(self.i, span) > 0.35:
                v = min(v, math.sqrt(self.corner ** 2 + 2 * 1.6 * max(0.0, span - 6)))
                break
        if abs(steer) > 12:
            v = min(v, self.corner)
        if abs(alpha) > math.radians(60):
            v = min(v, 0.8)
        v = min(v, max(0.8, math.sqrt(2 * 1.6 * self.remaining())))
        return {'type': 'Drive', 'params': {'speed_mps': round(v, 2), 'steering_deg': round(steer, 2),
                                            'duration_s': self.duration}}
