"""Per-task and grouped comparison of methods on the four-UAV tasks (and any other task present).

Run inside a results directory whose sub-directories are named <method>_<case>/round_NN/result.json, e.g.

    cd /shared2/wrp_uav/results/drone
    python /shared2/wrp_uav/uav_agent/analysis/compare.py agent agent-nohca wuren3 wuren3-alt18

The first method is the reference for the one-sided Fisher exact tests.
"""
import collections
import glob
import json
import math
import sys

METHODS = sys.argv[1:] or ['agent', 'agent-nohca', 'wuren3', 'wuren3-alt18']
rows = collections.defaultdict(list)
for f in sorted(glob.glob('*_town01_*/round_*/result.json') + glob.glob('*_island_*/round_*/result.json')):
    tag, case = f.split('/')[0].split('_', 1)
    if tag not in METHODS:
        continue
    r = json.load(open(f))
    e = r.get('evaluator_report') or {}
    if not e:
        continue
    em = e.get('emergency') or {}
    done = e.get('completed_tasks', {})
    e_lat = round(done['E']['time_s'] - em['time_s'], 1) if 'E' in done and em else None
    rows[(case, tag)].append({'ok': bool(r.get('success')), 'E': 'E' in done, 'E_lat': e_lat, 'hasE': bool(em),
                              'why': e.get('failure_reason'), 't': r.get('task_time_s')})


def fisher_one_sided(a, n1, b, n2):
    """P(X >= a) for group-1 successes under H0 (hypergeometric): a/n1 vs b/n2."""
    K, N = a + b, n1 + n2
    return sum(math.comb(n1, k) * math.comb(n2, K - k) for k in range(a, min(n1, K) + 1)) / math.comb(N, K)


def frac(v, key):
    return f"{sum(x[key] for x in v)}/{len(v)}"


cases = sorted({c for c, _ in rows})
print(f"{'case':40s} {'method':14s} {'mission':>8s} {'E done':>7s} {'E latency':>10s}  failures")
for c in cases:
    for m in METHODS:
        v = rows.get((c, m), [])
        if not v:
            continue
        lats = sorted(x['E_lat'] for x in v if x['E_lat'] is not None)
        med = lats[len(lats) // 2] if lats else '-'
        ev = [x for x in v if x['hasE']]
        print(f"{c:40s} {m:14s} {frac(v, 'ok'):>8s} {frac(ev, 'E') if ev else '-':>7s} {str(med):>10s}  "
              f"{[x['why'] for x in v if not x['ok']]}")

groups = (('ambiguous relative description', lambda c: 'ambig' in c),
          ('unambiguous relative description', lambda c: 'semantic' in c),
          ('four-UAV, no relative description', lambda c: 'four_uav' in c and 'ambig' not in c and 'semantic' not in c),
          ('all four-UAV tasks', lambda c: 'four_uav' in c))
ref = METHODS[0]
for name, sel in groups:
    agg = {m: [x for (c, mm), v in rows.items() if mm == m and sel(c) for x in v] for m in METHODS}
    if not agg[ref]:
        continue
    print(f"\n[{name}]")
    for m in METHODS:
        v = agg[m]
        if not v:
            continue
        ev = [x for x in v if x['hasE']]
        line = f"  {m:14s} mission {frac(v, 'ok'):>6s}"
        if ev:
            line += f"   E {frac(ev, 'E'):>6s}"
        if m != ref:
            rv, rev = agg[ref], [x for x in agg[ref] if x['hasE']]
            line += f"   p(mission {ref} > {m}) = {fisher_one_sided(sum(x['ok'] for x in rv), len(rv), sum(x['ok'] for x in v), len(v)):.2g}"
            if ev and rev:
                line += f"   p(E) = {fisher_one_sided(sum(x['E'] for x in rev), len(rev), sum(x['E'] for x in ev), len(ev)):.2g}"
        print(line)
