"""Failure attribution for the reproduced wuren3 pipeline: where did each failed round go wrong?
Run inside the drone results directory:  python w3_attribution.py ["wuren3_town01_four_uav_*/round_*" ...]"""
import collections
import glob
import json
import math

TRUE_E = {}
cats = collections.Counter()
rows = []
import os
import sys
BENCH = os.environ.get('BENCH', '/shared2/wrp_uav/bench_1123')
PAT = sys.argv[1:] or ['wuren3_town01_four_uav_*/round_*']
for d in sorted(sum((glob.glob(p) for p in PAT), [])):
    case = d.split('/')[0].split('_town01_')[1]
    try:
        r = json.load(open(d + '/result.json'))
    except Exception:
        continue
    e = r.get('evaluator_report') or {}
    if not e:
        continue
    if case not in TRUE_E:
        T = json.load(open(f'{BENCH}/benchmark/cases/town01_{case}.json'))['scene']['inspection_targets']
        TRUE_E[case] = T['E']['position'][:2] if 'E' in T else None
    E = TRUE_E[case]
    eE = None
    sentE = False
    for l in open(d + '/decisions.jsonl'):
        x = json.loads(l)
        for nt in x.get('out', {}).get('newTargets') or []:
            if E is not None and str(nt.get('id')) == 'E':
                try:
                    eE = round(math.dist([float(nt['x']), float(nt['y'])], E), 1)
                except Exception:
                    pass
        for p in x.get('pipeline', []):
            if 'E' in (p.get('cmd', {}).get('params', {}).get('target') or []) and not p.get('error'):
                sentE = True
    done = set(e.get('completed_tasks', {}))
    why = e.get('failure_reason')
    if r.get('success'):
        cat = 'success'
    elif why == 'emergency_deadline':
        if eE is None:
            cat = 'E: never located (no coordinates produced)'
        elif eE > 4.0:
            cat = f'E: wrong coordinates (>4 m off)'
        elif not sentE:
            cat = 'E: located but no drone sent'
        else:
            cat = 'E: right point, not imaged in time'
    elif why == 'mission_deadline':
        missing = sorted(set('ABCDE' if E else 'ABCD') - done)
        cat = 'deadline: tasks missing ' + ''.join(missing) if missing else 'deadline: all tasks done, not back home'
    else:
        cat = str(why)
    cats[cat] += 1
    rows.append((case, d.split('/')[-1], cat, eE))
for row in rows:
    print(*row)
print()
for k, v in cats.most_common():
    print(f'{v:3d}  {k}')
