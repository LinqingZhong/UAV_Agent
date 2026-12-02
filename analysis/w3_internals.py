"""Latency and review behaviour of the reproduced wuren3 pipeline.
Run inside the drone results directory:  python w3_internals.py [glob]"""
import sys
import glob
import json
import statistics as st

parse, astar, review, n_cmd, changed, used, errors = [], [], [], 0, 0, {'reviewed': 0, 'preliminary': 0}, {}
for f in glob.glob((sys.argv[1] if len(sys.argv) > 1 else 'wuren3_town01_*') + '/round_*/decisions.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x.get('parse_s') is not None:
            parse.append(x['parse_s'])
        for p in x.get('pipeline', []):
            n_cmd += 1
            if p.get('error'):
                errors[p['error'][:40]] = errors.get(p['error'][:40], 0) + 1
            if p.get('astar_s') is not None:
                astar.append(p['astar_s']); review.append(p['review_s'])
                used[p['review_used']] += 1
                pre = {a: g for a, g in p['assign'].items()}
                fin = {a: it['target'] for a, it in p['final']['agents'].items()}
                changed += pre != fin
med = lambda v: round(st.median(v), 2) if v else None
print(f'commands {n_cmd}; parse median {med(parse)} s; A* median {med(astar)} s; 3B review median {med(review)} s')
print(f'review accepted as final: {used}; review changed the A* assignment in {changed} commands')
print('pipeline errors:', errors)
