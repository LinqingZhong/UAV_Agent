"""HCA visual-confirmation statistics: TPR / FPR of the cloud VLM check and confirm / move counts.

Run inside the drone results directory:  python hca_checks.py ["agent_town01_four_uav_*/round_*"]
"""
import glob
import json
import math
import os
import sys

BENCH = os.environ.get('BENCH', '/shared2/wrp_uav/bench_1123')
pat = sys.argv[1] if len(sys.argv) > 1 else 'agent_town01_four_uav_*/round_*'
tot = {'at_true': [0, 0], 'elsewhere': [0, 0]}
n_conf = n_move = n_rounds = 0
for d in glob.glob(pat):
    case = d.split('/')[0].split('_', 1)[1]
    T = json.load(open(f'{BENCH}/benchmark/cases/{case}.json'))['scene']['inspection_targets']
    if 'E' not in T:
        continue
    E = T['E']['position'][:2]
    n_rounds += 1
    for l in open(d + '/decisions.jsonl'):
        x = json.loads(l)
        if x.get('type') == 'review' and x.get('candidate', {}).get('hca_cluster') is not None:
            k = 'at_true' if math.dist(x['candidate']['xy'], E) < 8 else 'elsewhere'
            tot[k][0 if x['accept'] else 1] += 1
        n_conf += x.get('type') == 'hca_confirm'
        n_move += x.get('type') == 'hca_move'
t, f = tot['at_true'], tot['elsewhere']
print(f'rounds with a relative-description task: {n_rounds}')
print(f'checks over the true location : yes {t[0]} / no {t[1]}  -> TPR {t[0] / max(1, sum(t)):.2f}')
print(f'checks over another location  : yes {f[0]} / no {f[1]}  -> FPR {f[0] / max(1, sum(f)):.2f}')
print(f'confirmations {n_conf}, moves to another observation point {n_move}')
