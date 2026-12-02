"""Summary of car-task rounds (run_car.py outputs).

    python summarize_car.py /shared2/wrp_uav/results/car
"""
import glob
import json
import sys

root = sys.argv[1] if len(sys.argv) > 1 else '.'
for d in sorted(glob.glob(f'{root}/*/')):
    rows = []
    for f in sorted(glob.glob(d + 'round_*/result.json')):
        r = json.load(open(f))
        rows.append((f.split('/')[-2], r.get('success'), r.get('task_finish_time_s') or r.get('arrived_at_s'),
                     r.get('seed'), (r.get('error') or '')[:60]))
    ok = sum(1 for x in rows if x[1])
    print(f"{d.rstrip('/').split('/')[-1]}: {ok}/{len(rows)}")
    for x in rows:
        print('   ', *x)
