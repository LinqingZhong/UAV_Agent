"""Offline check of PurePursuit on the road-delivery kinematic car (no simulator)."""
import json
import math
import sys

import os
from pathlib import Path
BENCH = os.environ.get('BENCH', '/shared2/wrp_uav/bench_1123')
sys.path.insert(0, BENCH)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from benchmark.core.road_driving import RoadDriving  # noqa: E402

import car_skills as cs  # noqa: E402

d = json.load(open(f'{BENCH}/benchmark/cases/town01_road_delivery.json'))['delivery']
STREETS = {
    '沿河路': ([68, 0], [341, 0]), '南侧横街': ([88.5, 0], [88.5, 131.45]), '北侧横街': ([156, 0], [156, 57.4]),
    '中街': ([88.5, 57.4], [336.95, 57.4]), '镇北横街': ([336.95, 0], [336.95, 131.45]),
    '运河西岸路': ([88.5, 131.45], [336.95, 131.45]),
}
ROUTES = {'A': ['沿河路', '北侧横街', '中街', '镇北横街', '运河西岸路'], 'B': ['沿河路', '南侧横街', '中街', '镇北横街', '运河西岸路'],
          'C': ['沿河路', '南侧横街', '运河西岸路'], 'D': ['沿河路', '镇北横街', '运河西岸路']}
dt = float(sys.argv[1]) if len(sys.argv) > 1 else 0.4
for name, names in ROUTES.items():
    pts = cs.street_path(STREETS, names, d['start'], d['driving']['dropoff'])
    pp = cs.PurePursuit(cs.smooth(pts), d['speed_mps'])
    car = RoadDriving(d['driving']['road_surface'], [], d['start'], d['heading_rad'])
    t, worst = 0.0, 0.0
    while t < 300:
        x, y, h = car.pose
        st = {'position': [x, y, 0], 'velocity': [car.speed * math.cos(h), car.speed * math.sin(h), 0], 'orientation_xyzw': [0, 0, math.sin(h / 2), math.cos(h / 2)]}
        a = pp.command(st)
        if a is None:
            break
        p = a['params']
        car.drive(p['speed_mps'], p['steering_deg'], p['duration_s'], t)
        car.advance(t, t + dt)
        t += dt
        worst = max(worst, min(math.dist((x, y), q) for q in pp.path[max(0, pp.i - 20):pp.i + 20]))
        if car.stop_reason:
            print(name, 'STOP', car.stop_reason, round(t, 1), car.pose)
            break
    print(name, 'path', [[round(c, 1) for c in q] for q in pts], 't=%.1f' % t, 'end', [round(c, 1) for c in car.pose[:2]],
          'dist_to_dropoff %.2f' % math.dist(car.pose[:2], d['driving']['dropoff'][:2]), 'max_dev %.2f' % worst)
