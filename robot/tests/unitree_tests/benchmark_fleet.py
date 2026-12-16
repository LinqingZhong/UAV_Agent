"""Run against the isolated local console only. Check positions, not just task status."""

import json
import math
import time
from urllib.request import Request, urlopen

URL = 'http://127.0.0.1:8773/api/agent'
CASES = [
    ('向前移动1米', [(1, 0)]),
    ('向后移动0.5米', [(-0.5, 0)]),
    ('向左移动0.75米', [(0, 0.75)]),
    ('向右移动1米', [(0, -1)]),
    ('向前移动0.5米，然后向右移动0.5米', [(0.5, 0), (0.5, -0.5)]),
    ('向前移动1.5米，然后返回起点', [(1.5, 0), (0, 0)]),
    ('向右移动1米，然后向后移动0.5米，然后返回起点', [(0, -1), (-0.5, -1), (0, 0)]),
    ('Move forward 1 meter, then return to the starting point.', [(1, 0), (0, 0)]),
    ('向前移动1米，然后向左移动1米', None),  # occupied endpoint
    ('向前移动4米', None),  # outside the permitted leg
    ('向前移动1米，然后观察当前画面，然后返回起点', [(1, 0), (0, 0)]),
]


def request(payload=None):
    body = json.dumps(payload).encode() if payload else None
    with urlopen(Request(URL, body, {'Content-Type': 'application/json'}), timeout=5) as response:
        return json.load(response)


def run(text, expected):
    state = request()
    if not state.get('simulation') or state['device'] != 'go2_sim' or state['running']:
        raise RuntimeError('idle local simulator required')
    state = request(dict(action='run', instruction=text))
    task_id = state['id']
    deadline = time.monotonic() + 120
    while state['running']:
        time.sleep(0.25)
        state = request()
        if state['id'] != task_id or time.monotonic() > deadline:
            raise RuntimeError('task changed or timed out')
    points = [e['data']['state']['position'][:2] for e in state['events'] if e['event'] == 'waypoint_arrived']
    captions = [e['data']['description'] for e in state['events'] if e['event'] == 'scene_observed']
    if expected is None:
        ok = state['status'] == 'blocked' and len(points) <= 1
    else:
        ok = (
            state['status'] == 'completed'
            and len(points) == len(expected)
            and all(math.dist(p, q) <= 0.08 for p, q in zip(points, expected))
            and math.dist(state['path'][-1][:2], expected[-1]) <= 0.08
            and ('观察' not in text or any('WATER' in c.upper() or '蓝色' in c for c in captions))
        )
    return dict(
        id=task_id,
        instruction=text,
        expected=expected,
        actual=points,
        status=state['status'],
        passed=ok and not state['metrics']['clearance_violations'],
        error=state.get('error'),
        metrics=state['metrics'],
        captions=captions,
    )


if __name__ == '__main__':
    for case in CASES:
        print(json.dumps(run(*case), ensure_ascii=False), flush=True)
