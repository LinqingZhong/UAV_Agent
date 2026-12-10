"""Go2 monitor. Only --live-input enables local preview and submission."""
import argparse
from functools import lru_cache
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from robot_sdk.fleet import Handler, LOOPBACK
from .watch_link import WatchFleet, WatchLink

ROOT = Path('outputs/tree-check')
STATE = ROOT / 'watch.json'


@lru_cache(maxsize=2)
def _recorded_map(source, size):
    from .task_map import TaskMap
    with source.open(encoding='utf8') as f:
        return TaskMap.replay(json.loads(line) for line in f if line.endswith('\n'))


class Watch:
    def snapshot(self):
        if STATE.exists():
            state = json.loads(STATE.read_text(encoding='utf-8'))
            task = state.get('id', '')
            if (not state.get('task_map') and len(task) == 12
                    and all(c in '0123456789abcdef' for c in task)):
                source = ROOT / task / 'telemetry.jsonl'
                if source.is_file():
                    state['task_map'] = _recorded_map(source, source.stat().st_size)
            return state
        return dict(device='go2_01', live_watch=True, model='InternVL3.5-1B', running=False,
                    instruction='寻找绿色假树，然后返回起点', status='准备中', history=[], events=[],
                    path=[[0., 0.]], metrics={'distance_traveled_m': 0}, bounds=[[-2,-2],[2,2]], obstacles=[])

    def submit(self, data):
        state = self.snapshot()
        if not state['running'] or data.get('action') != 'cancel' or data.get('id') != state.get('id'):
            raise ValueError('只能取消当前搜索任务')
        (ROOT / (state['id'] + '.stop')).touch()
        return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8774)
    parser.add_argument('--far-ssh', help='Optional read-only FAR layers from user@host')
    parser.add_argument('--live-input', action='store_true')
    args = parser.parse_args()
    agent = Watch()
    if args.live_input:
        if not args.far_ssh:
            parser.error('--live-input requires --far-ssh for the dedicated Agent channel')
        from .live_tasks import LiveModel, LiveTasks, MODEL_PATH
        agent = LiveTasks(agent, ROOT, args.far_ssh, LiveModel(MODEL_PATH))
    spec = next(s for s in json.loads(Path('robot/fleet.json').read_text(encoding='utf-8'))['devices']
                if s['id'] == 'go2_01' and s['provider'] == 'unitree' and s['sdk_port'] == 8810)
    fleet = WatchFleet([spec])
    fleet.devices[spec["id"]].link = WatchLink(spec)
    try:
        fleet.devices[spec['id']].connect(True)
        with ThreadingHTTPServer((LOOPBACK, args.port), Handler) as server:
            server.fleet, server.agent, server.agent_only = fleet, agent, True
            if args.far_ssh:
                from .far_monitor import FarMonitor
                server.far = FarMonitor(args.far_ssh, fleet.devices[spec['id']].link, ROOT)
            server.serve_forever()
    finally:
        fleet.close()


if __name__ == '__main__':
    main()
