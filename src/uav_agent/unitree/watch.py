"""Go2 monitor with optional desktop or onboard task submission."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from robot_sdk.fleet import ConsoleServer

from .watch_link import WatchFleet, WatchHandler, WatchLink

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
            if not state.get('task_map') and len(task) == 12 and all(c in '0123456789abcdef' for c in task):
                source = ROOT / task / 'telemetry.jsonl'
                if source.is_file():
                    state['task_map'] = _recorded_map(source, source.stat().st_size)
            return state
        return dict(
            device='go2_01',
            live_watch=True,
            model='InternVL3.5-1B',
            running=False,
            instruction='寻找绿色假树，然后返回起点',
            status='准备中',
            history=[],
            events=[],
            path=[[0.0, 0.0]],
            metrics={'distance_traveled_m': 0},
            bounds=[[-2, -2], [2, 2]],
            obstacles=[],
        )

    def submit(self, data):
        state = self.snapshot()
        if not state['running'] or data.get('action') != 'cancel' or data.get('id') != state.get('id'):
            raise ValueError('只能取消当前搜索任务')
        (ROOT / (state['id'] + '.stop')).touch()
        return state


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8774)
    parser.add_argument('--far-ssh', help='Optional read-only FAR layers from user@host')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live-input', action='store_true', help='Laptop inference via the Go2 SSH tunnel')
    mode.add_argument(
        '--jetson', type=Path, metavar='JOINT_DIR', help='Go2 inference with TensorRT + llama.cpp'
    )
    mode.add_argument('--onboard-model', type=Path, help='Go2 inference with a Transformers checkpoint')
    parser.add_argument('--token-file', type=Path, default=Path.home() / 'uav_agent/unitree.token')
    args = parser.parse_args(argv)
    if (args.onboard_model or args.jetson) and args.far_ssh:
        parser.error('onboard inference reads FAR locally and cannot use --far-ssh')
    if args.live_input and not args.far_ssh:
        parser.error('--live-input requires --far-ssh for the dedicated Agent channel')
    return args


def main(argv=None):
    args = parse_args(argv)
    agent = Watch()
    onboard = args.onboard_model or args.jetson
    if onboard:
        from .onboard import OnboardTasks

        ROOT.mkdir(parents=True, exist_ok=True)
        model = None
        if args.jetson:
            from .jetson import load_jetson

            model = load_jetson(args.jetson, ROOT)
        agent = OnboardTasks(agent, ROOT, onboard, args.token_file, model=model)
    elif args.live_input:
        from .live_tasks import MODEL_PATH, LiveModel, LiveTasks

        agent = LiveTasks(agent, ROOT, args.far_ssh, LiveModel(MODEL_PATH))
    spec = next(
        s
        for s in json.loads(Path('robot/fleet.json').read_text(encoding='utf-8'))['devices']
        if s['id'] == 'go2_01' and s['provider'] == 'unitree' and s['sdk_port'] == 8810
    )
    if onboard:
        spec['token_file'] = str(args.token_file.resolve())
    fleet = WatchFleet([spec])
    fleet.devices[spec['id']].link = WatchLink(spec)
    try:
        fleet.devices[spec['id']].connect(True)
        with ConsoleServer(args.port, fleet, None, {}, agent=agent) as server:
            server.agent_only = True
            if args.far_ssh or onboard:
                from .far_monitor import FarMonitor

                server.far = FarMonitor(args.far_ssh, fleet.devices[spec['id']].link, ROOT)
            if args.jetson:
                agent.far_snapshot = server.far.snapshot
                fleet.devices[spec['id']].link.preview = True
                server.RequestHandlerClass = WatchHandler
                version = Path.cwd().parent / 'REVISION'
                revision = version.read_text(encoding='ascii').strip()[:7] if version.is_file() else ''
                short = revision if revision and all(c in '0123456789abcdef' for c in revision) else 'Jetson'
                for page in ('/', '/multi.html'):
                    html, mime = server.assets[page]
                    body = f'<body data-go2-preview="{short}">'.encode()
                    server.assets[page] = html.replace(b'<body>', body), mime
            server.serve_forever()
    finally:
        fleet.close()


if __name__ == '__main__':
    main()
