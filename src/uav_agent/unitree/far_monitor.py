"""Go2 read-only FAR overlay. The SSH process never publishes motion commands."""

import json
import logging
import re
import subprocess
import threading
import time
from pathlib import Path


def history(folder):
    epoch, goals, home = None, {}, None
    with (folder / 'telemetry.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            if not line.endswith('\n'):
                continue
            r = json.loads(line)
            if r['kind'] == 'home':
                home = [*r['position'][:2], r['heading']]
            elif r['kind'] == 'map':
                if epoch and epoch != r['frame']['epoch']:
                    return None
                epoch = r['frame']['epoch']
            elif r['kind'] == 'accepted' and r['job']['op'] == 'follow_waypoints':
                j = r['job']
                if j['params']['frame'] == 'map':
                    goals[j['id']] = dict(xy=j['params']['points'][-1][:2], status='running')
            elif r['kind'] == 'receipt' and r['job']['id'] in goals:
                goals[r['job']['id']]['status'] = r['job']['status']
    return dict(epoch=epoch, home=home, goals=list(goals.values()), id=folder.name)


class FarMonitor:
    def __init__(self, host, link, root):
        if host is not None and not re.fullmatch(r'[\w.]+@[\w.-]+', host):
            raise ValueError('expected user@host')
        self.latest = None
        self.link, self.root, self.host = link, root, host
        threading.Thread(target=self.run, daemon=True).start()

    def snapshot(self):
        data = self.latest
        if not data or time.monotonic() - data[0] > 3:
            return {'waiting': True}
        return data[1]

    def run(self):
        script = Path('robot/robot_sdk/unitree/far_layers.py').read_bytes().replace(b'\r\n', b'\n')
        cmd = [
            'ssh',
            '-T',
            '-o',
            'ClearAllForwardings=yes',
            '-o',
            'StrictHostKeyChecking=yes',
            '-o',
            'ConnectTimeout=5',
            '-o',
            'ServerAliveInterval=5',
            '-o',
            'ServerAliveCountMax=2',
            self.host,
            'source ~/unitree_ros2/setup.sh >&2 && source ~/autonomy_stack_go2/install/setup.bash >&2 && python3 -u -',
        ]
        if self.host is None:
            setup = (
                'source ~/unitree_ros2/setup.sh >&2 && '
                'source ~/autonomy_stack_go2/install/setup.bash >&2 && exec /usr/bin/python3 -u -'
            )
            cmd = ['bash', '-c', setup]
        cached, last_id = None, None
        while True:
            try:
                with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                    try:
                        proc.stdin.write(script)
                        proc.stdin.close()
                        for raw in proc.stdout:
                            data = json.loads(raw)
                            # The display map collector already reads this epoch.
                            last_epoch = self.link.map_epoch()
                            state = (
                                json.loads((self.root / 'watch.json').read_bytes())
                                if (self.root / 'watch.json').exists()
                                else {}
                            )
                            uid = state.get('id', '')
                            if re.fullmatch('[0-9a-f]{12}', uid):
                                folder = self.root / uid
                                if (
                                    not state.get('running')
                                    and uid != last_id
                                    and (folder / 'telemetry.jsonl').exists()
                                ):
                                    cached = history(folder)
                                    last_id = uid
                                if last_epoch and cached and cached['epoch'] == last_epoch and uid == last_id:
                                    data['history'] = cached
                                if state.get('running') and 'goal' in data and folder.is_dir():
                                    with (folder / 'far.jsonl').open('ab') as f:
                                        f.write(raw)
                            self.latest = (time.monotonic(), data)
                    finally:
                        proc.terminate()
            except Exception:
                logging.exception('FAR layer stream disconnected')
            self.latest = None
            time.sleep(5)
