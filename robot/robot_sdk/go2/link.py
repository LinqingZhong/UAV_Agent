"""Sync the Go2 runtime and attach to its persistent, loopback-only service."""

import io
import json
import os
import secrets
import shlex
import socket
import socketserver
import threading
import time
import zipfile
from pathlib import Path

from ..fleet_transport import LOOPBACK, FleetError, HttpLink, RelayHandler

BOOTSTRAP = """
import json, sys, tempfile, os
config=json.loads(sys.stdin.buffer.readline())
with tempfile.TemporaryDirectory(prefix='go2-agent-') as tmp:
    path=os.path.join(tmp,'worker.zip')
    with open(path,'wb') as f:
        f.write(sys.stdin.buffer.read(config['size']))
    sys.path.insert(0,path)
    from robot_sdk.go2.deployment import attach
    attach(config, open(path,'rb').read())
"""


def bundle():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:

        def write(name, raw):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o600 << 16
            archive.writestr(info, raw)

        directory = Path(__file__).parent
        sdk = directory.parent
        for file in sorted(directory.glob('*.py')):
            if file.name != 'link.py':
                write('robot_sdk/go2/' + file.name, file.read_bytes())
        for name in ('__init__', 'client', 'mapping', 'ground_route', 'survey_map', 'survey_registration'):
            write('robot_sdk/' + name + '.py', (sdk / (name + '.py')).read_bytes())
        # Only shared geometry is required. The Go2 worker does not load OWL ROS.
        write('robot_sdk/owl/__init__.py', b'')
        write('robot_sdk/owl/map_feed.py', (sdk / 'owl' / 'map_feed.py').read_bytes())
    return stream.getvalue()


def password(spec, user, host):
    if spec.get('password_env'):
        return os.environ[spec['password_env']]
    if spec.get('windows_credential') is True and os.name == 'nt':
        import win32cred

        entry = win32cred.CredRead(f'ssh://{user}@{host}:22', win32cred.CRED_TYPE_GENERIC)
        return entry['CredentialBlob'].decode('utf-16-le')
    return None


class Go2Relay(socketserver.ThreadingTCPServer):
    request_queue_size = 64
    daemon_threads = True


class Go2Link(HttpLink):
    def __init__(self, spec):
        super().__init__(spec)
        self.host = LOOPBACK
        self.capabilities = frozenset(('camera', 'track', 'map3d', 'velocity', 'waypoint'))
        self.axes = frozenset(('x', 'y', 'yaw'))
        self.ssh = self.channel = self.relay = self.pulse = None
        self.ssh_address = spec.get('ssh_address') or spec.get('host')

    def transport_lost(self):
        return self.channel is None or self.channel.exit_status_ready() or not self.pulse.is_alive()

    def open(self):
        try:
            self._open()
        except Exception as exc:
            self.close()
            raise FleetError(f'Go2 SSH · {exc}') from exc

    def _open(self):
        try:
            import paramiko
        except ImportError as exc:
            raise FleetError('请在当前环境安装 Go2 依赖或使用 robot/deploy/go2/start_console.cmd') from exc

        user, host = self.spec.get('ssh_user', 'unitree'), self.spec['host']
        self.ssh = paramiko.SSHClient()
        self.ssh.load_system_host_keys(str(Path.home() / '.ssh' / 'known_hosts'))
        secret = password(self.spec, user, host)
        # A phone hotspot may assign a different transport address. Keep host
        # as the original pinned SSH identity and credential manager target.
        address = self.spec.get('ssh_address') or host
        sock = None
        if address != host:
            try:
                sock = socket.create_connection((address, 22), timeout=3)
            except OSError:
                address = host
        self.ssh.connect(
            host,
            sock=sock,
            username=user,
            password=secret,
            timeout=5,
            banner_timeout=6,
            auth_timeout=6,
            # Registered LiDAR JSON shares the radio with the control heartbeat.
            compress=True,
            allow_agent=secret is None,
            look_for_keys=secret is None,
        )
        transport = self.ssh.get_transport()
        self.channel = channel = transport.open_session(timeout=5)
        channel.settimeout(35)
        channel.set_combine_stderr(True)
        channel.exec_command(
            'cd "$HOME" && export LD_LIBRARY_PATH="/usr/local/lib:$LD_LIBRARY_PATH" '
            'CYCLONEDDS_HOME="$HOME/cyclonedds_ws/install/cyclonedds" '
            'PYTHONPATH="$HOME/unitree_sdk2_python:$PYTHONPATH" && '
            'exec python3 -Bu -c ' + shlex.quote(BOOTSTRAP)
        )
        payload = bundle()
        self.token = secrets.token_urlsafe(32)
        config = dict(
            size=len(payload),
            token=self.token,
            interface=self.spec.get('dds_interface', 'eth0'),
            registered_lidar_origin_m=self.spec.get('registered_lidar_origin_m'),
            allow_motion=self.spec.get('allow_motion') is True,
            motion_limits=self.spec.get('motion_limits'),
            navigation=self.spec.get('navigation'),
            battery_telemetry_override=self.spec.get('battery_telemetry_override', False),
            battery_telemetry_override_ttl_s=self.spec.get('battery_telemetry_override_ttl_s', 180),
            drive_model=self.spec.get('drive_model', 'holonomic'),
            minimum_battery_fraction=self.spec.get('minimum_battery_fraction', 0.25),
        )
        channel.sendall(json.dumps(config).encode() + b'\n' + payload)
        startup = b''
        deadline = time.monotonic() + 35
        while b'GO2_READY\n' not in startup:
            part = channel.recv(4096)
            if not part or time.monotonic() > deadline:
                raise FleetError('机上 SDK 启动失败 ' + startup[-600:].decode(errors='replace'))
            startup = (startup + part)[-4096:]

        self.quit = threading.Event()

        def pulse():
            try:
                while not self.quit.wait(0.3):
                    if channel.exit_status_ready():
                        break
                    channel.sendall(b'.')
                    if channel.recv_ready():
                        channel.recv(32768)
            except (EOFError, OSError, paramiko.SSHException):
                return

        self.pulse = threading.Thread(target=pulse, daemon=True)
        self.pulse.start()
        self.relay = relay = Go2Relay((LOOPBACK, 0), RelayHandler)
        relay.daemon_threads = True
        self.port = relay.server_address[1]
        relay.dial = lambda: transport.open_channel(
            'direct-tcpip', (LOOPBACK, 18802), (LOOPBACK, 0), timeout=3
        )
        threading.Thread(target=relay.serve_forever, args=(0.1,), daemon=True).start()
        self.ssh_address = address
        self.identity = f'{user}@{address}'
        deadline = time.monotonic() + 4
        while True:
            s = self.request('/state')['state']
            if s['backend'] != 'go2':
                raise FleetError('unexpected robot type')
            if (
                s['localisation_ok']
                and s['lidar_ok']
                and s['battery_fraction'] is not None
                and (s['mode'] or (s.get('mode_check_pending') and s['avoidance_enabled']))
            ) or time.monotonic() > deadline:
                break
            time.sleep(0.15)

    def close(self):
        if self.relay:
            self.relay.shutdown()
            self.relay.server_close()
            self.relay = None
        if self.pulse:
            self.quit.set()
            self.pulse.join(1)
            self.pulse = None
        if self.channel:
            try:
                self.channel.shutdown_write()
                end = time.monotonic() + 3
                while not self.channel.exit_status_ready() and time.monotonic() < end:
                    time.sleep(0.05)
            except (OSError, EOFError):
                pass
            self.channel.close()
            self.channel = None
        if self.ssh:
            self.ssh.close()
            self.ssh = None
        super().close()
