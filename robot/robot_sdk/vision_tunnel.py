"""One loopback-only OpenSSH forward shared by the console's cloud vision profiles."""

from __future__ import annotations

import http.client
import json
import re
import socket
import subprocess
import threading
import time

from .fleet_transport import LOOPBACK, finish_process


def configured_tunnel(config, profiles):
    settings = config.get('cloud_vision_tunnel')
    if settings is None:
        return None
    if not isinstance(settings, dict) or type(settings.get('enabled')) is not bool:
        raise ValueError('cloud_vision_tunnel.enabled 必须为布尔值')
    if not settings['enabled']:
        return None
    for key in ('local_port', 'remote_port', 'ssh_port'):
        port = settings.get(key)
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f'cloud_vision_tunnel.{key} 端口无效')
    for key in ('ssh_host', 'ssh_user'):
        value = settings.get(key)
        if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*', value):
            raise ValueError(f'cloud_vision_tunnel.{key} 无效')

    base = f'http://{LOOPBACK}:{settings["local_port"]}/v1'
    models = {}
    for device, profile in profiles.items():
        cloud = profile.vision_configs.get('cloud_vision', {}).get('cloud_vision', {})
        if str(cloud.get('base_url', '')).rstrip('/') == base:
            models[device] = cloud.get('model', 'qwen3.8-27b')
    return VisionTunnel(settings, models) if models else None


class VisionTunnel:
    def __init__(self, settings, models):
        self.port = settings['local_port']
        self.models = models
        self.command = [
            'ssh',
            '-N',
            '-T',
            '-o',
            'BatchMode=yes',
            '-o',
            'StrictHostKeyChecking=yes',
            '-o',
            'ExitOnForwardFailure=yes',
            '-o',
            'ConnectTimeout=6',
            '-o',
            'ServerAliveInterval=10',
            '-o',
            'ServerAliveCountMax=3',
            '-o',
            'ControlPath=none',
            '-o',
            'ForwardAgent=no',
            '-p',
            str(settings['ssh_port']),
            '-l',
            settings['ssh_user'],
            '-L',
            f'{LOOPBACK}:{self.port}:{LOOPBACK}:{settings["remote_port"]}',
            '--',
            settings['ssh_host'],
        ]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='cloud-vision-ssh', daemon=True)
        self._status = ('connecting', frozenset())

    def start(self):
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=7)

    def status(self, device):
        if device not in self.models:
            return None
        state, available = self._status
        if state == 'ready' and self.models[device] not in available:
            return 'model_missing'
        return state

    def _publish(self, state, available=frozenset()):
        if self._status != (state, available):
            self._status = state, available
            print(f'[cloud vision] {LOOPBACK}:{self.port} {state}', flush=True)

    def _probe(self):
        # Windows can take over two seconds to refuse a loopback connection.
        # A connect timeout alone is not evidence of an occupied port.
        conn = http.client.HTTPConnection(LOOPBACK, self.port, timeout=0.35)
        try:
            try:
                conn.connect()
            except TimeoutError:
                with socket.socket() as check:
                    check.bind((LOOPBACK, self.port))
                return None
            # No credentials, prompts, images or redirects during the health check.
            conn.sock.settimeout(2)
            conn.request('GET', '/v1/models')
            response = conn.getresponse()
            if response.status != 200:
                return frozenset()
            data = json.loads(response.read(256 * 1024))
            return frozenset(item['id'] for item in data['data'] if isinstance(item['id'], str))
        except ConnectionRefusedError:
            return None
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            return frozenset()
        finally:
            conn.close()

    def _run(self):
        child = None
        backoff = 1
        deadline = 0
        try:
            while not self._stop.is_set():
                if child is not None and (child.poll() is not None or time.monotonic() >= deadline):
                    finish_process(child)
                    child = None
                    self._publish('reconnecting')
                    self._stop.wait(backoff)
                    backoff = min(30, backoff * 2)
                    continue
                models = self._probe()
                if self._stop.is_set():
                    break
                if models is not None:
                    # Keep a live SSH connection when vLLM itself is restarting. OpenSSH
                    # keepalives handle a dead network even if the local socket is still open.
                    deadline = time.monotonic() + 15
                    if models:
                        self._publish('ready', models)
                        backoff = 1
                    else:
                        self._publish('service_unavailable' if child else 'port_busy')
                    for _ in range(5):
                        if self._stop.wait(1) or (child is not None and child.poll() is not None):
                            break
                elif child is not None:
                    self._stop.wait(0.25)
                else:
                    self._publish('connecting')
                    try:
                        child = subprocess.Popen(
                            self.command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL
                        )
                    except OSError:
                        self._publish('ssh_unavailable')
                        self._stop.wait(backoff)
                        backoff = min(30, backoff * 2)
                    else:
                        deadline = time.monotonic() + 15
        finally:
            finish_process(child)
