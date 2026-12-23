"""Install a persistent Go2 worker and attach an authenticated observer session.

This module uses only the Python standard library and supports Python 3.8.
Closing the attachment leaves an onboard mission running.
"""

import hashlib
import io
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


def _json(path, token, body=None, timeout=1.0):
    headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'}
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request('http://127.0.0.1:18802' + path, data, headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read())


def _write(path, data):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _worker_config(config, desired, data_directory):
    worker = dict(
        config,
        token=secrets.token_urlsafe(32),
        persistent=True,
        data_directory=str(data_directory),
        deployment=desired,
    )
    for key, value in desired.items():
        if key != 'release':
            worker[key] = value
    worker.pop('size', None)
    return worker


def attach(config, payload):
    import fcntl

    os.umask(0o077)
    base = Path.home() / '.local' / 'share' / 'uav-agent-go2'
    base.mkdir(parents=True, exist_ok=True)
    release = hashlib.sha256(payload).hexdigest()
    fields = (
        'interface',
        'registered_lidar_origin_m',
        'allow_motion',
        'motion_limits',
        'navigation',
        'drive_model',
        'minimum_battery_fraction',
        'battery_telemetry_override',
        'battery_telemetry_override_ttl_s',
    )
    desired = {key: config.get(key) for key in fields}
    desired['release'] = release
    metadata_path = base / 'runtime.json'
    with (base / 'deploy.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        metadata = None
        health = None
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            try:
                health = _json('/health', metadata['token'])
            except (OSError, ValueError, urllib.error.URLError):
                health = None
        if health and not config['allow_motion']:
            # A read-only attachment narrows its own session permission. It
            # does not reconfigure or restart the robot's existing worker.
            desired = dict(metadata.get('deployment', {}), release=release)
            desired['allow_motion'] = health.get('worker_allow_motion', health.get('allow_motion', False))
        if health and metadata.get('deployment') != desired:
            state = _json('/state', metadata['token'])['state']
            if (
                not health.get('autonomy_active')
                and not health.get('mapping_active')
                and not state.get('motion_active')
                and not health.get('controlled')
            ):
                _json('/lifecycle/shutdown', metadata['token'], {})
                for _ in range(50):
                    try:
                        _json('/health', metadata['token'], timeout=0.2)
                    except (OSError, ValueError, urllib.error.URLError):
                        health = None
                        break
                    time.sleep(0.1)
                else:
                    raise RuntimeError('Go2 worker did not shut down for an idle upgrade')
            else:
                print('GO2_ACTIVE_RELEASE_REUSED', flush=True)
        if health is None:
            try:
                with socket.create_connection(('127.0.0.1', 18802), timeout=0.2):
                    raise RuntimeError('Go2 port is occupied by an unrecognized or stopping service')
            except (ConnectionRefusedError, socket.timeout):
                pass
            directory = base / 'releases' / release
            directory.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                for name in archive.namelist():
                    parts = Path(name).parts
                    if name.startswith(('/', '\\')) or '..' in parts:
                        raise ValueError('invalid Go2 deployment archive path')
                archive.extractall(directory)
            worker = _worker_config(config, desired, base / 'data')
            worker_config = directory / 'worker.json'
            _write(worker_config, worker)
            runner = (
                'import sys,json;sys.path.insert(0,sys.argv[1]);'
                'from robot_sdk.go2.service import run;'
                'run(json.load(open(sys.argv[2])))'
            )
            with (base / 'worker.log').open('ab', buffering=0) as log:
                process = subprocess.Popen(
                    [sys.executable, '-u', '-c', runner, str(directory), str(worker_config)],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                    close_fds=True,
                )
            metadata = dict(token=worker['token'], pid=process.pid, deployment=desired)
            _write(metadata_path, metadata)
            for _ in range(150):
                if process.poll() is not None:
                    tail = (base / 'worker.log').read_text(encoding='utf-8', errors='replace')[-1600:]
                    raise RuntimeError('Go2 worker exited during startup\n' + tail)
                try:
                    health = _json('/health', metadata['token'], timeout=0.3)
                    break
                except (OSError, ValueError, urllib.error.URLError):
                    time.sleep(0.1)
            else:
                raise RuntimeError('Go2 persistent worker startup timed out')
        _json('/session', metadata['token'], dict(token=config['token'], allow_motion=config['allow_motion']))
    print('GO2_READY', flush=True)
    try:
        while sys.stdin.buffer.read(1) == b'.':
            if config['allow_motion']:
                _json('/transport/beat', config['token'], {}, timeout=0.5)
    finally:
        try:
            _json('/session/revoke', config['token'], {}, timeout=0.5)
        except (OSError, ValueError, urllib.error.URLError):
            pass
