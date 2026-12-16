"""Local connections to a fleet. SSH and device credentials stay on the operator's PC."""

from __future__ import annotations

import http.client
import ipaddress
import json
import locale
import math
import os
import re
import select
import shlex
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


class FleetError(RuntimeError):
    pass


class SdkHttpError(FleetError):
    def __init__(self, status, message):
        super().__init__(f'SDK {status} · {message}')
        self.status = status


LOOPBACK = '127.0.0.1'
OWL_BACKENDS = ('native', 'ego_planner', 'captain')
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def local_port():
    with socket.socket() as sock:
        sock.bind((LOOPBACK, 0))
        return sock.getsockname()[1]


def wait_for_port(port, process, timeout=6):
    until = time.monotonic() + timeout
    while time.monotonic() < until and process.poll() is None:
        try:
            with socket.create_connection((LOOPBACK, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise FleetError('本机转发端口没有就绪，请检查 SSH 端口转发权限')


def finish_process(process):
    if not process or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def finite_list(values, length):
    return (
        isinstance(values, (list, tuple))
        and len(values) == length
        and all(type(v) in (int, float) and math.isfinite(v) for v in values)
    )


def sdk_request(host, port, token, path, body=None, timeout=1.4):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    try:
        if body is None:
            conn.request('GET', path, headers=headers)
        else:
            headers['Content-Type'] = 'application/json'
            conn.request('POST', path, json.dumps(body, allow_nan=False), headers)
        response = conn.getresponse()
        mime = response.headers.get_content_type()
        payload = response.read(8 * 1024 * 1024 + 1)
        if len(payload) > 8 * 1024 * 1024:
            raise FleetError('SDK 响应超过 8 MB')
        if response.status >= 400:
            try:
                message = json.loads(payload).get('error') or f'HTTP {response.status}'
            except (ValueError, AttributeError):
                message = f'HTTP {response.status}'
            if isinstance(message, dict):
                message = message.get('message', str(message))
            raise SdkHttpError(response.status, message)
        if mime in ('image/jpeg', 'image/png'):
            return payload
        if mime != 'application/json':
            raise FleetError('设备没有返回兼容的 SDK 数据')
        return json.loads(payload, parse_constant=lambda value: None)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise FleetError(f'SDK 无响应 · {exc}') from exc
    finally:
        conn.close()


def run_process(args, *, script=None, timeout=10):
    try:
        payload = script.encode('utf-8') if script is not None else None
        result = subprocess.run(
            args, input=payload, capture_output=True, timeout=timeout, creationflags=NO_WINDOW
        )
        # netsh uses the Windows locale, whereas SSH sends the drone's UTF-8.
        encoding = locale.getpreferredencoding(False) if os.name == 'nt' and args[0] == 'netsh' else 'utf-8'
        return subprocess.CompletedProcess(
            args,
            result.returncode,
            result.stdout.decode(encoding, 'replace'),
            result.stderr.decode(encoding, 'replace'),
        )
    except FileNotFoundError as exc:
        raise FleetError(f'本机缺少命令 · {args[0]}') from exc
    except subprocess.TimeoutExpired as exc:
        raise FleetError(f'命令响应超时 · {args[0]}') from exc


def wifi_status():
    if os.name != 'nt':
        return {}
    result = run_process(['netsh', 'wlan', 'show', 'interfaces'], timeout=4)
    if result.returncode:
        raise FleetError('读取 Windows 无线网卡失败 · ' + (result.stderr.strip() or result.stdout.strip()))
    interfaces = {}
    current = None
    for line in result.stdout.splitlines():
        label, sep, value = line.strip().partition(':')
        if not sep:
            continue
        label, value = label.strip(), value.strip()
        if label in ('Name', '名称'):
            current = interfaces.setdefault(value, {})
        if current is not None and label in ('SSID', 'GUID', 'Profile', '配置文件'):
            key = label.lower() if label in ('GUID', 'SSID') else 'profile'
            current[key] = value
    return interfaces


def refresh_wifi_scan(guid):
    if not guid:
        return
    import ctypes
    from ctypes import wintypes

    handle, version = wintypes.HANDLE(), wintypes.DWORD()
    wlan = ctypes.windll.wlanapi
    if wlan.WlanOpenHandle(2, None, ctypes.byref(version), ctypes.byref(handle)) != 0:
        return
    try:
        interface = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(guid).bytes_le)
        if wlan.WlanScan(handle, ctypes.byref(interface), None, None, None) == 0:
            time.sleep(2.5)
    finally:
        wlan.WlanCloseHandle(handle, None)


def associate_wifi(interface, ssid, profile):
    if not interface:
        return
    if os.name != 'nt':
        raise FleetError('自动连接 Wi-Fi 需要 Windows')
    old = wifi_status().get(interface, {})
    if old.get('ssid') == ssid:
        return
    refresh_wifi_scan(old.get('guid'))
    networks = run_process(['netsh', 'wlan', 'show', 'networks', f'interface={interface}'], timeout=5)
    available = re.findall(r'^\s*SSID\s+\d+\s*:\s*(.+?)\s*$', networks.stdout, re.MULTILINE)
    if ssid not in available:
        raise FleetError(f'{interface} 未扫描到 {ssid}')
    args = ['netsh', 'wlan', 'connect', f'name={profile}', f'ssid={ssid}', f'interface={interface}']
    result = run_process(args, timeout=5)
    if result.returncode:
        raise FleetError(f'{interface} 无法连接 {ssid}，请检查 Windows 保存的 Wi-Fi 配置')
    for _ in range(12):
        if wifi_status().get(interface, {}).get('ssid') == ssid:
            return
        time.sleep(0.4)
    if old.get('profile'):
        run_process(
            ['netsh', 'wlan', 'connect', f'name={old["profile"]}', f'interface={interface}'], timeout=5
        )
    raise FleetError(f'{interface} 连接 {ssid} 超时')


def interface_index(name, configured):
    if name and os.name == 'nt':
        # Resolve the Windows adapter alias even after a USB adapter is reinstalled.
        import ctypes
        from ctypes import wintypes

        luid, index = ctypes.c_uint64(), wintypes.ULONG()
        iphlp = ctypes.windll.iphlpapi
        if iphlp.ConvertInterfaceAliasToLuid(
            ctypes.c_wchar_p(name), ctypes.byref(luid)
        ) or iphlp.ConvertInterfaceLuidToIndex(ctypes.byref(luid), ctypes.byref(index)):
            raise FleetError(f'Windows 找不到网卡 {name}')
        return index.value
    return configured


def adapter_mac(value):
    return re.sub(r'[:-]', '', value).upper() if isinstance(value, str) else ''


def physical_adapters():
    command = (
        '[Console]::OutputEncoding = [Text.Encoding]::UTF8; '
        "$adapters = @(Get-NetAdapter -Physical -ErrorAction Stop | Where-Object AdminStatus -eq 'Up' | "
        'Select-Object InterfaceGuid, ifIndex, PermanentAddress); '
        'ConvertTo-Json -Compress -InputObject $adapters'
    )
    result = run_process(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command], timeout=6)
    if result.returncode:
        raise FleetError('读取 Windows 物理网卡失败 · ' + (result.stderr.strip() or result.stdout.strip()))
    return {entry['InterfaceGuid'].strip('{}').casefold(): entry for entry in json.loads(result.stdout)}


class WifiInventory:
    """Resolve OWL routes from the current Windows hotspot associations."""

    def __init__(self, devices, reserved_aliases, reserved_indexes, protected_macs):
        self.devices = devices
        self.reserved_aliases = reserved_aliases
        self.reserved_indexes = reserved_indexes
        self.protected_macs = protected_macs

    def is_protected(self, adapter):
        return adapter_mac(adapter['PermanentAddress']) in self.protected_macs

    def resolve(self, device):
        if os.name != 'nt':
            raise FleetError('按已连接热点选择网卡需要 Windows')
        adapters = physical_adapters()
        matches = {ssid: [] for ssid in self.devices.values()}
        available = 0
        for alias, status in wifi_status().items():
            adapter = adapters.get(status.get('guid', '').strip('{}').casefold())
            if not adapter:
                continue
            index = adapter['ifIndex']
            if (
                not index
                or alias.casefold() in self.reserved_aliases
                or index in self.reserved_indexes
                or self.is_protected(adapter)
            ):
                continue
            ssid = status.get('ssid')
            if ssid in matches:
                matches[ssid].append((alias, index))
            if not ssid or ssid in matches:
                available += 1

        ssid = self.devices[device]
        candidates = matches[ssid]
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            aliases = '、'.join(sorted(alias for alias, _ in candidates))
            raise FleetError(f'{device} 的热点 {ssid} 同时连接在 {aliases}，请只保留一张网卡连接后重试')
        message = f'{device} 未找到连接热点 {ssid} 的可用网卡，请在 Windows 中连接该热点后重试'
        if available < len(self.devices):
            unassigned = '、'.join(
                name for name, hotspot in self.devices.items() if len(matches[hotspot]) != 1
            )
            message = (
                f'无线网卡不足，需要 {len(self.devices)} 张，可用 {available} 张，'
                f'未分配设备：{unassigned}。{message}'
            )
        raise FleetError(message)


class Relay(socketserver.ThreadingTCPServer):
    """An interface-bound SSH socket, addressed by OpenSSH through a loopback port."""

    daemon_threads = True

    def __init__(self, host, port, index):
        self.target, self.index = (host, port), index
        super().__init__((LOOPBACK, 0), RelayHandler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def dial(self, timeout=2.5):
        peer = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # Windows IP_UNICAST_IF expects the 32-bit interface index in network byte order.
            peer.setsockopt(socket.IPPROTO_IP, 31, struct.pack('!I', self.index))
            peer.settimeout(timeout)
            peer.connect(self.target)
            peer.settimeout(None)
            return peer
        except OSError:
            peer.close()
            raise

    def wait_for_peer(self):
        deadline = time.monotonic() + 14
        while True:
            try:
                with self.dial():
                    return
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise FleetError(
                        f'网卡 {self.index} 到 {self.target[0]} 的 SSH TCP 连接未就绪 · {exc}'
                    ) from exc
                time.sleep(0.4)


class RelayHandler(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            with self.server.dial() as peer:
                sockets = (self.request, peer)
                while True:
                    ready, _, _ = select.select(sockets, [], [])
                    for sender in ready:
                        data = sender.recv(65536)
                        if not data:
                            return
                        (peer if sender is self.request else self.request).sendall(data)
        except OSError:
            return


OWL_CONFIG = r"""
cfg="$root/sdk/deploy/owl/robot.json"
lock_sdk() {
    exec 9>>"$root/.fleet-sdk.lock" || return
    flock -n "$1" 9 || { echo '机上 SDK 正在处理另一项操作' >&2; return 24; }
}
read_backend() {
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("backend", "native"))' "$cfg"
}
supports_ego() {
    [ -r "$root/sdk/robot_sdk/owl/ego.py" ] && grep -q 'EgoControl' "$root/sdk/robot_sdk/owl/robot.py"
}
backend_options() {
    if supports_ego; then echo 'native ego_planner captain'; else echo 'native captain'; fi
}
require_backend_support() {
    if [ "$1" = ego_planner ] && ! supports_ego; then
        echo '当前机上 SDK 不支持 EGO Planner，请先安装兼容版本' >&2
        return 28
    fi
}
sdk_running() { pgrep -f 'robot_sdk[.]server' >/dev/null; }
sdk_status() {
    read_backend || return
    if sdk_running; then echo running; else echo stopped; fi
    backend_options
}
"""

OWL_ROS = r"""
source /opt/ros/noetic/setup.bash
source "$HOME/ros_ws/devel/setup.bash"
export ROS_MASTER_URI=http://127.0.0.1:11311
ROS_IP="$(ip -o -4 addr show dev wlan0 | awk 'NR==1{split($4,a,"/"); print a[1]}')"
export ROS_IP
grounded() {
    state="$(timeout 5 rostopic echo -n1 /mavros/state)" || return
    ext="$(timeout 5 rostopic echo -n1 /mavros/extended_state)" || return
    grep -qx 'connected: True' <<<"$state" && grep -qx 'armed: False' <<<"$state" && grep -qx 'landed_state: 1' <<<"$ext"
}
require_grounded() {
    grounded || { echo '飞控尚未确认在地面且未解锁' >&2; return 20; }
}
restore_vendor_node() {
    local node="$1" marker="$2" n nodes
    [ -f "$marker" ] || return 0
    require_grounded || return
    nodes="$(timeout 5 rosnode list)" || return
    if ! grep -Fxq "/$node" <<<"$nodes"; then
        sudo -n systemd-run --quiet --unit="owl-fleet-restore-$node-$(date +%s%N)" \
          --property="WorkingDirectory=$HOME" --setenv="ROS_IP=$ROS_IP" \
          --setenv="ROS_MASTER_URI=$ROS_MASTER_URI" /bin/bash -c \
          'source /opt/ros/noetic/setup.bash && source "$1" &&
           exec roslaunch "$2" captain.launch' _ "$HOME/ros_ws/devel/setup.bash" "$node" || return
    fi
    for n in $(seq 1 12); do
        if timeout 3 rosnode list | grep -Fxq "/$node"; then
            rm -f -- "$marker"
            return $?
        fi
        sleep .3
    done
    echo "原厂控制节点 /$node 未恢复" >&2
    return 1
}
restore_vendor() {
    local status=0
    restore_vendor_node captain "$root/.fleet-captain-paused" || status=$?
    if [ "${1:-}" != captain ]; then
        restore_vendor_node mavros_controller "$root/.fleet-vendor-paused" || status=$?
    fi
    return "$status"
}
"""

OWL_SDK = r"""
cleanup_stale_sdk_nodes() {
    python3 - <<'PY'
import os
import re
import socket
from urllib.parse import urlsplit

import rosgraph
import rosnode
from rosgraph.masterapi import Error

master = rosgraph.Master('/owl_fleet_sdk_cleanup')
publishers = master.getSystemState()[0]
local_hosts = {'127.0.0.1', 'localhost', os.environ.get('ROS_IP', '')}
stale = []
for node in sorted({node for _, nodes in publishers for node in nodes}):
    match = re.fullmatch(r'/robot_sdk_owl_\d+_(\d+)', node)
    if not match or os.path.exists('/proc/' + match[1]):
        continue
    try:
        address = urlsplit(master.lookupNode(node))
    except Error:
        continue
    if address.hostname not in local_hosts or not address.port:
        continue
    try:
        with socket.create_connection((address.hostname, address.port), timeout=0.3):
            pass
    except ConnectionRefusedError:
        stale.append(node)
    except OSError:
        continue
if stale:
    rosnode.cleanup_master_blacklist(master, stale)
PY
}
pause_vendor_node() {
    local node="$1" marker="$2" nodes n
    nodes="$(timeout 5 rosnode list)" || return
    if ! grep -Fxq "/$node" <<<"$nodes"; then return 0; fi
    require_grounded || return
    sudo -n systemd-run --quiet --wait --collect --unit="owl-fleet-check-$(date +%s%N)" /bin/true ||
        { echo 'SSH 账号需要运行 systemd-run 的权限以恢复原厂控制节点' >&2; return 21; }
    touch "$marker" || return
    timeout 8 rosnode kill "/$node" >/dev/null || return 22
    for n in $(seq 1 10); do
        nodes="$(timeout 3 rosnode list)" || return
        if ! grep -Fxq "/$node" <<<"$nodes"; then return 0; fi
        sleep .2
    done
    echo "原厂控制节点 /$node 仍在线" >&2
    return 22
}
prepare_vendor() {
    local nodes subscribers
    if [ "$1" = captain ]; then
        restore_vendor || return
        nodes="$(timeout 5 rosnode list)" || return
        subscribers="$(timeout 5 rostopic info /control)" || return
        if ! grep -qx /mavros_controller <<<"$nodes" ||
           ! awk '/^Subscribers:/ { subscribers=1; next } subscribers && $2 == "/captain" { found=1 } END { exit !found }' <<<"$subscribers"; then
            echo 'Captain 需要原厂 mavros_controller 和订阅 /control 的 Captain 节点' >&2
            return 25
        fi
        return 0
    fi
    if [ "$1" = native ]; then
        restore_vendor captain || return
    else
        pause_vendor_node captain "$root/.fleet-captain-paused" || return
    fi
    pause_vendor_node mavros_controller "$root/.fleet-vendor-paused"
}
start_sdk() {
    case "$1" in native|ego_planner|captain) ;; *) echo '机上配置中的后端无效' >&2; return 28 ;; esac
    if sdk_running; then return 0; fi
    require_backend_support "$1" && require_grounded && cleanup_stale_sdk_nodes || return
    local prepare_status=0
    prepare_vendor "$1" || prepare_status=$?
    if [ "$prepare_status" -ne 0 ]; then
        restore_vendor
        return "$prepare_status"
    fi
    require_grounded || return
    if ! env -u OWL_TOKEN "$root/uav.sh" start 9>&- | sed '/#token=/d'; then
        "$root/uav.sh" stop
        restore_vendor
        echo '机上 SDK 启动失败' >&2
        return 23
    fi
}
stop_sdk() {
    require_grounded && "$root/uav.sh" stop || return
    if [ "${1:-}" != transition ]; then restore_vendor; fi
}
remote_state() {
    python3 - "$cfg" "$root/token" "${1:-}" <<'PY'
import json
import sys
import urllib.request

with open(sys.argv[1]) as source:
    port = json.load(source)['server']['port']
with open(sys.argv[2]) as source:
    token = source.read().strip()
request = urllib.request.Request('http://127.0.0.1:{}/state'.format(port),
                                 headers={'Authorization': 'Bearer ' + token})
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=2) as response:
        state = json.load(response)['state']
    navigation = state.get('navigation') or {}
    if navigation.get('state') in ('planning', 'tracking', 'executing'):
        sys.exit(2)
    if sys.argv[3] == 'ready':
        if (state.get('armed') is not False or state.get('landed_state') != 1
                or (state.get('planner') or {}).get('ready') is not True):
            sys.exit(3)
    print(state['backend'])
except (OSError, ValueError, KeyError):
    sys.exit(1)
PY
}
verify_sdk() {
    local actual deadline mode='' needed=1 consecutive=0
    deadline=$((SECONDS + 4))
    if [ "$1" = ego_planner ]; then
        deadline=$((SECONDS + 20))
        mode=ready
        needed=2
    fi
    while [ "$SECONDS" -lt "$deadline" ]; do
        if actual="$(remote_state "$mode")" && [ "$actual" = "$1" ] && [ "$SECONDS" -le "$deadline" ]; then
            consecutive=$((consecutive + 1))
            if [ "$consecutive" -ge "$needed" ]; then
                if [ "$mode" = ready ]; then require_grounded; else return 0; fi
                return $?
            fi
        else
            consecutive=0
        fi
        sleep 1
    done
    if [ "$mode" = ready ]; then
        echo 'EGO 规划器未在落地未解锁状态下连续两次回读就绪' >&2
        return 26
    fi
    echo "未收到 $1 后端的有效遥测" >&2
    return 26
}
"""

OWL_SET_BACKEND = r"""
lock_sdk -x
if systemctl is-active --quiet uav_agent.service; then
    echo '机上 SDK 由 systemd 管理，无法通过此控制台切换后端' >&2
    exit 27
fi
case "$target" in native|ego_planner|captain) ;; *) exit 28 ;; esac
require_backend_support "$target"
original="$(read_backend)"
case "$original" in native|ego_planner|captain) ;; *) echo '机上配置中的后端无效' >&2; exit 28 ;; esac
was_running=0
if sdk_running; then
    was_running=1
    if ! active="$(remote_state)"; then
        echo '无法读取当前后端，或仍有航点任务在执行' >&2
        exit 29
    fi
    if [ "$active" != "$original" ]; then
        echo '运行和保存的后端不同，请先用设备卡片停止 SDK' >&2
        exit 29
    fi
fi
if [ "$was_running" != "$expected_running" ]; then
    echo '机上 SDK 运行状态已变化，请确认后重试' >&2
    exit 29
fi
require_grounded
if [ "$original" = "$target" ]; then exit 0; fi

backup="$(mktemp "$cfg.backup.XXXXXX")"
staged=""
touched=0
finish_switch() {
    local code=$?
    trap - EXIT HUP INT TERM
    if [ "$code" -ne 0 ] && [ "$touched" -eq 1 ]; then
        if ! require_grounded || { sdk_running && ! stop_sdk; } || ! mv -f -- "$backup" "$cfg"; then
            echo '切换及回退失败，原配置备份保留在机上' >&2
        elif [ "$was_running" -eq 1 ] && ! { start_sdk "$original" && verify_sdk "$original"; }; then
            echo "已恢复 $original 配置，但 SDK 未恢复运行" >&2
        else
            echo "切换失败，已恢复 $original 后端及原 SDK 运行状态" >&2
        fi
    else
        rm -f -- "$backup"
    fi
    if [ -n "$staged" ]; then rm -f -- "$staged"; fi
    exit "$code"
}
trap finish_switch EXIT
trap 'exit 130' HUP INT TERM
cp -p -- "$cfg" "$backup"
staged="$(mktemp "$cfg.new.XXXXXX")"
cp -p -- "$backup" "$staged"
python3 - "$staged" "$target" <<'PY'
import json
import sys

path, target = sys.argv[1:]
with open(path, encoding='utf-8') as source:
    config = json.load(source)
config['backend'] = target
with open(path, 'w', encoding='utf-8') as output:
    json.dump(config, output, ensure_ascii=False, indent=2)
    output.write('\n')
PY
touched=1
if [ "$was_running" -eq 1 ]; then stop_sdk transition; fi
mv -f -- "$staged" "$cfg"
if [ "$was_running" -eq 1 ]; then
    start_sdk "$target"
    verify_sdk "$target"
fi
"""


class HttpLink:
    """Externally managed SDK for telemetry, or a loopback connection to a simulator."""

    def __init__(self, spec):
        self.spec = spec
        self.host, self.port, self.token = spec.get('host', LOOPBACK), spec.get('sdk_port', 8801), ''
        self.can_start = False
        self.identity = ''
        self.min_takeoff_battery = spec.get('min_takeoff_battery')
        self.capabilities = frozenset(spec.get('capabilities', ('camera', 'track', 'velocity', 'waypoint')))
        self.axes = frozenset(spec.get('axes', ('x', 'y', 'yaw')))

    def grounded(self, state):
        return state.get('landed_state') == 1 and state.get('armed') is False

    def can_move(self, state):
        if 'flight' in self.capabilities:
            return state.get('armed') is True and state.get('airborne') is True
        return state.get('motion_ready') is True

    def transport_lost(self):
        return False

    def open(self):
        self.token = os.environ.get(self.spec.get('token_env', ''), '')
        self.request('/state')

    def request(self, path, body=None, *, timeout=1.4):
        return sdk_request(self.host, self.port, self.token, path, body, timeout)

    def close(self):
        self.token = ''


class OwlLink(HttpLink):
    def __init__(self, spec):
        super().__init__(spec)
        self.host = LOOPBACK
        self.relay = self.tunnel = None
        self.sdk_lease = None
        self.ssh = []
        self.installed = False
        self.configured_backend = None
        self.backend_options = ()
        self.ssid = spec.get('ssid', '')
        self.interface = spec.get('interface')
        self.stage = '未连接'
        self.remote_port = None
        self.capabilities |= {'flight', 'map3d'}
        self.axes = frozenset(('x', 'y', 'z', 'yaw'))

    def transport_lost(self):
        return self.tunnel is not None and self.tunnel.poll() is not None

    def _remote_guard(self):
        guard = (
            'set -eo pipefail\n'
            'root="$HOME/uav_agent"\n'
            'actual="$(iw dev wlan0 info | awk \'/ssid /{print $2}\')"\n'
        )
        if self.ssid:
            guard += (
                'test "$actual" = '
                + shlex.quote(self.ssid)
                + ' || { echo "热点身份不匹配 · $actual" >&2; exit 19; }\n'
            )
        return guard

    def _remote(self, script, timeout=10):
        result = run_process([*self.ssh, 'bash -s'], script=self._remote_guard() + script, timeout=timeout)
        if result.returncode:
            raise FleetError(result.stderr.strip()[-500:] or result.stdout.strip()[-500:] or 'SSH 指令失败')
        return result.stdout

    def open(self, *, associate=True):
        try:
            self._open(associate=associate)
        except (OSError, ValueError, FleetError, IndexError) as exc:
            stage = self.stage
            self.close()
            raise FleetError(f'{stage}失败 · {exc}') from exc

    def _open(self, *, associate):
        spec = self.spec
        self.stage = '网卡绑定'
        if spec.get('auto_interface'):
            self.interface = None
            self.interface, index = spec['_wifi_inventory'].resolve(spec['id'])
        else:
            index = self._bind_configured_interface(associate)
        address = spec.get('host', '192.168.2.20')
        port = spec.get('ssh_port', 22)
        target = address
        if index:
            if os.name != 'nt':
                raise FleetError('绑定网卡索引需要 Windows')
            ipaddress.IPv4Address(address)
            self.relay = Relay(address, port, index)
            target, port = self.relay.server_address
        ssh_user = spec.get('ssh_user', 'visbot')
        host_key_alias = spec.get('host_key_alias', spec.get('ssh_host_key', address))
        self.ssh = [
            'ssh',
            '-T',
            '-o',
            'BatchMode=yes',
            '-o',
            'ConnectTimeout=5',
            '-o',
            'StrictHostKeyChecking=yes',
            '-o',
            f'HostKeyAlias={host_key_alias}',
            '-o',
            'ServerAliveInterval=4',
            '-o',
            'ServerAliveCountMax=2',
            '-p',
            str(port),
            '-l',
            ssh_user,
            '--',
            target,
        ]
        try:
            self.stage = 'SSH TCP 连接'
            if self.relay:
                self.relay.wait_for_peer()
            self.stage = 'SSH 登录与设备身份核验'
            inspect = self._remote(
                OWL_CONFIG + 'hostname\nprintf "%s\\n" "$actual"\n'
                'if [ -x "$root/uav.sh" ] && [ -s "$root/token" ]; then\n'
                '    env -u OWL_TOKEN "$root/uav.sh" url\n'
                '    python3 -c "import json,sys; cfg=json.load(open(sys.argv[1])); '
                "print(cfg.get('min_takeoff_battery', 0.3)); print(cfg.get('backend', 'native'))\""
                ' "$cfg"\n    backend_options\nfi\n',
            ).splitlines()
            self.identity = inspect[1] or inspect[0]
            if len(inspect) < 3:
                return
            self.stage = '机上 SDK 配置读取'
            url = urlsplit(inspect[2])
            if len(inspect) > 3:
                self.min_takeoff_battery = float(inspect[3])
            if len(inspect) > 4:
                self.configured_backend = inspect[4]
            if len(inspect) > 5:
                self.backend_options = tuple(
                    backend for backend in OWL_BACKENDS if backend in inspect[5].split()
                )
            self.token = parse_qs(url.fragment).get('token', [''])[0]
            if not self.token or not url.port:
                raise FleetError('远端 SDK 未提供有效的控制凭据')
            self.remote_port = url.port
            self.stage = 'SSH 端口转发'
            self.port = local_port()
            self.tunnel = subprocess.Popen(
                [
                    *self.ssh[:-2],
                    '-N',
                    '-o',
                    'ExitOnForwardFailure=yes',
                    '-L',
                    f'{LOOPBACK}:{self.port}:127.0.0.1:{url.port}',
                    *self.ssh[-2:],
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=NO_WINDOW,
            )
            wait_for_port(self.port, self.tunnel)
            self.installed = self.can_start = True
            self.stage = '已连接'
        except (OSError, ValueError, FleetError):
            self.close()
            raise

    def _bind_configured_interface(self, associate):
        interface = self.interface
        index = interface_index(interface, self.spec.get('interface_index'))
        wifi = self.spec.get('_wifi_inventory')
        if index and os.name == 'nt' and wifi and wifi.protected_macs:
            if any(
                adapter['ifIndex'] == index and wifi.is_protected(adapter)
                for adapter in physical_adapters().values()
            ):
                raise FleetError('使用了保留的上网网卡')
        self.stage = 'Wi-Fi 连接'
        if associate:
            associate_wifi(interface, self.ssid, self.spec.get('profile', self.ssid))
        elif interface:
            current = wifi_status().get(interface, {}).get('ssid')
            if current != self.ssid:
                raise FleetError(f'{interface} 当前热点为 {current or "未连接/无法读取"}，预期 {self.ssid}')
        return index

    def is_running(self):
        if not self.installed:
            return False
        value = self._remote("if pgrep -f 'robot_sdk[.]server' >/dev/null; then echo running; fi\n")
        return value.strip() == 'running'

    def switch_sdk(self, on):
        if not self.installed:
            raise FleetError('这台 OWL 尚未安装 SDK 或缺少本机 token')
        action = (
            r"""
configured="$(read_backend)"
start_sdk "$configured"
if [ "$configured" = ego_planner ] && ! verify_sdk "$configured"; then
    stop_sdk
    exit 26
fi
"""
            if on
            else 'stop_sdk'
        )
        output = self._remote(
            OWL_CONFIG + OWL_ROS + OWL_SDK + f'\nlock_sdk -x\n{action}\nsdk_status\n',
            timeout=75 if on else 45,
        )
        self._read_backend_status(output.splitlines()[-3:])

    def backend_status(self):
        output = self._remote(OWL_CONFIG + '\nlock_sdk -s\nsdk_status\n', timeout=6).splitlines()
        return self._read_backend_status(output)

    def _read_backend_status(self, output):
        if len(output) != 3 or output[0] not in OWL_BACKENDS or output[1] not in ('running', 'stopped'):
            raise FleetError('无法确认机上 SDK 后端和运行状态')
        self.configured_backend = output[0]
        self.backend_options = tuple(backend for backend in OWL_BACKENDS if backend in output[2].split())
        return output[1] == 'running'

    def set_backend(self, backend, *, running):
        if not self.installed or backend not in OWL_BACKENDS:
            raise FleetError('机上 SDK 或目标后端不可用')
        arguments = f'\ntarget={shlex.quote(backend)}\nexpected_running={int(running)}\n'
        self._remote(OWL_CONFIG + OWL_ROS + OWL_SDK + arguments + OWL_SET_BACKEND, timeout=125)
        self.configured_backend = backend

    def hold_sdk(self):
        """Keep SDK lifecycle operations locked out for a live mission."""
        if not self.installed or self.sdk_lease is not None:
            raise FleetError('任务无法保留机上 SDK')
        script = self._remote_guard() + OWL_CONFIG + '\nlock_sdk -s\necho ready\nread -r unused\n'
        lease = subprocess.Popen(
            [*self.ssh, 'bash -c ' + shlex.quote(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        )
        self.sdk_lease = lease
        handshake = []
        reader = threading.Thread(target=lambda: handshake.append(lease.stdout.readline()), daemon=True)
        reader.start()
        reader.join(timeout=8)
        if handshake != [b'ready\n'] or lease.poll() is not None:
            raise FleetError('无法保留机上 SDK，请确认未在启停或切换后端')

    def release_sdk(self):
        if self.sdk_lease:
            self.sdk_lease.stdin.close()
            finish_process(self.sdk_lease)
            self.sdk_lease.stdout.close()
            self.sdk_lease = None

    def close(self):
        self.release_sdk()
        finish_process(self.tunnel)
        self.tunnel = None
        if self.relay:
            self.relay.shutdown()
            self.relay.server_close()
            self.relay = None
        self.can_start = self.installed = False
        self.configured_backend = None
        self.backend_options = ()
        super().close()


class DemoLink(HttpLink):
    def __init__(self, spec):
        super().__init__(spec)
        self.can_start = True
        self.process = None
        self.capabilities |= {'flight', 'map3d'}
        self.axes = frozenset(('x', 'y', 'z', 'yaw'))

    def open(self):
        self.token = 'fleet-demo'
        self.identity = '本机模拟器'

    def switch_sdk(self, on):
        if not on:
            finish_process(self.process)
            self.process = None
            return
        self.port = local_port()
        self.map_epoch = uuid.uuid4().hex
        self.process = subprocess.Popen(
            [sys.executable, '-m', 'robot_sdk.sim.run_sim', '--port', str(self.port), '--token', self.token],
            cwd=Path(__file__).resolve().parents[1],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        )
        try:
            wait_for_port(self.port, self.process, timeout=12)
        except FleetError:
            self.switch_sdk(False)
            raise

    def request(self, path, body=None, *, timeout=1.4):
        if path not in ('/map3d', '/survey/scan'):
            return super().request(path, body, timeout=timeout)
        state = super().request('/state', timeout=timeout)['state']
        if not state['localisation_ok']:
            return {'status': 'stale'}
        if path == '/survey/scan':
            return self.survey_scan(state)
        # The two demo views share a wall and an object in a single metric scene.
        tx, ty, tz, yaw = self.spec.get('map_pose') or (0, 0, 0, 0)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        scene = [(i * 0.15, 1.8, k * 0.15) for i in range(-18, 19) for k in range(10)]
        scene.extend(
            (i * 0.15, j * 0.15, k * 0.15)
            for i in range(-2, 3)
            for j in range(-7, -3)
            for k in range(6)
            if i in (-2, 2) or j in (-7, -4) or k == 5
        )
        occupied = []
        for x, y, z in scene:
            local = (c * (x - tx) + s * (y - ty), -s * (x - tx) + c * (y - ty), z - tz)
            if abs(local[0] - state['position'][0]) <= 2.1:
                occupied.append(local)
        return dict(
            status='ready',
            format='occupancy3d-v1',
            frame_id='world',
            epoch=self.map_epoch,
            stamp_s=time.time(),
            timestamp_source='receipt',
            voxel_m=0.15,
            occupied=occupied,
            position=state['position'],
            heading=state['heading'],
        )

    def survey_scan(self, state):
        # A fixed asymmetric room, viewed from the two demo devices' distinct odometry frames.
        tx, ty, tz, yaw = self.spec.get('map_pose') or (0, 0, 0, 0)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        scene = set()
        for i in range(-24, 31):
            for j in range(-18, 21):
                scene.add((i, j, 0))
        for k in range(27):
            scene.update((i, 20, k) for i in range(-24, 31))
            scene.update((-24, j, k) for j in range(-18, 21))
            scene.update((i, -18, k) for i in range(5, 31))
        for k in range(15):
            scene.update((7, j, k) for j in range(-9, 3))
            scene.update((i, -9, k) for i in range(7, 18))
        scene.update((i, j, 14) for i in range(7, 18) for j in range(-9, 3))
        points = [
            (
                round(c * (x / 10 - tx) + s * (y / 10 - ty), 4),
                round(-s * (x / 10 - tx) + c * (y / 10 - ty), 4),
                z / 10 - tz,
            )
            for x, y, z in sorted(scene)
        ]
        position = state['position']
        context = dict(
            session=state['localization_session'], frame=state['odom_frame'], epoch=state['odom_epoch']
        )
        return dict(
            status='ready',
            context=context,
            stamp_s=state['odom_stamp_s'],
            position=position,
            origin=[position[0], position[1], position[2] + 0.11],
            heading=state['heading'],
            points=points,
        )

    def close(self):
        self.switch_sdk(False)
        super().close()


class UnitreeLink(HttpLink):
    def __init__(self, spec):
        super().__init__(spec)
        self.host = LOOPBACK
        self.capabilities = frozenset(('camera', 'waypoint', 'follow_waypoints', 'map3d'))
        self.axes = frozenset(('x', 'y', 'yaw'))
        self.identity = spec['robot_id']

    def open(self):
        token_file = Path(__file__).resolve().parents[2] / self.spec['token_file']
        try:
            self.token = token_file.read_text(encoding='utf-8').strip()
        except OSError as exc:
            raise FleetError('无法读取本机 Go2 SDK token 文件') from exc
        if not self.token:
            raise FleetError('Go2 SDK token 为空')
        self.request('/state')

    def request(self, path, body=None, *, timeout=1.4):
        data = super().request(path, body, timeout=timeout)
        if path != '/state':
            return data
        s = data['state']
        if s.get('kind') != 'unitree' or s.get('robot_id') != self.identity:
            raise FleetError('SSH 转发所连接的 Go2 身份与设备配置不符')
        if 'velocity' in s.get('capabilities', ()):
            self.capabilities |= {'velocity'}
        else:
            self.capabilities -= {'velocity'}
        odom = s.get('odometry') or {}
        localised = odom.get('received_age_s', 99) < 0.5 and finite_list(odom.get('position'), 3)
        monitor = s.get('monitor') or {}
        battery = monitor.get('battery') or {}
        soc = battery.get('soc_pct') if battery.get('age_s', 99) < 2 else None
        chassis = s.get('chassis') or {}
        s.update(
            position=odom.get('position') if localised else None,
            localisation_ok=localised,
            battery_fraction=soc / 100 if soc is not None else None,
            motion_ready=bool(
                localised
                and s.get('action_available')
                and chassis.get('ready')
                and chassis.get('lease_confirmed')
            ),
        )
        return data
