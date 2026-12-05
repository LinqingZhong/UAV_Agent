"""Local connections to a fleet. SSH and device credentials stay on the operator's PC."""
from __future__ import annotations

import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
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
from urllib.parse import parse_qs, urlsplit
import uuid


class FleetError(RuntimeError):
    pass


class SdkHttpError(FleetError):
    def __init__(self, status, message):
        super().__init__(f"SDK {status} · {message}")
        self.status = status


LOOPBACK = "127.0.0.1"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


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
    raise FleetError("本机转发端口没有就绪，请检查 SSH 端口转发权限")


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
    return (isinstance(values, (list, tuple)) and len(values) == length
            and all(type(v) in (int, float) and math.isfinite(v) for v in values))


def sdk_request(host, port, token, path, body=None, timeout=1.4):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        if body is None:
            conn.request("GET", path, headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            conn.request("POST", path, json.dumps(body, allow_nan=False), headers)
        response = conn.getresponse()
        mime = response.headers.get_content_type()
        payload = response.read(8 * 1024 * 1024 + 1)
        if len(payload) > 8 * 1024 * 1024:
            raise FleetError("SDK 响应超过 8 MB")
        if response.status >= 400:
            try:
                message = json.loads(payload).get("error") or f"HTTP {response.status}"
            except (ValueError, AttributeError):
                message = f"HTTP {response.status}"
            if isinstance(message, dict):
                message = message.get("message", str(message))
            raise SdkHttpError(response.status, message)
        if mime in ("image/jpeg", "image/png"):
            return payload
        if mime != "application/json":
            raise FleetError("设备没有返回兼容的 SDK 数据")
        return json.loads(payload, parse_constant=lambda value: None)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise FleetError(f"SDK 无响应 · {exc}") from exc
    finally:
        conn.close()


def run_process(args, *, script=None, timeout=10):
    try:
        payload = script.encode("utf-8") if script is not None else None
        result = subprocess.run(args, input=payload, capture_output=True, timeout=timeout, creationflags=NO_WINDOW)
        return subprocess.CompletedProcess(args, result.returncode, result.stdout.decode("utf-8", "replace"),
                                           result.stderr.decode("utf-8", "replace"))
    except FileNotFoundError as exc:
        raise FleetError(f"本机缺少命令 · {args[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise FleetError(f"命令响应超时 · {args[0]}") from exc


def wifi_status():
    if os.name != "nt":
        return {}
    result = run_process(["netsh", "wlan", "show", "interfaces"], timeout=4)
    interfaces = {}
    current = None
    for line in result.stdout.splitlines():
        label, sep, value = line.strip().partition(":")
        if not sep:
            continue
        label, value = label.strip(), value.strip()
        if label in ("Name", "名称"):
            current = interfaces.setdefault(value, {})
        if current is not None and label in ("SSID", "GUID", "Profile", "配置文件"):
            key = label.lower() if label in ("GUID", "SSID") else "profile"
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
    if os.name != "nt":
        raise FleetError("自动连接 Wi-Fi 需要 Windows")
    old = wifi_status().get(interface, {})
    if old.get("ssid") == ssid:
        return
    refresh_wifi_scan(old.get("guid"))
    networks = run_process(["netsh", "wlan", "show", "networks", f"interface={interface}"], timeout=5)
    available = re.findall(r"^\s*SSID\s+\d+\s*:\s*(.+?)\s*$", networks.stdout, re.MULTILINE)
    if ssid not in available:
        raise FleetError(f"{interface} 未扫描到 {ssid}")
    args = ["netsh", "wlan", "connect", f"name={profile}", f"ssid={ssid}", f"interface={interface}"]
    result = run_process(args, timeout=5)
    if result.returncode:
        raise FleetError(f"{interface} 无法连接 {ssid}，请检查 Windows 保存的 Wi-Fi 配置")
    for _ in range(12):
        if wifi_status().get(interface, {}).get("ssid") == ssid:
            return
        time.sleep(0.4)
    if old.get("profile"):
        run_process(["netsh", "wlan", "connect", f"name={old['profile']}", f"interface={interface}"], timeout=5)
    raise FleetError(f"{interface} 连接 {ssid} 超时")


def interface_index(name, configured):
    if name and os.name == "nt":
        # Resolve the Windows adapter alias even after a USB adapter is reinstalled.
        import ctypes
        from ctypes import wintypes
        luid, index = ctypes.c_uint64(), wintypes.ULONG()
        iphlp = ctypes.windll.iphlpapi
        if (iphlp.ConvertInterfaceAliasToLuid(ctypes.c_wchar_p(name), ctypes.byref(luid))
                or iphlp.ConvertInterfaceLuidToIndex(ctypes.byref(luid), ctypes.byref(index))):
            raise FleetError(f"Windows 找不到网卡 {name}")
        return index.value
    return configured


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
            peer.setsockopt(socket.IPPROTO_IP, 31, struct.pack("!I", self.index))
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
                    raise FleetError(f"网卡 {self.index} 到 {self.target[0]} 的 SSH TCP 连接未就绪 · {exc}") from exc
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
restore_vendor() {
    if [ -f "$root/.fleet-vendor-paused" ]; then
        if ! rosnode list | grep -qx /mavros_controller; then
            sudo -n systemd-run --quiet --unit="owl-fleet-restore-$(date +%s%N)" \
              --property="WorkingDirectory=$HOME" --setenv="ROS_IP=$ROS_IP" \
              --setenv="ROS_MASTER_URI=$ROS_MASTER_URI" /bin/bash -c \
              'source /opt/ros/noetic/setup.bash && source /home/visbot/ros_ws/devel/setup.bash &&
               exec roslaunch mavros_controller captain.launch'
        fi
        for n in $(seq 1 12); do
            if rosnode list | grep -qx /mavros_controller; then
                rm -f -- "$root/.fleet-vendor-paused"
                return
            fi
            sleep .3
        done
        echo 'SDK 已停止，但原厂控制节点未恢复' >&2
        return 1
    fi
}
grounded || { echo '飞控尚未确认在地面且未解锁' >&2; exit 20; }
"""

OWL_START = r"""
command -v rosnode >/dev/null
if ! pgrep -f 'robot_sdk[.]server' >/dev/null && rosnode list | grep -qx /mavros_controller; then
    sudo -n systemd-run --quiet --wait --collect --unit="owl-fleet-check-$(date +%s%N)" /bin/true ||
        { echo 'SSH 账号需要运行 systemd-run 的权限以恢复原厂控制节点' >&2; exit 21; }
    touch "$root/.fleet-vendor-paused"
    if ! timeout 8 rosnode kill /mavros_controller >/dev/null ||
       rosnode list | grep -qx /mavros_controller; then
        restore_vendor
        echo '原厂设定点节点仍在线' >&2
        exit 22
    fi
fi
if ! env -u OWL_TOKEN "$root/uav.sh" start | sed '/#token=/d'; then
    "$root/uav.sh" stop
    restore_vendor
    exit 23
fi
"""

OWL_STOP = r"""
"$root/uav.sh" stop
restore_vendor
"""


class HttpLink:
    """Externally managed SDK for telemetry, or a loopback connection to a simulator."""

    def __init__(self, spec):
        self.spec = spec
        self.host, self.port, self.token = spec.get("host", LOOPBACK), spec.get("sdk_port", 8801), ""
        self.can_start = False
        self.identity = ""
        self.min_takeoff_battery = spec.get("min_takeoff_battery")
        self.capabilities = frozenset(spec.get("capabilities", ("camera", "track", "velocity", "waypoint")))
        self.axes = frozenset(spec.get("axes", ("x", "y", "yaw")))

    def grounded(self, state):
        return state.get("landed_state") == 1 and state.get("armed") is False

    def can_move(self, state):
        if "flight" in self.capabilities:
            return state.get("armed") is True and state.get("airborne") is True
        return state.get("motion_ready") is True

    def transport_lost(self):
        return False

    def open(self):
        self.token = os.environ.get(self.spec.get("token_env", ""), "")
        self.request("/state")

    def request(self, path, body=None, *, timeout=1.4):
        return sdk_request(self.host, self.port, self.token, path, body, timeout)

    def close(self):
        self.token = ""


class OwlLink(HttpLink):
    def __init__(self, spec):
        super().__init__(spec)
        self.host = LOOPBACK
        self.relay = self.tunnel = None
        self.ssh = []
        self.installed = False
        self.configured_backend = None
        self.ssid = spec.get("ssid", "")
        self.capabilities |= {"flight", "map3d"}
        self.axes = frozenset(("x", "y", "z", "yaw"))

    def transport_lost(self):
        return self.tunnel is not None and self.tunnel.poll() is not None

    def _remote(self, script, timeout=10):
        guard = (
            "set -eo pipefail\n"
            "root=\"$HOME/uav_agent\"\n"
            "actual=\"$(iw dev wlan0 info | awk '/ssid /{print $2}')\"\n"
        )
        if self.ssid:
            guard += ("test \"$actual\" = " + shlex.quote(self.ssid)
                      + " || { echo \"热点身份不匹配 · $actual\" >&2; exit 19; }\n")
        result = run_process([*self.ssh, "bash -s"], script=guard + script, timeout=timeout)
        if result.returncode:
            raise FleetError(result.stderr.strip()[-500:] or result.stdout.strip()[-500:] or "SSH 指令失败")
        return result.stdout

    def open(self):
        spec = self.spec
        interface = spec.get("interface")
        index = interface_index(interface, spec.get("interface_index"))
        associate_wifi(interface, self.ssid, spec.get("profile", self.ssid))
        address = spec.get("host", "192.168.2.20")
        port = spec.get("ssh_port", 22)
        target = address
        if index:
            if os.name != "nt":
                raise FleetError("绑定网卡索引需要 Windows")
            ipaddress.IPv4Address(address)
            self.relay = Relay(address, port, index)
            target, port = self.relay.server_address
        ssh_user = spec.get("ssh_user", "visbot")
        host_key_alias = spec.get("host_key_alias", spec.get("ssh_host_key", address))
        self.ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                    "-o", "StrictHostKeyChecking=yes", "-o", f"HostKeyAlias={host_key_alias}",
                    "-o", "ServerAliveInterval=4", "-o", "ServerAliveCountMax=2",
                    "-p", str(port), "-l", ssh_user, "--", target]
        try:
            if self.relay:
                self.relay.wait_for_peer()
            inspect = self._remote(
                'hostname\nprintf "%s\\n" "$actual"\n'
                'if [ -x "$root/uav.sh" ] && [ -s "$root/token" ]; then\n'
                '    env -u OWL_TOKEN "$root/uav.sh" url\n'
                '    python3 -c "import json,sys; cfg=json.load(open(sys.argv[1])); '
                'print(cfg.get(\'min_takeoff_battery\', 0.3)); print(cfg.get(\'backend\', \'native\'))"'
                ' "$root/sdk/deploy/owl/robot.json"\nfi\n',
            ).splitlines()
            self.identity = inspect[1] or inspect[0]
            if len(inspect) < 3:
                return
            url = urlsplit(inspect[2])
            if len(inspect) > 3:
                self.min_takeoff_battery = float(inspect[3])
            if len(inspect) > 4:
                self.configured_backend = inspect[4]
            self.token = parse_qs(url.fragment).get("token", [""])[0]
            if not self.token or not url.port:
                raise FleetError("远端 SDK 未提供有效的控制凭据")
            self.port = local_port()
            self.tunnel = subprocess.Popen(
                [*self.ssh[:-2], "-N", "-o", "ExitOnForwardFailure=yes",
                 "-L", f"{LOOPBACK}:{self.port}:127.0.0.1:{url.port}", *self.ssh[-2:]],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=NO_WINDOW,
            )
            wait_for_port(self.port, self.tunnel)
            self.installed = self.can_start = True
        except (OSError, ValueError, FleetError):
            self.close()
            raise

    def is_running(self):
        if not self.installed:
            return False
        value = self._remote("if pgrep -f 'robot_sdk[.]server' >/dev/null; then echo running; fi\n")
        return value.strip() == "running"

    def switch_sdk(self, on):
        if not self.installed:
            raise FleetError("这台 OWL 尚未安装 SDK 或缺少本机 token")
        self._remote(OWL_ROS + (OWL_START if on else OWL_STOP), timeout=38)

    def close(self):
        finish_process(self.tunnel)
        self.tunnel = None
        if self.relay:
            self.relay.shutdown()
            self.relay.server_close()
            self.relay = None
        self.can_start = self.installed = False
        self.configured_backend = None
        super().close()


class DemoLink(HttpLink):
    def __init__(self, spec):
        super().__init__(spec)
        self.can_start = True
        self.process = None
        self.capabilities |= {"flight", "map3d"}
        self.axes = frozenset(("x", "y", "z", "yaw"))

    def open(self):
        self.token = "fleet-demo"
        self.identity = "本机模拟器"

    def switch_sdk(self, on):
        if not on:
            finish_process(self.process)
            self.process = None
            return
        self.port = local_port()
        self.map_epoch = uuid.uuid4().hex
        self.process = subprocess.Popen(
            [sys.executable, "-m", "robot_sdk.sim.run_sim", "--port", str(self.port), "--token", self.token],
            cwd=Path(__file__).resolve().parents[1], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
        )
        try:
            wait_for_port(self.port, self.process, timeout=12)
        except FleetError:
            self.switch_sdk(False)
            raise

    def request(self, path, body=None, *, timeout=1.4):
        if path != '/map3d':
            return super().request(path, body, timeout=timeout)
        state = super().request('/state', timeout=timeout)['state']
        if not state['localisation_ok']:
            return {'status': 'stale'}
        # The two demo views share a wall and an object in a single metric scene.
        tx, ty, tz, yaw = self.spec.get('map_pose') or (0, 0, 0, 0)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        scene = [(i*.15, 1.8, k*.15) for i in range(-18, 19) for k in range(10)]
        scene.extend((i*.15, j*.15, k*.15) for i in range(-2, 3) for j in range(-7, -3)
                     for k in range(6) if i in (-2, 2) or j in (-7, -4) or k == 5)
        occupied = []
        for x, y, z in scene:
            local = (c*(x-tx)+s*(y-ty), -s*(x-tx)+c*(y-ty), z-tz)
            if abs(local[0]-state['position'][0]) <= 2.1:
                occupied.append(local)
        return dict(status='ready', format='occupancy3d-v1', frame_id='world', epoch=self.map_epoch,
                    stamp_s=time.time(), timestamp_source='receipt', voxel_m=.15, occupied=occupied,
                    position=state['position'], heading=state['heading'])

    def close(self):
        self.switch_sdk(False)
        super().close()


class UnitreeLink(HttpLink):
    def __init__(self, spec):
        super().__init__(spec)
        self.host = LOOPBACK
        self.capabilities = frozenset(("camera", "waypoint", "follow_waypoints", "map3d"))
        self.axes = frozenset(("x", "y", "yaw"))
        self.identity = spec["robot_id"]

    def open(self):
        token_file = Path(__file__).resolve().parents[2] / self.spec["token_file"]
        try:
            self.token = token_file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise FleetError("无法读取本机 Go2 SDK token 文件") from exc
        if not self.token:
            raise FleetError("Go2 SDK token 为空")
        self.request("/state")

    def request(self, path, body=None, *, timeout=1.4):
        data = super().request(path, body, timeout=timeout)
        if path != "/state":
            return data
        s = data["state"]
        if s.get("kind") != "unitree" or s.get("robot_id") != self.identity:
            raise FleetError("SSH 转发所连接的 Go2 身份与设备配置不符")
        if 'velocity' in s.get('capabilities', ()):
            self.capabilities |= {'velocity'}
        else:
            self.capabilities -= {'velocity'}
        odom = s.get("odometry") or {}
        localised = (odom.get("received_age_s", 99) < .5
                     and finite_list(odom.get("position"), 3))
        monitor = s.get("monitor") or {}
        battery = monitor.get("battery") or {}
        soc = battery.get("soc_pct") if battery.get("age_s", 99) < 2 else None
        chassis = s.get("chassis") or {}
        s.update(position=odom.get("position") if localised else None,
                 localisation_ok=localised,
                 battery_fraction=soc / 100 if soc is not None else None,
                 motion_ready=bool(localised and s.get("action_available")
                                   and chassis.get("ready") and chassis.get("lease_confirmed")))
        return data
