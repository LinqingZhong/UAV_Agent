"""Run the multi-robot console on the operator's computer."""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .fleet_transport import (
    LOOPBACK,
    OWL_BACKENDS,
    DemoLink,
    FleetError,
    HttpLink,
    OwlLink,
    finite_list,
)
from .go2.link import Go2Link
from .ground_survey import GroundSurvey
from .inventory import DEFAULT_CONFIG, configuration, resolve_config_path, validated_specs
from .inventory import inventory as inventory
from .mapping import FusionMap
from .recording import ConsoleRecording
from .survey import Survey
from .survey_map import FILE_LIMIT
from .vision_tunnel import configured_tunnel

WEB = Path(__file__).resolve().with_name('web')
FILES = {
    '/': ('multi.html', 'text/html; charset=utf-8'),
    '/multi.html': ('multi.html', 'text/html; charset=utf-8'),
    '/multi.css': ('multi.css', 'text/css; charset=utf-8'),
    '/camera.js': ('camera.js', 'text/javascript; charset=utf-8'),
    '/multi.js': ('multi.js', 'text/javascript; charset=utf-8'),
    '/agent.html': ('agent.html', 'text/html; charset=utf-8'),
    '/agent.css': ('agent.css', 'text/css; charset=utf-8'),
    '/agent.js': ('agent.js', 'text/javascript; charset=utf-8'),
    '/recording.js': ('recording.js', 'text/javascript; charset=utf-8'),
    '/map3d.js': ('map3d.js', 'text/javascript; charset=utf-8'),
    '/survey.js': ('survey.js', 'text/javascript; charset=utf-8'),
    '/ground.js': ('ground.js', 'text/javascript; charset=utf-8'),
    '/go2_keyboard.js': ('go2_keyboard.js', 'text/javascript; charset=utf-8'),
}
LINK_TYPES = {'owl': OwlLink, 'demo': DemoLink, 'http': HttpLink, 'go2': Go2Link}
PALETTE = ('#087d70', '#4660aa', '#a65d19', '#a34777', '#567426', '#7556a1')
JOG_TIMEOUT = 0.6
ACTIONS = {
    'connect',
    'sdk',
    'control',
    'set_backend',
    'jog',
    'release',
    'hover',
    'takeoff',
    'land',
    'land_smooth',
    'waypoint',
}
LIFECYCLE = {'connect', 'sdk', 'control'}
SURVEY_API_VERSION = 2


def number(value, low, high, label):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise FleetError(f'{label} 必须在 {low} 到 {high} 之间')
    return float(value)


def demo_inventory():
    return [
        {'id': 'OWL-01', 'kind': 'drone', 'provider': 'demo', 'map_pose': [-0.8, 0.0, 0.0, 0.0]},
        {'id': 'OWL-02', 'kind': 'drone', 'provider': 'demo', 'map_pose': [0.8, 0.0, 0.0, 0.0]},
    ]


def gimbal_warning(state):
    gimbal = state.get('gimbal') or {}
    fault = gimbal.get('fault')
    if not fault or state.get('camera_source') != 'gimbal':
        return ''
    measured = gimbal.get('measured_pitch')
    if fault == 'feedback_stale' or type(measured) not in (int, float):
        return '云台反馈失效'
    issue = '越界' if fault == 'pitch_out_of_range' else '未到位'
    return f'云台{issue} {math.degrees(measured):.1f}°'


class Device:
    def __init__(self, spec, color):
        self.spec = spec
        self.id = spec['id']
        self.kind = spec.get('kind', 'drone')
        self.provider = spec.get('provider', 'owl')
        self.transform = spec.get('map_pose')
        if self.transform is not None and not finite_list(self.transform, 4):
            raise FleetError(f'{self.id} 的 map_pose 应为 [x, y, z, yaw_deg]')
        self.link = LINK_TYPES[self.provider](spec)
        self.color = color
        self.lock = threading.RLock()
        self.linked = self.sdk = self.enabled = self.jogging = False
        self.last_seq = -1
        self.last_poll = 0.0
        self.state = None
        self.job = None
        self.agent_run = None
        self.note = ''
        self.poll_error = ''
        self.backend_pending = False
        self.backend_poll = 0.0

    def _poll(self, *, force=False):
        if self.linked and self.link.transport_lost():
            self.link.close()
            self.linked = self.sdk = self.enabled = self.jogging = False
            self.state = self.job = None
            self.poll_error = ''
            if not self.backend_pending:
                self.note = 'SSH 转发已断开，可重新连接设备'
            return
        if self.backend_pending:
            now = time.monotonic()
            if not self.linked or (not force and now - self.backend_poll < 2):
                return
            self.backend_poll = now
            try:
                self.sdk = self.link.backend_status()
            except FleetError:
                return
            if not self.sdk:
                self.backend_pending = False
                self.poll_error = ''
            force = True
        if not self.sdk or (not force and time.monotonic() - self.last_poll < 0.3):
            return
        self.last_poll = time.monotonic()
        try:
            data = self.link.request('/state', timeout=0.85)
            state = data['state']
            if self.backend_pending and state.get('backend') not in OWL_BACKENDS:
                raise FleetError('等待有效的后端遥测')
            self.state = state
            self.backend_pending = False
            if self.job and self.job.get('status') == 'running':
                self.job = self.link.request(f'/jobs/{self.job["id"]}', timeout=0.65)
                if self.job.get('status') == 'error':
                    self.note = self.job.get('error', {}).get('message', '动作失败')
            self.poll_error = ''
        except (FleetError, KeyError, TypeError) as exc:
            self.state = None
            self.enabled = self.jogging = False
            self.poll_error = str(exc)

    def capabilities(self):
        if (self.state or {}).get('backend') == 'captain':
            return self.link.capabilities - {'velocity'}
        return self.link.capabilities

    def view(self):
        with self.lock:
            self._poll()
            state = self.state or {}
            position = state.get('position')
            capabilities = self.capabilities()
            configured_backend = self.link.configured_backend if self.provider == 'owl' else None
            return {
                'id': self.id,
                'name': self.spec.get('name', self.id),
                'color': self.color,
                'kind': self.kind,
                'provider': self.provider,
                'identity': self.link.identity,
                'address': getattr(self.link, 'ssh_address', None)
                or self.spec.get('ssid')
                or self.spec.get('host')
                or '本机',
                'interface': self.link.interface
                if self.spec.get('auto_interface')
                else self.spec.get('interface'),
                'linked': self.linked,
                'sdk': self.sdk,
                'capabilities': sorted(capabilities),
                'axes': sorted(self.link.axes),
                'controllable': bool(capabilities & {'velocity', 'waypoint', 'flight'}),
                'motion_ready': self.link.can_move(state),
                'motion_blocked': state.get('motion_blocked'),
                'drive_model': state.get('drive_model', self.spec.get('drive_model')),
                'avoidance_enabled': state.get('avoidance_enabled'),
                'native_task': state.get('native_task'),
                'native_mapping': state.get('native_mapping'),
                'lidar_ok': state.get('lidar_ok'),
                'motor_temperatures_c': state.get('motor_temperatures_c'),
                'can_start': self.link.can_start,
                'enabled': self.enabled,
                'online': self.state is not None,
                'position': position if finite_list(position, 3) else None,
                'map_pose': self.transform,
                'heading': state.get('heading', state.get('yaw')),
                'mode': state.get('mode'),
                'armed': state.get('armed') is True,
                'rc_ok': state.get('rc_ok') is True,
                'airborne': state.get('airborne') is True,
                'landed_state': state.get('landed_state'),
                'backend': state.get('backend'),
                'configured_backend': configured_backend,
                'backend_options': self.link.backend_options
                if self.provider == 'owl' and self.link.can_start
                else (),
                'backend_pending': self.backend_pending,
                'planner_ready': (
                    (state.get('planner') or {}).get('ready') is True
                    if state.get('backend') == 'ego_planner'
                    else None
                ),
                'battery': state.get('battery_fraction'),
                'gimbal_warning': gimbal_warning(state),
                'localised': state.get('localisation_ok') is True,
                'min_takeoff_battery': self.link.min_takeoff_battery,
                'job': ({k: self.job.get(k) for k in ('op', 'status', 'error')} if self.job else None),
                'note': self.poll_error or self.note,
                'agent_busy': self.agent_run is not None or state.get('autonomous_control') is True,
            }

    def connect(self, on):
        if on == self.linked:
            return
        if not on:
            if self.enabled or (self.link.can_start and self.sdk):
                raise FleetError('先锁定控制并停止 SDK，再断开连接')
            self.link.close()
            self.linked = self.sdk = False
            self.state = None
            self.job = None
            return
        try:
            self.link.open()
            self.sdk = self.provider in ('http', 'go2') or (self.provider == 'owl' and self.link.is_running())
        except Exception:
            self.link.close()
            raise
        self.linked = True
        if self.provider == 'owl' and not self.link.installed:
            self.note = '已连接 SSH，机上尚无 SDK 或 token'

    def sdk_switch(self, on):
        if self.backend_pending:
            raise FleetError('切换结果待确认')
        if not self.linked or not self.link.can_start:
            raise FleetError('需要先建立可管理的设备连接')
        if on == self.sdk:
            return
        if not on:
            self._poll(force=True)
            if self.state and not self.link.grounded(self.state):
                raise FleetError('停 SDK 前需要确认飞机在地面且未解锁')
            self.enabled = self.jogging = False
        self.link.switch_sdk(on)
        self.sdk = on
        self.state = None
        self.job = None
        if on:
            self._poll(force=True)

    def set_backend(self, backend, *, running):
        if self.provider != 'owl' or not self.linked or not self.link.can_start:
            raise FleetError('需要先连接可管理的 OWL 设备')
        if self.backend_pending:
            raise FleetError('切换结果待确认')
        if self.enabled or self.jogging:
            raise FleetError('切换后端前请先锁定网页控制')
        self._poll(force=True)
        if not self.linked or (self.sdk and (self.state is None or not self.link.grounded(self.state))):
            raise FleetError('切换后端前需要确认飞机在地面且未解锁')
        if self.sdk != running:
            raise FleetError('SDK 运行状态已变化，请确认后重试')
        if self.job and self.job.get('status') == 'running':
            raise FleetError('上一项动作还在执行')
        try:
            self.link.set_backend(backend, running=running)
        except FleetError:
            self.state = self.job = None
            self.backend_pending = True
            self._poll(force=True)
            raise
        self.state = self.job = None
        self._poll(force=True)
        if running and (self.state or {}).get('backend') != backend:
            self.backend_pending = True
            raise FleetError('已应用后端配置，等待控制台确认遥测')

    def control(self, on):
        if on:
            if self.backend_pending:
                raise FleetError('切换结果待确认')
            self._poll(force=True)
            if self.provider == 'go2' and not self.link.can_move(self.state or {}):
                raise FleetError((self.state or {}).get('motion_blocked') or 'Go2 控制不可用')
            if (
                not self.link.capabilities & {'velocity', 'waypoint', 'flight'}
                or not self.linked
                or not self.sdk
                or not (self.state or {}).get('localisation_ok')
            ):
                raise FleetError('需要可控的 SDK 在线且定位正常')
            self.enabled = True
            return
        self.enabled = False
        if self.sdk and (self.provider == 'go2' or (self.state and self.link.can_move(self.state))):
            self.link.request('/command', {'op': 'hover'})
        self.jogging = False

    def check_motion(self, action):
        if self.agent_run:
            raise FleetError('Agent 任务占用设备，请在 Agent 页面中止或降落')
        if not self.linked or not self.sdk:
            raise FleetError('SDK 未连接')
        capability = {
            'takeoff': 'flight',
            'land': 'flight',
            'land_smooth': 'flight',
            'jog': 'velocity',
            'waypoint': 'waypoint',
        }.get(action)
        if action in ('land', 'land_smooth', 'hover'):
            if capability and capability not in self.capabilities():
                raise FleetError('此设备不支持该动作')
            return
        self._poll()
        if self.backend_pending:
            raise FleetError('切换结果待确认')
        if capability and capability not in self.capabilities():
            raise FleetError('此设备或当前飞控后端不支持该动作')
        if not self.enabled or not (self.state or {}).get('localisation_ok'):
            raise FleetError('需要先解锁控制并确认定位正常')
        if self.job and self.job.get('status') == 'running':
            raise FleetError('上一项动作还在执行')
        if action == 'takeoff':
            if not self.link.grounded(self.state):
                raise FleetError('起飞需要在地面且未解锁')
            minimum = self.link.min_takeoff_battery
            battery = self.state.get('battery_fraction')
            if minimum is not None and (not isinstance(battery, (int, float)) or battery < minimum):
                raise FleetError(f'起飞需要确认电量至少 {minimum:.0%}')
        elif not self.link.can_move(self.state):
            raise FleetError('设备尚未进入可移动状态')

    def check_axes(self, axes, names):
        if any(value and name not in self.link.axes for value, name in zip(axes, names)):
            raise FleetError('此设备不支持所选运动轴')

    def jog(self, seq, axes):
        if seq <= self.last_seq:
            return
        self.last_seq = seq
        forward, left, up, yaw = axes
        norm = max(1.0, math.hypot(forward, left))
        speed, yaw_rate = 0.30, math.radians(30)
        if self.provider == 'go2':
            limits = (self.state or {}).get('motion_limits') or self.spec.get('motion_limits') or {}
            speed = min(speed, limits.get('max_speed_m_s', 0.30))
            yaw_rate = min(yaw_rate, limits.get('max_yaw_rate_rad_s', 0.52))
        self.jogging = True
        self.link.request(
            '/velocity',
            {
                'vx': speed * forward / norm,
                'vy': speed * left / norm,
                'vz': 0.22 * up,
                'yaw_rate': yaw_rate * yaw,
                'frame': 'body',
                'timeout_s': JOG_TIMEOUT,
            },
            timeout=0.5,
        )

    def release(self, seq):
        if seq <= self.last_seq:
            return
        self.last_seq = seq
        if self.sdk and self.jogging:
            try:
                self.link.request('/goal/stop', {}, timeout=0.6)
            finally:
                self.jogging = False

    def act(self, action, params):
        with self.lock:
            if self.agent_run and not (action == 'connect' and params is True):
                raise FleetError('Agent 任务占用设备，请在 Agent 页面中止或降落')
            if action in LIFECYCLE:
                return {'connect': self.connect, 'sdk': self.sdk_switch, 'control': self.control}[action](
                    params
                )
            if action == 'set_backend':
                backend, running = params
                return self.set_backend(backend, running=running)
            if action == 'release':
                return self.release(params)
            self.check_motion(action)
            if action == 'jog':
                self.check_axes(params[1], ('x', 'y', 'z', 'yaw'))
                return self.jog(*params)
            if action == 'waypoint':
                self.check_axes((params['dx'], params['dy'], params['dz']), ('x', 'y', 'z'))
            self.jogging = False
            op = 'move_by' if action == 'waypoint' else action
            self.job = self.link.request('/command', {'op': op, 'params': params}, timeout=1.2)

    def camera(self):
        if not self.sdk or 'camera' not in self.link.capabilities:
            raise FleetError('相机需要 SDK 在线')
        image = self.link.request('/camera?depth=0', timeout=2.5)
        if not isinstance(image, bytes) or not image.startswith(b'\xff\xd8'):
            raise FleetError('相机没有返回 JPEG')
        return image

    def map_image(self):
        if not self.sdk or 'map' not in self.link.capabilities:
            raise FleetError('该设备没有地图图层')
        image = self.link.request('/map', timeout=2.5)
        if not isinstance(image, bytes) or not image.startswith((b'\x89PNG', b'\xff\xd8')):
            raise FleetError('地图图层需要 PNG 或 JPEG')
        return image

    def map_frame(self):
        with self.lock:
            if not self.linked or not self.sdk or self.link.transport_lost():
                return {'status': 'offline'}
            endpoint = self.link.port, self.link.token
        frame = self.link.request('/map3d', timeout=1.65)
        with self.lock:
            if not self.linked or not self.sdk or (self.link.port, self.link.token) != endpoint:
                return {'status': 'offline'}
        if not isinstance(frame, dict):
            raise FleetError('设备未返回 3D 地图帧')
        return frame

    def survey_scan(self):
        with self.lock:
            if not self.linked or not self.sdk or self.link.transport_lost():
                return {'status': 'offline'}
            endpoint = self.link.port, self.link.token
        data = self.link.request('/survey/scan', timeout=1.3)
        with self.lock:
            if not self.linked or not self.sdk or endpoint != (self.link.port, self.link.token):
                return {'status': 'offline'}
        if not isinstance(data, dict):
            raise FleetError('设备未返回雷达扫描')
        return data

    def close(self):
        try:
            if self.jogging:
                self.release(self.last_seq + 1)
        except FleetError:
            pass
        finally:
            self.link.close()


class Fleet:
    def __init__(self, specs, protected_interfaces=(), mapping=None, *, protected_interface_macs=()):
        specs = validated_specs(specs, protected_interfaces, protected_interface_macs)
        self.devices = {
            name: Device(spec, PALETTE[index % len(PALETTE)])
            for index, (name, spec) in enumerate(specs.items())
        }
        self.pool = ThreadPoolExecutor(max_workers=max(4, len(self.devices) * 2))
        self.maps = FusionMap({device.id: device.transform for device in self.devices.values()}, mapping)
        self.ground_surveys = {d.id: GroundSurvey(d) for d in self.devices.values() if d.provider == 'go2'}
        self.survey = Survey({k: d for k, d in self.devices.items() if k not in self.ground_surveys})
        self.map_pool = ThreadPoolExecutor(max_workers=max(1, min(8, len(self.devices))))
        self.map_stop = threading.Event()
        self.map_thread = threading.Thread(target=self._collect_maps, name='fleet-mapping', daemon=True)
        self.map_thread.start()
        self.ground_threads = []
        for survey in self.ground_surveys.values():
            thread = threading.Thread(
                target=self._collect_ground,
                args=(survey,),
                daemon=True,
                name=f'ground-map-{survey.device.id}',
            )
            self.ground_threads.append(thread)
            thread.start()

    def _collect_ground(self, survey):
        # A slow camera or a different aircraft's map must not delay the next
        # alignment check, cancellation or navigation leg.
        while not self.map_stop.wait(0.35):
            self._collect_survey(survey.device)

    def _collect_maps(self):
        sources = [device for device in self.devices.values() if 'map3d' in device.link.capabilities]
        while not self.map_stop.wait(1.0):
            for _ in self.map_pool.map(self._collect_map, sources):
                pass
            for _ in self.map_pool.map(self._collect_survey, (d for d in sources if d.provider != 'go2')):
                pass

    def _collect_survey(self, device):
        try:
            self.ground_surveys.get(device.id, self.survey).update(device)
        except (FleetError, ValueError, TypeError, OSError):
            # A failed scan or an unreachable goal stays eligible for the next polling cycle.
            pass

    def _collect_map(self, device):
        try:
            frame = device.map_frame()
            status = frame.get('status', 'ready')
            if status == 'ready':
                self.maps.ingest(device.id, frame)
            else:
                self.maps.set_status(
                    device.id, status if status in ('offline', 'waiting', 'stale') else 'unavailable'
                )
        except (FleetError, ValueError, TypeError, OSError):
            self.maps.set_status(device.id, 'unavailable')

    def state(self):
        return list(self.pool.map(lambda device: device.view(), self.devices.values()))

    def _parse_action(self, data):
        action, ids = data.get('action'), data.get('ids')
        if (
            action not in ACTIONS
            or not isinstance(ids, list)
            or not ids
            or not all(isinstance(i, str) for i in ids)
        ):
            raise FleetError('需要动作以及设备 ID')
        if len(ids) != len(set(ids)) or any(i not in self.devices for i in ids):
            raise FleetError('设备 ID 未登记或重复')
        if (action in LIFECYCLE or action == 'set_backend') and len(ids) != 1:
            raise FleetError('此动作应指定一台设备')
        if action in LIFECYCLE:
            params = data.get('on')
            if type(params) is not bool:
                raise FleetError('开关值需要为布尔值')
        elif action == 'set_backend':
            backend, running = data.get('backend'), data.get('running')
            if backend not in OWL_BACKENDS:
                raise FleetError('无效的 OWL 后端')
            if type(running) is not bool:
                raise FleetError('需要确认机上 SDK 当前的运行状态')
            params = backend, running
        elif action in ('jog', 'release'):
            seq = data.get('seq')
            if type(seq) is not int or not 0 <= seq <= 2**53 - 1:
                raise FleetError('移动指令缺少有效序号')
            params = seq
            if action == 'jog':
                axes = data.get('axes')
                if not finite_list(axes, 4) or not any(axes) or any(abs(v) > 1 for v in axes):
                    raise FleetError('移动轴需要四个 -1 到 1 的非零合成输入')
                params = (seq, axes)
        elif action == 'takeoff':
            params = {'height_m': number(data.get('height', 1.0), 0.5, 2.5, '起飞高度')}
        elif action == 'waypoint':
            values = data.get('offset')
            if not finite_list(values, 3) or not any(values):
                raise FleetError('航点需要一组非零 XYZ 偏移')
            dx, dy, dz = (
                number(v, -limit, limit, axis) for v, limit, axis in zip(values, (1, 1, 0.5), 'XYZ')
            )
            params = {'dx': dx, 'dy': dy, 'dz': dz, 'frame': 'body'}
        else:
            params = {}

        return action, ids, params

    def batch(self, data):
        # The legacy envelope broadcasts one command. The commands envelope allows
        # different commands while validating every member before the first dispatch.
        if 'commands' in data:
            if set(data) != {'commands'} or not isinstance(data['commands'], list):
                raise FleetError('commands 必须为动作列表，不能与广播字段混用')
            if not 1 <= len(data['commands']) <= len(self.devices):
                raise FleetError('每台设备最多一个批量动作')
            parsed = []
            for command in data['commands']:
                if not isinstance(command, dict):
                    raise FleetError('每个动作必须为 JSON 对象')
                action, ids, params = self._parse_action(command)
                if len(ids) != 1 or action in LIFECYCLE or action == 'set_backend':
                    raise FleetError('差异化批量动作只接受单台设备的运动指令')
                parsed.append((self.devices[ids[0]], action, params))
            if len({device.id for device, _, _ in parsed}) != len(parsed):
                raise FleetError('批量动作不能重复设备')
        else:
            action, ids, params = self._parse_action(data)
            parsed = [(self.devices[key], action, params) for key in ids]
        if len(parsed) > 1:
            for device, action, params in parsed:
                if action not in ('jog', 'waypoint', 'takeoff'):
                    continue
                with device.lock:
                    try:
                        device._poll(force=True)
                        device.check_motion(action)
                        if action == 'jog':
                            device.check_axes(params[1], ('x', 'y', 'z', 'yaw'))
                        elif action == 'waypoint':
                            device.check_axes((params['dx'], params['dy'], params['dz']), ('x', 'y', 'z'))
                    except FleetError as exc:
                        raise FleetError(f'{device.id} · {exc}') from exc

        def dispatch(command):
            device, action, params = command
            try:
                with device.lock:
                    if device.provider == 'go2':
                        survey = self.ground_surveys.get(device.id)
                        if survey and survey.control and action in ('jog', 'waypoint'):
                            raise FleetError('自主建图任务占用设备，请先结束任务')
                        if survey and survey.moving and not survey.control:
                            if action == 'hover' or (action == 'control' and not params):
                                survey.cancel(device.id)
                            elif action in ('jog', 'waypoint'):
                                raise FleetError('请先取消地图导航')
                    device.act(action, params)
                    if action not in ('jog', 'release'):
                        if not (action == 'connect' and device.linked and not device.link.can_start):
                            device.note = ''
                return {'id': device.id, 'ok': True}
            except (FleetError, OSError, ValueError) as exc:
                with device.lock:
                    device.note = str(exc)
                return {'id': device.id, 'ok': False, 'error': str(exc)}

        return list(self.pool.map(dispatch, parsed))

    def close(self):
        self.map_stop.set()
        for thread in self.ground_threads:
            thread.join()
        self.map_thread.join()
        self.map_pool.shutdown()
        self.survey.close()
        for ground in self.ground_surveys.values():
            ground.close()
        for device in self.devices.values():
            with device.lock:
                device.close()
        self.pool.shutdown()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def configuration_changed(self):
        path = self.server.config_path
        if path is None:
            return False
        try:
            return configuration(path) != self.server.loaded_config
        except (OSError, ValueError):
            return True

    def send(self, content, mime='application/json; charset=utf-8', status=200, *, detections=None):
        if not isinstance(content, bytes):
            content = json.dumps(content, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(content)))
        if detections:
            self.send_header(
                'X-Detections',
                json.dumps(detections, ensure_ascii=True, allow_nan=False, separators=(',', ':')),
            )
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header(
            'Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'"
        )
        try:
            self.end_headers()
            self.wfile.write(content)
        except ConnectionError:
            # Navigation can cancel an in-flight preview before even the headers arrive.
            pass

    def dispatch(self, method):
        origin = self.headers.get('Origin')
        valid_hosts = {f'{host}:{self.server.server_port}' for host in (LOOPBACK, 'localhost')}
        host = self.headers.get('Host')
        if host not in valid_hosts or (origin is not None and origin != f'http://{host}'):
            return self.send({'error': '此控制台只接受本机同源请求'}, status=403)
        url = urlsplit(self.path)
        path = url.path
        fleet = self.server.fleet
        try:
            if method == 'GET' and path in self.server.assets:
                content, mime = self.server.assets[path]
                return self.send(content, mime)
            if method == 'GET' and path == '/api/fleet':
                return self.send(
                    {
                        'devices': fleet.state(),
                        'agent_vision': self.server.agent.fleet_vision() if self.server.agent else {},
                        'config_changed': self.configuration_changed(),
                        'source_changed': self.server.source_changed(),
                    }
                )
            if method == 'GET' and path == '/api/maps':
                return self.send(fleet.maps.view())
            if method == 'GET' and path == '/api/recording':
                return self.send(self.server.recording.view(page=self.headers.get('X-Console-Page')))
            if path == '/api/agent' or path.startswith('/api/agent/'):
                service = self.server.agent
                if service is None:
                    if method == 'GET' and path == '/api/agent':
                        return self.send({'devices': [], 'sessions': [], 'active': None})
                    return self.send({'error': '启动控制台时请指定 --agent-profile'}, status=503)
                body = {}
                if method == 'POST':
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 16384 or self.headers.get_content_type() != 'application/json':
                        raise FleetError('请求必须是 JSON')
                    body = json.loads(self.rfile.read(size))
                    if not isinstance(body, dict):
                        raise FleetError('请求必须是 JSON 对象')
                result = service.api(method, path, url.query, body)
                return self.send(result, 'image/jpeg') if isinstance(result, bytes) else self.send(result)
            if path == '/api/ground':
                query = parse_qs(url.query)
                ground = fleet.ground_surveys.get(query.get('device', [''])[0])
                if ground is None:
                    raise FleetError('请选择 Go2 设备')
                return self.ground_api(method, query, ground)
            if path.startswith('/api/survey') and self.survey_api(
                method, path, parse_qs(url.query), fleet.survey
            ):
                return
            if method == 'GET' and path.startswith('/api/camera/'):
                device = fleet.devices.get(path.rsplit('/', 1)[-1])
                if device:
                    jpeg = self.server.recording.preview(device)
                    detections = None
                    if self.server.agent and parse_qs(url.query).get('overlay') == ['1']:
                        detections = self.server.agent.camera_preview(device.id, jpeg)
                    return self.send(jpeg, 'image/jpeg', detections=detections)
            if method == 'GET' and path.startswith('/api/map/'):
                device = fleet.devices.get(path.rsplit('/', 1)[-1])
                if device:
                    image = device.map_image()
                    return self.send(image, 'image/png' if image.startswith(b'\x89PNG') else 'image/jpeg')
            if method == 'POST' and path in ('/api/action', '/api/recording'):
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 8192 or self.headers.get_content_type() != 'application/json':
                    raise FleetError('请求必须是 JSON')
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise FleetError('请求必须是 JSON 对象')
                if path == '/api/recording':
                    recording = self.server.recording
                    page = self.headers.get('X-Console-Page')
                    if data.get('action') == 'start':
                        recording.start(fleet.devices.get(data.get('device')))
                    elif data.get('action') == 'stop':
                        recording.stop(data.get('session'))
                    elif data.get('action') == 'leave':
                        recording.leave(page)
                        return self.send({})
                    else:
                        raise FleetError('未知的录制操作')
                    return self.send(recording.view(page=page))
                return self.send({'results': fleet.batch(data)})
            return self.send({'error': '找不到接口'}, status=404)
        except (FleetError, KeyError, ValueError, TypeError, OSError) as exc:
            return self.send({'error': str(exc)}, status=400)

    def ground_api(self, method, query, ground):
        device = ground.device
        with device.lock:
            device._poll()
        ground.sync_native()
        native = (device.state or {}).get('native_task')
        native_active = native and native.get('status') in ('running', 'cancelling')
        native_view = native and (native_active or (not ground.activation and not ground.native_mapping_id))
        if method == 'GET':
            if native_view:
                task_id = native['task_id']
                if 'download' in query:
                    if query['download'][0] != 'native_' + task_id:
                        raise FleetError('机载任务已变化，请刷新地图')
                    data = device.link.request('/autonomy/' + task_id + '/map', timeout=3)
                    return self.send(json.dumps(data, allow_nan=False).encode(), 'application/octet-stream')
                data = device.link.request('/autonomy/' + task_id + '/grid', timeout=3)
                task = data['task']
                progress = task.get('progress') or {}
                result = dict(
                    device=device.id,
                    native_task=task,
                    mode='onboard' if native_active else None,
                    run_id=task_id if native_active else None,
                    capture=bool(native_active),
                    activation='native_' + task_id,
                    token=None,
                    grid=data.get('grid'),
                    frames=progress.get('scans', 0),
                    progress=progress,
                    position=(data.get('position') or [])[:2] or None,
                    heading=data.get('heading'),
                    saved_path=task.get('map_file') or '',
                    track=task.get('return_trail') or [],
                    result=dict(
                        complete=task.get('complete'),
                        returned_home=task.get('returned_home'),
                        error=task.get('error'),
                    ),
                    revision=task_id + '/' + str(task.get('updated_at')),
                )
                return self.send(result)
            if 'download' in query:
                return self.send(ground.export(query['download'][0]), 'application/octet-stream')
            return self.send(
                ground.snapshot(query.get('revision', [None])[0], watch=query.get('watch', [None])[0])
            )
        size = int(self.headers.get('Content-Length', '0'))
        if self.headers.get_content_type() == 'application/octet-stream' and 0 < size <= FILE_LIMIT:
            ground.load(self.rfile.read(size))
            return self.send({})
        if self.headers.get_content_type() != 'application/json' or not 0 < size <= 8192:
            raise FleetError('请提交地图操作或有效的地图文件')
        data = json.loads(self.rfile.read(size))
        if not isinstance(data, dict):
            raise FleetError('请求必须是 JSON 对象')
        action = data.get('action')
        if action == 'native_cancel':
            task_id = data.get('task_id')
            if not native or task_id != native['task_id']:
                raise FleetError('机载任务已变化，请刷新')
            return self.send(device.link.request('/autonomy/' + task_id + '/cancel', {}, timeout=2))
        if native_active:
            raise FleetError('机载自主任务正在运行，请先停止该任务')
        if action == 'start':
            ground.start(ground.device.id)
        elif action in ('finish', 'discard'):
            with ground.lock:
                if not ground.capture or data.get('activation') != ground.activation:
                    raise FleetError('采集任务已变化，请刷新')
                if action == 'finish':
                    ground.finish(data.get('name'))
                else:
                    ground.discard()
        else:
            return self.send(ground.command(data))
        return self.send({})

    def survey_api(self, method, path, query, survey):
        requested_version = self.headers.get('X-Survey-API-Version')
        if requested_version is not None and requested_version != str(SURVEY_API_VERSION):
            self.send({'error': '网页和建图接口版本不一致，请刷新控制台'}, status=409)
            return True
        if method == 'GET' and path == '/api/survey':
            height = float(query['height'][0]) if 'height' in query else None
            view = survey.view(number(height, -1000, 1000, '地图高度') if height is not None else None)
        elif method == 'GET' and path == '/api/survey/file':
            self.send(survey.export(query.get('activation', [''])[0]), 'application/octet-stream')
            return True
        elif method == 'POST' and path == '/api/survey/import':
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= FILE_LIMIT or self.headers.get_content_type() != 'application/octet-stream':
                raise FleetError('请选择有效的地图文件')
            survey.load(self.rfile.read(size))
            view = survey.view()
        elif method == 'POST' and path == '/api/survey/action':
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 8192 or self.headers.get_content_type() != 'application/json':
                raise FleetError('请求必须是 JSON')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise FleetError('请求必须是 JSON 对象')
            action = data.get('action')
            if action == 'start':
                survey.start(data.get('device'))
            elif action == 'finish':
                survey.finish(data.get('name'))
            elif action == 'discard':
                survey.discard()
            elif action == 'navigate':
                survey.navigate(
                    data.get('device'), data.get('activation'), data.get('token'), data.get('target')
                )
            elif action == 'cancel':
                survey.cancel(data.get('device'))
            else:
                raise FleetError('未知的建图操作')
            view = survey.view()
        else:
            return False
        self.send({**view, 'api_version': SURVEY_API_VERSION})
        return True

    def do_GET(self):
        self.dispatch('GET')

    def do_POST(self):
        self.dispatch('POST')


class ConsoleServer(ThreadingHTTPServer):
    # SO_REUSEADDR on Windows also permits duplicate listeners on the same address.
    allow_reuse_address = not hasattr(socket, 'SO_EXCLUSIVEADDRUSE')

    def __init__(self, port, fleet, config_path, config, *, agent=None):
        self.fleet = fleet
        self.agent = agent
        self.recording = ConsoleRecording()
        self.config_path = config_path
        self.loaded_config = config
        # Keep static pages tied to the routes loaded by this process. Reading live
        # files per request can expose a new page while the server still has old routes.
        web_files = {WEB / filename for filename, _ in FILES.values()}
        source_files = set(Path(__file__).resolve().parent.glob('*.py')) | web_files
        self.source_versions = {path: path.stat().st_mtime_ns for path in source_files}
        content = {path: path.read_bytes() for path in web_files}
        self.assets = {url: (content[WEB / filename], mime) for url, (filename, mime) in FILES.items()}
        try:
            super().__init__((LOOPBACK, port), Handler)
        except OSError as exc:
            raise OSError(f'无法监听 {LOOPBACK}:{port}，请检查该端口是否已有控制台运行 · {exc}') from exc

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def server_close(self):
        super().server_close()
        self.recording.close()

    def source_changed(self):
        try:
            return any(path.stat().st_mtime_ns != version for path, version in self.source_versions.items())
        except OSError:
            return True


def sdk_cli(fleet, device_id, *, start=None, require_backend=None):
    device = fleet.devices[device_id]
    result = fleet.batch({'action': 'connect', 'ids': [device_id], 'on': True})[0]
    if result['ok'] and start is not None:
        if require_backend:
            current = (
                device.view()['backend'] if device.sdk else getattr(device.link, 'configured_backend', None)
            )
            if current != require_backend:
                return {
                    'id': device_id,
                    'ok': False,
                    'error': f'需要 {require_backend} 后端，当前为 {current or "未知"}',
                }, device.view()
        result = fleet.batch({'action': 'sdk', 'ids': [device_id], 'on': start})[0]
    state = device.view()
    if result['ok'] and start is True and not state['online']:
        result = {'id': device_id, 'ok': False, 'error': 'SDK 启动后未收到状态回读'}
    elif result['ok'] and require_backend and state['backend'] != require_backend:
        result = {'id': device_id, 'ok': False, 'error': f'SDK 未确认使用 {require_backend} 后端'}
    return result, state


def agent_profile_paths(config_path, config, overrides):
    if overrides or config_path is None:
        return overrides
    profiles = config.get('agent_profiles', [])
    if not isinstance(profiles, list) or any(
        not isinstance(path, str) or not path.strip() for path in profiles
    ):
        raise ValueError('agent_profiles 必须是档案文件路径列表')
    return [(config_path.parent / path).resolve() for path in profiles]


def start_agent_console(fleet, profiles):
    from importlib.util import find_spec

    repo = Path(__file__).resolve().parents[2]
    source = repo / 'src'
    if find_spec('uav_agent') is None and (source / 'uav_agent' / '__init__.py').is_file():
        sys.path.insert(0, str(source))
    from .agent_console import AgentConsole

    history = (
        'agent_console_go2' if all(d.provider == 'go2' for d in fleet.devices.values()) else 'agent_console'
    )
    return AgentConsole(fleet, profiles, repo / 'outputs' / history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--demo', action='store_true', help='Two local simulators, no real SDK or SSH')
    parser.add_argument(
        '--agent-profile',
        type=Path,
        action='append',
        default=[],
        help='override configured Harness profiles',
    )
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--probe', metavar='ID', help='Check one configured link and report SDK status')
    operation.add_argument('--start-sdk', metavar='ID', help='Start the deployed SDK on one device')
    operation.add_argument('--stop-sdk', metavar='ID', help='Stop the SDK after ground and disarm checks')
    parser.add_argument('--require-backend', choices=OWL_BACKENDS, help='Verify the backend with --start-sdk')
    args = parser.parse_args()
    if args.require_backend and not args.start_sdk:
        parser.error('--require-backend requires --start-sdk')
    if args.agent_profile and (args.demo or args.probe or args.start_sdk or args.stop_sdk):
        parser.error('--agent-profile requires the live fleet console')
    config_path = None if args.demo else resolve_config_path(args.config)
    try:
        config = configuration(config_path) if config_path else {'devices': demo_inventory()}
    except FileNotFoundError:
        parser.error(f'找不到设备清单 {config_path}。可省略 --config 使用 {DEFAULT_CONFIG}')
    except (OSError, ValueError) as exc:
        parser.error(f'无法读取设备清单 {config_path} · {exc}')
    try:
        fleet = Fleet(
            config['devices'],
            config.get('protected_interfaces', ()),
            config.get('mapping'),
            protected_interface_macs=config.get('protected_interface_macs', ()),
        )
    except FleetError as exc:
        parser.error(str(exc))
    agent = None
    try:
        device_id = args.probe or args.start_sdk or args.stop_sdk
        if device_id:
            if device_id not in fleet.devices:
                parser.error(f'unknown device ID: {device_id}')
            start = None if args.probe else bool(args.start_sdk)
            result, device = sdk_cli(fleet, device_id, start=start, require_backend=args.require_backend)
            print(json.dumps({'result': result, 'device': device}, ensure_ascii=False))
            return 0 if result['ok'] else 1
        try:
            with ConsoleServer(args.port, fleet, config_path, config) as server:
                profiles = agent_profile_paths(config_path, config, args.agent_profile)
                if profiles:
                    agent = server.agent = start_agent_console(fleet, profiles)
                    agent.vision_tunnel = configured_tunnel(config, agent.profiles)
                    if agent.vision_tunnel is not None:
                        agent.vision_tunnel.start()
                print(f'Fleet console: http://{LOOPBACK}:{server.server_port}/multi.html', flush=True)
                if config_path:
                    print(f'Fleet config: {config_path}', flush=True)
                if agent is not None:
                    print(f'Fleet Agent: http://{LOOPBACK}:{server.server_port}/agent.html', flush=True)
                server.serve_forever()
        except (OSError, ImportError, KeyError, ValueError, TypeError) as exc:
            print(f'控制台启动失败 · {exc}', file=sys.stderr)
            return 1
    except KeyboardInterrupt:
        pass
    finally:
        if agent is not None:
            agent.close()
        fleet.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
