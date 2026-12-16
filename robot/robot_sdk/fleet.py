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
    SdkHttpError,
    UnitreeLink,
    finite_list,
)
from .inventory import DEFAULT_CONFIG, configuration, resolve_config_path, validated_specs
from .inventory import inventory as inventory
from .mapping import FusionMap
from .survey import Survey
from .survey_map import FILE_LIMIT
from .unitree.waypoints import route_params

WEB = Path(__file__).resolve().with_name('web')
FILES = {
    '/': ('multi.html', 'text/html; charset=utf-8'),
    '/multi.html': ('multi.html', 'text/html; charset=utf-8'),
    '/multi.css': ('multi.css', 'text/css; charset=utf-8'),
    '/multi.js': ('multi.js', 'text/javascript; charset=utf-8'),
    '/agent.html': ('agent.html', 'text/html; charset=utf-8'),
    '/agent.css': ('agent.css', 'text/css; charset=utf-8'),
    '/agent.js': ('agent.js', 'text/javascript; charset=utf-8'),
    '/map3d.js': ('map3d.js', 'text/javascript; charset=utf-8'),
    '/survey.js': ('survey.js', 'text/javascript; charset=utf-8'),
}
LINK_TYPES = {'owl': OwlLink, 'demo': DemoLink, 'http': HttpLink, 'unitree': UnitreeLink}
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
    'go2_route',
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
            if self.provider == 'unitree' and state.get('active_job'):
                self.job = self.state['active_job']
            elif self.job and self.job.get('status') == 'running':
                try:
                    self.job = self.link.request(f'/jobs/{self.job["id"]}', timeout=0.65)
                except SdkHttpError as exc:
                    if self.provider != 'unitree' or exc.status != 404:
                        raise
                    self.job = dict(
                        self.job,
                        status='error',
                        phase='unknown',
                        error={'message': '机载 SDK 已无此任务记录，结果未知'},
                    )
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
                'address': self.spec.get('ssid') or self.spec.get('host') or '本机',
                'interface': self.link.interface
                if self.spec.get('auto_interface')
                else self.spec.get('interface'),
                'linked': self.linked,
                'sdk': self.sdk,
                'capabilities': sorted(capabilities),
                'axes': sorted(self.link.axes),
                'controllable': bool(capabilities & {'velocity', 'waypoint', 'flight'}),
                'motion_ready': self.link.can_move(state),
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
                'agent_busy': self.agent_run is not None,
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
            self.sdk = self.provider in ('http', 'unitree') or (
                self.provider == 'owl' and self.link.is_running()
            )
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
        if self.sdk and self.state and self.link.can_move(self.state):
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

    def jog(self, seq, axes, gesture=None):
        if seq <= self.last_seq:
            return
        self.last_seq = seq
        forward, left, up, yaw = axes
        norm = max(1.0, math.hypot(forward, left))
        self.jogging = True
        body = {
            'vx': 0.30 * forward / norm,
            'vy': 0.30 * left / norm,
            'vz': 0.22 * up,
            'yaw_rate': math.radians(30) * yaw,
            'frame': 'body',
            'timeout_s': JOG_TIMEOUT,
        }
        if self.provider == 'unitree':
            if type(gesture) is not int or not 0 <= gesture <= seq:
                raise FleetError('请重新按键以开始 Go2 速度控制')
            body['gesture'], body['seq'] = gesture, seq
        self.link.request('/velocity', body, timeout=0.5)

    def release(self, seq):
        if seq <= self.last_seq:
            return
        self.last_seq = seq
        if self.sdk and self.jogging:
            try:
                self.link.request(
                    '/goal/stop', {'seq': seq} if self.provider == 'unitree' else {}, timeout=0.6
                )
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


class Go2Device(Device):
    def view(self):
        with self.lock:
            result = super().view()
            state = self.state or {}
            result.update(
                job=self.job,
                chassis=state.get('chassis'),
                monitor=state.get('monitor'),
                action_available=bool(state.get('action_available')),
            )
            return result

    def check_route(self, params):
        if self.agent_run:
            raise FleetError('Agent 任务占用设备')
        self._poll(force=True)
        state = self.state or {}
        if not self.enabled or not state.get('localisation_ok') or not state.get('action_available'):
            raise FleetError('请确认 Go2 定位和航点执行器在线并解锁控制')
        if params['execution'] == 'live' and not self.link.can_move(state):
            raise FleetError((state.get('chassis') or {}).get('reason') or 'Go2 底盘或 Sport 租约未就绪')
        active = state.get('active_job')
        if active and active.get('params', {}).get('task_id') != params['task_id']:
            raise FleetError('Go2 已有活动航点任务')

    def cancel_active(self):
        if not self.sdk:
            raise FleetError('Go2 SDK 未连接')
        state = self.link.request('/state')['state']
        if self.jogging or (state.get('chassis') or {}).get('manual_active'):
            self.last_seq = max(self.last_seq + 1, time.time_ns() // 1000)
            self.link.request('/goal/stop', {'seq': self.last_seq})
            self.jogging = False
        active = state.get('active_job')
        if active:
            self.job = self.link.request('/jobs/' + active['id'] + '/cancel', {})

    def control(self, on):
        if on:
            self._poll(force=True)
            if self.linked and self.sdk and (self.state or {}).get('chassis', {}).get('manual_ready'):
                self.enabled = True
                return
            return super().control(True)
        self.cancel_active()
        self.enabled = False

    def check_motion(self, action):
        if self.agent_run or action != 'jog':
            return super().check_motion(action)
        self._poll()
        if (
            not self.enabled
            or not self.linked
            or not self.sdk
            or 'velocity' not in self.link.capabilities
            or not ((self.state or {}).get('chassis') or {}).get('manual_ready')
        ):
            raise FleetError('Go2 手动速度控制未就绪')
        if self.job and self.job.get('status') == 'running':
            raise FleetError('请先结束当前航点任务')

    def act(self, action, params):
        if action == 'go2_route':
            self.check_route(params)
            self.job = self.link.request('/command', {'op': 'follow_waypoints', 'params': params})
        elif action == 'hover':
            self.cancel_active()
        else:
            super().act(action, params)


def route_for_action(action, data, targets, params):
    if action == 'go2_route' and (len(targets) != 1 or not isinstance(targets[0], Go2Device)):
        raise FleetError('路线需要指定一台 Go2')
    route = (
        data.get('route')
        if action == 'go2_route'
        else {
            'frame': 'base_link',
            'points': [data['offset']],
            'task_id': data.get('task_id'),
            'execution': data.get('go2_execution', 'preview'),
        }
    )
    if not isinstance(route, dict) or not route.get('task_id'):
        raise FleetError('Go2 航点需要任务标识')
    go2_params = route_params(route)
    if action == 'waypoint' and params['dz']:
        raise FleetError('Go2 群体航点仅支持平面位移')
    return go2_params


class Fleet:
    def __init__(self, specs, protected_interfaces=(), mapping=None, *, protected_interface_macs=()):
        specs = validated_specs(specs, protected_interfaces, protected_interface_macs)
        self.devices = {}
        for index, (name, spec) in enumerate(specs.items()):
            device_type = Go2Device if spec.get('provider') == 'unitree' else Device
            self.devices[name] = device_type(spec, PALETTE[index % len(PALETTE)])
        self.pool = ThreadPoolExecutor(max_workers=max(4, len(self.devices) * 2))
        self.maps = FusionMap({device.id: device.transform for device in self.devices.values()}, mapping)
        self.survey = Survey(self.devices)
        self.map_pool = ThreadPoolExecutor(max_workers=max(1, min(8, len(self.devices))))
        self.map_stop = threading.Event()
        self.map_thread = threading.Thread(target=self._collect_maps, name='fleet-mapping', daemon=True)
        self.map_thread.start()

    def _collect_maps(self):
        sources = [device for device in self.devices.values() if 'map3d' in device.link.capabilities]
        while not self.map_stop.wait(1.0):
            for _ in self.map_pool.map(self._collect_map, sources):
                pass
            for _ in self.map_pool.map(self._collect_survey, sources):
                pass

    def _collect_survey(self, device):
        try:
            self.survey.update(device)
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

    def _device_commands(self, data):
        action, ids, params = self._parse_action(data)
        targets = [self.devices[i] for i in ids]
        route = None
        if action == 'go2_route' or (action == 'waypoint' and any(isinstance(d, Go2Device) for d in targets)):
            route = route_for_action(action, data, targets, params)
        commands = []
        for device in targets:
            if isinstance(device, Go2Device):
                if route is not None:
                    commands.append((device, 'go2_route', route))
                    continue
                if action == 'jog':
                    commands.append((device, action, (*params, data.get('gesture'))))
                    continue
            commands.append((device, action, params))
        return commands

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
                members = self._device_commands(command)
                if len(members) != 1 or members[0][1] in LIFECYCLE or members[0][1] == 'set_backend':
                    raise FleetError('差异化批量动作只接受单台设备的运动指令')
                parsed.extend(members)
            if len({device.id for device, _, _ in parsed}) != len(parsed):
                raise FleetError('批量动作不能重复设备')
        else:
            parsed = self._device_commands(data)
        if len(parsed) > 1:
            for device, action, params in parsed:
                if action not in ('jog', 'waypoint', 'go2_route', 'takeoff'):
                    continue
                with device.lock:
                    try:
                        if action == 'go2_route':
                            device.check_route(params)
                            continue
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
        self.map_thread.join()
        self.map_pool.shutdown()
        self.survey.close()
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

    def send(self, content, mime='application/json; charset=utf-8', status=200):
        if not isinstance(content, bytes):
            content = json.dumps(content, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header(
            'Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'"
        )
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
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
        go2_console = getattr(self.server, 'agent_only', False)
        agent = self.server.agent
        try:
            if method == 'GET' and path in self.server.assets:
                content, mime = self.server.assets[path]
                return self.send(content, mime)
            if method == 'GET' and path == '/api/fleet':
                return self.send(
                    {
                        'devices': fleet.state(),
                        **({'agent': agent.snapshot()} if go2_console else {}),
                        'config_changed': self.configuration_changed(),
                        'source_changed': self.server.source_changed(),
                    }
                )
            if method == 'GET' and path == '/api/maps':
                return self.send(fleet.maps.view())
            if go2_console and method == 'POST' and path != '/api/agent':
                raise FleetError('此控制台由 Go2 Agent 独占控制')
            if method == 'GET' and path == '/api/far':
                monitor = getattr(self.server, 'far', None)
                return self.send(monitor.snapshot() if monitor else {'disabled': True})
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
                if go2_console:
                    if path != '/api/agent':
                        return self.send({'error': '找不到接口'}, status=404)
                    return self.send(agent.submit(body) if method == 'POST' else agent.snapshot())
                result = service.api(method, path, url.query, body)
                return self.send(result, 'image/jpeg') if isinstance(result, bytes) else self.send(result)
            if path.startswith('/api/survey') and self.survey_api(
                method, path, parse_qs(url.query), fleet.survey
            ):
                return
            if method == 'GET' and path.startswith('/api/projection-preview/'):
                device = fleet.devices.get(path.rsplit('/', 1)[-1])
                if device and device.sdk and isinstance(device.link, UnitreeLink):
                    return self.send(device.link.request('/projection-preview', timeout=2.5))
                raise FleetError('需要在线的 Go2 网关')
            if method == 'GET' and path.startswith('/api/camera/'):
                device = fleet.devices.get(path.rsplit('/', 1)[-1])
                if device:
                    return self.send(device.camera(), 'image/jpeg')
            if method == 'GET' and path.startswith('/api/map/'):
                device = fleet.devices.get(path.rsplit('/', 1)[-1])
                if device:
                    image = device.map_image()
                    return self.send(image, 'image/png' if image.startswith(b'\x89PNG') else 'image/jpeg')
            if method == 'POST' and path == '/api/action':
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 8192 or self.headers.get_content_type() != 'application/json':
                    raise FleetError('请求必须是 JSON')
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise FleetError('请求必须是 JSON 对象')
                return self.send({'results': fleet.batch(data)})
            return self.send({'error': '找不到接口'}, status=404)
        except (FleetError, KeyError, ValueError, TypeError, OSError) as exc:
            return self.send({'error': str(exc)}, status=400)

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

    return AgentConsole(fleet, profiles, repo / 'outputs' / 'agent_console')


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
        help='override configured OWL Harness profiles',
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
