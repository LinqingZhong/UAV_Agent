"""One survey capture, a shared reference map and independent live OWL alignments."""

from __future__ import annotations

import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .fleet_transport import FleetError
from .mapping import finite_point
from .survey_map import CELL_M, DEFAULT_MAP_DIRECTORY, Capture, SavedMap, Scan, context_key, state_context
from .survey_registration import Registrar, apply, heading, inverse

FRESH_S = 7.0
ACTIVE = {'planning', 'executing'}


@dataclass
class Alignment:
    context: tuple | None
    stamp: float = 0.0
    frames: list = field(default_factory=list)
    future: object = None
    candidate: object = None
    transform: object = None
    verified: float = 0.0
    last_scan: float = 0.0
    token: str = ''
    message: str = '等待实时雷达扫描'
    retry_at: float = 0.0

    def ready(self, now):
        return self.transform is not None and now - min(self.verified, self.last_scan) <= FRESH_S


class Survey:
    def __init__(self, devices, registrar_factory=Registrar, *, map_directory=DEFAULT_MAP_DIRECTORY):
        self.devices = devices
        self.lock = threading.RLock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='owl-map-registration')
        self.registrar_factory = registrar_factory
        self.registrar = None
        self.capture = None
        self.reference = None
        self.map_directory = map_directory
        self.saved_path = None
        self.activation = None
        self.alignments = {}
        self.goals = {}
        self.preview_cache = None

    def _device(self, id_):
        if (
            not isinstance(id_, str)
            or id_ not in self.devices
            or self.devices[id_].provider not in ('owl', 'demo', 'go2')
        ):
            raise ValueError('请选择支持建图的设备')
        return self.devices[id_]

    def wants_scan(self, device):
        with self.lock:
            if device.provider not in ('owl', 'demo', 'go2'):
                return False
            if self.capture:
                return self.capture.device == device.id and self.capture.stop_reason is None
            return self.reference is not None

    def update(self, device):
        if not self.wants_scan(device):
            return
        with self.lock:
            scope = self.capture or self.reference
            activation = self.activation
        try:
            data = device.survey_scan()
        except (FleetError, OSError, ValueError) as exc:
            data = {'status': 'error', 'error': str(exc)}
        with device.lock, self.lock:
            if self.activation != activation or scope is not (self.capture or self.reference):
                return
            try:
                self.observe(device.id, data)
            finally:
                self._watch_goal(device)

    def observe(self, id_, data):
        context = context_key(data.get('context'))
        if self.capture:
            if id_ != self.capture.device or self.capture.stop_reason:
                return
            if context and self.capture.context and context != self.capture.context:
                self.capture.stop_reason = '里程计坐标已重置，可保存已采集部分'
                return
            if context and data.get('status') == 'ready':
                self.capture.ingest(Scan.parse(data, context))
            elif data.get('status') == 'error':
                self.capture.message = data.get('error')
            return

        current = self.alignments.get(id_)
        if current is None or (context and current.context != context):
            if current and current.future:
                current.future.cancel()
            current = self.alignments[id_] = Alignment(context)
        now = time.monotonic()
        if data.get('status') != 'ready' or context is None:
            if not current.ready(now):
                current.transform = current.candidate = None
                current.frames.clear()
                current.message = data.get('error') or '等待有效雷达扫描'
            return
        scan = Scan.parse(data, context)
        if scan.stamp <= current.stamp:
            return
        if current.transform is not None and not current.ready(now):
            current.transform = current.candidate = None
            current.frames.clear()
        current.stamp, current.last_scan = scan.stamp, now
        if current.future:
            if not current.future.done():
                return
            try:
                current.candidate, current.message = current.future.result()
            except (ValueError, RuntimeError, OSError) as exc:
                current.message = str(exc)
            current.future = None
            current.frames.clear()
            current.retry_at = now + 3.0
        current.frames.append(scan.points)
        if len(current.frames) < 3:
            return
        points = np.concatenate(current.frames)
        current.frames.clear()
        transform = current.transform if current.transform is not None else current.candidate
        if transform is not None:
            try:
                verified = self.registrar.verify(points, transform)
            except (ValueError, RuntimeError):
                verified = False
            if verified:
                if current.transform is None:
                    current.token = uuid.uuid4().hex
                current.transform, current.candidate = transform, None
                current.verified = time.monotonic()
                current.message = ''
                return
            current.transform = current.candidate = None
            current.message = '最新扫描无法确认地图对齐，正在重新定位'
        if now >= current.retry_at:
            if self.registrar is None:
                try:
                    self.registrar = self.registrar_factory(self.reference.points)
                except (ValueError, RuntimeError, OSError) as exc:
                    current.retry_at = now + 8.0
                    current.message = str(exc)
                    return
            current.message = '正在匹配全局地图'
            proposal = self._registration_points(scan, points)
            current.future = self.worker.submit(self.registrar.locate, proposal)

    def _registration_points(self, scan, points):
        return points

    def _idle(self):
        if self.capture or any(goal['state'] in ACTIVE for goal in self.goals.values()):
            raise ValueError('请先结束建图或取消正在执行的地图航点')

    def start(self, id_):
        device = self._device(id_)
        with device.lock, self.lock:
            self._idle()
            device._poll(force=True)
            state = device.state or {}
            context = state_context(state)
            if not device.linked or not state.get('localisation_ok') or context is None:
                raise ValueError('需要已连接、具备雷达扫描接口且定位可用的设备')
            self.capture = Capture(id_)
            self.capture.context = context

    def finish(self, name=None):
        with self.lock:
            if not self.capture:
                raise ValueError('当前没有建图采集')
            reference = self.capture.finish()
            saved_path = reference.save(self.map_directory, name)
            self.capture = None
            self._activate(reference, saved_path=str(saved_path))

    def discard(self):
        with self.lock:
            self.capture = None

    def load(self, raw):
        reference = SavedMap.decode(raw)
        with self.lock:
            self._idle()
            self._activate(reference)

    def _activate(self, reference, *, saved_path=None):
        for current in self.alignments.values():
            if current.future:
                current.future.cancel()
        self.reference = reference
        self.saved_path = saved_path
        self.registrar = None
        self.activation = uuid.uuid4().hex
        self.alignments.clear()
        self.goals.clear()
        self.preview_cache = None

    def export(self, activation):
        with self.lock:
            if self.reference is None or self.activation != activation:
                raise ValueError('地图已变化，请重新选择要下载的地图')
            reference = self.reference
        return reference.encode()

    def view(self, height=None):
        now = time.monotonic()
        with self.lock:
            capture = None
            if self.capture:
                capture = dict(
                    device=self.capture.device,
                    frames=self.capture.count,
                    points=len(self.capture.points),
                    stopped=self.capture.stop_reason,
                    message=self.capture.message,
                )
            reference = None
            if self.reference and height is not None:
                key = math.floor(height / CELL_M)
                if self.preview_cache is None or self.preview_cache[0] != key:
                    self.preview_cache = key, self.reference.preview(height)
                reference = self.preview_cache[1]
            alignments = {
                id_: dict(
                    ready=item.ready(now) and capture is None,
                    token=item.token,
                    message=item.message or '等待新扫描确认对齐',
                )
                for id_, item in self.alignments.items()
            }
            result = dict(
                capture=capture,
                activation=self.activation,
                map=reference,
                saved_path=self.saved_path,
                devices=alignments,
                goals={key: dict(value) for key, value in self.goals.items()},
            )
            poses = {
                id_: (item.transform, item.context)
                for id_, item in self.alignments.items()
                if item.ready(now) and capture is None
            }
        for id_, (transform, context) in poses.items():
            device = self.devices[id_]
            with device.lock:
                device._poll()
                state = device.state or {}
                yaw = state.get('heading')
                if (
                    state_context(state) != context
                    or not state.get('localisation_ok')
                    or not finite_point(state.get('position'))
                    or type(yaw) not in (int, float)
                    or not -math.tau <= yaw <= math.tau
                ):
                    alignments[id_].update(ready=False, message='实时里程计不可用')
                    continue
                alignments[id_].update(
                    position=apply(transform, state['position']).tolist(),
                    heading=math.remainder(yaw + heading(transform), math.tau),
                    can_navigate=self._can_navigate(device, state),
                )
        return result

    @staticmethod
    def _can_navigate(device, state):
        if getattr(device, 'provider', None) == 'go2':
            return (
                device.linked
                and device.sdk
                and device.enabled
                and not device.jogging
                and not device.agent_run
                and state.get('motion_ready') is True
                and not state.get('motion_active')
            )
        return (
            device.linked
            and device.sdk
            and not getattr(device, 'agent_run', None)
            and device.enabled
            and not device.jogging
            and state.get('backend') == 'ego_planner'
            and state.get('armed') is True
            and state.get('airborne') is True
            and state.get('mode') == 'OFFBOARD'
            and (state.get('planner') or {}).get('ready') is True
            and (device.job or {}).get('status') != 'running'
        )

    def navigate(self, id_, activation, token, target):
        device = self._device(id_)
        if not finite_point(target):
            raise ValueError('地图航点需要有限的 XYZ 坐标')
        with device.lock, self.lock:
            current = self.alignments.get(id_)
            if (
                self.reference is None
                or self.capture
                or self.activation != activation
                or current is None
                or not current.ready(time.monotonic())
                or current.token != token
            ):
                raise ValueError('地图或重定位状态已变化，请重选航点')
            device._poll(force=True)
            state = device.state or {}
            if (
                not state.get('localisation_ok')
                or state_context(state) != current.context
                or not self._can_navigate(device, state)
                or not current.ready(time.monotonic())
            ):
                if device.provider == 'go2':
                    raise ValueError('Go2 需要定位有效、避障已开启并已解锁控制')
                raise ValueError('地图航点要求定位可用、控制已解锁且 EGO 已就绪的空中 OWL')
            self._watch_goal(device)
            if (state.get('navigation') or {}).get('state') in ACTIVE or self.goals.get(id_, {}).get(
                'state'
            ) in ACTIVE:
                raise ValueError('请先取消或等待当前航点')
            ground = device.provider == 'go2'
            if ground:
                height = apply(current.transform, state['position'])[2]
                if abs(target[2] - height) > 0.10:
                    raise ValueError('Go2 航点必须在当前机身高度')
                target = [*target[:2], float(height)]
                self.reference.check_ground_target(target)
            else:
                self.reference.check_target(target)
            x, y, z = inverse(current.transform, target).tolist()
            context = dict(zip(('session', 'frame', 'epoch'), current.context))
            response = device.link.request(
                '/goal',
                dict(x=x, y=y, z=None if ground else z, frame='world', map_context=context),
                timeout=1.2,
            )
            goal = response['goal']
            self.goals[id_] = dict(id=goal['id'], state=goal['state'], target=target, error=goal.get('error'))
            return self.goals[id_]

    def _watch_goal(self, device):
        goal = self.goals.get(device.id)
        if not goal or goal['state'] not in ACTIVE:
            return
        device._poll()
        state = device.state or {}
        nav = state.get('navigation') or {}
        if not state:
            goal['error'] = '等待机上 SDK 恢复连接以确认航点状态'
        elif nav.get('id') != goal['id']:
            goal.update(state='cancelled', error='航点已由机上或人工控制替换')
        else:
            goal.update(state=nav['state'], error=nav.get('error'))
            alignment = self.alignments.get(device.id)
            if goal['state'] in ACTIVE and (
                alignment is None
                or not alignment.ready(time.monotonic())
                or state_context(state) != alignment.context
                or not state.get('localisation_ok')
            ):
                self._stop(device, goal, '地图对齐失效，航点已取消')

    @staticmethod
    def _stop(device, goal, message):
        result = device.link.request('/goal/stop', {'expected_goal_id': goal['id']}, timeout=1.2)
        if result.get('stopped') is True:
            goal.update(state='cancelled', error=message)

    def cancel(self, id_):
        device = self._device(id_)
        with device.lock, self.lock:
            goal = self.goals.get(id_)
            if goal and goal['state'] in ACTIVE:
                self._stop(device, goal, '航点已取消')
                self._watch_goal(device)

    def close(self):
        with self.lock:
            goals = list(self.goals.items())
        for id_, goal in goals:
            if goal['state'] in ACTIVE:
                device = self.devices[id_]
                try:
                    with device.lock:
                        self._stop(device, goal, '控制台已结束地图航点')
                except (FleetError, OSError):
                    pass
        self.worker.shutdown(wait=True, cancel_futures=True)
