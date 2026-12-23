"""Independent Go2 survey session. The Agent remains the sole owner during exploration."""

from __future__ import annotations

import math
import time
import uuid
from collections import deque

import numpy as np

from .fleet_transport import FleetError
from .ground_route import new_grid, next_leg, plan_route, reference_grid
from .mapping import finite_point
from .survey import ACTIVE, FRESH_S, Survey
from .survey_map import Capture, SavedMap, context_key, state_context
from .survey_registration import GroundViews, Registrar, apply, heading


class ExplorationControl:
    """A single versioned request, shared by the web thread and the Agent event loop."""

    def __init__(self):
        self.request = ('explore', None)
        self.progress = {}
        self.target = None

    def change(self, mode, point=None):
        self.request = (mode, point)


class GroundSurvey(Survey):
    def __init__(self, device, **options):
        super().__init__({device.id: device}, **options)
        self.device = device
        self.control = None
        self._reset()

    def _reset(self):
        self.viewpoints = GroundViews()
        self.watch = None
        self.last_seen = 0.0
        self.track = deque(maxlen=5000)
        self.track_token = None
        self.goal = None
        self.overlay = None
        self.base = None
        self.base_aligned = False
        self.result = None
        self.native_mapping_id = None
        self.native_mapping = None

    def _idle(self):
        super()._idle()
        if self.control or self.moving:
            raise ValueError('请先停止探索或导航')

    @property
    def moving(self):
        return self.goal is not None and self.goal['state'] in ACTIVE

    def _activate(self, reference, *, saved_path=None):
        super()._activate(reference, saved_path=saved_path)
        self._reset()
        if reference is not None and self.registrar_factory is Registrar:
            self.registrar = Registrar(reference.points, free=reference.free, ground=True)

    def start(self, id_):
        with self.device.lock, self.lock:
            if self.device.agent_run:
                raise ValueError('Agent 正在使用设备')
            super().start(id_)
            self._activate(None)
            self.capture.ground = new_grid(self.device.state)
            if self.device.state.get('native_mapping_api') == 1:
                try:
                    reply = self.device.link.request(
                        '/mapping', dict(device_id=id_, request_id=uuid.uuid4().hex), timeout=3
                    )
                except (FleetError, OSError):
                    # A lost reply may still have created an onboard capture.
                    # The next state refresh attaches by its persisted ID.
                    self.capture = None
                    raise
                self.native_mapping = reply['mapping']
                self.native_mapping_id = self.native_mapping['mapping_id']

    def sync_native(self):
        """Attach a disposable display mirror to the robot's authoritative capture."""
        with self.device.lock, self.lock:
            record = (self.device.state or {}).get('native_mapping')
            if not record:
                return
            key = record['mapping_id']
            if record.get('status') != 'capturing' and self.native_mapping_id != key:
                if self.activation or not record.get('map_file') or record.get('status') == 'discarded':
                    return
            if self.native_mapping_id != key:
                self._idle()
                data = self.device.link.request('/mapping/' + key + '/snapshot', timeout=3)
                record = data['manifest']
                self._activate(None)
                capture = Capture(self.device.id, ground=new_grid(self.device.state))
                capture.context = tuple(record['context'])
                capture.stamp = record.get('stamp_s', 0)
                capture.count = record.get('frames', 0)
                if data.get('map') is not None:
                    import json

                    reference = SavedMap.decode(json.dumps(data['map']).encode())
                    capture.points = {
                        tuple(np.floor(point / capture.point_spacing).astype(int)): tuple(point)
                        for point in reference.points
                    }
                    capture.free = set(reference.free)
                grid = data.get('grid')
                if grid:
                    capture.ground.free = set(map(tuple, grid['free']))
                    capture.ground.occupied = set(map(tuple, grid['occupied']))
                    capture.ground._evidence = {cell: 1 for cell in capture.ground.occupied}
                    capture.ground.context = capture.context
                    capture.ground.stamp = capture.stamp
                    capture.ground.generation = 1
                    # A downloaded historical checkpoint cannot satisfy fresh
                    # local observation requirements for click navigation.
                self.capture = capture
                self.native_mapping_id = key
            self.native_mapping = record
            if self.capture:
                self.capture.message = record.get('message')
                if tuple(record['context']) != state_context(self.device.state or {}):
                    self.capture.stop_reason = '里程计坐标已重置，可保存已采集部分'
                elif record.get('status') != 'capturing':
                    self.capture.stop_reason = record.get('message') or '机载采集已结束，可保存地图'

    def bind(self, capture):
        with self.lock:
            self._idle()
            self._activate(None)
            self.capture = capture
            self.control = ExplorationControl()
            return self.control

    def unbind(self, control, reference, path, result):
        with self.lock:
            if self.control is not control:
                return
            self.control = None
            self.goal = None
            if reference:
                self.capture = None
                self._activate(reference, saved_path=str(path))
            else:
                self.capture.stop_reason = self.capture.stop_reason or '未能自动保存，请检查采集数据后重试'
            self.result = result

    def _manual(self):
        if self.control or self.moving:
            raise ValueError('请先结束自主任务或取消导航')

    def finish(self, name=None):
        with self.lock:
            self._manual()
            if not self.native_mapping_id:
                super().finish(name)
                return
            import json

            key = self.native_mapping_id
            self.device.link.request('/mapping/' + key + '/finish', dict(name=name), timeout=5)
            raw = self.device.link.request('/mapping/' + key + '/map', timeout=5)
            reference = SavedMap.decode(json.dumps(raw).encode())
            saved_path = reference.save(self.map_directory, name)
            self.capture = None
            self._activate(reference, saved_path=str(saved_path))

    def discard(self):
        with self.lock:
            self._manual()
            if self.native_mapping_id:
                self.device.link.request('/mapping/' + self.native_mapping_id + '/discard', {}, timeout=3)
            super().discard()
            self._activate(None)

    def wants_scan(self, device):
        with self.lock:
            return self.control is None and (self.moving or super().wants_scan(device))

    def observe(self, id_, data):
        if self.control:
            return
        self.device._poll()
        state = self.device.state or {}
        if self.capture and not 0.20 <= (state.get('body_height_m') or 0) <= 0.50:
            self.capture.message = '等待机器狗站立'
            return
        super().observe(id_, data)
        if self.capture or data.get('status') != 'ready':
            return
        key = context_key(data.get('context'))
        if not key or key != state_context(state):
            return
        if self.overlay is None or self.overlay.context != key:
            self.overlay = new_grid(state)
        if 0.20 <= (state.get('body_height_m') or 0) <= 0.50:
            self.overlay.update(data)

    def _registration_points(self, scan, points):
        return self.viewpoints.proposal(scan, points)

    def _pose(self, state):
        key = state_context(state)
        if not key or not state.get('localisation_ok') or not finite_point(state.get('position')):
            raise ValueError('等待实时定位')
        if self.capture:
            grid = self.capture.ground
            if key != self.capture.context or self.capture.stop_reason:
                raise ValueError(self.capture.stop_reason or '定位已重置，请结束采集')
            if not grid.generation or time.monotonic() - grid.accepted_at > FRESH_S:
                raise ValueError(self.capture.message or '等待新的有效扫描')
            return np.eye(4), self.activation
        item = self.alignments.get(self.device.id)
        if not item or item.context != key or not item.ready(time.monotonic()):
            raise ValueError((item and item.message) or '等待雷达重定位')
        return item.transform, item.token

    def _grid(self, pose=None):
        if self.capture:
            return self.capture.ground
        if not self.reference:
            return None
        if self.base is None or (pose is not None and not self.base_aligned):
            height = apply(pose, self.device.state['position'])[2] if pose is not None else 0.32
            self.base = reference_grid(self.reference, height)
            self.base_aligned = pose is not None
        grid = self.base
        if pose is not None and self.overlay and self.overlay.occupied:
            grid = grid.snapshot()
            points = np.array([(*self.overlay.center(k), 0) for k in self.overlay.occupied])
            grid.occupied.update(
                map(tuple, np.floor(apply(pose, points)[:, :2] / grid.cell_m).astype(int).tolist())
            )
        return grid

    def _checked(self, activation, token, *, preview=False):
        device = self.device
        device._poll(force=True)
        state = device.state or {}
        transform, current = self._pose(state)
        if activation != self.activation or token != current:
            raise ValueError('地图或定位已变化，请重新选点')
        if preview:
            return state, transform
        if not (
            device.linked
            and device.sdk
            and state.get('motion_ready')
            and state.get('avoidance_enabled')
            and state.get('lidar_ok')
            and state.get('path_planning')
        ):
            raise ValueError(state.get('motion_blocked') or '定位、避障或地面规划未就绪')
        if not self.control and not self._can_navigate(device, state):
            raise ValueError('请解锁控制并等待设备空闲')
        return state, transform

    def _plan(self, state, transform, point):
        start = apply(transform, state['position'])
        route = plan_route(
            self._grid(transform), start[:2], point, heading=state['heading'] + heading(transform)
        )
        return [start[:2].tolist(), *route]

    def _submit_leg(self, state, transform, route):
        point, final = next_leg(route[1:], state['position'], transform)
        context = dict(zip(('session', 'frame', 'epoch'), state_context(state)))
        data = dict(
            x=point[0],
            y=point[1],
            frame='world',
            map_context=context,
            rolling=bool(state.get('rolling_navigation')),
            motion_timeout_s=90,
        )
        if not final:
            data['more_legs'] = True
        if self.goal.get('id'):
            data['previous_goal_id'] = self.goal['id']
        try:
            job_id = self.device.link.request('/goal', data, timeout=1.2)['goal']['id']
        except (KeyError, TypeError, FleetError, OSError):
            # No other console motion can start under this device lock. A
            # missing reply does not prove the SDK rejected the command.
            self.device.link.request('/command', {'op': 'hover'}, timeout=1.2)
            raise
        self.goal.update(
            id=job_id, state='executing', final=final, route=route, legs=self.goal.get('legs', 0) + 1
        )

    def command(self, data):
        action = data.get('action')
        with self.device.lock, self.lock:
            if not self.activation or data.get('activation') != self.activation:
                raise ValueError('地图已变化，请刷新')
            if self.control and self.control.request[0] == 'finishing':
                raise ValueError('正在结束探索，请等待地图保存')
            if action == 'cancel':
                self.cancel(self.device.id)
                return {}
            if action in ('pause', 'resume'):
                if not self.control or self.moving:
                    raise ValueError('当前不可暂停或继续')
                if action == 'resume':
                    self._checked(self.activation, data.get('token'))
                    self.goal = None
                self.control.change('paused' if action == 'pause' else 'explore')
                return {}
            target = data.get('target')
            if (
                action not in ('preview', 'navigate')
                or not isinstance(target, list)
                or len(target) != 2
                or not finite_point([*target, 0])
                or self.moving
            ):
                raise ValueError('请先取消当前目标或重新选择地面点')
            token = data.get('token')
            state, transform = self._checked(self.activation, token, preview=action == 'preview')
            route = self._plan(state, transform, target)
            if action == 'preview':
                return dict(route=route)
            self.goal = dict(target=target, state='planning', token=token, route=route)
            if self.control:
                self.control.change('navigate', tuple(target))
            else:
                try:
                    self._submit_leg(state, transform, route)
                except Exception:
                    self.goal = None
                    raise
                self.watch = uuid.uuid4().hex
                self.last_seen = time.monotonic()
                return dict(watch=self.watch)
            return {}

    def agent_goal(self, request, **status):
        with self.lock:
            if self.control and self.control.request is request and self.goal:
                self.goal.update(status)
                if not self.moving:
                    self.control.change('paused')

    def _watch_goal(self, device):
        if self.control or not self.moving:
            return
        device._poll(force=True)
        state = device.state or {}
        nav = state.get('navigation') or {}
        goal = self.goal
        if goal.get('stop_requested'):
            self._abort(goal['stop_requested'], goal['error'])
            return
        try:
            if time.monotonic() - self.last_seen > 3:
                raise ValueError('选点页面已失联，停止地图导航')
            transform, token = self._pose(state)
            if (
                goal['token'] != token
                or not device.enabled
                or device.agent_run
                or not state.get('motion_ready')
                or not state.get('lidar_ok')
                or not state.get('avoidance_enabled')
            ):
                raise ValueError('定位、控制权或避障失效')
            if nav.get('id') != goal['id']:
                raise ValueError('导航已被替换')
            if nav.get('state') == 'arrived':
                if goal['final']:
                    if math.dist(apply(transform, state['position'])[:2], goal['target']) > 0.065:
                        raise ValueError('停车位置超出容差')
                    goal.update(state='arrived', route=[])
                elif goal['legs'] >= 128:
                    raise ValueError('超过导航分段上限')
                else:
                    state, transform = self._checked(self.activation, token)
                    self._submit_leg(state, transform, self._plan(state, transform, goal['target']))
            elif nav.get('state') in ('failed', 'cancelled'):
                goal.update(state=nav['state'], error=nav.get('error'), route=[])
        except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
            self._abort('failed', str(exc))

    def _abort(self, state, message):
        # Latch before transport I/O. A lost stop reply must never advance
        # to the next leg when telemetry recovers.
        self.goal.update(stop_requested=state, error=message, route=[])
        self._stop(self.device, self.goal, message)
        self.goal.update(state=state, error=message)

    def cancel(self, id_):
        with self.device.lock, self.lock:
            if not self.moving:
                return
            if self.control:
                self.control.change('paused')
                self.goal.update(state='cancelled', route=[])
            else:
                self._abort('cancelled', '已取消')

    def close(self):
        try:
            self.cancel(self.device.id)
        except (FleetError, OSError):
            pass
        finally:
            super().close()

    def snapshot(self, revision=None, *, watch=None):
        device = self.device
        with device.lock, self.lock:
            now = time.monotonic()
            if watch and self.watch == watch and now - self.last_seen <= 3:
                self.last_seen = now
            device._poll()
            s = device.state or {}
            capture, control = self.capture, self.control
            result = dict(
                activation=self.activation,
                saved_path=self.saved_path,
                result=self.result,
                capture=capture is not None,
                frames=capture.count if capture else 0,
                goal=dict(self.goal) if self.goal else None,
                mode=control.request[0] if control else None,
                run_id=device.agent_run if control else None,
                progress=control.progress if control else {},
                exploration_target=control.target if control else None,
                native_mapping=self.native_mapping,
            )
            if not capture and not self.reference:
                return result
            transform = None
            try:
                transform, token = self._pose(s)
                xy = apply(transform, s['position'])[:2].tolist()
                if self.track_token != token:
                    self.track.clear()
                    self.track_token = token
                if not self.track or math.dist(self.track[-1], xy) >= 0.05:
                    self.track.append(xy)
                result.update(
                    position=xy,
                    heading=s['heading'] + heading(transform),
                    token=token,
                    track=list(self.track),
                )
                nav = s.get('navigation') or {}
                if s.get('motion_active') and nav.get('route'):
                    result['local_route'] = [
                        xy,
                        *[apply(transform, [*p[:2], s['position'][2]])[:2].tolist() for p in nav['route']],
                    ]
            except ValueError as exc:
                result['message'] = str(exc)
            grid = self._grid(transform)
            key = f'{self.activation}/{grid.generation}/{self.overlay.generation if self.overlay else 0}/{result.get("token")}'
            result['revision'] = key
            if revision != key:
                result['grid'] = dict(cell_m=grid.cell_m, free=list(grid.free), occupied=list(grid.occupied))
            return result
