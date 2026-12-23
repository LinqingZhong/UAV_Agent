"""Run independent Harness missions with per-device ownership and recovery."""

import asyncio
import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from urllib.parse import parse_qs

from .agent_history import AgentHistory
from .client import RobotClient, RobotClientError
from .fleet_transport import FleetError
from .flight_ownership import release_grounded, verify_operator_api
from .operator_control import OperatorControl

MULTI = re.compile(
    r'多(?:台|架|机)|双机|[两二三四五六七八九十2-9](?:台|架)(?:飞机|无人机)?|'
    r'所有(?:飞机|无人机)|全体(?:飞机|无人机)|编队|\b(?:all|both|multiple) (?:drones|aircraft)\b',
    re.I,
)
REFERENCE = re.compile(
    r'刚才(?:那个|那件|那棵|那瓶|的)?(?:目标|对象|东西)|'
    r'上一(?:个|次)(?:的)?(?:目标|对象)|\b(?:it|that object|the previous target)\b|它',
    re.I,
)
PHOTO_REFERENCE = re.compile(r'给\s*([^，,。；;\n]+?)\s*拍(?:个|一?[张幅])?(?:照片|照)')
RECOVERY = {'stopping', 'landing', 'holding', 'unverified'}


class Clarification(ValueError):
    pass


def resolve_instruction(instruction, subjects, device_id, devices):
    mentioned = {
        device
        for device in devices
        if re.search(rf'(?<![\w-]){re.escape(device)}(?![\w-])', instruction, re.I | re.ASCII)
    }
    if len(mentioned) > 1 or MULTI.search(instruction):
        raise Clarification('此指令入口对应一台设备；请分别提交各机指令，或使用多机批量任务接口。')
    if mentioned and device_id not in mentioned:
        raise Clarification('指令中的设备与所选执行设备不一致。')
    if not REFERENCE.search(instruction):
        return instruction
    if len(subjects) != 1:
        choices = '、'.join(subjects)
        raise Clarification(f'请在指令中写明目标。{f"最近的目标有 {choices}。" if choices else ""}')
    if re.search(r'[，,。；;\n]', subjects[0]):
        raise Clarification('请在本条指令中明确写出目标名称。')
    resolved = REFERENCE.sub(lambda _: subjects[0], instruction)
    return PHOTO_REFERENCE.sub(lambda match: f'拍摄{match[1]}', resolved)


@dataclass
class RunControl:
    worker: threading.Thread | None = None
    recovery: threading.Thread | None = None
    sent: tuple | None = None
    unknown: threading.Event = field(default_factory=threading.Event)
    stop_requested: threading.Event = field(default_factory=threading.Event)
    present: float = 0.0
    link_watch: bool = False
    presence_sequence: int = 0
    page_visibility: str = 'unknown'
    heartbeat_client: RobotClient | None = field(default=None, repr=False)
    heartbeat_lock: threading.Lock = field(default_factory=threading.Lock)
    acknowledged: float = 0.0
    last_warning: float = -float('inf')
    status_retry: bool = False
    landing_reason: str | None = None
    native_terminal: bool = False


class AgentConsole:
    def __init__(self, fleet, paths, root, *, load_profile=None, client_factory=RobotClient):
        if load_profile is None:
            from uav_agent.web_mission import load_web_profile

            load_profile = load_web_profile
        self.fleet = fleet
        self.profiles = {}
        models = {}
        for path in paths:
            profile = load_profile(path, models)
            device = fleet.devices.get(profile.device)
            expected = 'go2' if getattr(profile, 'ground', False) else 'owl'
            if device is None or device.provider != expected or profile.device in self.profiles:
                raise ValueError(f'{profile.device} 必须是设备清单中的 {expected.upper()}，且只能配置一次')
            self.profiles[profile.device] = profile
        self.vision_tunnel = None
        self.previews = {}
        self.client_factory = client_factory
        from uav_agent.fleet_frames import FleetFrames

        self.frames = FleetFrames()
        self.history = AgentHistory(root)
        self.lock = threading.RLock()
        self.controls = {}
        self.wake = threading.Event()
        self.closing = threading.Event()
        for active in self.history.actives():
            self.controls[active['id']] = RunControl(link_watch=not bool(active.get('native_task')))
            if active['device'] in fleet.devices:
                fleet.devices[active['device']].agent_run = active['id']
        self.monitor = threading.Thread(target=self._monitor, daemon=True, name='agent-recovery')
        self.monitor.start()

    def _ground(self, device):
        return getattr(self.fleet.devices.get(device), 'provider', None) == 'go2'

    def fleet_vision(self):
        """Read-only connection status, without profile URLs or credentials."""
        return {
            key: {'tunnel': self.vision_tunnel.status(key) if self.vision_tunnel else None}
            for key in self.profiles
        }

    def camera_preview(self, device_id, jpeg):
        with self.lock:
            preview = self.previews.get(device_id)
        if preview is None:
            return []
        try:
            labels = preview.detections(jpeg)
        except (ImportError, RuntimeError, OSError, ValueError):
            # A display failure must not obscure the operator's camera.
            return []
        with self.lock:
            return labels if self.previews.get(device_id) is preview else []

    def view(self):
        with self.lock:
            return {
                'devices': sorted(self.profiles),
                'sessions': self.history.sessions(),
                'active': self.history.active(),
                'active_runs': self.history.actives(),
            }

    def create(self, devices):
        if (
            not isinstance(devices, list)
            or not devices
            or any(not isinstance(device, str) or device not in self.profiles for device in devices)
            or len(set(devices)) != len(devices)
        ):
            raise ValueError('请选择一台或多台已配置的设备')
        with self.lock:
            return self.history.create_session(devices)

    def session(self, session_id):
        with self.lock:
            return {**self.history.session(session_id), 'runs': self.history.runs(session_id)}

    def submit(self, session_id, device_id, instruction, request_id):
        if not isinstance(instruction, str) or not 0 < len(instruction.strip()) <= 1600:
            raise ValueError('请输入 1–1600 字符的指令')
        if not isinstance(request_id, str) or not re.fullmatch('[0-9a-f-]{32,36}', request_id):
            raise ValueError('无效的请求编号')
        with self.lock:
            session = self.history.session(session_id)
            if (
                not isinstance(device_id, str)
                or device_id not in session['devices']
                or device_id not in self.profiles
            ):
                raise ValueError('请先选择本次任务的执行设备')
            existing = self.history.existing(session_id, request_id)
            if existing:
                if existing['device'] != device_id or existing['instruction'] != instruction.strip():
                    raise ValueError('请求编号已用于另一条指令')
                return existing
            if self.closing.is_set() or self.history.active(device_id):
                raise ValueError('该设备任务尚未结束或仍未确认落地')
            if any(
                control.worker and control.worker.is_alive() and self.history.run(key)['device'] == device_id
                for key, control in self.controls.items()
            ):
                raise ValueError('该设备执行线程尚未退出')
            run = self.history.add_run(
                session_id,
                request_id,
                device_id,
                instruction.strip(),
                'go2' if self._ground(device_id) else 'owlv2_then_qwen',
            )
            control = self.controls[run['id']] = RunControl(present=time.monotonic())
            control.worker = threading.Thread(
                target=self._run, args=(run,), daemon=True, name=f'agent-{device_id}'
            )
            control.worker.start()
            return run

    def interrupt(self, run_id, intent):
        if intent not in ('stop', 'land'):
            raise ValueError('未知的任务控制请求')
        with self.lock:
            run = self.history.run(run_id)
            if intent == 'land' and self._ground(run['device']):
                raise ValueError('Go2 不支持降落，请使用中止')
            if run != self.history.active(run['device']):
                return run
            if run['intent'] == 'land' or (run['intent'] == 'stop' and intent == 'stop'):
                if run['status'] == 'unverified':
                    self.controls[run_id].sent = None
                    self.wake.set()
                return run
            self.history.update(run_id, intent=intent, status='landing' if intent == 'land' else 'stopping')
            self.controls[run_id].stop_requested.set()
            self.wake.set()
            return self.history.run(run_id)

    def submit_many(self, session_id, instructions, request_id):
        if not isinstance(instructions, dict) or not instructions:
            raise ValueError('instructions 必须按设备 ID 给出指令')
        if not isinstance(request_id, str) or not re.fullmatch('[0-9a-f-]{32,36}', request_id):
            raise ValueError('无效的请求编号')
        with self.lock:
            session = self.history.session(session_id)
            previous = self.history.batch(session_id, request_id)
            if previous:
                runs = [self.history.run(key) for key in previous[1]]
                if previous[0] != instructions:
                    raise ValueError('请求编号已用于另一组指令')
                return {'request_id': request_id, 'runs': runs}
            if self.closing.is_set():
                raise ValueError('控制台正在关闭')
            for device, instruction in instructions.items():
                if device not in session['devices'] or device not in self.profiles:
                    raise ValueError('批量任务包含未配置的会话设备')
                if not isinstance(instruction, str) or not 0 < len(instruction.strip()) <= 1600:
                    raise ValueError('请输入 1–1600 字符的指令')
                if self.history.active(device) or any(
                    control.worker and control.worker.is_alive() and self.history.run(key)['device'] == device
                    for key, control in self.controls.items()
                ):
                    raise ValueError(f'{device} 的任务尚未结束')
            # Child request IDs make retries safe even if persistence fails after submission.
            runs = []
            try:
                for device, instruction in instructions.items():
                    child = uuid.uuid5(uuid.NAMESPACE_URL, f'{session_id}:{request_id}:{device}').hex
                    runs.append(self.submit(session_id, device, instruction, child))
                self.history.save_batch(session_id, request_id, instructions, [run['id'] for run in runs])
            except Exception:
                for run in runs:
                    self.interrupt(run['id'], 'stop')
                raise
            return {'request_id': request_id, 'runs': runs}

    def _endpoint(self, run, *, reserve=False):
        device = self.fleet.devices[run['device']]
        with device.lock:
            # Preflight needs fresh telemetry. An existing owner must be able to
            # query the SDK or request landing even if a dashboard poll timed out.
            check_state = reserve or device.agent_run != run['id']
            if check_state:
                device._poll(force=True)
            if not device.linked or not device.sdk or (check_state and not device.state):
                raise FleetError('SDK 未连接，请在集群控制台检查设备')
            if reserve:
                survey = (
                    getattr(self.fleet, 'ground_surveys', {}).get(device.id)
                    if device.provider == 'go2'
                    else None
                )
                if (
                    device.agent_run not in (None, run['id'])
                    or (survey and survey.moving)
                    or device.jogging
                    or (device.job or {}).get('status') == 'running'
                ):
                    raise FleetError('设备正在执行其他动作')
                device.agent_run = run['id']
                if device.provider == 'owl' and device.link.sdk_lease is None:
                    device.link.hold_sdk()
            return (device.link.host, device.link.port, device.link.token), device.link.min_takeoff_battery

    def _client(self, run):
        endpoint, _ = self._endpoint(run)
        client = self.client_factory(endpoint[0], endpoint[1], token=endpoint[2], timeout_s=2)
        client.agent_run = run['id']
        return client

    def _release_local(self, run):
        self.controls[run['id']].heartbeat_client = None
        device = self.fleet.devices.get(run['device'])
        if device is not None:
            with device.lock:
                if device.agent_run == run['id']:
                    if device.provider == 'owl':
                        device.link.release_sdk()
                    device.agent_run = None

    def _update(self, run_id, **fields):
        with self.lock:
            self.history.update(run_id, **fields)

    def _updated_run(self, run_id):
        with self.lock:
            return self.history.run(run_id)

    def _check_state(self, state, minimum):
        battery = state.get('battery_fraction')
        if not OperatorControl.grounded(state):
            raise ValueError('任务须从落地、锁桨的状态开始')
        if state.get('backend') != 'ego_planner' or (state.get('planner') or {}).get('ready') is not True:
            raise ValueError('EGO Planner 未就绪')
        if state.get('localisation_ok') is not True:
            raise ValueError('定位不可用')
        if not isinstance(battery, (int, float)) or not minimum <= battery <= 1:
            raise ValueError(f'无法确认电量达到起飞门槛 {minimum:.0%}')

    async def _execute(self, run, instruction, memory):
        from uav_agent.web_mission import prepare

        run_id, device_id = run['id'], run['device']
        control = self.controls[run_id]
        endpoint, sdk_minimum = self._endpoint(run, reserve=True)
        profile = self.profiles[device_id]
        ground = self._ground(device_id)
        if ground:
            from uav_agent.go2_onboard import build_onboard_settings

            native = build_onboard_settings(profile, instruction, run_id)
            if native is not None:
                return await self._execute_native(run, instruction, memory, native)
        agent = profile.agent(endpoint, run_id, instruction, memory)
        client = agent.skills.robot.client
        client.agent_interrupted = lambda: control.stop_requested.is_set() or control.unknown.is_set()
        minimum = max(profile.profile.min_battery, sdk_minimum if sdk_minimum is not None else 0.30)
        try:
            await asyncio.to_thread(verify_operator_api, client)
            if (await asyncio.to_thread(client.health)).get('agent_link_api') != 1:
                raise ValueError('机上 SDK 不支持普通 Agent 任务失联降落')
            if ground:
                state = await agent.prepare()
                agent.survey = getattr(self.fleet, 'ground_surveys', {}).get(device_id)
            else:
                state = await asyncio.to_thread(client.state)
                self._check_state(state, minimum)
                await prepare(agent)
            memory.record(device_id, 1, 'web_plan', steps=[step.as_record() for step in agent.steps])
            fresh = await asyncio.to_thread(client.state)
            if ground:
                agent.check(fresh)
            else:
                self._check_state(fresh, minimum)
            context_keys = ('localization_session', 'odom_epoch', 'odom_frame')
            if any(state.get(key) != fresh.get(key) for key in context_keys):
                raise ValueError('定位会话在预检期间变化，请重新发送指令')
            subjects = list(
                dict.fromkeys(
                    step.text for step in agent.steps if step.skill in ('find', 'photograph_object')
                )
            )
            deadline = time.monotonic() + 1.5
            while not control.presence_sequence and time.monotonic() < deadline:
                if self._updated_run(run_id)['intent']:
                    return 'cancelled', None
                await asyncio.sleep(0.05)
            with self.lock:
                if not control.presence_sequence or time.monotonic() - control.present >= 1.5:
                    raise ValueError('未收到页面心跳，保持停止' if ground else '未收到页面心跳，保持锁桨')
            with self.lock:
                if self.history.run(run_id)['intent']:
                    return 'cancelled', None
                # Persist the attempt before contacting the SDK so a restart can reconcile it.
                self.history.update(run_id, acquired=1, subjects=json.dumps(subjects) if subjects else None)
            try:
                await asyncio.to_thread(client.operator, 'acquire')
            except RobotClientError as exc:
                if exc.status == 400:
                    self._update(run_id, acquired=0)
                raise
            with self.lock:
                if time.monotonic() - control.present >= 1.5:
                    raise ValueError('页面心跳已超时，请保持 Agent 页面连接')
            await asyncio.to_thread(client.operator, 'link_watch')
            heartbeat = self.client_factory(endpoint[0], endpoint[1], token=endpoint[2], timeout_s=0.45)
            heartbeat.agent_run = run_id
            with self.lock:
                control.heartbeat_client = heartbeat
                control.link_watch = True
                self.wake.set()
            if ground:
                # Only an actual browser pulse can open the motion gate.
                deadline = time.monotonic() + 1.4
                while not control.acknowledged:
                    if control.stop_requested.is_set():
                        return 'cancelled', None
                    if time.monotonic() >= deadline:
                        raise ValueError('Go2 未收到有效页面心跳')
                    await asyncio.sleep(0.04)
            with self.lock:
                if self.history.run(run_id)['intent']:
                    return 'cancelled', None
                self.history.update(run_id, status='running')
            memory.record(device_id, 1, 'web_preflight_passed')
            if subjects and getattr(agent.open_detector, 'local', None) is not None:
                from uav_agent.vision_preview import VisionPreview

                agent.preview = VisionPreview(agent)
                with self.lock:
                    self.previews[device_id] = agent.preview
            task = asyncio.create_task(agent.run(initialized=True))
            try:
                while not task.done():
                    await asyncio.wait((task,), timeout=0.15)
                    if not task.done() and (self._updated_run(run_id)['intent'] or control.unknown.is_set()):
                        agent.operator_interrupted = True
                        task.cancel()
                        break
                with suppress(asyncio.CancelledError):
                    report = await task
                    return report['status'], report.get('error')
                return 'cancelled', None
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        finally:
            with self.lock:
                self.previews.pop(device_id, None)
            await agent.skills.close_maps()

    async def _execute_native(self, run, instruction, memory, settings):
        from uav_agent.go2_onboard import execute_onboard

        run_id = run['id']
        control = self.controls[run_id]
        client = self._client(run)
        health = await asyncio.to_thread(client.health)
        if health.get('autonomy_api') != 1:
            raise ValueError('机上 SDK 不支持常驻自主建图，请更新后重试')
        # Persistence precedes POST. A lost reply is resolved with this same ID.
        with self.lock:
            if self.history.run(run_id)['intent']:
                return 'cancelled', None
            self.history.update(run_id, native_task=run_id, acquired=1, status='running')
            control.link_watch = False
            control.heartbeat_client = None
        memory.record(run['device'], 1, 'web_onboard_task_started', task_id=run_id)
        task = asyncio.create_task(
            execute_onboard(
                self.profiles[run['device']],
                client,
                instruction,
                memory,
                run_id,
                stop_requested=control.stop_requested.is_set,
                settings=settings,
            )
        )
        try:
            while not task.done():
                await asyncio.wait((task,), timeout=0.15)
                if self.closing.is_set():
                    # Cancelling a local observer does not send a robot stop.
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    return 'detached', '本机观察已退出，机载任务继续运行'
            report = await task
            native_status = (report.get('native_task') or {}).get('status')
            control.native_terminal = native_status in (
                'completed',
                'partial',
                'failed',
                'cancelled',
                'interrupted',
            )
            return report['status'], report.get('error')
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def _run(self, run):
        from uav_agent.memory import MissionMemory

        run_id, device = run['id'], run['device']
        memory = None
        result, error = 'blocked', None
        try:
            memory = MissionMemory(self.history.directory(run_id))
            memory.record(device, 0, 'web_preflight_started', vision_mode=run['vision_mode'])
            with self.lock:
                subjects = self.history.latest_subjects(run['session_id'], device)
            instruction = resolve_instruction(run['instruction'], subjects, device, self.fleet.devices)
            self._update(run_id, resolved=instruction)
            memory.record(device, 0, 'web_instruction_resolved', instruction=instruction)
            if self._updated_run(run_id)['intent']:
                result = 'cancelled'
            else:
                result, error = asyncio.run(self._execute(run, instruction, memory))
        except Clarification as exc:
            result, error = 'clarification', str(exc)
        except Exception as exc:
            error = str(exc)[:400]
        finally:
            try:
                if memory:
                    if error:
                        memory.record(device, 0, 'web_blocked', error=error)
                    if result == 'cancelled' and not self._updated_run(run_id)['acquired']:
                        memory.record(device, 0, 'web_preflight_cancelled')
                    memory.close()
            finally:
                self._finish_run(run_id, result, error)

    def _finish_run(self, run_id, result, error):
        latest = self._updated_run(run_id)
        if latest.get('native_task'):
            if not self.controls[run_id].native_terminal or self.closing.is_set():
                self._update(run_id, status='running', error=error or '等待重新观察机载任务')
                self.wake.set()
            else:
                self._release_local(latest)
                self._update(run_id, acquired=0, status=result, error=error)
            return
        if not latest['acquired']:
            try:
                self._release_local(latest)
            finally:
                with self.lock:
                    stopped = self.history.run(run_id)['intent']
                    self.history.update(run_id, status='cancelled' if stopped else result, error=error)
            return
        if latest['intent'] or latest['status'] == 'unverified':
            self.wake.set()
            return
        try:
            client = self._client(latest)
            # A failsafe landing can end a hold before the monitoring thread
            # reads the expiry. Releasing ownership clears the SDK's link watch.
            control = self.controls[run_id]
            if control.link_watch and result in ('blocked', 'inconclusive'):
                remote = client.operator('status')
                if (remote.get('link_watch') or {}).get('expired'):
                    self._link_landing(latest, control, 'heartbeat_timeout')
                    result, error = 'cancelled', None
            if self._ground(latest['device']):
                client.operator('release')
            else:
                release_grounded(client)
            self._release_local(latest)
            self._update(run_id, acquired=0, status=result, error=error)
        except (FleetError, RobotClientError, OSError, ValueError) as exc:
            with self.lock:
                if not self.history.run(run_id)['intent']:
                    self.history.update(run_id, status='unverified', error=error or str(exc))
            self.wake.set()

    def _monitor(self):
        while not self.closing.is_set():
            self.wake.wait(0.5)
            self.wake.clear()
            with self.lock:
                runs = self.history.actives()
            for run in runs:
                control = self.controls[run['id']]
                executing = control.worker and control.worker.is_alive()
                if run.get('native_task'):
                    if not run['acquired'] or (executing and not run['intent']):
                        continue
                elif not run['acquired'] or (
                    run['status'] not in RECOVERY and not run['intent'] and not control.link_watch
                ):
                    continue
                if control.recovery and control.recovery.is_alive():
                    continue
                control.recovery = threading.Thread(
                    target=self._recover_run,
                    args=(run, executing),
                    daemon=True,
                    name=f'agent-recovery-{run["device"]}',
                )
                control.recovery.start()

    def _presence(self, run_id, visibility=None):
        # The HTTP server already gives each request a thread. Forward only a
        # real page pulse, outside the fleet lock and the recovery/telemetry loop.
        now = time.monotonic()
        with self.lock:
            control = self.controls.get(run_id)
            if not control or self.closing.is_set():
                raise ValueError('任务已结束')
            run = self.history.run(run_id)
            if run != self.history.active(run['device']):
                raise ValueError('任务已结束')
            if run.get('native_task'):
                return {'ok': True, 'native': True}
            gap = now - control.present
            if gap < 0 or time.monotonic() - now > 0.5:
                return {'ok': False}
            control.present = now
            control.page_visibility = visibility if visibility in ('visible', 'hidden') else 'unknown'
            control.presence_sequence += 1
            sequence = control.presence_sequence
            client = control.heartbeat_client
            if not client or control.unknown.is_set():
                return {'ok': not control.link_watch}
            if not control.heartbeat_lock.acquire(blocking=False):
                return {'ok': False}
        try:
            remote = client.operator('link_beat', sequence=sequence)
            watch = remote.get('link_watch') or {}
            if watch.get('expired') or watch.get('sequence') != sequence:
                self.wake.set()
                return {'ok': False}
            control.acknowledged = time.monotonic()
        except (RobotClientError, OSError, ValueError):
            # No synthetic retries. The next fresh page pulse gets its own sequence.
            self._link_warning(run, control, 'sdk_heartbeat')
            return {'ok': False}
        finally:
            control.heartbeat_lock.release()
        if gap >= 1.0:
            self._link_warning(
                run, control, 'page_gap', gap_s=round(gap, 3), visibility=control.page_visibility
            )
        return {'ok': True, 'delayed': gap >= 1.0}

    def _link_warning(self, run, control, reason, **data):
        now = time.monotonic()
        if now - control.last_warning >= 5:
            control.last_warning = now
            self._operator_event(run, 'web_link_warning', reason=reason, **data)

    def _link_landing(self, run, control, reason):
        if control.landing_reason is None:
            control.landing_reason = reason
            now = time.monotonic()
            self._operator_event(
                run,
                'web_link_stop' if self._ground(run['device']) else 'web_link_landing',
                reason=reason,
                page_age_s=round(now - control.present, 3) if control.present else None,
                last_page_visibility=control.page_visibility,
                ack_age_s=round(now - control.acknowledged, 3) if control.acknowledged else None,
            )

    def _recover_run(self, run, executing):
        try:
            if run.get('native_task'):
                self._reconcile_native(run)
                return
            self._reconcile(run, executing)
        except (FleetError, RobotClientError, OSError, ValueError, KeyError) as exc:
            with self.lock:
                # A queued heartbeat can arrive after grounded release. Never
                # overwrite the terminal result of an already released run.
                if not self.history.run(run['id'])['acquired']:
                    return
                control = self.controls[run['id']]
                control.unknown.set()
                fields = {}
                if control.link_watch:
                    control.stop_requested.set()
                    fields['intent'] = 'stop' if self._ground(run['device']) else 'land'
                self.history.update(run['id'], status='unverified', error=f'状态未确认 · {exc}', **fields)
            if control.link_watch and not run['intent']:
                self._link_landing(run, control, 'sdk_unavailable')

    def _reconcile_native(self, run):
        if not self._updated_run(run['id'])['acquired']:
            return
        client = self._client(run)
        control = self.controls[run['id']]
        path = '/autonomy/' + run['native_task']
        if run['intent'] and control.sent != (run['id'], run['intent']):
            reply = client._json('POST', path + '/cancel', {})
            control.sent = (run['id'], run['intent'])
        else:
            reply = client._json('GET', path)
        task = reply['task']
        if task['task_id'] != run['native_task']:
            raise ValueError('机载任务编号不匹配')
        if task['status'] == 'running':
            self._update(run['id'], status='stopping' if run['intent'] else 'running', error=None)
            return
        if task['status'] == 'unverified':
            self._update(run['id'], status='unverified', error=task.get('error'))
            return
        if control.worker and control.worker.is_alive():
            # The initial observer owns its artifact writer until it exits.
            return
        from uav_agent.go2_onboard import execute_onboard
        from uav_agent.memory import MissionMemory

        memory = MissionMemory(self.history.directory(run['id']))
        try:
            report = asyncio.run(
                execute_onboard(
                    self.profiles[run['device']],
                    client,
                    run['resolved'] or run['instruction'],
                    memory,
                    run['id'],
                    settings=task.get('settings') or dict(request_id=run['native_task']),
                    resume_status=task,
                )
            )
        finally:
            memory.close()
        self._operator_event(run, 'web_onboard_task_observed', task=task)
        self._release_local(run)
        self._update(run['id'], acquired=0, status=report['status'], error=report.get('error'))

    def _reconcile(self, run, executing):
        if not self._updated_run(run['id'])['acquired']:
            return
        client = self._client(run)
        control = self.controls[run['id']]
        request = (run['id'], run['intent'])
        if run['intent'] and request != control.sent:
            remote = client.operator(run['intent'])
            control.sent = request
            if not control.landing_reason:
                self._operator_event(run, 'web_operator_requested', action=run['intent'])
        else:
            try:
                remote = client.operator('status')
            except (RobotClientError, OSError) as exc:
                # Only tolerate one lost read while a separate, fresh pulse was
                # confirmed by this owner. Never retry a command or an SDK refusal.
                if (
                    not executing
                    or run['intent']
                    or control.status_retry
                    or getattr(exc, 'status', 0)
                    or not control.acknowledged
                    or time.monotonic() - control.acknowledged >= 0.75
                ):
                    raise
                control.status_retry = True
                self._link_warning(run, control, 'status_timeout')
                return
            control.status_retry = False
        phase = remote['phase']
        if (remote.get('link_watch') or {}).get('expired'):
            control.stop_requested.set()
            control.unknown.set()
            intent = 'stop' if self._ground(run['device']) else 'land'
            if run['intent'] != intent:
                self._update(run['id'], intent=intent, error=remote.get('error'))
                self._link_landing(run, control, 'heartbeat_timeout')
                run = dict(run, intent=intent)
        if phase == 'running' and executing and not run['intent']:
            return
        state = client.state()
        if phase in ('stopping', 'landing'):
            self._update(run['id'], status=phase, error=None)
        elif self._ground(run['device']) and not executing and state.get('motion_active') is False:
            client.operator('release')
            self._release_local(run)
            self._update(
                run['id'], status='cancelled' if run['intent'] else 'interrupted', acquired=0, error=None
            )
            self._operator_event(run, 'web_operator_stopped')
        elif OperatorControl.grounded(state) and not executing:
            release_grounded(client, state)
            self._release_local(run)
            self._update(
                run['id'], status='cancelled' if run['intent'] else 'interrupted', acquired=0, error=None
            )
            self._operator_event(run, 'web_operator_grounded', grounded=True, armed=False)
        elif phase == 'holding' and state.get('mode') == 'OFFBOARD' and state.get('localisation_ok') is True:
            self._update(run['id'], status='holding', error=None)
            if run['status'] != 'holding':
                self._operator_event(run, 'web_operator_holding')
        elif phase == 'unverified' or not executing:
            self._update(
                run['id'], status='unverified', error=remote.get('error') or '状态未确认，请检查真机遥测'
            )

    def _operator_event(self, run, kind, **data):
        with suppress(sqlite3.Error):
            self.history.append_event(run, kind, **data)

    def frame_view(self):
        from uav_agent.fleet_frames import localization_context

        with self.lock:
            for key, device in self.fleet.devices.items():
                with device.lock:
                    device._poll(force=True)
                    state = dict(device.state or {})
                try:
                    self.frames.update(key, state)
                    if key not in self.frames.registrations and device.transform is not None:
                        self.frames.register(
                            key,
                            device.transform,
                            context=localization_context(state),
                            source='fleet.json map_pose',
                        )
                except ValueError:
                    self.frames.invalid[key] = 'localization unavailable'
            return {'frame': 'fleet', 'devices': self.frames.snapshot()}

    def api(self, method, path, query, body):
        parts = path.strip('/').split('/')[2:]
        if method == 'GET' and not parts:
            return self.view()
        if method == 'GET' and parts == ['frames']:
            return self.frame_view()
        if method == 'POST' and parts == ['frames', 'register']:
            self.frame_view()
            with self.lock:
                device = self.fleet.devices.get(body.get('device'))
                if device is None:
                    raise ValueError('unknown device')
                with device.lock:
                    if device.agent_run or not OperatorControl.grounded(device.state or {}):
                        raise ValueError('registration requires an idle, grounded device')
                    self.frames.register(
                        device.id,
                        body.get('map_pose'),
                        context=body.get('context', ()),
                        uncertainty_m=body.get('uncertainty_m', 0),
                        source='operator',
                    )
                return {'frame': 'fleet', 'devices': self.frames.snapshot()}
        if method == 'GET' and parts == ['frames', 'relative']:
            self.frame_view()
            values = parse_qs(query)
            with self.lock:
                return self.frames.relative(values['observer'][0], values['target'][0])
        if method == 'POST' and parts == ['sessions']:
            return self.create(body.get('devices'))
        if len(parts) == 2 and parts[0] == 'sessions' and method == 'GET':
            return self.session(parts[1])
        if len(parts) == 3 and parts[0] == 'sessions' and method == 'POST':
            if 'vision_mode' in body:
                # Stale clients may still promise local-only processing.
                raise ValueError('请刷新页面。Agent 现使用 OWLv2 检测和云端 Qwen 复核。')
            if parts[2] == 'runs':
                return self.submit(
                    parts[1], body.get('device'), body.get('instruction'), body.get('request_id')
                )
            if parts[2] == 'batch':
                return self.submit_many(parts[1], body.get('instructions'), body.get('request_id'))
        if len(parts) >= 3 and parts[0] == 'runs':
            if method == 'POST' and parts[2:] == ['presence']:
                started = time.monotonic()
                reply = self._presence(parts[1], body.get('visibility'))
                # Forward exactly one real page request immediately. Pace only
                # the HTTP reply, outside all locks, so the page can use fetch
                # completion instead of a throttled background JS timer.
                if body.get('paced') is True and reply.get('ok'):
                    self.closing.wait(max(0.0, 0.25 - (time.monotonic() - started)))
                    return {**reply, 'paced': True}
                return reply
            with self.lock:
                run = self.history.run(parts[1])
            if method == 'POST' and len(parts) == 3 and parts[2] in ('stop', 'land'):
                return self.interrupt(run['id'], parts[2])
            if method == 'GET' and parts[2:] == ['events']:
                after = int(parse_qs(query).get('after', ['0'])[0])
                if not 0 <= after <= (1 << 63) - 1:
                    raise ValueError('无效的事件序号')
                return {'events': self.history.events(run['id'], after), 'run': run}
            if method == 'GET' and len(parts) == 4 and parts[2] == 'images':
                return self.history.image(run['id'], parts[3])
        raise ValueError('找不到 Agent 接口')

    def close(self):
        # Persist every unresolved owner before shutting down its transport.
        with self.lock:
            runs = self.history.actives()
            for run in runs:
                if not run['intent'] and not run.get('native_task'):
                    self.interrupt(run['id'], 'stop')
            runs = self.history.actives()
        for run in runs:
            if run.get('native_task'):
                continue
            if run['acquired'] and run['intent']:
                with suppress(FleetError, RobotClientError, OSError, ValueError, KeyError):
                    self._client(run).operator(run['intent'])
        self.closing.set()
        self.wake.set()
        self.monitor.join(timeout=4)
        workers = [
            thread
            for control in self.controls.values()
            for thread in (control.worker, control.recovery)
            if thread
        ]
        for worker in workers:
            worker.join(timeout=4)
        if not self.monitor.is_alive() and not any(worker.is_alive() for worker in workers):
            self.history.close()
        if self.vision_tunnel is not None:
            self.vision_tunnel.close()
