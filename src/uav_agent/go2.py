"""Planar instruction skills shared by the Go2 hardware, CLI, console and RoomRobot."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
import time
import uuid
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from .instructions import Step
from .map_skills import MapSkills
from .mission import Assignment, InstructionMission, PlanInbox
from .robot import Observation, RobotProfile, RobotSkills, SdkRobot, SkillError

MOTION = {'move', 'goto', 'goto_pose', 'map_goto', 'return_home', 'search', 'explore', 'navigate'}


class _ChangedRequest(Exception):
    """The operator paused exploration or selected another mode."""


class _MotionInspectionRequired(SkillError):
    """A physical drive stall must not start an automatic return attempt."""


class _LidarGap(SkillError):
    """The onboard controller reports a lapse in cloud delivery only."""


class _RouteBlocked(SkillError):
    """The onboard planner exhausted the observed approaches to this point."""


DIST = r'(\d+(?:\.\d+)?)'
COORD = r'(-?\d+(?:\.\d+)?)'
XY = re.compile(r'(地图导航到|导航到|到达|走到|goto)[(（]' + COORD + r'[,，]' + COORD + r'[)）]')
POSE = re.compile(r'导航到[(（]' + COORD + r'[,，]' + COORD + r'[,，]朝向' + COORD + r'(?:度|°)[)）]')
SCOPE = re.compile(
    r'(全局|区域)(建图(?:并搜索)?|搜索)([^()（）]{0,100}?)(?:[(（]' + r'[,，]'.join([COORD] * 4) + r'[)）])?'
)
MAP = {'加载地图': 'load_map', '导入地图': 'load_map', '保存地图': 'save_map', '保存为': 'save_map'}
SIMPLE = {
    '查看当前状态': 'status',
    '查看当前机器狗状态': 'status',
    '查看机器狗状态': 'status',
    '查看当前位置': 'status',
    '查看避障状态': 'status',
    '查看状态': 'status',
    '状态': 'status',
    '电量': 'status',
    '查看电量': 'status',
    '电池': 'status',
    '定位': 'status',
    '位置': 'status',
    '查看定位': 'status',
    '避障状态': 'status',
    'status': 'status',
    '拍照': 'photo',
    '拍张照': 'photo',
    '拍一张照': 'photo',
    '拍一张照片': 'photo',
    'photo': 'photo',
    '雷达': 'scan',
    '查看点云': 'scan',
    '读取雷达': 'scan',
    'scan': 'scan',
    '回到起点': 'return_home',
    '返回起点': 'return_home',
    '开始建图': 'start_mapping',
    '停止': 'stop',
    '停下': 'stop',
    'stop': 'stop',
}


def compile_ground(instruction: str, device: str) -> tuple[Step, ...]:
    """Parse whole clauses before any command. No implicit distance or flight fallback."""
    raw = instruction.strip().rstrip('。.!！')
    raw = re.sub(r'^(?:请)?(?:让)?(?:' + re.escape(device) + r'|机器狗|go2)?[\s，,:：]*', '', raw, flags=re.I)
    # Keep the comma inside an XY coordinate pair.
    clauses = re.split(r'(?:[,，](?![^()（）]*[)）])|[;；。、\n]|然后|接着|再|之后)+', raw)
    steps = []
    capturing = loaded = False
    auto_save = False
    for clause in clauses:
        text = re.sub(r'\s+', '', clause).lower()
        if text in SIMPLE:
            step = Step(SIMPLE[text])
        elif m := SCOPE.fullmatch(re.sub(r'\s+', '', clause)):
            scope, operation, subject, *coords = m.groups()
            if ('搜索' in operation) != bool(subject) or (scope == '区域') != bool(coords[0]):
                raise ValueError('请写明搜索目标，区域格式为 (xmin,ymin,xmax,ymax)')
            bounds = 0
            if scope == '区域':
                x0, y0, x1, y1 = map(float, coords)
                if not (x0 <= 0 <= x1 and y0 <= 0 <= y1 and 0.1 <= x1 - x0 <= 25 and 0.1 <= y1 - y0 <= 25):
                    raise ValueError('区域应包含起点，每轴范围 0.1 至 25 米')
                bounds = dict(min_m=[x0, y0], max_m=[x1, y1])
            if '建图' in operation and not capturing:
                steps.append(Step('start_mapping'))
                capturing, loaded = True, False
            if scope == '全局' and '建图' in operation:
                auto_save = True
            step = Step(
                'search' if subject else 'explore', text=subject, bounds=bounds, transit='建图' in operation
            )
        elif m := re.fullmatch(r'(?:导航到|前往)前方' + DIST + r'(?:米|m)(?:的点)?', text):
            if not 0.1 <= float(m[1]) <= 5:
                raise ValueError('前方航点应在 0.1 至 5 米之间')
            step = Step('navigate', offset=(float(m[1]), 0, 0))
        elif m := re.fullmatch(r'相对航点[(（]' + COORD + r'[,，]' + COORD + r'[)）]', text):
            dx, dy = map(float, m.groups())
            if not 0.10 <= math.hypot(dx, dy) <= 5:
                raise ValueError('单次移动距离应在 0.1 至 5 米之间')
            step = Step('move', offset=(dx, dy, 0))
        elif m := re.fullmatch(
            r'(前进|向前走?|后退|向后走?|左移|右移|forward|backward)' + DIST + r'(米|m|厘米|cm)', text
        ):
            direction, amount, unit = m.groups()
            d = float(amount) / (100 if unit in ('厘米', 'cm') else 1)
            if not 0.10 <= d <= 5:
                raise ValueError('单次移动距离应在 0.1 至 5 米之间')
            if direction in ('后退', '向后', '向后走', '右移', 'backward'):
                d = -d
            step = Step('move', offset=(0, d, 0) if direction in ('左移', '右移') else (d, 0, 0))
        elif m := re.fullmatch(r'(?:向)?(左转|右转|left|right)' + DIST + r'(度|°|deg)', text):
            angle = float(m[2])
            if not 5 <= angle <= 180:
                raise ValueError('转向角度应在 5 至 180 度之间')
            step = Step('move', yaw_deg=angle if m[1] in ('左转', 'left') else -angle)
        elif m := POSE.fullmatch(text):
            x, y, yaw = map(float, m.groups())
            if max(abs(x), abs(y)) > 1000 or abs(yaw) > 180:
                raise ValueError('目标坐标或朝向超出范围')
            step = Step('goto_pose', offset=(x, y, 0), yaw_deg=yaw)
        elif m := XY.fullmatch(text):
            saved = m[1] == '地图导航到'
            if saved and not loaded:
                raise ValueError('请先在同一任务中加载地图')
            x, y = float(m[2]), float(m[3])
            if not max(abs(x), abs(y)) <= 1000:
                raise ValueError('目标坐标超出范围')
            step = Step('map_goto' if saved else 'goto', offset=(x, y, 0))
        elif m := re.fullmatch(r'等待' + DIST + r'秒', text):
            step = Step.parse({'skill': 'wait', 'seconds': float(m[1])})
        elif m := re.fullmatch(r'(?:搜索|寻找|搜寻)(.{1,100})', clause.strip()):
            step = Step('search', text=m[1].strip())
        elif m := re.fullmatch(r'(保存地图|保存为|加载地图|导入地图)\s*([\w.-]{1,60})', clause.strip()):
            step = Step(MAP[m[1]], map_name=MapSkills.name(m[2]))
        else:
            raise ValueError(f'无法确认 Go2 指令「{clause}」，请写明动作、距离和角度')
        if step.skill == 'start_mapping':
            if capturing:
                raise ValueError('已经开始建图')
            capturing, loaded = True, False
        elif step.skill == 'load_map':
            if capturing:
                raise ValueError('请先保存当前地图')
            loaded = True
        elif step.skill == 'save_map':
            if not capturing:
                raise ValueError('请在同一任务内先开始建图')
            capturing = False
            auto_save = False
        steps.append(step)
    if capturing and auto_save:
        steps.append(Step('save_map', map_name=MapSkills.name('')))
        capturing = False
    if capturing:
        raise ValueError('请在建图任务末尾指定“保存地图 名称”')
    if not 1 <= len(steps) <= 16 or any(s.skill == 'stop' for s in steps[:-1]):
        raise ValueError('任务最多 16 步，停止只能放在末尾')
    return tuple(steps)


def ground_profile(device, backend='go2'):
    return RobotProfile(
        device,
        frozenset({'waypoint', 'camera', 'map3d', 'velocity'}),
        frozenset({backend}),
        require_planner=False,
        min_battery=0.25,
        timeout_s=45,
    )


class Go2Profile:
    ground = True
    cloud_config = {}

    def __init__(self, path: Path, config):
        raw = config['robots'][0]
        self.device = raw['id']
        self.profile = ground_profile(self.device)
        timeout = config.get('waypoint_timeout_s', self.profile.timeout_s)
        if type(timeout) not in (int, float) or not 0 < timeout <= 300:
            raise ValueError('invalid Go2 waypoint timeout')
        self.profile = replace(self.profile, timeout_s=timeout)
        self.cloud_config = config.get('cloud_vision', {})
        self.mission = config['mission']
        self.directory = (path.parent / config['saved_maps']['directory']).resolve()

    def agent(self, endpoint, run_id, instruction, memory):
        mission = InstructionMission.parse({**self.mission, 'instruction': instruction})
        robot = SdkRobot(*endpoint)
        robot.client.agent_run = run_id
        detector = None
        if self.cloud_config:
            from .cloud_vision import CloudVision, CloudVisionDetector
            from .connections import require_env

            cloud = self.cloud_config
            token = require_env(cloud['token_env']) if cloud.get('token_env') else ''
            detector = CloudVisionDetector(CloudVision(cloud['base_url'], cloud['model'], token))
        return Go2Agent(
            robot,
            self.profile,
            mission,
            memory,
            self.directory,
            detector=detector,
            distance_budget_m=self.mission.get('max_distance_m', math.inf),
        )


class Go2Agent:
    def __init__(
        self, robot, profile, mission, memory, directory, *, detector=None, distance_budget_m=math.inf
    ):
        self.device, self.mission, self.memory = profile.id, mission, memory
        self.skills = RobotSkills(
            robot, profile, mission, maps=MapSkills(robot, self.device, directory, ground=True)
        )
        self.inbox = PlanInbox(Assignment(1, 'execute'))
        self.steps = ()
        self.status = 'pending'
        self.active = False
        self.operator_interrupted = False
        self.actions = 0
        self.view_traces = []
        self.covered = set()
        self.evidence = []
        self.context = None
        self.detector = detector
        self.region = None
        self.trail = []
        self.exploration = None
        self.lidar_pauses = 0
        self.survey = self.control = None
        self.home_cloud = None
        if (
            type(distance_budget_m) not in (int, float)
            or math.isnan(distance_budget_m)
            or distance_budget_m <= 0
        ):
            raise ValueError('invalid Go2 mission distance budget')
        self.distance_budget_m = distance_budget_m
        self.distance_travelled_m = 0.0
        self.distance_position = None

    def record(self, event, **data):
        self.memory.record(self.device, 1, event, **data)

    def _operator_stopping(self) -> bool:
        # The console can close the SDK command gate before it cancels the task.
        robot = self.skills.robot
        interrupted = robot.client.agent_interrupted if isinstance(robot, SdkRobot) else None
        return self.operator_interrupted or (interrupted is not None and interrupted())

    def check(self, s):
        from robot_sdk.survey_map import state_context

        if s.get('kind') != 'dog' or s.get('backend') not in self.skills.profile.allowed_backends:
            raise SkillError('expected a Go2 ground SDK')
        if any(step.skill in MOTION for step in self.steps):
            if (
                not s.get('motion_ready')
                or not s.get('localisation_ok')
                or not s.get('avoidance_enabled')
                or not s.get('lidar_ok')
                or (
                    not self.skills.profile.min_battery <= (s.get('battery_fraction') or 0) <= 1
                    and not (
                        s.get('battery_telemetry_override_active') is True
                        and s.get('bms_status') == 'no_cell_voltage'
                    )
                )
            ):
                if s.get('lidar_gap_only') is True and self.context and state_context(s) == self.context:
                    raise _LidarGap(s['motion_blocked'])
                raise SkillError(s.get('motion_blocked') or 'Go2 motion unavailable')
            if state_context(s) is None or (self.context and state_context(s) != self.context):
                raise SkillError('Go2 localization changed')
            self.context = state_context(s)
        self.skills.maps.check_context(s)
        if s.get('position') and any(step.skill in MOTION for step in self.steps):
            xy = tuple(s['position'][:2])
            if self.distance_position is not None:
                self.distance_travelled_m += math.dist(xy, self.distance_position)
            self.distance_position = xy
            if self.distance_travelled_m > self.distance_budget_m:
                raise SkillError('Go2 total mission distance budget reached')

    async def prepare(self):
        self.steps = compile_ground(self.mission.instruction, self.device)
        if len(self.steps) > self.mission.max_actions:
            raise SkillError('Go2 action budget exceeded')
        saves = set()
        for step in self.steps:
            if step.skill == 'save_map':
                saves.add(step.map_name)
            if step.skill == 'load_map' and step.map_name not in saves:
                self.skills.maps.validate_name(step.map_name, exists=True)
        state = await self.skills.robot.state()
        self.check(state)
        self.home = state.get('position'), state.get('heading')
        for step in self.steps:
            if step.skill == 'search':
                if self.detector is None:
                    raise SkillError('Go2 搜索需要配置 cloud_vision 并连接视觉模型')
                await self.detector.spec(step.text)
        self.record('mission_origin', position=self.home[0], heading=self.home[1], context=self.context)
        self.record('instruction_planned', steps=[s.as_record() for s in self.steps])
        return state

    async def _move(
        self, step, s, *, rolling=False, returning=False, request=None, observation=False, entry_arc_deg=None
    ):
        from robot_sdk.go2.motion import context, stationary, target
        from robot_sdk.go2.terminal import ObservationPose, TerminalPose

        robot = self.skills.robot
        if request is not None and self.control.request is not request:
            raise _ChangedRequest
        if step.skill == 'move':
            if step.yaw_deg:
                op, p = 'rotate', dict(dyaw=math.radians(step.yaw_deg))
            else:
                op, p = 'move_by', dict(dx=step.offset[0], dy=step.offset[1])
        else:
            x, y = step.offset[:2]
            yaw = math.radians(step.yaw_deg) if step.skill == 'goto_pose' else None
            if step.skill == 'return_home':
                pos, yaw = self.home
                x, y = pos[:2]
            elif step.skill == 'map_goto':
                from robot_sdk.survey_registration import apply, inverse

                maps = self.skills.maps
                if not maps.ready:
                    raise SkillError('地图定位未就绪')
                point = [x, y, float(apply(maps.transform, s['position'])[2])]
                maps.reference.check_ground_target(point)
                x, y, _ = inverse(maps.transform, point).tolist()
            op, p = 'goto', dict(x=x, y=y, yaw=yaw)
            if rolling:
                p['rolling'] = True
        if observation:
            if not rolling or returning or step.skill != 'goto_pose':
                raise SkillError('invalid Go2 observation leg')
            p['observation'] = True
        if entry_arc_deg is not None:
            p['entry_arc_deg'] = entry_arc_deg
        # RobotClient.command(timeout_s=...) sets the HTTP timeout and consumes
        # that keyword. Use a Go2 job field so the motion deadline reaches DDS.
        p.update(map_context=context(s), motion_timeout_s=self.skills.profile.timeout_s)
        if self.region is not None:
            p['region'] = self.region
        x, y, yaw = target(s, op, p)
        save_trail = rolling and not returning and any(st.skill == 'return_home' for st in self.steps)
        if save_trail:
            self.trail.append(tuple(s['position'][:2]))
        self.record('waypoint_submitted', waypoint=step.skill, position=[x, y, s['position'][2]], yaw=yaw)
        self.active = True
        try:
            job = await robot.command(op, **p)
            deadline = time.monotonic() + self.skills.profile.timeout_s
            while job['status'] == 'running':
                if request is not None and self.control.request is not request:
                    raise _ChangedRequest
                if time.monotonic() >= deadline:
                    raise SkillError('Go2 waypoint timeout')
                await asyncio.sleep(0.13)
                current = await robot.state()
                self.check(current)
                if save_trail and math.dist(current['position'][:2], self.trail[-1]) >= 0.50:
                    self.trail.append(tuple(current['position'][:2]))
                job = await robot.job(job['id'])
            if job['status'] != 'done':
                error = job.get('error')
                if isinstance(error, dict) and error.get('inspection_required') is True:
                    raise _MotionInspectionRequired(error['message'])
                if isinstance(error, dict) and error.get('route_blocked') is True:
                    raise _RouteBlocked(error['message'])
                if observation and isinstance(error, dict) and error.get('view_shifted') is True:
                    raise _RouteBlocked(error['message'])
                guard = (error.get('guard_sample') or {}) if isinstance(error, dict) else {}
                if guard and error.get('message') == guard['motion_blocked']:
                    if guard.get('lidar_gap_only'):
                        raise _LidarGap(error['message'])
                raise SkillError(str(job.get('error') or 'motion cancelled'))
            self.active = False
            arrived = await robot.state()
            self.check(arrived)
            if observation and (arrived.get('motion_active') is not False or not stationary(arrived)):
                arrived = await self._wait_for_scans(self.skills.maps.capture, lidar_gap=False)
            result = dict(
                position=arrived['position'],
                heading=arrived['heading'],
                position_error_m=math.dist(arrived['position'][:2], (x, y)),
                heading_error_deg=math.degrees(math.remainder(arrived['heading'] - yaw, math.tau)),
                heading_required=not (op == 'goto' and p.get('yaw') is None),
            )
            limits = ObservationPose if observation else TerminalPose
            yaw_tolerance = limits.RELEASE_YAW_TOLERANCE_RAD
            if (
                not (step.skill == 'move' and step.yaw_deg)
                and result['position_error_m'] > limits.POSITION_TOLERANCE_M
            ) or (
                result['heading_required'] and abs(math.radians(result['heading_error_deg'])) > yaw_tolerance
            ):
                self.record('waypoint_outside_tolerance', waypoint=step.skill, **result)
                if (
                    observation
                    and result['position_error_m'] <= ObservationPose.MAX_SETTLED_OFFSET_M
                    and abs(result['heading_error_deg']) <= 15
                ):
                    raise _RouteBlocked('Go2 observation shifted after release')
                raise SkillError('Go2 停车复核超过航点容差')
            self.record(
                'ground_observation' if observation else 'waypoint_arrived', waypoint=step.skill, **result
            )
            return result
        finally:
            # On a web interrupt the console owns stopping and verifying the robot.
            if self.active and not self._operator_stopping():
                await robot.hold()
                self.active = False

    async def _search(self, step, index, *, single_view=False):
        from robot_sdk.go2.navigation import GroundGrid

        from .open_vocabulary import ObjectCandidate

        robot, grid = self.skills.robot, GroundGrid()
        visited = []
        views = 0
        while True:
            state = await robot.state()
            self.check(state)
            visited.append(tuple(state['position']))
            previous = None
            seen = False
            for attempt in range(4):
                # One intermittent rejection should not immediately send the
                # robot to a new viewpoint. Still require consecutive matches.
                if attempt >= 2 and not seen:
                    break
                captured_at = time.monotonic()
                scan = await robot.survey_scan()
                grid.update(scan)
                jpeg, meta = await robot.camera()
                pose = await robot.state()
                self.check(pose)
                if (
                    math.dist(pose['position'][:2], state['position'][:2]) > 0.08
                    or abs(math.remainder(pose['heading'] - state['heading'], math.tau)) > 0.05
                ):
                    raise SkillError('Go2 搜索画面采集期间位姿不稳定')
                obs = Observation(
                    jpeg, meta, tuple(pose['position']), pose['heading'], pose['odom_epoch'], time.time()
                )
                image = self.memory.store_image(obs)
                matches = [
                    item for item in await self.detector.survey(step.text, jpeg) if item['match'] is True
                ]
                verified = []
                for item in matches:
                    check = await self.detector.verify_closeup(step.text, jpeg, item['box_1000'])
                    if check['match'] is True:
                        verified.append(ObjectCandidate(step.text, 0.9, tuple(item['box_1000'])))
                latest = await robot.state()
                self.check(latest)
                if (
                    time.monotonic() - captured_at > 20
                    or math.dist(latest['position'][:2], pose['position'][:2]) > 0.08
                    or abs(math.remainder(latest['heading'] - pose['heading'], math.tau)) > 0.05
                ):
                    raise SkillError('Go2 搜索证据已过期或采集位姿发生变化')
                self.record(
                    'ground_search_view',
                    target=step.text,
                    image=image,
                    boxes=[v.box for v in verified],
                    position=pose['position'],
                    heading=pose['heading'],
                )
                digest = hashlib.sha256(jpeg).hexdigest()
                seen |= bool(verified)
                if (
                    previous
                    and digest != previous[0]
                    and any(current.overlaps(old) for current in verified for old in previous[2])
                ):
                    photo = self.memory.save_photo(index, 'search_' + step.text, image)
                    result = dict(
                        found=True,
                        target=step.text,
                        images=[previous[1], image],
                        path=photo,
                        observation_position=pose['position'],
                        observation_heading=pose['heading'],
                    )
                    self.record('ground_target_confirmed', **result)
                    return result
                previous = (digest, image, verified) if verified else None
                if attempt < 3:
                    await asyncio.sleep(0.3)
            if single_view:
                return None
            remaining_steps = len(self.steps) - index - 1
            if self.actions + remaining_steps >= self.mission.max_actions:
                raise SkillError('Go2 搜索预算已用完，目标尚未确认')
            self.actions += 1
            if views < 8:
                await self._move(Step('move', yaw_deg=45), await robot.state())
            else:
                candidate = next(grid.viewpoints(state['position'], visited), None)
                if candidate is None:
                    raise SkillError('Go2 未确认搜索目标，已观测区域没有可安全到达的新视点')
                await self._move(Step('goto', offset=(*candidate, 0)), await robot.state())
            views += 1

    async def _interactive(self, request, state, index):
        import numpy as np
        from robot_sdk.ground_route import next_leg, plan_route

        self.control.target = None
        if request[0] == 'paused':
            await asyncio.sleep(0.15)
            return
        grid = self.skills.maps.capture.ground
        if time.monotonic() - grid.accepted_at > 7:
            raise SkillError('Go2 地图扫描已过期')
        if self.actions + len(self.steps) - index - 1 >= self.mission.max_actions:
            self.exploration.update(reason='action_budget')
            raise SkillError('Go2 探索预算已用完，尚未完成')
        try:
            position = state['position']
            route = await asyncio.to_thread(
                plan_route, grid, position[:2], request[1], heading=state['heading']
            )
            xy, final = next_leg(route, position, np.eye(4), limit=self.mission.max_leg_m)
            self.survey.agent_goal(request, state='executing', route=[position[:2], *route])
            self.trail.append(tuple(position[:2]))
            self.actions += 1
            await self._move(
                Step('goto', offset=(*xy, 0)),
                state,
                rolling=bool(state.get('rolling_navigation')),
                request=request,
            )
            if final:
                self.survey.agent_goal(request, state='arrived', route=[])
        except _ChangedRequest:
            pass
        except (ValueError, SkillError) as exc:
            self.survey.agent_goal(request, state='failed', error=str(exc), route=[])
            if self.active:
                raise

    async def _wait_for_scans(self, capture, *, lidar_gap=True):
        """Only replan after a confirmed stop and new observations."""
        from robot_sdk.go2.motion import stationary
        from robot_sdk.survey_map import state_context

        if self.active or not capture or capture.ground is None:
            raise SkillError('Go2 无法确认停车或建图状态')
        if lidar_gap:
            if self.lidar_pauses >= 3:
                raise SkillError('Go2 雷达反复中断，已结束探索')
            self.lidar_pauses += 1
            self.record('ground_lidar_pause', count=self.lidar_pauses)
        deadline = time.monotonic() + 5
        first = None
        while time.monotonic() < deadline:
            if self._operator_stopping() or self.inbox.current.mode != 'execute':
                raise SkillError('Go2 assignment cancelled')
            s = await self.skills.robot.state()
            if state_context(s) != self.context or capture.stop_reason or capture.context != self.context:
                raise SkillError('Go2 localization changed during sensor stop')
            try:
                self.check(s)
            except _LidarGap:
                if not lidar_gap:
                    raise
                first = None
            else:
                grid = capture.ground
                if s.get('motion_active') is not False or not stationary(s) or grid.warning:
                    first = None
                elif first is None:
                    first = grid.generation, time.monotonic()
                elif grid.generation >= first[0] + 3 and time.monotonic() - first[1] >= 0.6:
                    if lidar_gap:
                        self.record('ground_lidar_recovered', scans=grid.generation)
                    return s
            await asyncio.sleep(0.15)
        raise SkillError('Go2 停车后雷达或站姿未稳定，已结束探索')

    async def _exploration_state(self, mapping, capture):
        state = await self.skills.robot.state()
        try:
            self.check(state)
        except _LidarGap:
            if not mapping or (self.control and self.control.request[0] != 'explore'):
                raise
            await self._wait_for_scans(capture)
            state = await self.skills.robot.state()
            self.check(state)
        return state

    @staticmethod
    def _recent_view(capture, state, generation):
        """Reuse an asynchronous scan only if it covers the current pose."""
        from robot_sdk.go2.navigation import LIDAR_FRESH_S

        grid = capture.ground
        if (
            not generation
            or grid.generation <= generation
            or not capture.last_scan_pose
            or grid.warning
            or capture.stop_reason
            or time.monotonic() - grid.accepted_at > LIDAR_FRESH_S
        ):
            return False
        stamp = state.get('odom_stamp_s')
        if stamp is None or abs(stamp - grid.stamp) > LIDAR_FRESH_S:
            return False
        pos, yaw = capture.last_scan_pose
        return (
            math.dist(pos[:2], state['position'][:2]) <= 0.1
            and abs(math.remainder(yaw - state['heading'], math.tau)) <= 0.15
        )

    async def _explore(self, step, index, *, goal=None):
        from robot_sdk.go2.terminal import TerminalPose
        from robot_sdk.survey_map import context_key

        from .go2_exploration import GroundExplorer

        robot = self.skills.robot
        capture = self.skills.maps.capture
        mapping = step.skill == 'explore' and goal is None and capture is not None
        start_state = await self._exploration_state(mapping, capture)
        planner = GroundExplorer(
            self.home,
            step.bounds,
            self.mission.max_leg_m,
            visual=step.skill == 'search',
            goal=goal,
            side_clearance_m=(start_state.get('ground_grid') or {}).get('side_clearance_m'),
            rolling=mapping and bool(start_state.get('rolling_navigation')),
            spacing_m=self.mission.spacing_m if mapping and start_state.get('backend') == 'go2' else 0.4,
        )
        self.region = planner.region
        views = 0
        found = None
        observe = True
        self.exploration = dict(
            bounds=step.bounds,
            complete=False,
            waypoints=0,
            max_leg_m=planner.leg,
            spacing_m=planner.spacing_m,
        )
        if self.survey and capture and step.skill == 'explore' and not step.bounds:
            self.control = self.survey.bind(capture)
        while True:
            if self.inbox.current.mode != 'execute':
                raise SkillError('Go2 assignment cancelled')
            pauses = self.lidar_pauses
            state = await self._exploration_state(mapping, capture)
            if pauses != self.lidar_pauses:
                planner.stable = 0
            if state.get('backend') == 'go2' and not state.get('path_planning'):
                raise SkillError('Go2 exploration requires onboard path planning')
            if self.skills.maps.capture and self.skills.maps.capture.stop_reason:
                raise SkillError(self.skills.maps.capture.stop_reason)
            request = self.control.request if self.control else None
            if request is not None and state.get('motion_active'):
                # A cancelled job can take a few control cycles to release the chassis.
                await asyncio.sleep(0.1)
                continue
            if request is not None and request[0] != 'explore':
                planner.stable = 0
                await self._interactive(request, state, index)
                continue
            if observe and step.skill == 'search' and found is None:
                found = await self._search(step, index, single_view=True)
                if found:
                    self.exploration['target_evidence'] = found
                    planner.visual = False
                    if not step.transit:
                        self.exploration.update(complete=True, reason='target_confirmed')
                        return found
            observe = False
            initial = planner.grid.generation
            if initial and capture and capture.ground is not None:
                if not (planner.rolling and self._recent_view(capture, state, initial)):
                    initial = capture.ground.generation
            required = 1 if initial else (8 if state.get('backend') == 'go2' else 3)
            for _ in range(required * 3 + 12):
                if capture and capture.ground is not None:
                    # Include observations taken while walking and while paused.
                    if capture.stop_reason:
                        raise SkillError(capture.stop_reason)
                    if capture.ground.generation - initial >= required:
                        planner.grid = capture.ground
                        break
                else:
                    scan = await robot.survey_scan()
                    if context_key(scan.get('context')) != self.context:
                        raise SkillError('Go2 exploration localization changed')
                    await asyncio.to_thread(planner.grid.update, scan)
                if planner.grid.generation - initial >= required:
                    break
                await asyncio.sleep(0.15)
            if planner.grid.generation - initial < required:
                raise SkillError('Go2 未获得足够的新雷达帧')
            state = await self._exploration_state(mapping, capture)
            if self.lidar_pauses != pauses:
                planner.stable = 0
                continue
            view = await asyncio.to_thread(planner.next_view, state['position'], state['heading'])
            self.exploration.pop('entry_distance_m', None)
            self.exploration.pop('entry_arc_deg', None)
            self.exploration.update(planner.stats)
            self.record('ground_exploration', **self.exploration)
            if self.control:
                self.control.progress = dict(self.exploration)
                if self.control.request is not request:
                    continue
            if view is None:
                if planner.stable < 3:
                    await asyncio.sleep(0.2)
                    continue
                if goal:
                    raise SkillError('Go2 未找到到达终点的已观测通道')
                self.exploration.update(complete=True, reason='reachable_views_exhausted')
                result = dict(self.exploration)
                if step.skill == 'search':
                    result.update(found or dict(found=False, target=step.text))
                return result
            remaining = len(self.steps) - index - 1
            if self.actions + remaining >= self.mission.max_actions:
                self.exploration.update(reason='action_budget')
                raise SkillError('Go2 探索预算已用完，尚未完成')
            if any(
                s.skill == 'return_home' for s in self.steps[index + 1 :]
            ) and self.end - time.monotonic() < max(45, self.mission.return_time_reserve_s):
                self.exploration.update(reason='return_reserve')
                raise SkillError('Go2 探索未完成，预留返程时间')
            self.actions += 1
            xy, yaw = view
            delta = math.remainder(yaw - state['heading'], math.tau)
            final = goal is not None and math.dist(xy, goal[:2]) < 1e-6
            command = Step('goto_pose', offset=(*xy, 0), yaw_deg=math.degrees(yaw))
            if not final and math.dist(xy, state['position'][:2]) < 0.01:
                command = Step('move', yaw_deg=math.degrees(delta))
            on_board = mapping and bool(state.get('rolling_navigation'))
            if planner.entry_distance is not None:
                self.record('ground_turn_approach', distance_m=planner.entry_distance)
                command = Step('move', offset=(planner.entry_distance, 0, 0))
            elif (
                not (on_board and command.skill == 'goto_pose')
                and planner.grid.side_clearance_m is not None
                and not planner.grid.turn_clear(state['position'])
            ):
                dx, dy = xy[0] - state['position'][0], xy[1] - state['position'][1]
                # Never overshoot a nearby goal just to make space for a turn.
                if (
                    final
                    and abs(delta) < 0.045
                    and planner.grid.swept_clear(state['position'], xy, state['heading'])
                ):
                    c, s = math.cos(state['heading']), math.sin(state['heading'])
                    command = Step('move', offset=(dx * c + dy * s, dy * c - dx * s, 0))
                else:
                    d = planner.turn_position(state['position'], state['heading'])
                    if final and d >= math.hypot(dx, dy):
                        raise SkillError('Go2 终点附近缺少转身空间')
                    self.record('ground_turn_approach', distance_m=d)
                    command = Step('move', offset=(d, 0, 0))
                    xy = (
                        state['position'][0] + d * math.cos(state['heading']),
                        state['position'][1] + d * math.sin(state['heading']),
                    )
                    final = False
            self.trail.append(tuple(state['position'][:2]))
            if self.control:
                self.control.target = xy
            rolling = on_board and command.skill == 'goto_pose'
            if planner.entry_arc_deg is not None:
                self.record('ground_arc_approach', degrees=planner.entry_arc_deg, target=xy)
            try:
                result = await self._move(
                    command,
                    state,
                    rolling=rolling,
                    request=request,
                    observation=rolling and math.dist(xy, state['position'][:2]) >= 0.35,
                    entry_arc_deg=planner.entry_arc_deg,
                )
            except _ChangedRequest:
                continue
            except _RouteBlocked as exc:
                # Only an autonomous observation point may be replaced. Never
                # replace a clicked destination or continue a failed stop.
                if (
                    not on_board
                    or planner.entry_distance is not None
                    or self.active
                    or self._operator_stopping()
                ):
                    raise
                stopped = await self._wait_for_scans(capture, lidar_gap=False)
                footprint = stopped.get('ground_grid') or {}
                if (
                    footprint.get('body_clear') is False
                    and (footprint.get('support') or {}).get('occupied_cells', 0) > 0
                ):
                    # A different destination cannot resolve a blocked origin.
                    self.record('ground_start_blocked', position=stopped['position'], reason=str(exc))
                    raise SkillError('Go2 停车复测后机身范围内仍有占用，已停止换点') from exc
                planner.grid = capture.ground
                planner.defer(xy, stopped['position'], yaw)
                self.record('ground_view_deferred', point=xy, reason=str(exc))
                continue
            except _LidarGap:
                if not mapping:
                    raise
                await self._wait_for_scans(capture)
                planner.stable = 0
                continue
            views += 1
            self.exploration.update(waypoints=views)
            if final:
                if (
                    math.dist(result['position'][:2], goal[:2]) > 0.065
                    or abs(math.remainder(result['heading'] - goal[2], math.tau))
                    > TerminalPose.RELEASE_YAW_TOLERANCE_RAD
                ):
                    raise SkillError('Go2 最终航点误差超限')
                self.exploration.update(complete=True, reason='goal_reached')
                return dict(result, waypoints=views)
            observe = True
            if not rolling:
                await asyncio.sleep(0.35)

    async def _home_cloud(self):
        import numpy as np
        from robot_sdk.survey_map import context_key

        from .go2_home import local_points

        points = []
        stamp = 0
        for _ in range(5):
            scan = await self.skills.robot.survey_scan()
            if scan.get('status') != 'ready' or context_key(scan.get('context')) != self.context:
                raise SkillError('Go2 home scan unavailable')
            if scan['stamp_s'] > stamp:
                stamp = scan['stamp_s']
                points.append(local_points(scan['points'], scan['position'], scan['heading']))
            if len(points) == 3:
                return np.concatenate(points)
            await asyncio.sleep(0.15)
        raise SkillError('Go2 home scan stale')

    async def _return(self, state):
        rolling = bool(state.get('rolling_navigation'))
        # Stay within the live observation radius when stepping along the
        # return trail. Older trail segments may be absent from a new SDK map.
        limit = 3.0 if rolling else 5.000001
        while math.dist(state['position'][:2], self.home[0][:2]) > limit:
            # Use an observed point from the outbound leg for longer returns.
            skip = 0.75 if rolling else 0.20
            while len(self.trail) > 1 and math.dist(self.trail[-1], state['position'][:2]) < skip:
                self.trail.pop()
            if not self.trail:
                raise SkillError('Go2 缺少已走过的返程路径')
            xy = self.trail.pop()
            # A return trail point is a position on the observed route. The
            # final home command alone restores the starting heading.
            await self._move(Step('goto', offset=(*xy, 0)), state, rolling=rolling, returning=True)
            state = await self.skills.robot.state()
            self.check(state)
        result = await self._move(
            Step('return_home'), state, rolling=bool(state.get('rolling_navigation')), returning=True
        )
        if self.home_cloud is not None:
            from .go2_home import compare_home

            try:
                await asyncio.sleep(0.65)
                current = await self._home_cloud()
                check = await asyncio.to_thread(compare_home, self.home_cloud, current)
            except Exception as exc:
                check = dict(status='unavailable', detail=str(exc))
            result['lidar_home_check'] = check
            self.record('ground_home_check', **check)
        return result

    async def _step(self, step, index):
        robot = self.skills.robot
        if step.skill == 'explore' or (step.skill == 'search' and step.bounds is not None):
            try:
                return await self._explore(step, index)
            finally:
                if self.control:
                    self.control.change('finishing')
                    self.control.target = None
        s = await robot.state()
        self.check(s)
        if step.skill == 'return_home':
            return await self._return(s)
        if step.skill == 'navigate' or (step.skill == 'move' and step.offset[0] > 3 and not step.offset[1]):
            a = s['heading']
            goal = (
                s['position'][0] + math.cos(a) * step.offset[0],
                s['position'][1] + math.sin(a) * step.offset[0],
                a,
            )
            if s.get('rolling_navigation') and step.offset[0] <= 5:
                return await self._move(
                    Step('goto_pose', offset=(*goal[:2], 0), yaw_deg=math.degrees(a)), s, rolling=True
                )
            return await self._explore(step, index, goal=goal)
        if (
            step.skill in ('goto', 'goto_pose')
            and s.get('rolling_navigation')
            and math.dist(step.offset[:2], s['position'][:2]) <= 8.0
        ):
            return await self._move(step, s, rolling=True)
        if step.skill in ('goto', 'goto_pose') and math.dist(step.offset[:2], s['position'][:2]) > 3:
            yaw = math.radians(step.yaw_deg) if step.skill == 'goto_pose' else s['heading']
            return await self._explore(step, index, goal=(*step.offset[:2], yaw))
        if step.skill == 'search':
            return await self._search(step, index)
        if step.skill in MOTION:
            return await self._move(step, s)
        if step.skill == 'status':
            result = {'state': s}
            if self.skills.maps.ready:
                from robot_sdk.survey_registration import apply, heading

                transform = self.skills.maps.transform
                result.update(
                    map_position=apply(transform, s['position']).tolist(),
                    map_heading=math.remainder(s['heading'] + heading(transform), math.tau),
                )
            return result
        if step.skill == 'scan':
            scan = await self.skills.maps.read_scan()
            return {'points': len(scan.points), 'frame': scan.context[1], 'stamp_s': scan.stamp}
        if step.skill == 'photo':
            jpeg, meta = await robot.camera()
            obs = Observation(
                jpeg, meta, tuple(s.get('position') or ()), s.get('heading'), s.get('odom_epoch'), time.time()
            )
            image = self.memory.store_image(obs)
            path = self.memory.save_photo(index, 'go2', image)
            self.record('photo_saved', image=image, path=path)
            return dict(image=image, path=path)
        if step.skill == 'wait':
            await asyncio.sleep(step.seconds)
            return {}
        if step.skill == 'stop':
            await robot.hold()
            return {}
        result = await self.skills.map_skill(step.skill, step.map_name)
        if step.skill == 'save_map':
            self._release_survey()
        return result

    def _release_survey(self, error=None):
        if self.control:
            maps = self.skills.maps
            self.survey.unbind(
                self.control, maps.saved_ground, maps.path, dict(self.exploration, error=error)
            )
            self.control = None

    async def _finish_capture(self):
        try:
            if self.skills.maps.capture is not None:
                names = [step.map_name for step in self.steps if step.skill == 'save_map']
                if names:
                    try:
                        result = await self.skills.maps.save_map(names[-1])
                        self.record('partial_map_saved', **result)
                    except Exception as exc:
                        self.record('partial_map_save_failed', error=str(exc))
        finally:
            await self.skills.close_maps()

    async def run(self, *, initialized=False, coordinated=False):
        results = []
        error = None
        return_attempted = False
        self.status = 'running'
        try:
            if coordinated:
                raise SkillError('Go2 accepts one ground plan per run')
            if not initialized:
                await self.prepare()
            self.end = end = time.monotonic() + self.mission.timeout_s
            if (
                any(s.skill == 'return_home' for s in self.steps)
                and 'go2' in self.skills.profile.allowed_backends
            ):
                try:
                    self.home_cloud = await asyncio.wait_for(self._home_cloud(), timeout=4)
                except Exception as exc:
                    self.record('ground_home_reference_unavailable', detail=str(exc))
            for index, step in enumerate(self.steps):
                if self.inbox.current.mode != 'execute':
                    raise SkillError('Go2 assignment cancelled')
                self.actions += 1
                return_attempted |= step.skill == 'return_home'
                result = await asyncio.wait_for(
                    self._step(step, index), timeout=max(0, end - time.monotonic())
                )
                entry = {**result, 'skill': step.skill, 'status': 'completed'}
                results.append(entry)
                self.record('instruction_step', **entry)
            self.status = 'completed'
        except Exception as exc:
            self.status = 'blocked'
            error = str(exc) or type(exc).__name__
            self.record('mission_blocked', error=error)
            if (
                not return_attempted
                and not isinstance(exc, _MotionInspectionRequired)
                and not self._operator_stopping()
                and self.inbox.current.mode == 'execute'
                and hasattr(self, 'home')
                and any(step.skill == 'return_home' for step in self.steps)
            ):
                try:
                    state = await self.skills.robot.state()
                    self.check(state)
                    self.record('ground_return_recovery_started')
                    result = await asyncio.wait_for(
                        self._return(state), timeout=min(120, self.skills.profile.timeout_s)
                    )
                    entry = {**result, 'skill': 'return_home', 'status': 'completed', 'recovery': True}
                    results.append(entry)
                    self.record('instruction_step', **entry)
                except Exception as exc:
                    self.record('ground_return_recovery_blocked', error=str(exc))
        finally:
            # Heartbeat loss cancels the task, including during a recovery leg.
            # Finalize local evidence without issuing another motion command.
            try:
                await self._finish_capture()
            finally:
                self._release_survey(error)
        cleanup = 'unverified' if self.active else 'stopped'
        self.record('mission_finished', status=self.status, cleanup=cleanup)
        return dict(
            device=self.device,
            status=self.status,
            cleanup=cleanup,
            error=error,
            results=results,
            exploration=self.exploration,
            distance_travelled_m=self.distance_travelled_m,
            distance_budget_m=self.distance_budget_m if math.isfinite(self.distance_budget_m) else None,
        )


async def run_go2(profile, endpoint, instruction, memory, execute):
    run_id = uuid.uuid4().hex
    agent = profile.agent(endpoint, run_id, instruction, memory)
    client = agent.skills.robot.client
    health = await asyncio.to_thread(client.health)
    if health.get('autonomy_api') == 1:
        from .go2_onboard import build_onboard_settings, execute_onboard

        settings = build_onboard_settings(profile, instruction, run_id)
        if settings is not None:
            return [
                await execute_onboard(
                    profile, client, instruction, memory, run_id, execute=execute, settings=settings
                )
            ]
    if health.get('operator_api') != 1 or health.get('agent_link_api') != 1:
        raise SkillError('Go2 requires ownership and heartbeat support')
    state = await agent.prepare()
    if not execute:
        return [
            dict(
                device=profile.device, status='ready', state=state, steps=[s.as_record() for s in agent.steps]
            )
        ]

    from .go2_heartbeat import Go2Heartbeat, Go2HeartbeatClient

    beat_client = Go2HeartbeatClient(client.host, client.port, client.token, run_id)
    heartbeat = Go2Heartbeat(beat_client.send)

    tasks = []
    try:
        await asyncio.to_thread(client.operator, 'acquire')
        await asyncio.to_thread(client.operator, 'link_watch')
        await asyncio.to_thread(beat_client.send, 1)
        tasks = [asyncio.create_task(agent.run(initialized=True)), asyncio.create_task(heartbeat.run())]
        finished, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if tasks[1] in finished:
            await tasks[1]
        return [await tasks[0]]
    finally:
        heartbeat.stop.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        beat_client.close()
        agent.record('ground_heartbeat_summary', **heartbeat.summary())
        with suppress(Exception):
            await asyncio.to_thread(client.operator, 'stop')
        deadline = time.monotonic() + 3
        while (await agent.skills.robot.state()).get('motion_active') and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        await asyncio.to_thread(client.operator, 'release')
