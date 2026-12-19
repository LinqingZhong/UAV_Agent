"""Isolated worker for one previewed Go2 task. Started by LiveTasks."""

import asyncio
import base64
import io
import json
import math
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

from PIL import Image

from uav_agent.instructions import Step
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, PlanInbox
from uav_agent.robot import RobotProfile, RobotUnavailable, SkillError
from uav_agent.unitree.communication import TimedClient, agent_channel
from uav_agent.unitree.object_vision import Go2Vision
from uav_agent.unitree.open_search import (
    TREE_STANDOFF_M,
    FlowSearchMap,
    endpoint_clearance,
    search_mission,
    track_bounds,
)
from uav_agent.unitree.return_route import TransitChanged, supported_stop
from uav_agent.unitree.robot import Go2Skills, UnitreeRobot
from uav_agent.unitree.task_map import TaskMap

from .capture_window import CaptureWindow
from .live_tasks import GREEN_TREE, MODEL_PATH
from .static_object import StaticObjectAgent
from .static_tree import TreeVerifier
from .tree_alignment import OBSERVATION_RESERVE_M

root = Path('outputs/tree-check')
MIN_BATTERY = 0.15
profile = RobotProfile(
    'go2_01',
    frozenset({'waypoint', 'camera', 'map3d'}),
    frozenset({'unitree'}),
    min_battery=MIN_BATTERY,
    timeout_s=28,
    arrival_m=0.16,
)
execute = False
begin = time.monotonic()
task_map = TaskMap()


def log(kind, **data):
    task_map.consume(kind, **data)
    with (folder / 'telemetry.jsonl').open('a', encoding='utf-8') as f:
        print(
            json.dumps(
                dict(t=round(time.monotonic() - begin, 3), ts=time.time(), kind=kind, **data),
                ensure_ascii=False,
            ),
            file=f,
        )


class Monitored(UnitreeRobot):
    origin = None
    map_epoch = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.capture_window = CaptureWindow()

    async def monitor_state(self):
        generation = self._dispatch_generation
        raw = await super().monitor_state()
        if generation == self._dispatch_generation:
            self.capture_window.observe(raw, generation)
        return raw

    def _check_dispatch(self):
        if not execute or stop.exists() or time.monotonic() - begin > mission.timeout_s + 15:
            raise RobotUnavailable('dispatch disabled, cancelled or expired')

    def _telemetry_event(self, source, attempt, status):
        log('telemetry_retry', source=source, attempt=attempt, status=status)

    def _camera_event(self, source, attempt, status):
        log('camera_retry', source=source, attempt=attempt, status=status)

    def _ready(self, raw):
        pct = super()._ready(raw)
        mo = raw['monitor']['motion']
        if (
            pct < MIN_BATTERY
            or mo['age_s'] > 0.5
            or mo['error_code'] != 0
            or mo['body_height_m'] < 0.20
            or max(map(abs, mo['rpy_deg'][:2])) > 18
        ):
            raise RobotUnavailable('unsafe power or motion state')
        return pct

    async def _snapshot(self):
        start = time.monotonic()
        raw = await super()._snapshot()
        log('state', elapsed=time.monotonic() - start, state=raw)
        return raw

    async def local_map(self):
        m = await super().local_map()
        if (
            m.get('status') != 'ready'
            or not m.get('occupied')
            or m['frame_id'] != 'odom'
            or (self.map_epoch and self.map_epoch != m['epoch'])
        ):
            raise RobotUnavailable('missing or reset lidar')
        self.map_epoch = m['epoch']
        log('map', frame=m)
        z = m['position'][2]
        # The ground plane straddles the two +/- 7.5 cm voxel centres. The
        # onboard planner still uses the original full-resolution point cloud.
        return {
            **m,
            'ground': [p for p in m['occupied'] if abs(p[2]) < 0.10],
            'occupied': [p for p in m['occupied'] if z - 0.18 <= p[2] <= z + 0.55],
        }

    async def goal(self, position, yaw, *, turn_only=False):
        if not execute or stop.exists() or not self.origin:
            raise RobotUnavailable('dispatch disabled')
        s = await self.state()
        dest = self.origin.to_local(position)
        length = math.dist(position[:2], s['position'][:2])
        pair = self.transit_pair
        if pair is None and length > mission.max_leg_m + 1e-6:
            raise SkillError('waypoint exceeds single-leg limit')
        if length < 0.10 and not turn_only:
            raise SkillError('already at requested position')
        m = await self.local_map()
        if pair and (
            turn_only
            or pair.limit != mission.max_leg_m
            or not pair.supported(self.origin, s, m)
            or not all(mission.contains(self.origin.to_local(p)) for p in (pair.via, pair.end))
        ):
            raise TransitChanged('Go2 transit corridor changed before dispatch')
        gap = endpoint_clearance(m, position)
        if self.observation_epoch is not None and (
            m['epoch'] != self.observation_epoch or not supported_stop(m, s, position, OBSERVATION_RESERVE_M)
        ):
            raise SkillError('observation turn clearance changed before dispatch')
        via = (
            self.return_via_target is not None
            and math.dist(position[:2], self.origin.position[:2]) > 0.30
            and length > 0.25
            and supported_stop(m, s, position, 0.15)
        )
        # Distance is telemetry only. FAR and localPlanner own translation.
        log(
            'preview',
            target=position,
            relative=dest,
            via=pair.via if pair else None,
            body_clearance_m=gap,
            return_via=via,
            leg_m=length,
            turn_only=turn_only,
            max_leg_m=mission.max_leg_m,
        )
        if stop.exists() or time.monotonic() - begin > mission.timeout_s + 15:
            raise RobotUnavailable('cancelled or expired')
        started = time.monotonic()
        self.return_via_checked = via
        try:
            job = await super().goal(position, yaw, turn_only=turn_only)
        finally:
            self.return_via_checked = False
        log('accepted', elapsed=time.monotonic() - started, job=job)
        return job

    async def job(self, id_):
        job = await super().job(id_)
        log('receipt', job=job)
        return job


class Skills(Go2Skills):
    async def initialize(self):
        await super().initialize()
        self.robot.origin = self.frame
        log('home', position=self.frame.position, heading=self.frame.heading)

    async def wait_waypoint(self, goal, position, *args, **kwargs):
        state = await super().wait_waypoint(goal, position, *args, **kwargs)
        error = math.dist(position[:2], state['position'][:2])
        log('arrival', id=goal['id'], error=error, state=state)
        if error > 0.25:
            raise RobotUnavailable('arrival error exceeds 25 cm')
        if goal.get('params', {}).get('return_via'):
            if error > 0.20 or not supported_stop(await self.robot.local_map(), state, state['position'], 0):
                raise SkillError('return via position or clearance not verified')
            log('return_via_verified', id=goal['id'], error=error)
        return state


class Search(StaticObjectAgent):
    continuous_search = True
    inspecting = False
    exploration_type = FlowSearchMap
    standoff_m = TREE_STANDOFF_M

    def verifier_for(self, target):
        if target == GREEN_TREE:
            return TreeVerifier(self.model)
        return super().verifier_for(target)

    async def _inspect_visual_target(self, *args, **kwargs):
        self.inspecting = True
        try:
            return await super()._inspect_visual_target(*args, **kwargs)
        finally:
            self.inspecting = False

    async def _move(self, plan, index, step):
        if step.skill == 'move':
            return await super()._move(plan, index, step)
        if step.skill != 'return_home':
            raise RobotUnavailable('unexpected step')
        state = await self.skills.get_state()
        if math.dist(self.skills.frame.position[:2], state['position'][:2]) < 0.10:
            return dict(status='completed', state=state, waypoint='home')
        return await super()._move(plan, index, step)


class SearchDisplay:
    """Keep one small, frame-aligned crop reference separate from live RGB."""

    previous = thumbnail = None

    def snapshot(self, agent, skills):
        phase = None
        if agent.inspecting:
            phase = '静止复核 · 并行评估下一视点'
        elif skills.turn_scan:
            phase = '转向扫视 · 跟踪候选'
        elif skills.arrival_scan:
            phase = '到点预检' if skills.arrival_scan.vote_anchor else '行进搜索'
        elif skills.robot.transit_pair:
            phase = '中间航点连续通过'
        candidate = agent.candidate_snapshot
        if not candidate or not 0 <= time.time() - candidate[0].time_s < 4:
            self.previous = self.thumbnail = None
        elif candidate is not self.previous:
            self.previous, self.thumbnail = candidate, None
            obs, box, label = candidate
            try:
                with Image.open(io.BytesIO(obs.jpeg)) as image:
                    image.draft('RGB', (240, 135))
                    image.thumbnail((240, 135))
                    buffer = io.BytesIO()
                    image.convert('RGB').save(buffer, 'JPEG', quality=65)
                self.thumbnail = dict(
                    jpeg=base64.b64encode(buffer.getvalue()).decode('ascii'),
                    box=box,
                    label=label,
                    captured=obs.time_s,
                )
            except (OSError, ValueError):
                pass
        return dict(phase=phase, sample=self.thumbnail)


async def main():
    with agent_channel(os.environ.get('GO2_AGENT_SSH')) as port:
        await run_task(port)


async def run_task(port, model=None, token_file=Path('.venv/unitree.token'), far_snapshot=None):
    robot = Monitored(
        '127.0.0.1',
        port,
        token_file.read_text().strip(),
        robot_id='go2_01',
        execution='live',
        min_battery=MIN_BATTERY,
    )
    robot.client = TimedClient(
        '127.0.0.1', port, token=robot.client.token, timeout_s=2.0, metrics=folder / 'requests.jsonl'
    )
    log('channel', dedicated=port != 8810)
    raw = await robot.monitor_state()
    robot._ready(raw)
    speed = raw['monitor']['motion']['velocity_mps']
    if raw.get('active_job') or raw['chassis'].get('forwarding') or not all(abs(v) < 0.06 for v in speed[:2]):
        raise RobotUnavailable('底盘未静止或已有其他任务')
    robot.validate_steps(steps)
    if stop.exists():
        raise RobotUnavailable('任务已取消')
    packet = await robot.projection_frame()
    if not packet['epoch'] or not packet['pose']['received_age_s'] < 0.25:
        raise RobotUnavailable('投影或位姿已过期')
    print('projection', packet['count'], packet['skew_ms'])
    skills = Skills(robot, profile, mission)
    await skills.initialize()
    m = await robot.local_map()
    obs = await skills.observe()
    print(uid, 'home', skills.frame, 'obstacles', len(m['occupied']), 'frame', len(obs.jpeg), flush=True)
    if not execute:
        return
    if model is None:
        model = Go2Vision(MODEL_PATH, 'cuda:0')
    memory = MissionMemory(folder)
    inbox = PlanInbox(Assignment(1, 'execute'))
    agent = Search(skills, model, inbox, memory, trace_views=True)
    agent.far_snapshot = far_snapshot
    agent.steps = steps
    path = [[0.0, 0.0, 0.0]]
    display = SearchDisplay()
    heading = 0.0

    def publish(status, done=False, error=None):
        events = memory.context(profile.id, 120)['recent']
        for e in events:
            if e['event'] == 'waypoint_submitted':
                e['data']['position'] = skills.frame.to_local(e['data']['position'])
            if e['event'] == 'waypoint_arrived':
                s = e['data']['state']
                s['position'] = skills.frame.to_local(s['position'])
        d = dict(
            live_watch=True,
            id=uid,
            model='InternVL3.5-1B',
            device=profile.id,
            running=not done,
            instruction=instruction,
            status=status,
            error=error,
            events=events,
            history=[],
            path=path,
            heading=heading,
            metrics=dict(
                distance_traveled_m=sum(math.dist(a[:2], b[:2]) for a, b in zip(path, path[1:])),
                routes_arrived=sum(
                    e['event'] == 'waypoint_arrived' and not e['data'].get('turn_only') for e in events
                ),
            ),
            bounds=track_bounds(path, events),
            obstacles=[],
            task_map=task_map.snapshot(agent.exploration),
            search=None if done else display.snapshot(agent, skills),
        )
        if done:
            (folder / 'watch.json').write_text(json.dumps(d, ensure_ascii=False), encoding='utf8')
        tmp = folder / 'view.tmp'
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
        for _ in range(5):
            try:
                os.replace(tmp, root / 'watch.json')
                break
            except PermissionError:
                time.sleep(0.02)

    publish('准备模型')
    await model.warm_up()
    if stop.exists():
        publish('cancelled', True)
        return

    async def watch_stop():
        while not stop.exists():
            await asyncio.sleep(0.1)
        inbox.publish(Assignment(2, 'cancel'))

    watcher = asyncio.create_task(watch_stop())
    task = asyncio.create_task(agent.run())
    try:
        last_map = 0
        while not task.done():
            if stop.exists():
                break
            try:
                raw = await robot.monitor_state()
                log('sample', state=raw)
                robot._ready(raw)
                od = raw['odometry']
                x, y, z, w = od['orientation_xyzw']
                heading = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) - skills.frame.heading
                p = skills.frame.to_local(od['position'])
                if od['received_age_s'] > 0.45 or abs(p[2]) > 0.18:
                    raise RobotUnavailable('pose guard')
                if math.dist(p[:2], path[-1][:2]) > 0.035:
                    path.append(p)
                if time.monotonic() - last_map > 1.0:
                    await robot.local_map()
                    last_map = time.monotonic()
            except Exception as exc:
                log('guard', error=str(exc))
                stop.touch()
                inbox.publish(Assignment(2, 'cancel'))
                break
            publish(agent.status)
            await asyncio.wait([task], timeout=0.17)
        result = await task
        (folder / 'report.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        (folder / 'traces.json').write_text(json.dumps(agent.view_traces), encoding='utf-8')
        publish(result['status'], True, result.get('error'))
        print(result['status'], result['cleanup'], result.get('error'), flush=True)
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        log('telemetry_summary', shared_reads=robot._reads.shared)
        memory.close()


def launch(args, *, onboard_model=None, token_file=None, far_snapshot=None):
    global uid, folder, stop, instruction, steps, mission, execute, begin, task_map
    if len(args) != 2 or args[0] not in ('--execute', '--check') or not re.fullmatch('[0-9a-f]{12}', args[1]):
        raise ValueError('expected operation and task id')
    execute, uid = args[0] == '--execute', args[1]
    folder, stop = root / uid, root / (uid + '.stop')
    try:
        spec = json.loads((folder / 'instruction.json').read_bytes())
        instruction = spec['instruction']
        steps = tuple(Step(**item) for item in spec['steps'])
        if not steps or (onboard_model is None and not os.environ.get('GO2_AGENT_SSH')):
            raise ValueError('Missing plan or Go2 channel')
        mission = replace(search_mission(instruction), timeout_s=240)
        begin = time.monotonic()
        task_map = TaskMap()
        if onboard_model is None:
            asyncio.run(main())
        else:
            asyncio.run(run_task(8810, onboard_model, token_file, far_snapshot))
    except Exception as exc:
        (folder / 'error.txt').write_text(str(exc)[:300], encoding='utf8')
        raise


if __name__ == '__main__':
    launch(sys.argv[1:])
