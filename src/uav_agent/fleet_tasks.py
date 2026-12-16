"""Single-flight instruction runner for the fleet dashboard."""

import asyncio
import threading
import uuid
from pathlib import Path

from .instruction_agent import InstructionAgent
from .memory import MissionMemory
from .mission import Assignment, PlanInbox
from .robot import RobotSkills


class FleetTasks:
    skills_type = RobotSkills
    instruction_type = InstructionAgent

    def __init__(self, profile, model, prepare, output: Path):
        self.profile, self.model, self.prepare, self.output = profile, model, prepare, output
        self.lock = threading.RLock()
        self.current = dict(status='idle', running=False, events=[])
        self.history = []
        self.cancel_event = threading.Event()

    def snapshot(self):
        with self.lock:
            return {
                **self.current,
                'events': list(self.current['events']),
                'history': list(self.history),
                'device': self.profile.id,
                'model': Path(self.model.path).name,
            }

    def submit(self, data):
        with self.lock:
            if data.get('action') == 'cancel':
                if not self.current['running'] or self.current['id'] != data.get('id'):
                    raise ValueError('任务已结束或编号已变化')
                self.cancel_event.set()
                self.current['status'] = 'cancelling'
            elif data.get('action') == 'run':
                if self.current['running']:
                    raise ValueError('已有任务执行中')
                text = data.get('instruction')
                if not isinstance(text, str) or not 1 <= len(text.strip()) <= 400:
                    raise ValueError('请输入 1 至 400 字的任务')
                robot, mission = self.prepare(text.strip())
                self.cancel_event.clear()
                self.current = dict(
                    id=uuid.uuid4().hex[:12],
                    instruction=text.strip(),
                    events=[],
                    status='planning',
                    running=True,
                )
                threading.Thread(target=self._worker, args=(robot, mission), daemon=True).start()
            else:
                raise ValueError('未知任务操作')
            return self.snapshot()

    def _worker(self, robot, mission):
        try:
            result = asyncio.run(self._run(robot, mission))
            final = {key: result.get(key) for key in ('status', 'error', 'cleanup')}
        except Exception as exc:
            final = dict(status='failed', error=str(exc)[:300])
        with self.lock:
            self.current.update(**final, running=False)
            self.history = [
                dict(id=self.current['id'], instruction=mission.instruction, **final),
                *self.history[:19],
            ]

    async def _run(self, robot, mission):
        inbox = PlanInbox(Assignment(1, 'execute'))
        memory = MissionMemory(self.output / self.current['id'])
        try:
            skills = self.skills_type(robot, self.profile, mission)
            agent = self.instruction_type(skills, self.model, inbox, memory)
            task = asyncio.create_task(agent.run())
            while True:
                if self.cancel_event.is_set():
                    inbox.publish(Assignment(2, 'cancel'))
                await asyncio.wait([task], timeout=0.12)
                events = memory.context(agent.device, 100)['recent']
                with self.lock:
                    self.current['events'] = events
                    if agent.steps and not self.cancel_event.is_set():
                        self.current['status'] = agent.status
                if task.done():
                    return task.result()
        finally:
            memory.close()
