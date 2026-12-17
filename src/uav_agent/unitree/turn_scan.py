"""Go2 turn frames are bearing hints only. Confirm on fresh stationary images."""

import asyncio
import math
import time

from ..robot import RobotUnavailable, SkillError


def separation(left, right):
    return abs(math.remainder(left - right, math.tau))


class TurnScan:
    def __init__(self, agent, plan, view_id, target, detector, start, end):
        self.agent, self.plan, self.view_id = agent, plan, view_id
        self.target, self.detector = target, detector
        self.last, self.end = start, end
        self.interval = min(math.radians(25), max(math.radians(10), separation(start, end) / 3))
        if getattr(agent, 'continuous_search', False) and separation(start, end) > math.radians(90):
            self.interval = math.radians(18)
        self.worker = None
        self.latest = None
        self.best = None
        self.negative = None
        self.ambiguous = False
        self.checkpoint_sampled = False
        self.seen = set()
        self.sweep = None
        self.braking = False

    async def progress(self, goal, state):
        # Called only by wait_waypoint on an executing, owned goal. Never replace it.
        if self.braking:
            return
        if goal and 'sweep_rate_rad_s' in goal.get('params', {}):
            self.sweep = goal['id'], goal['params']['task_id']
        angle = state['heading']
        near_checkpoint = (
            getattr(self.agent, 'continuous_search', False)
            and self.view_id.endswith('_scan')
            and not self.checkpoint_sampled
            and not self.ambiguous
            and separation(angle, self.end) <= math.radians(9)
            and (self.worker is None or self.worker.done())
        )
        if len(self.seen) >= 7 or (
            not near_checkpoint
            and (
                separation(angle, self.last) < self.interval or separation(angle, self.end) < math.radians(7)
            )
        ):
            return
        self.checkpoint_sampled |= near_checkpoint
        try:
            # Go2 RGB has no exposure-synchronized pose. observe() checks odometry
            # before and after the request. Never use this pose for metric fusion.
            obs = await self.agent.skills.observe()
        except RobotUnavailable:
            raise
        except SkillError as exc:
            self.agent.record('turn_frame_skipped', self.plan.revision, reason=str(exc))
            return
        if self.braking:
            return
        self.last = obs.heading
        image = self.agent.memory.store_image(obs)
        if image in self.seen:
            return
        self.seen.add(image)
        if self.worker is not None and self.worker.done():
            self.worker.result()
        if self.latest is not None:
            self._drop_latest()
        self.latest = obs, image
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._recognize())

    def _drop_latest(self):
        self.agent.record(
            'turn_frame_superseded',
            self.plan.revision,
            waypoint=self.view_id,
            heading_rad=self.latest[0].heading,
        )
        self.latest = None

    async def _recognize(self):
        while self.latest is not None:
            (obs, image), self.latest = self.latest, None
            started = time.monotonic()
            result = await self.agent._current(self.detector(self.target, obs), self.plan)
            if self.sweep:
                self.agent.scan_latency = time.monotonic() - started
            if result.uncertain or getattr(result, 'reframe', False) or result.box or result.confirmed:
                self.ambiguous = True
                if hasattr(self.agent, 'show_candidate'):
                    self.agent.show_candidate(obs, result, '扫视候选')
            else:
                self.negative = obs
            note = getattr(self.agent, '_note_search_frame', None)
            if note:
                note(obs)
            self.agent.record(
                'turn_observation',
                self.plan.revision,
                waypoint=self.view_id,
                heading_rad=obs.heading,
                image=image,
                box_1000=result.box,
                confirmed=result.confirmed,
                uncertain=result.uncertain,
                detail=result.detail[:120],
                target=self.target,
            )
            if result.confirmed or (result.box and (result.uncertain or result.reframe)):
                rank = (int(result.confirmed), -separation(obs.heading, self.end))
                if self.best is None or rank > self.best[0]:
                    self.best = rank, obs.heading
                if self.sweep and not self.braking:
                    # Only stop our scan. Never turn cancel or lost ownership into arrival.
                    self.braking = True
                    robot = self.agent.skills.robot
                    if self.latest is not None:
                        self._drop_latest()
                    if robot._job_id == self.sweep[0] and robot._completed is None:
                        await self.agent._current(
                            asyncio.to_thread(robot.client.finish_sweep, *self.sweep), self.plan
                        )

    def clear_at(self, state):
        obs = self.negative
        received = obs.metadata.get('received_unix_s') if obs else None
        return bool(
            obs
            and not self.ambiguous
            and obs.epoch == state.get('odom_epoch')
            and math.dist(obs.pose, state['position']) <= 0.04
            and separation(obs.heading, state['heading']) <= math.radians(8)
            and isinstance(received, (float, int))
            and 0 <= obs.time_s - received <= 0.14
            and 0 <= time.time() - received <= 1.5
        )

    async def finish(self):
        # An in-flight model call owns the GPU. Only discard unstarted hints;
        # the stationary verifier still takes fresh images after this turn.
        if self.worker is not None:
            if self.latest is not None and len(self.seen) > 1:
                self._drop_latest()
            await self.worker
        return self.best[1] if self.best else None

    async def close(self):
        self.latest = None
        if self.worker is not None:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
