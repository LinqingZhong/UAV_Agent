"""Go2 turn frames are bearing hints only. Confirm on fresh stationary images."""

import asyncio
import math

from ..robot import RobotUnavailable, SkillError


def separation(left, right):
    return abs(math.remainder(left - right, math.tau))


class TurnScan:
    def __init__(self, agent, plan, view_id, target, detector, start, end):
        self.agent, self.plan, self.view_id = agent, plan, view_id
        self.target, self.detector = target, detector
        self.last, self.end = start, end
        self.interval = min(math.radians(25), max(math.radians(10), separation(start, end) / 3))
        self.worker = None
        self.latest = None
        self.best = None
        self.seen = set()

    async def progress(self, goal, state):
        # Called only by wait_waypoint on an executing, owned goal. Never replace it.
        angle = state['heading']
        if (
            len(self.seen) >= 7
            or separation(angle, self.last) < self.interval
            or separation(angle, self.end) < math.radians(7)
        ):
            return
        try:
            # Go2 RGB has no exposure-synchronized pose. observe() checks odometry
            # before and after the request. Never use this pose for metric fusion.
            obs = await self.agent.skills.observe()
        except RobotUnavailable:
            raise
        except SkillError as exc:
            self.agent.record('turn_frame_skipped', self.plan.revision, reason=str(exc))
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
            result = await self.agent._current(self.detector(self.target, obs), self.plan)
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
