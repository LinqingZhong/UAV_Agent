"""Speculative work for Go2 search. Only the mission loop may dispatch motion."""

import asyncio
import copy
import math
import time

from ..robot import RobotUnavailable, SkillError
from .turn_scan import separation


class ClearView(Exception):
    """End only the current Go2 inspection after logging its first negative."""


def clear_negative(detection):
    return not (
        detection.confirmed or detection.uncertain or detection.reframe or detection.box
    ) and detection.detail.strip().lower() in ('no', 'no.')


def same_pose(state, anchor):
    return (
        anchor is not None
        and state.get('odom_epoch') == anchor['odom_epoch']
        and math.dist(state['position'], anchor['position']) <= 0.02
        and separation(state['heading'], anchor['heading']) <= math.radians(2)
    )


class ArrivalScan:
    """One early hint and one stationary first vote during the ROS dwell."""

    def __init__(self, agent, plan, waypoint, target, detector, *, stationary_only=False):
        self.agent, self.plan = agent, plan
        self.waypoint, self.target, self.detector = waypoint, target, detector
        self.end = agent.skills.frame.to_world(waypoint.offset)
        self.anchor = self.worker = self.vote_anchor = None
        self.hinted = stationary_only
        self.hint = None
        self.moving_box = None
        self.attempts = 0
        self.last_stamp = None

    async def progress(self, goal, state):
        # Called by the owner only for a matching executing receipt. No camera
        # or model waits on the control polling path.
        distance = math.dist(state['position'][:2], self.end[:2])
        velocity = state.get('linear_velocity')
        stamp = state.get('odom_stamp_s')
        if not velocity or not stamp or state.get('odom_epoch') != self.agent.skills.frame.epoch:
            self.anchor = None
            return
        speed = math.hypot(*velocity[:2])
        if (
            distance > 0.15
            or state.get('forwarding') is not False
            or not speed <= 0.055
            or (self.last_stamp is not None and not 0 < stamp - self.last_stamp <= 0.40)
        ):
            self.anchor = None
        elif not same_pose(state, self.anchor):
            self.anchor = dict(state, since=time.time())
        self.last_stamp = stamp
        if self.worker and not self.worker.done():
            return
        if self.worker:
            previous = self.worker.result()
            if self.vote_anchor and self.anchor is self.vote_anchor and previous:
                return
            if self.attempts >= 2:
                return
        if self.anchor and stamp - self.anchor['odom_stamp_s'] >= 0.16:
            self.vote_anchor = self.anchor
            self.attempts += 1
        elif not self.attempts and not self.hinted and 0.85 <= distance <= 1.35 and speed >= 0.09:
            self.hinted = True
        else:
            return
        self.worker = asyncio.create_task(self._sample(self.vote_anchor))

    async def _sample(self, anchor):
        agent, plan = self.agent, self.plan
        try:
            obs = await agent.skills.observe()
        except RobotUnavailable:
            raise
        except SkillError as exc:
            agent.record('search_preview_skipped', plan.revision, reason=str(exc))
            return
        if anchor and not self._valid_frame(anchor, obs):
            return
        started = time.monotonic()
        result = None
        if anchor and self.moving_box and hasattr(agent, 'track_motion'):
            result = await agent._current(
                agent.track_motion(self.target, self.hint, self.moving_box, obs), plan
            )
        tracked = result is not None
        if not tracked:
            result = await agent._current(self.detector(self.target, obs), plan)
        elapsed = time.monotonic() - started
        agent.record(
            'settling_observation' if anchor else 'moving_observation',
            plan.revision,
            waypoint=self.waypoint.id,
            target=self.target,
            heading_rad=obs.heading,
            model_latency_s=round(elapsed, 3),
            box_1000=result.box,
            candidate=result.confirmed,
            tracked=tracked,
            uncertain=result.uncertain,
        )
        agent.show_candidate(obs, result, '到点预检' if anchor else '行进预判')
        if not anchor:
            if result.box and (result.confirmed or result.reframe or result.uncertain):
                self.hint = obs
                if result.confirmed:
                    self.moving_box = result.box
            return
        return obs, result, elapsed

    def _valid_frame(self, anchor, obs):
        # The SDK may return a cached JPEG. Its receipt must postdate the hold.
        received = obs.metadata.get('received_unix_s')
        return (
            self.anchor is anchor
            and obs.epoch == anchor['odom_epoch']
            and isinstance(received, (float, int))
            and anchor['since'] <= received <= obs.time_s
            and 0 <= time.time() - received <= 2.5
            and math.dist(obs.pose, anchor['position']) <= 0.02
            and separation(obs.heading, anchor['heading']) <= math.radians(2)
        )

    async def finish(self):
        if not self.worker:
            return
        vote = await self.worker
        if not vote or not self.vote_anchor:
            return
        state = self.agent.last_state
        if (
            self._valid_frame(self.vote_anchor, vote[0])
            and same_pose(state, self.vote_anchor)
            and 0 <= state['odom_stamp_s'] - self.last_stamp <= 0.40
        ):
            return vote

    async def close(self):
        if self.worker:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)


def predicted_view(search, frame, state, scan, height):
    """Estimate the no-match continuation on an isolated coverage snapshot."""
    pos = frame.to_local(state['position'])
    search.mark_observed(pos, math.degrees(state['heading'] - frame.heading), frame, scan)
    search.coverage.looks += 1
    views = search.candidates(frame, state, scan, height)
    return views[0] if views else None


async def preplan(agent, plan):
    state = agent.last_state
    frame = agent.skills.frame
    search = copy.deepcopy(agent.exploration)
    scan = await agent._current(agent.skills.read_map(), plan)
    if scan.get('status') != 'ready' or not scan.get('epoch'):
        return
    view = await asyncio.to_thread(predicted_view, search, frame, state, scan, agent._search_height)
    if view:
        agent.record('view_preplanned', plan.revision, **view.context())
        return view, state, scan['epoch'], time.monotonic()
