"""Go2-only instruction execution and visual search."""

from __future__ import annotations

import asyncio
import math
import time

from ..edge import InconclusiveObservation
from ..instruction_agent import InstructionAgent
from ..instructions import Step
from ..mission import Waypoint
from ..models import InternVL
from ..robot import RobotUnavailable, SkillError
from .box_registration import register_box
from .exploration import Go2ExplorationMap
from .open_search import DISPATCH_MARGIN_M, return_segments
from .return_route import TransitChanged, shortcut_index, transit_pair
from .robot import Go2Skills
from .search_pipeline import ArrivalScan, ClearView, clear_negative, preplan, same_pose
from .turn_scan import TurnScan, separation


def projected_turn_drift(drift, swept, remaining):
    """Estimate displacement from the original search pose, including a reverse arc."""
    if not all(math.isfinite(v) and v >= 0 for v in (drift, swept, remaining)) or swept <= 0:
        raise SkillError('invalid search turn measurements')
    if drift > 0.12:
        raise SkillError('observation turn position drift')
    return drift * (1 + remaining / swept)


class Go2InstructionAgent(InstructionAgent):
    continuous_search = False
    candidate_snapshot = None
    _prediction = None
    _preferred = None
    _clear_checkpoint = None
    _verify_hint = False
    scan_latency = 0.6
    exploration_type = Go2ExplorationMap
    initial_rear_view = False
    observation_attempts = 1
    confirmation_attempts = 2

    def __init__(self, skills: Go2Skills, model, inbox, memory, **kwargs):
        if not isinstance(skills, Go2Skills):
            raise TypeError('Go2InstructionAgent requires Go2Skills')
        super().__init__(skills, model, inbox, memory, **kwargs)
        self._alternate_hint = None

    async def _follow_return_route(self, plan, stop_index=0):
        if (
            self.skills.robot.execution != 'live'
            or 'map3d' not in self.skills.profile.capabilities
            or self.skills.requires_free_space
        ):
            return await super()._follow_return_route(plan, stop_index)
        # Navigation also updates _return_route. Do not let it change this traversal.
        route = tuple(self._return_route)
        frame = self.skills.frame
        limit = self.mission.max_leg_m
        index = len(route) - 2
        epoch = None
        while index >= stop_index:
            scan = None
            start = frame.to_local(self.last_state['position'])
            if math.dist(start[:2], route[stop_index][:2]) < 0.10:
                break
            if index > stop_index and any(
                math.dist(start[:2], p[:2]) <= limit - DISPATCH_MARGIN_M for p in route[stop_index:index]
            ):
                scan = await self._current(self.skills.read_map(), plan)
                if epoch and scan.get('epoch') != epoch:
                    raise SkillError('map changed during Go2 return')
                epoch = scan.get('epoch')
                selected = shortcut_index(route, stop_index, index, frame, self.last_state, scan, limit)
                if selected is not None:
                    self.record(
                        'return_shortcut',
                        plan.revision,
                        skipped=index - selected,
                        destination=route[selected],
                        distance_m=math.dist(start[:2], route[selected][:2]),
                    )
                    index = selected
            end = route[index]
            if math.dist(start[:2], end[:2]) >= 0.10:
                parts = return_segments(start, end, limit - DISPATCH_MARGIN_M)
                if self.continuous_search and (len(parts) == 2 or (len(parts) == 1 and index > stop_index)):
                    scan = scan or await self._current(self.skills.read_map(), plan)
                    if epoch and scan.get('epoch') != epoch:
                        raise SkillError('map changed during Go2 return')
                    epoch = scan.get('epoch')
                    following = parts[1] if len(parts) == 2 else route[index - 1]
                    pair = transit_pair(self.mission, frame, self.last_state, scan, parts[0], following)
                    if pair:
                        destination = index - 1 if len(parts) == 1 else index
                        self.active = f'home_leg_{destination}_through'
                        try:
                            await self._return_leg(plan, following, destination > stop_index, pair)
                        except TransitChanged:
                            self.record('transit_fallback', plan.revision, waypoint=self.active)
                        else:
                            index = destination - 1
                            continue
                for part, offset in enumerate(parts):
                    self.active = f'home_leg_{index}_{part}'
                    via = index > stop_index or part + 1 < len(parts)
                    await self._return_leg(plan, offset, via)
            index -= 1

    async def _return_leg(self, plan, offset, intermediate, pair=None):
        robot = self.skills.robot
        waypoint = Waypoint(self.active, offset, 0.0)
        if intermediate and self.continuous_search:
            robot.return_via_target = self.skills.frame.to_world(offset)
        try:
            if pair:
                await self._through(plan, pair, waypoint)
            else:
                await self._navigate_waypoint(plan, waypoint)
        finally:
            robot.return_via_target = None

    async def _through(self, plan, pair, waypoint):
        robot = self.skills.robot
        self.record(
            'transit_planned',
            plan.revision,
            waypoint=waypoint.id,
            via=self.skills.frame.to_local(pair.via),
            destination=waypoint.offset,
        )
        robot.transit_pair = pair
        try:
            await self._navigate_waypoint(plan, waypoint)
        finally:
            robot.transit_pair = None

    def _failed_search_action(self, plan, step):
        super()._failed_search_action(plan, step)
        if step.skill != 'find':
            return False
        # Each failed navigation or observation was charged at entry.
        self.actions -= 1
        self._search_failures = getattr(self, '_search_failures', 0) + 1
        self.record(
            'search_action_failed',
            plan.revision,
            waypoint=self.active,
            failures=self._search_failures,
            actions=self.actions,
            retry_limit=5,
        )
        return self._search_failures >= 5

    async def compile(self) -> tuple[Step, ...]:
        steps = await super().compile()
        self.steps = ()
        self.skills.robot.validate_steps(steps)
        self.steps = steps
        return steps

    async def _explore(self, plan, step, index):
        self._search_failures = 0
        self._alternate_hint = None
        self._prediction = self._preferred = self.candidate_snapshot = None
        self._verify_hint = False
        return await super()._explore(plan, step, index)

    def show_candidate(self, obs, result, stage):
        if self.continuous_search and result.box:
            self.candidate_snapshot = obs, result.box, stage

    async def _inspect_visual_target(self, plan, view_id, step, detector, *, prechecked=None):
        self._alternate_hint = None
        if step.skill != 'find':
            return await super()._inspect_visual_target(plan, view_id, step, detector, prechecked=prechecked)

        # Only use the generic crop hint for the standard find detector. Custom
        # detectors (e.g. the tree experiment) apply their own semantic checks.
        if isinstance(self.model, InternVL) and getattr(detector, 'func', None) == self._detect_target:
            full_frame = detector
            reference = None
            if prechecked and prechecked[1].confirmed and prechecked[1].box:
                reference = (prechecked[0], prechecked[1].box)

            async def detector(target, observation):
                nonlocal reference
                if reference is not None:
                    prior, old_box = reference
                    hint = register_box(prior, observation, old_box)
                    if hint is not None and hint != old_box:
                        vote = await self.model.detect(target, observation, suggested_box=hint)
                        self.record(
                            'box_registered',
                            plan.revision,
                            original=old_box,
                            candidate=hint,
                            confirmed=vote.confirmed,
                        )
                        if vote.confirmed:
                            return vote
                result = await full_frame(target, observation)
                if result.confirmed and result.box:
                    reference = (observation, result.box)
                return result

        first_sample = True
        verify_hint, self._verify_hint = self._verify_hint, False

        def remember(detection, evidence):
            nonlocal first_sample
            first, first_sample = first_sample, False
            if (
                self.continuous_search
                and first
                and not verify_hint
                and clear_negative(detection)
                and evidence['odom_epoch'] == self.skills.frame.epoch
                and 0 <= time.time() - evidence['observed_at_s'] <= 2.5
            ):
                self.record('clear_negative', plan.revision, waypoint=view_id, image=evidence['image'])
                raise ClearView
            if detection.box and (detection.uncertain or detection.reframe or detection.confirmed):
                self._alternate_hint = evidence

        self._prediction = None
        # A prefetched first vote may exit immediately. Do not race the
        # real map read with speculative work on the same observation.
        pending = (
            asyncio.create_task(preplan(self, plan)) if self.continuous_search and not prechecked else None
        )
        try:
            matched = await self._inspect(
                plan,
                view_id,
                step.text,
                detector=detector,
                prechecked=prechecked,
                confirm_frames=2,
                max_frames=self.confirmation_attempts,
                on_sample=remember,
            )
        except ClearView:
            matched = False
        except InconclusiveObservation:
            if self._alternate_hint is None:
                raise
            return False
        finally:
            if pending:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
                if not pending.cancelled():
                    if isinstance(pending.exception(), RobotUnavailable):
                        raise pending.exception()
                    if pending.exception():
                        self.record('preplan_skipped', plan.revision, reason=str(pending.exception())[:120])
                    else:
                        self._prediction = pending.result()
        if matched:
            self._alternate_hint = None
            self._prediction = None
        return matched

    async def _try_reframe(self, plan, step, id_, detector):
        if self._alternate_hint is not None:
            return False  # Prefer a different baseline over another crop at this pose.
        return await super()._try_reframe(plan, step, id_, detector)

    def _candidate_views(self, plan, frame, local_map, trace, bearing, retreat):
        hint, self._alternate_hint = self._alternate_hint, None
        prediction, self._prediction = self._prediction, None
        self._preferred = None
        search = self.exploration
        if hint:
            self._view_failures += 1
            if (
                search.shifts < 2
                and hint['odom_epoch'] == frame.epoch
                and 0 <= time.time() - hint['observed_at_s'] < 8
                and math.dist(hint['observer_pose_m'], self.last_state['position']) < 0.15
            ):
                angle = math.remainder(self._observed_bearing(hint) - math.degrees(frame.heading), 360)
                search.alternate_bearing_deg = angle
                search.shifts += 1
                self.record(
                    'alternate_view_requested',
                    plan.revision,
                    image=hint['image'],
                    bearing_deg=round(angle, 1),
                    attempt=search.shifts,
                )
        try:
            started = time.monotonic()
            views = super()._candidate_views(plan, frame, local_map, trace, bearing, retreat)
            if self.continuous_search:
                self.record(
                    'view_ranking',
                    plan.revision,
                    elapsed_ms=round(1000 * (time.monotonic() - started), 1),
                    options=len(views),
                    preplanned=bool(prediction),
                )
            if prediction and views and not hint and bearing is None and not retreat:
                view, state, epoch, created = prediction
                if (
                    epoch == local_map.get('epoch')
                    and time.monotonic() - created <= 2.5
                    and same_pose(self.last_state, state)
                    and views[0].waypoint == view.waypoint
                    and views[0].transit == view.transit
                    and views[0].orientation == view.orientation
                ):
                    self._preferred = views[0]
            if search.alternate_bearing_deg is not None:
                self.record(
                    'alternate_view_options',
                    plan.revision,
                    options=[v.context() for v in views if v.waypoint.id.startswith('side_')],
                )
            return views
        finally:
            search.alternate_bearing_deg = None

    async def _choose_view(self, plan, views, objective, trace=None, *, ranked_only=False):
        preferred, self._preferred = self._preferred, None
        if preferred is not None and views and views[0] is preferred:
            self.record('preplan_validated', plan.revision, waypoint=preferred.waypoint.id)
            ranked_only = True
        return await super()._choose_view(plan, views, objective, trace, ranked_only=ranked_only)

    def _note_search_frame(self, obs):
        observe = getattr(self.exploration, 'observe_frame', None)
        if observe:
            observe(self.skills.frame, obs)

    async def _scan_turn(self, plan, waypoint, step, detector, start, desired):
        self._clear_checkpoint = None
        scan = TurnScan(self, plan, waypoint.id, step.text, detector, start, desired)
        self.skills.turn_scan = scan
        try:
            await self._navigate_waypoint(plan, waypoint, turn_only=True)
            hint = await scan.finish()
            self._verify_hint |= scan.ambiguous
            if self.continuous_search and hint is None and scan.clear_at(self.last_state):
                self._clear_checkpoint = waypoint.id
            return hint
        finally:
            self.skills.turn_scan = None
            await scan.close()

    def _recheck_heading(self, state):
        # The shared search deduplicates 90-degree sectors. A positive hint
        # must get stationary verification even when it lands in a known sector.
        frame = self.skills.frame
        cell = self.exploration.cell(frame.to_local(state['position']))
        direction = round(math.degrees(state['heading'] - frame.heading) / 90) % 4
        self.exploration.looked.discard((cell, direction))

    async def _move_to_view(self, plan, view, step, subject_approach):
        await self._navigate_waypoint(plan, view.waypoint)

    async def _stationary_search(self, plan, waypoint, step, detector, *, ready=None, moving_hint=None):
        first = ready or await self._preview_photo(plan, step, detector)
        if first:
            obs, result, _ = first
            self.show_candidate(obs, result, '到点候选')
            self._note_search_frame(obs)
            self.record(
                'arrival_observation',
                plan.revision,
                waypoint=waypoint.id,
                heading_rad=obs.heading,
                image=self.memory.store_image(obs),
                confirmed=result.confirmed,
                uncertain=result.uncertain,
                box_1000=result.box,
                target=step.text,
                detail=result.detail[:120],
            )
            if result.confirmed:
                self._recheck_heading(self.last_state)
                return first  # _inspect still requires a second distinct image.
            if (
                moving_hint
                and result.uncertain
                and result.box
                and moving_hint.epoch == obs.epoch
                and 0 < obs.time_s - moving_hint.time_s <= 6
                and separation(moving_hint.heading, obs.heading) <= math.radians(12)
            ):
                # Keep this direction for independent stationary checks before
                # rotating away. A moving box never enters the verifier.
                self.record('moving_hint_recheck', plan.revision, waypoint=waypoint.id)
                self._recheck_heading(self.last_state)
                return first

    async def _wide_search_turn(self, plan, turn, step, detector, start, desired):
        # A long pivot can drift before reaching the next camera sector.
        # Capture at the intermediate stop and retain the original odometry anchor.
        frame = self.skills.frame
        anchor = tuple(self.last_state['position'])
        epoch = self.last_state.get('odom_epoch')
        arc = math.remainder(desired - start, math.tau)
        mid = start + math.copysign(math.radians(75), arc)
        first = Waypoint(
            turn.id + '_scan',
            frame.to_local(anchor),
            math.degrees(math.remainder(mid - frame.heading, math.tau)),
        )
        hint = await self._scan_turn(plan, first, step, detector, start, mid)
        state = self.last_state
        if separation(mid, state['heading']) > math.radians(8):
            raise SkillError('intermediate observation heading not reached')
        if state.get('odom_epoch') != epoch:
            raise SkillError('odometry changed during observation turn')
        drift = math.dist(anchor, state['position'])
        remaining = separation(desired, state['heading'])
        self.record(
            'turn_checkpoint',
            plan.revision,
            waypoint=turn.id,
            drift_m=round(drift, 4),
            remaining_deg=round(math.degrees(remaining), 1),
        )
        if drift > 0.12:
            raise SkillError('observation turn position drift')
        if hint is not None:
            return mid, hint, None
        # Reserve 2 cm for settling. Preserve the checkpoint inspection when
        # drift will shorten or stop this turn.
        swept = separation(start, state['heading'])
        can_continue = projected_turn_drift(drift, swept, remaining) < 0.10
        if can_continue and self._clear_checkpoint == first.id:
            self.record('scan_continued', plan.revision, waypoint=first.id)
        else:
            photo = await self._stationary_search(plan, first, step, detector)
            if photo:
                return mid, None, photo
        if not can_continue:
            if remaining > math.radians(55):
                raise SkillError('insufficient drift margin for remaining turn')
            self.record('turn_shortened', plan.revision, waypoint=turn.id, drift_m=drift)
            self._recheck_heading(state)
            return mid, None, None
        final = Waypoint(turn.id, frame.to_local(tuple(state['position'])), turn.yaw_deg)
        hint = await self._scan_turn(plan, final, step, detector, state['heading'], desired)
        return desired, hint, None

    async def _navigate_view(self, plan, view, step, detector, *, subject_approach=False):
        waypoint = view.waypoint
        frame = self.skills.frame
        desired = frame.heading + math.radians(waypoint.yaw_deg)
        search = step.skill == 'find' and detector is not None and not view.transit
        self._verify_hint = False
        ready = moving_hint = anchor = None
        if view.orientation is None:
            if search and self.continuous_search and not subject_approach:
                scan = ArrivalScan(self, plan, waypoint, step.text, detector)
                self.skills.arrival_scan = scan
                try:
                    await self._move_to_view(plan, view, step, subject_approach)
                    ready = await scan.finish()
                    moving_hint, anchor = scan.hint, scan.vote_anchor
                    self._verify_hint = moving_hint is not None
                finally:
                    self.skills.arrival_scan = None
                    await scan.close()
            else:
                await self._move_to_view(plan, view, step, subject_approach)
        if view.transit:
            return
        self.last_state = await self._current(self.skills.get_state(), plan)
        if ready:
            if same_pose(self.last_state, anchor) and self.last_state.get('observation_turn'):
                self.record('settling_reused', plan.revision, waypoint=waypoint.id)
            else:
                ready = None
        start = self.last_state['heading']
        error = math.remainder(desired - start, math.tau)
        if not self.last_state.get('observation_turn'):
            return
        if view.orientation is None and abs(error) <= math.radians(8):
            # Require the normal stationary inspection even for a revisited sector.
            if search:
                self._recheck_heading(self.last_state)
            self.record(
                'observation_aligned',
                plan.revision,
                waypoint=waypoint.id,
                error_deg=round(math.degrees(error), 1),
            )
            return ready
        turn = waypoint
        if view.orientation is None:
            if search:
                first = await self._stationary_search(
                    plan, waypoint, step, detector, ready=ready, moving_hint=moving_hint
                )
                if first:
                    return first
            local = frame.to_local(tuple(self.last_state['position']))
            self.record(
                'observation_turn',
                plan.revision,
                waypoint=waypoint.id,
                correction_deg=round(math.degrees(error), 1),
            )
            turn = Waypoint(waypoint.id + '_yaw', local, waypoint.yaw_deg)
        wide = search and abs(error) > math.radians(90)
        robot = getattr(self.skills, 'robot', None)
        if search and robot is not None:
            robot.turn_anchor = tuple(self.last_state['position'])
            if (
                self.continuous_search
                and self.last_state.get('search_sweep')
                and math.radians(25) <= abs(error) <= math.radians(120)
            ):
                robot.sweep_rate = max(0.28, min(0.45, math.radians(22) / max(self.scan_latency, 0.1)))
                wide = False
                self.record(
                    'sweep_started',
                    plan.revision,
                    waypoint=turn.id,
                    degrees=round(math.degrees(error), 1),
                    rate_rad_s=robot.sweep_rate,
                )
        try:
            return await self._finish_observation(
                plan, turn, waypoint, step, detector, start, desired, search, wide
            )
        finally:
            if search and robot is not None:
                robot.turn_anchor = None
                robot.sweep_rate = None

    async def _finish_observation(self, plan, turn, waypoint, step, detector, start, desired, search, wide):
        frame = self.skills.frame
        origin = tuple(self.last_state['position'])
        epoch = self.last_state.get('odom_epoch')
        if wide:
            desired, hint, photo = await self._wide_search_turn(plan, turn, step, detector, start, desired)
            if photo:
                return photo
        elif search:
            hint = await self._scan_turn(plan, turn, step, detector, start, desired)
            robot = self.skills.robot
            if getattr(robot, 'sweep_rate', None) is not None:
                receipt = robot._completed
                if not receipt or receipt['id'] != robot._job_id or receipt['phase'] != 'succeeded':
                    raise RobotUnavailable('missing search sweep receipt')
                if not receipt.get('sweep_stop') and separation(start, desired) > math.radians(90):
                    self._recheck_heading(self.last_state)
                    cell = self.exploration.cell(frame.to_local(self.last_state['position']))
                    self.exploration.scanned_sectors.add(self.exploration.sector(cell))
                if receipt.get('sweep_stop'):
                    desired = receipt['sweep_yaw']
                    if desired is None or not math.isfinite(desired):
                        raise RobotUnavailable('missing search sweep stop heading')
                    self.record(
                        'sweep_stopped',
                        plan.revision,
                        waypoint=turn.id,
                        reason=receipt['sweep_stop'],
                        swept_deg=round(math.degrees(separation(start, desired)), 1),
                    )
                    self._recheck_heading(self.last_state)
                robot.sweep_rate = None
        else:
            await self._navigate_waypoint(plan, turn, turn_only=True)
            hint = None
        if separation(desired, self.last_state['heading']) > math.radians(8):
            raise SkillError('observation heading not reached')
        if hint is not None:
            # Let the camera and inference finish, then use the latest settled pose.
            # Never reset the original anchor at a checkpoint or before a revisit.
            state = self.last_state = await self._current(self.skills.get_state(), plan)
            if state.get('odom_epoch') != epoch:
                raise SkillError('odometry changed during observation turn')
            remaining = separation(hint, state['heading'])
            if remaining > math.radians(8):
                drift = math.dist(origin, state['position'])
                predicted = projected_turn_drift(drift, separation(start, state['heading']), remaining)
                # Keep the same 2 cm settling reserve as the forward scan. When
                # exhausted, let the normal inspector verify the actual sector.
                if predicted >= 0.10:
                    self.record(
                        'turn_recheck_skipped',
                        plan.revision,
                        waypoint=waypoint.id,
                        reason='drift_margin',
                        drift_m=round(drift, 4),
                        projected_m=round(predicted, 4),
                        remaining_deg=round(math.degrees(remaining), 1),
                        heading_rad=state['heading'],
                    )
                    self._recheck_heading(state)
                    return None
                local = frame.to_local(tuple(state['position']))
                bearing = math.degrees(math.remainder(hint - frame.heading, math.tau))
                revisit = Waypoint(waypoint.id + '_verify', local, bearing)
                self.record('turn_recheck', plan.revision, waypoint=waypoint.id, yaw_deg=bearing)
                await self._navigate_waypoint(plan, revisit, turn_only=True)
                desired = hint
                if separation(desired, self.last_state['heading']) > math.radians(8):
                    raise SkillError('recheck heading not reached')
            self._recheck_heading(self.last_state)
        self.record(
            'observation_aligned',
            plan.revision,
            waypoint=waypoint.id,
            error_deg=round(math.degrees(math.remainder(desired - self.last_state['heading'], math.tau)), 1),
        )
