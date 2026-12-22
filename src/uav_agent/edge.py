from __future__ import annotations

import asyncio
import math
from collections import Counter
from contextlib import suppress

from .memory import MissionMemory
from .mission import Assignment, PlanInbox, Waypoint
from .models import Detection, EdgeModel
from .robot import Observation, RobotSkills, RobotUnavailable, SkillError, TurnNotSettled, world_goal


class PlanChanged(Exception):
    pass


class EdgeAgent:
    """System 1 search loop. System 2 may replace the assignment while a skill is running."""

    def __init__(self, skills: RobotSkills, model: EdgeModel, inbox: PlanInbox, memory: MissionMemory):
        self.skills, self.model, self.inbox, self.memory = skills, model, inbox, memory
        self.device, self.mission = skills.profile.id, skills.mission
        self.covered: set[str] = set()
        self.failures: Counter[str] = Counter()
        self.status = 'pending'
        self.active: str | None = None
        self.last_state: dict = {}
        self.evidence: list[dict] = []
        self.cleanup: str | None = None
        self.error: str | None = None
        self.operator_interrupted = False
        self.deadline = 0.0

    def record(self, kind: str, revision: int | None = None, **data) -> None:
        version = self.inbox.current.revision if revision is None else revision
        self.memory.record(self.device, version, kind, **data)

    def report(self, *, recent: int = 6) -> dict:
        return {
            'device': self.device,
            'revision': self.inbox.current.revision,
            'status': self.status,
            'active_waypoint': self.active,
            'covered': sorted(self.covered),
            'failed': dict(self.failures),
            'state': self.last_state,
            'evidence': self.evidence,
            'assignment': list(self.inbox.current.viewpoints),
            'cleanup': self.cleanup,
            'error': self.error,
            **self.memory.context(self.device, recent),
        }

    def _assert_current(self, plan: Assignment) -> None:
        if self.inbox.current.revision != plan.revision:
            raise PlanChanged
        if asyncio.get_running_loop().time() >= self.deadline:
            raise TimeoutError('mission deadline expired')

    async def _current(self, operation, plan: Assignment):
        """Race cancellable work against a newer assignment or the mission deadline."""
        work = asyncio.create_task(operation)
        update = asyncio.create_task(self.inbox.after(plan.revision))
        try:
            remaining = max(0.0, self.deadline - asyncio.get_running_loop().time())
            finished, _ = await asyncio.wait(
                (work, update),
                timeout=remaining if math.isfinite(remaining) else None,
                return_when=asyncio.FIRST_COMPLETED,
            )
            self._assert_current(plan)
            if work not in finished:
                raise TimeoutError('mission deadline expired')
            return work.result()
        finally:
            for task in (work, update):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, update, return_exceptions=True)

    @staticmethod
    async def _finish_dispatch(operation):
        task = asyncio.create_task(operation)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # The transport may already have accepted the operation. Serialize recovery after it.
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def _choose(self, plan: Assignment, remaining: list[str]) -> str:
        self.last_state = await self._current(self.skills.get_state(), plan)
        frame = self.skills.frame
        current = self.skills.navigation_position(self.last_state)
        choices = []
        for id_ in remaining:
            point = self.mission.waypoint(id_)
            distance = round(math.dist(current, frame.to_world(point.offset)), 2)
            choices.append(
                {
                    **point.as_mission_goal(),
                    'distance_m': distance,
                    'previous_failures': self.failures[id_],
                }
            )
        choices.sort(key=lambda item: (item['previous_failures'], item['distance_m']))
        context = {
            'covered': sorted(self.covered),
            'failed': dict(self.failures),
            'recent': self.memory.context(self.device, 3)['recent'],
        }
        try:
            selected = await self._current(self.model.select(self.mission.target, choices, context), plan)
            if selected not in remaining:
                raise ValueError('selected waypoint is outside the current assignment')
            self.record(
                'select',
                plan.revision,
                waypoint=selected,
                source=getattr(self.model, 'selection_source', 'edge_model'),
            )
            return selected
        except ValueError as exc:
            selected = choices[0]['id']
            self.record(
                'select', plan.revision, waypoint=selected, source='nearest_unvisited', error=str(exc)
            )
            return selected

    async def _navigate(self, plan: Assignment, id_: str) -> None:
        await self._navigate_waypoint(plan, self.mission.waypoint(id_))

    def _remember_replaced_leg(self, preview, state: dict) -> bool:
        return self.skills.remember_flown_corridor(preview, state, partial=True)

    async def _navigate_waypoint(
        self,
        plan: Assignment,
        waypoint: Waypoint,
        *,
        turn_only: bool = False,
        on_approach=None,
        returning: bool = False,
        recent_reverse: bool = False,
        view_pose: bool = False,
        redirect=None,
        on_redirect=None,
        view_height_tolerance_m: float = 0.15,
        transit: bool = False,
        lookahead=None,
        on_handover=None,
    ) -> None:
        async def settle_turn():
            result = await self._current(self.skills.wait_until_settled(), plan)
            if result and result.get('action') == 'warn':
                self.record('turn_settle_warning', plan.revision, waypoint=waypoint.id, **result)

        if turn_only:
            try:
                await settle_turn()
            except TurnNotSettled as exc:
                self.record(
                    'turn_wait_retry',
                    plan.revision,
                    waypoint=waypoint.id,
                    stage='before_preview',
                    diagnostics=exc.diagnostics,
                )
                await settle_turn()
        preview = await self._current(
            self.skills.preview(
                waypoint, turn_only=turn_only, returning=returning, recent_reverse=recent_reverse
            ),
            plan,
        )
        self._assert_current(plan)

        def log_submission(goal):
            self.record(
                'waypoint_submitted',
                plan.revision,
                waypoint=waypoint.id,
                mission_goal=waypoint.as_mission_goal(),
                sdk_goal=world_goal(preview.position, preview.yaw),
                turn_only=turn_only,
                odom_frame=self.skills.odom_frame,
                odom_epoch=self.skills.frame.epoch,
                height_source=(self.skills.height_reference or {}).get('source', 'odometry'),
                # Keep the original absolute position (m) and yaw (rad) for older readers.
                position=preview.position,
                yaw=preview.yaw,
                goal_id=goal.get('id'),
                map_status=preview.map_status,
                direct_clearance_m=preview.direct_clearance_m,
                arrival_mode=goal.get('arrival_mode', 'precise'),
            )

        active_goal = None
        stop = getattr(self.skills.robot, 'stop_navigation', None)
        replace_goal = getattr(self.skills.robot, 'replace_goal', None)
        queued = None
        next_waypoint = None
        considered = False
        queue_attempts = 0

        async def handover(goal, state):
            nonlocal active_goal, queued, next_waypoint, considered, queue_attempts, preview, waypoint
            navigation = state.get('navigation') or {}
            if queued is not None:
                successor, candidate, next_preview = queued
                if (
                    navigation.get('id') != successor['id']
                    or navigation.get('previous_goal_id') != goal['id']
                ):
                    return None
                self.skills.remember_flown_corridor(preview, state, partial=True)
                self.record(
                    'waypoint_passed',
                    plan.revision,
                    waypoint=waypoint.id,
                    goal_id=goal['id'],
                    next_waypoint=candidate.id,
                    position=state['position'],
                    navigation_position_m=self.skills.navigation_position(state),
                    velocity=state.get('linear_velocity'),
                    goal_distance_m=math.dist(self.skills.navigation_position(state), preview.position),
                )
                if on_handover:
                    on_handover(waypoint, state)
                active_goal, preview, waypoint = successor['id'], next_preview, candidate
                self.active = waypoint.id
                log_submission(successor)
                queued, next_waypoint, considered, queue_attempts = None, None, False, 0
                return successor, preview.position, preview.yaw
            if navigation.get('id') != goal['id'] or navigation.get('state') != 'executing':
                return None
            distance = math.dist(self.skills.navigation_position(state), preview.position)
            if not considered and distance <= 0.95:
                considered = True
                next_waypoint = await lookahead(waypoint, state)
            if next_waypoint is None or distance > 0.45 or queue_attempts >= 2:
                return None
            candidate, earlier = next_waypoint
            queue_attempts += 1
            self._assert_current(plan)
            try:
                next_preview, context = await self.skills.validate_transit_successor(candidate, earlier)
                self._assert_current(plan)
                successor = await self._finish_dispatch(
                    self.skills.robot.queue_transit_goal(next_preview, context, goal['id'])
                )
            except RobotUnavailable:
                raise
            except SkillError as exc:
                self.record(
                    'waypoint_successor_rejected', plan.revision, waypoint=candidate.id, reason=str(exc)
                )
                return None
            queued = successor, candidate, next_preview
            self.skills.waypoints_dispatched += 1
            self.record(
                'waypoint_successor_queued',
                plan.revision,
                waypoint=candidate.id,
                current_goal_id=goal['id'],
                goal_id=successor['id'],
            )
            return None

        async def reconsider(goal, state):
            nonlocal active_goal, preview, waypoint
            proposal = redirect(state, preview.position)
            if proposal is None:
                return None
            next_waypoint, observation = proposal
            self._assert_current(plan)
            try:
                next_preview = await self.skills.preview(next_waypoint)
            except RobotUnavailable:
                raise
            except SkillError as exc:
                self.record(
                    'in_flight_proposal_rejected', plan.revision, reason=str(exc), active_goal=goal['id']
                )
                return None
            self._assert_current(plan)
            if asyncio.get_running_loop().time() - observation.metadata['received_monotonic_s'] > 2.5:
                return None

            async def submit_replacement():
                nonlocal active_goal
                accepted = await replace_goal(
                    next_preview.position, next_preview.yaw, observation, goal['id']
                )
                active_goal = accepted['id']
                return accepted

            try:
                next_goal = await self._finish_dispatch(submit_replacement())
            except Exception as exc:
                from robot_sdk.client import RobotClientError

                if not isinstance(exc, RobotClientError) or not 400 <= exc.status < 500:
                    raise
                self.record(
                    'in_flight_proposal_rejected', plan.revision, reason=str(exc), active_goal=goal['id']
                )
                return None
            self.skills.waypoints_dispatched += 1
            self._remember_replaced_leg(preview, state)
            preview, waypoint = next_preview, next_waypoint
            self.active = waypoint.id
            log_submission(next_goal)
            self.record(
                'in_flight_goal_replaced',
                plan.revision,
                old_goal=goal['id'],
                goal=active_goal,
                observation_stamp_s=observation.camera_stamp,
                odom_epoch=observation.epoch,
            )
            if on_redirect:
                on_redirect()
            return next_goal, preview.position, preview.yaw

        # Only the task waiting on a goal can submit its successor.
        async def submit_initial():
            nonlocal active_goal
            options = {'transit': True} if transit else {}
            accepted = await self.skills.start_waypoint(
                preview.position, preview.yaw, turn_only=turn_only, **options
            )
            active_goal = accepted.get('id')
            return accepted

        try:
            try:
                goal = await self._finish_dispatch(submit_initial())
            except TurnNotSettled:
                self.record('turn_wait_retry', plan.revision, waypoint=waypoint.id)
                await settle_turn()
                self._assert_current(plan)
                goal = await self._finish_dispatch(submit_initial())
            log_submission(goal)
            self._assert_current(plan)
            timeout_s = None
            if waypoint.id == 'home' and preview.map_status == 'ego_live_return':
                timeout_s = min(120.0, self.deadline - asyncio.get_running_loop().time())
            handover_options = {'handover': handover} if lookahead is not None else {}
            self.last_state = await self._current(
                self.skills.wait_waypoint(
                    goal,
                    preview.position,
                    preview.yaw,
                    on_approach=on_approach,
                    view_pose=view_pose,
                    timeout_s=timeout_s,
                    view_height_tolerance_m=view_height_tolerance_m,
                    reconsider=reconsider if redirect and replace_goal and not returning else None,
                    **handover_options,
                ),
                plan,
            )
        except (Exception, asyncio.CancelledError):
            if stop and active_goal and self.skills.profile.allowed_backends == {'ego_planner'}:
                await stop(active_goal)
            else:
                await self.skills.hold()
            raise
        if queued:
            self.record(
                'waypoint_successor_not_used',
                plan.revision,
                waypoint=queued[1].id,
                reason=(self.last_state.get('navigation') or {}).get('trajectory_rejection'),
            )
        self.skills.remember_flown_corridor(preview, self.last_state)
        event = 'view_pose_ready' if self.last_state.get('reached_view_pose') else 'waypoint_arrived'
        self.record(event, plan.revision, waypoint=waypoint.id, state=self.last_state)

    async def _detect_target(self, target: str, observation: Observation) -> Detection:
        return await self.model.detect(target, observation)

    async def _observe_view(self, plan: Assignment, id_: str) -> Observation:
        return await self._current(self.skills.observe(), plan)

    async def _inspect(
        self,
        plan: Assignment,
        id_: str,
        target: str | None = None,
        *,
        detector=None,
        prechecked=None,
        confirm_frames: int = 2,
    ) -> bool:
        confirmed = []
        identities = set()
        negative = 0
        detect = detector or self._detect_target
        target = target or self.mission.target
        attempts = 1 if confirm_frames == 1 else 3
        loop = asyncio.get_running_loop()

        async def next_frame():
            await asyncio.sleep(0.35)
            return await self._observe_view(plan, id_)

        pending = None
        try:
            for attempt in range(attempts):
                ready = prechecked if attempt == 0 else None
                if ready:
                    observation, detected, latency = ready
                else:
                    observation = await pending if pending else await self._observe_view(plan, id_)
                pending = asyncio.create_task(next_frame()) if attempt + 1 < attempts else None
                image_id = self.memory.store_image(observation)
                stamp = observation.camera_stamp
                identity = ('stamp', stamp) if stamp is not None else ('jpeg', image_id)
                if identity in identities:
                    continue
                identities.add(identity)
                if not ready:
                    started = loop.time()
                    detected = await self._current(detect(target, observation), plan)
                    latency = loop.time() - started
                evidence = {
                    'image': image_id,
                    'waypoint': id_,
                    'target': target,
                    'frame': 'world',
                    'height_source': observation.metadata.get('height_source'),
                    'observer_pose_m': observation.pose,
                    'heading_rad': observation.heading,
                    'box_1000': detected.box,
                    'gimbal_pitch_rad': observation.metadata.get('gimbal_pitch_rad'),
                    'camera_stamp_s': stamp,
                    'observed_at_s': observation.time_s,
                    'odom_epoch': observation.epoch,
                    'subject_depth_m': observation.subject_depth_m(detected.box),
                    **{
                        k: observation.metadata[k]
                        for k in (
                            'depth_source',
                            'depth_status',
                            'depth_valid_cells',
                            'depth_skew_ms',
                            'depth_projection',
                        )
                        if k in observation.metadata
                    },
                    'visual_check': detected.detail[:120],
                }
                if (
                    evidence.get('depth_status') == 'ready'
                    and detected.box
                    and evidence['subject_depth_m'] is None
                ):
                    evidence['depth_status'] = 'insufficient_target_support'
                self.record(
                    'observation',
                    plan.revision,
                    **evidence,
                    model_latency_s=round(latency, 3),
                    prefetched=bool(ready),
                    camera_request_s=observation.metadata.get('request_elapsed_s'),
                    confirmed=detected.confirmed,
                    uncertain=detected.uncertain,
                    reframe=detected.reframe,
                    detail=detected.detail[:120],
                )
                if detected.confirmed:
                    confirmed.append(evidence)
                    if len(confirmed) == confirm_frames:
                        self.evidence = confirmed
                        return True
                elif detected.reframe and not confirmed:
                    return False
                elif not detected.uncertain:
                    negative += 1
                    if not confirmed and negative >= 2:
                        break
        finally:
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
        if confirm_frames == 1:
            return False
        if len(identities) < 2:
            raise SkillError('camera did not yield two distinct frames')
        if confirmed:
            raise SkillError('only one frame confirmed the target; retry the viewpoint')
        if negative < 2:
            raise SkillError('camera returned unresolved target evidence; retry the viewpoint')
        return False

    async def _takeoff_if_needed(self, plan: Assignment) -> None:
        if 'flight' in self.skills.profile.capabilities and not self.skills.flight_owned:
            self._assert_current(plan)
            self.record('takeoff_started', plan.revision)
            result = await self._finish_dispatch(self.skills.takeoff())
            self.record('takeoff_completed', plan.revision, result=result)
            self._assert_current(plan)

    async def _search(self, *, coordinated: bool) -> None:
        while True:
            plan = self.inbox.current
            if plan.mode in ('cancel', 'complete'):
                self.status = (
                    'cancelled'
                    if plan.mode == 'cancel'
                    else ('inconclusive' if set(plan.viewpoints) - self.covered else 'not_found')
                )
                return
            remaining = [
                point for point in plan.viewpoints if point not in self.covered and self.failures[point] < 2
            ]
            if plan.mode == 'hold' or not remaining:
                if not coordinated and plan.mode != 'hold':
                    self.status = 'inconclusive' if set(plan.viewpoints) - self.covered else 'not_found'
                    return
                self.status = 'waiting'
                self._assert_current(plan)
                remaining_s = self.deadline - asyncio.get_running_loop().time()
                try:
                    await asyncio.wait_for(self.inbox.after(plan.revision), min(1.0, remaining_s))
                except asyncio.TimeoutError:
                    self.last_state = await self.skills.check_hold()
                continue
            self.status = 'searching'
            try:
                await self._takeoff_if_needed(plan)
                self.active = await self._choose(plan, remaining)
                await self._navigate(plan, self.active)
                if await self._inspect(plan, self.active):
                    self._assert_current(plan)
                    self.status = 'found'
                    self.record(
                        'target_found', plan.revision, target=self.mission.target, evidence=self.evidence
                    )
                    return
                self.covered.add(self.active)
                self.record('view_checked', plan.revision, waypoint=self.active)
            except PlanChanged:
                self.record(
                    'assignment_superseded',
                    plan.revision,
                    waypoint=self.active,
                    new_revision=self.inbox.current.revision,
                )
            except RobotUnavailable:
                raise
            except SkillError as exc:
                if self.active is None:
                    raise
                self.failures[self.active] += 1
                self.record('skill_failed', plan.revision, waypoint=self.active, error=str(exc)[:240])
            finally:
                self.active = None

    def _mission_started(self) -> dict:
        return {'target': self.mission.target}

    async def _finalize_after_flight(self) -> None:
        pass

    async def _initialize_for_run(self) -> None:
        await self.skills.initialize()

    async def run(self, *, coordinated: bool = False, initialized: bool = False) -> dict:
        self.deadline = asyncio.get_running_loop().time() + self.mission.timeout_s
        self.record('mission_started', **self._mission_started())
        try:
            if not initialized:
                await self._initialize_for_run()
            await self._search(coordinated=coordinated)
        except asyncio.CancelledError:
            self.status = 'cancelled'
            raise
        except Exception as exc:
            self.status = 'blocked'
            self.error = str(exc)[:240]
            self.record(
                'mission_blocked',
                error=self.error,
                **({'reason': exc.reason} if isinstance(exc, RobotUnavailable) else {}),
            )
        finally:
            if self.operator_interrupted:
                self.status = 'cancelled'
                self.cleanup = 'operator'
            elif self.skills.flight_owned:
                try:
                    state = await self.skills.robot.state()
                    if state.get('armed') is not False or state.get('grounded') is not True:
                        await self.skills.land()
                    self.cleanup = 'grounded'
                except Exception as exc:
                    # A failed telemetry request must not prevent a bounded landing attempt.
                    try:
                        await self.skills.land()
                        self.cleanup = 'grounded'
                    except Exception as landing_error:
                        self.cleanup = 'unverified'
                        self.record(
                            'cleanup_failed', error=str(exc)[:160], landing_error=str(landing_error)[:160]
                        )
            elif self.skills.motion_attempted and self.cleanup != 'grounded':
                try:
                    await self.skills.hold()
                    self.cleanup = 'holding'
                except Exception as exc:
                    self.cleanup = 'unverified'
                    self.record('cleanup_failed', error=str(exc)[:240])
            with suppress(Exception):
                self.last_state = await self.skills.get_state()
            try:
                await self._finalize_after_flight()
            finally:
                await self.skills.close_maps()
            self.record('mission_finished', status=self.status, cleanup=self.cleanup)
        return self.report()
