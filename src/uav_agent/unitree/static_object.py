"""Go2 stationary objects: visual bearing, projected lidar range and waypoint approach."""

import asyncio
import base64
import copy
import json
import math
import time

from ..mission import Waypoint
from ..models import Detection
from ..robot import Observation, SkillError
from .box_registration import register_box
from .object_vision import Go2Vision, comparable, is_surface_target, same_region, visual_description
from .open_search import OpenSearchMap, endpoint_clearance
from .planner_approach import STANDOFF_TOLERANCE_M, Go2ApproachAgent
from .projection_fusion import GroundContradiction, WeakDepth, project_region, projected_fix
from .return_route import TransitChanged, transit_pair
from .search_pipeline import ArrivalScan
from .tree_alignment import (
    CENTER_RAD,
    TreeAlignment,
    ViewChange,
    camera_error,
    observation_step,
    target_bearing,
)


class ObjectVerifier:
    """Associate a confirmed semantic label with a box at a stationary viewpoint."""

    mode = 'box_depth'
    locate = staticmethod(projected_fix)
    preview = None

    def __init__(self, model):
        self.model = model
        self.reference = None

    def first(self, obs, result):
        if result.confirmed:
            box = result.box
            if (
                not box
                or len(box) != 4
                or not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000)
            ):
                return Detection(False, detail='invalid object box', uncertain=True)
            self.reference = (obs, box)
        return result

    async def check(self, target, obs, detector):
        if not self.reference:
            return self.first(obs, await detector(target, obs))
        prior, box = self.reference
        if not comparable(prior, obs):
            return Detection(False, detail='duplicate or changed view', uncertain=True)
        # Registration is a spatial prediction, never a second semantic vote.
        result = await detector(target, obs)
        if result.confirmed and not same_region(register_box(prior, obs, box) or box, result.box):
            return Detection(False, result.box, 'independent boxes disagree', uncertain=True)
        return self.first(obs, result)


class StaticObjectAgent(Go2ApproachAgent):
    """Reuse one fixed target anchor only within its own find/approach pair."""

    waypoint_prefix = 'object'
    _backtrack = None

    def verifier_for(self, target):
        return ObjectVerifier(self.model)

    async def track_motion(self, target, prior, box, obs):
        """A moving detection may guide a new stationary crop, never vote itself."""
        verifier = self.verifier_for(target)
        if (
            verifier.preview
            and isinstance(self.model, Go2Vision)
            and prior.epoch == obs.epoch
            and prior.jpeg != obs.jpeg
            and 0 < obs.time_s - prior.time_s <= 5
            and math.dist(prior.pose, obs.pose) <= 1.5
            and abs(math.remainder(obs.heading - prior.heading, math.tau)) <= CENTER_RAD
            and (await asyncio.to_thread(verifier.first, prior, Detection(True, box))).confirmed
        ):
            vote = await verifier.preview(target, obs, prior.heading + camera_error(verifier.reference[1]))
            if vote.confirmed:
                return vote

    confirmation_attempts = 3
    exploration_type = OpenSearchMap

    async def _explore(self, plan, step, index):
        result = await super()._explore(plan, step, index)
        search = self.exploration
        if step.skill == 'find' and isinstance(search, OpenSearchMap):
            cov = search.coverage
            if cov.reason and result.get('reason') == 'reachable_views_exhausted':
                result['reason'] = cov.reason
            self.record(
                'search_budget',
                plan.revision,
                moves=cov.moves,
                looks=cov.looks,
                move_limit=cov.move_limit,
                look_limit=cov.look_limit,
            )
        return result

    async def _after_backtrack(self, plan, view):
        """Pass only a designated transit cell with a known inbound view."""
        search, frame = self.exploration, self.skills.frame
        via = view.waypoint
        if (
            view.cell not in search.trail
            or (view.cell, round(via.yaw_deg / 90) % 4) not in search.looked
            or self.actions + 2 > self._exploration_limit
            or search.coverage.moves + 2 > search.coverage.move_limit
        ):
            return
        scan = await self._current(self.skills.read_map(), plan)
        future = copy.deepcopy(search)
        future.reached(view)
        state = dict(
            self.last_state,
            position=frame.to_world(via.offset),
            heading=frame.heading + math.radians(via.yaw_deg),
        )
        choices = future.candidates(frame, state, scan, self._search_height)
        if len(choices) != 1 or choices[0].transit or choices[0].orientation is not None:
            return
        next_view = choices[0]
        pair = transit_pair(self.mission, frame, self.last_state, scan, via.offset, next_view.waypoint.offset)
        if pair:
            return pair, next_view

    async def _navigate_view(self, plan, view, step, detector, *, subject_approach=False):
        if self.continuous_search and view.transit and step.skill == 'find' and not subject_approach:
            continuation = await self._after_backtrack(plan, view)
            if continuation:
                self._backtrack = continuation[0], view
                view = continuation[1]
                self.active = view.waypoint.id
                self.actions += 1
        try:
            result = await super()._navigate_view(
                plan, view, step, detector, subject_approach=subject_approach
            )
        except TransitChanged:
            if not self._backtrack:
                raise
            _, view = self._backtrack
            self._backtrack = None
            self.actions -= 1
            self.active = view.waypoint.id
            self.record('transit_fallback', plan.revision, waypoint=self.active)
            return await super()._navigate_view(plan, view, step, detector)
        finally:
            self._backtrack = None
        if view.orientation is not None and step.skill == 'find':
            self._recheck_heading(self.last_state)
        return result

    async def _move_to_view(self, plan, view, step, subject_approach):
        before = self.skills.waypoints_dispatched
        try:
            if self._backtrack:
                pair, transit = self._backtrack
                await self._through(plan, pair, view.waypoint)
                self.exploration.reached(transit)
                # Preserve both legs for a later return with a different map.
                self._return_route.insert(-1, transit.waypoint.offset)
            else:
                await super()._move_to_view(plan, view, step, subject_approach)
        except SkillError:
            if (
                isinstance(self.exploration, OpenSearchMap)
                and step.skill == 'find'
                and not subject_approach
                and view.orientation is None
                and not view.transit
                and self.skills.waypoints_dispatched > before
                and self.active == view.waypoint.id
            ):
                self.exploration.defer_neighborhood(view.cell, missed_yaw=view.waypoint.yaw_deg)
                self.record(
                    'defer_search_area',
                    plan.revision,
                    cell=view.cell,
                    seconds=15,
                    missed_yaw_deg=view.waypoint.yaw_deg,
                )
            raise
        # Charge the translation on arrival, even if a subsequent yaw change fails.
        if isinstance(self.exploration, OpenSearchMap):
            self.exploration.reached(view)

    async def _inspect_visual_target(self, plan, view_id, step, detector, *, prechecked=None):
        if step.skill != 'find':
            return await super()._inspect_visual_target(plan, view_id, step, detector, prechecked=prechecked)
        verifier = self.verifier_for(step.text)
        if prechecked:
            obs, result, latency = prechecked
            prechecked = obs, verifier.first(obs, result), latency
            self.show_candidate(obs, prechecked[1], '静止复核')

        async def check(target, observation):
            vote = await verifier.check(target, observation, detector)
            self.show_candidate(observation, vote, '静止复核')
            return vote

        matched = await super()._inspect_visual_target(plan, view_id, step, check, prechecked=prechecked)
        if (
            matched
            and verifier.reference
            and await self._ground_conflict(plan, step.text, verifier.reference)
        ):
            self.evidence = []
            self._alternate_hint = None
            self._aim_heading = self._aim_xy = None
            matched = False
        if isinstance(self.exploration, OpenSearchMap):
            self.exploration.coverage.looks += 1
            if matched and verifier.reference:
                self.exploration.observe_frame(self.skills.frame, verifier.reference[0])
                if self.exploration.last_map:
                    self.exploration.update_coverage(self.skills.frame, self.exploration.last_map)
        self._target_reference = verifier.reference if matched else None
        if matched and verifier.reference and self.continuous_search:
            self.candidate_snapshot = (*verifier.reference, '已确认')
        return matched

    async def _ground_conflict(self, plan, target, reference):
        # Only positive evidence against a raised object can veto a visual match.
        label = visual_description(target)
        if is_surface_target(label):
            return False
        prior, box = reference
        packet = await self._current(self.skills.robot.projection_frame(), plan)
        pose = packet['pose']
        x, y, z, w = pose['orientation_xyzw']
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        obs = Observation(
            base64.b64decode(packet['jpeg']),
            {},
            tuple(pose['position']),
            yaw,
            self.last_state['odom_epoch'],
            time.time(),
        )
        hint = box if prior.jpeg == obs.jpeg and prior.epoch == obs.epoch else register_box(prior, obs, box)
        if not hint:
            return False
        stats = {}
        try:
            project_region(packet, hint, stats=stats)
        except GroundContradiction as exc:
            self.record(
                'target_rejected',
                plan.revision,
                target=target,
                description=label,
                reason=str(exc),
                box_1000=hint,
                **stats,
            )
            return True
        except SkillError as exc:
            # The approach must still validate its own synchronized capture.
            self.record('ground_check_unavailable', plan.revision, reason=str(exc))
        return False

    async def _execute_step(self, plan, index, step):
        if step.skill == 'find':
            self._target_reference = None
        if step.skill != 'approach_target':
            return await super()._execute_step(plan, index, step)
        self._aim_xy = self._aim_heading = None
        self._relocated = False
        last = None

        async def monitor(goal, state):
            nonlocal last
            if scan := getattr(self.skills, 'arrival_scan', None):
                await scan.progress(goal, state)
            if self._aim_heading is None or not self.skills.robot.approach_epoch:
                return
            bearing = target_bearing(state, self._aim_xy, self._aim_heading)
            error = math.remainder(bearing - state['heading'], math.tau)
            outside = abs(error) > CENTER_RAD
            if last != (goal['id'], outside):
                self.record(
                    'target_heading',
                    plan.revision,
                    goal_id=goal['id'],
                    correction_deg=round(math.degrees(error), 1),
                    outside=outside,
                )
                last = goal['id'], outside

        self.skills.bearing_monitor = monitor
        try:
            return await super()._execute_step(plan, index, step)
        finally:
            self.skills.bearing_monitor = None
            self._aim_xy = self._aim_heading = None
            self._target_reference = None

    async def _face_target(self, plan, state, anchor, stamp, epoch):
        bearing = target_bearing(state, anchor, None)
        error = math.remainder(bearing - state['heading'], math.tau)
        # Use the measured stopping pose, not the requested waypoint or the direction of travel.
        if abs(error) > math.radians(5):
            turn = ViewChange(bearing, stamp, epoch.removeprefix('static:'), state, True)
            await self._change_view(plan, turn, 'fixed_' + str(self.skills.waypoints_dispatched))
            state = await self._current(self.skills._localized(moving=True), plan)
            bearing = target_bearing(state, anchor, None)
        residual = math.remainder(bearing - state['heading'], math.tau)
        self.record(
            'approach_alignment',
            plan.revision,
            bearing_rad=bearing,
            initial_error_deg=math.degrees(error),
            final_error_deg=math.degrees(residual),
        )
        if not math.isfinite(residual) or abs(residual) > CENTER_RAD:
            raise SkillError('target not centered after approach turn')
        return state, bearing

    async def _after_approach_leg(self, plan, target, stamp, anchor, epoch):
        # Keep the fixed anchor through a detour even when the camera briefly looks away.
        state = await self._current(self.skills._localized(moving=True), plan)
        scan = await self._current(self.skills.robot.local_map(), plan)
        if (
            scan.get('status') != 'ready'
            or scan.get('frame_id') != 'odom'
            or 'static:' + scan['epoch'] != epoch
        ):
            raise SkillError('fixed target map changed')
        gap = endpoint_clearance(scan, state['position'])
        correction = math.remainder(target_bearing(state, anchor, None) - state['heading'], math.tau)
        if (
            not getattr(self, '_relocated', False)
            and gap is not None
            # After parking the remaining uncertainty is the turn drift limit.
            and 0 <= gap < 0.12
            and abs(correction) > math.radians(25)
            and abs(math.dist(state['position'][:2], anchor) - self.standoff_m) <= STANDOFF_TOLERANCE_M
            and any(math.dist(p[:2], anchor) < 0.20 for p in scan['occupied'])
        ):
            # Only before the turn, never restart motion after a protection stop.
            self._relocated = True
            return anchor, epoch, stamp, dict(state, relocation_scan=scan)
        state, bearing = await self._face_target(plan, state, anchor, stamp, epoch)
        if abs(correction) > math.radians(5):
            scan = await self._current(self.skills.robot.local_map(), plan)
            if (
                scan.get('status') != 'ready'
                or scan.get('frame_id') != 'odom'
                or 'static:' + scan['epoch'] != epoch
            ):
                raise SkillError('fixed target map changed during alignment')
        if not any(math.dist(p[:2], anchor) < 0.20 for p in scan['occupied']):
            # Recover in place only. The caller still checks the original anchor.
            return await self._locate(plan, target, stamp, bearing=bearing, epoch=scan['epoch'])
        self.record(
            'target_range',
            plan.revision,
            distance_m=math.dist(state['position'][:2], anchor),
            source='fixed_odom',
        )
        return anchor, epoch, stamp, state

    async def _locate(self, plan, target, previous_stamp=0.0, *, bearing=None, epoch=None):
        alignment = TreeAlignment(allow_steps=previous_stamp == 0.0)
        alignment.bearing = bearing
        if epoch is not None:
            alignment.check_epoch(epoch)
        reference = getattr(self, '_target_reference', None)
        if reference:
            prior, box = reference
            alignment.remember(prior.heading + camera_error(box))
        stamp = previous_stamp
        budget = min(11, getattr(getattr(self, 'mission', None), 'max_actions', 11))
        for index in range(budget):
            result = await self._sample_object(plan, target, stamp, alignment)
            if not isinstance(result, ViewChange):
                return result
            if index + 1 >= budget:
                break
            stamp = result.stamp
            await self._change_view(plan, result, index, target=target)
        raise SkillError('object observation budget exhausted')

    async def _change_view(self, plan, change, index, *, target=None):
        robot, frame = self.skills.robot, self.skills.frame
        pos = change.state['position']
        dest = pos
        if not change.turn:
            scan = await self._current(robot.local_map(), plan)
            dest = observation_step(
                scan, change, self.mission.max_leg_m, lambda p: self.mission.contains(frame.to_local(p))
            )
            self.record(
                'observation_site',
                plan.revision,
                distance_m=math.dist(pos, dest),
                turn_margin_m=endpoint_clearance(scan, dest),
                lateral_m=(dest[1] - pos[1]) * math.cos(change.heading)
                - (dest[0] - pos[0]) * math.sin(change.heading),
            )
        local = frame.to_local(dest)
        yaw = math.degrees(math.remainder(change.heading - frame.heading, math.tau))
        if not self.mission.contains(local):
            raise SkillError('object observation outside mission bounds')
        if self.deadline - asyncio.get_running_loop().time() < 35 + 10 * len(self._return_route):
            raise SkillError('reserving time for return')
        kind = self.waypoint_prefix + ('_center' if change.turn else '_observe')
        self.record(
            kind,
            plan.revision,
            offset=local,
            leg_m=math.dist(pos, dest),
            remembered=change.remembered,
            bearing_rad=change.heading,
            correction_deg=math.degrees(math.remainder(change.heading - change.state['heading'], math.tau)),
        )
        self._assert_current(plan)
        waypoint = Waypoint(f'{kind}_{index}', local, yaw)
        preview = None
        ready = None
        if target and not change.turn and self.continuous_search and isinstance(self.model, Go2Vision):
            verifier = self.verifier_for(target)
            if verifier.preview:

                async def detect(label, obs):
                    return await verifier.preview(label, obs, change.heading)

                preview = ArrivalScan(self, plan, waypoint, target, detect, stationary_only=True)
                self.skills.arrival_scan = preview
        robot.approach_epoch = None if change.turn else 'static:' + change.epoch
        robot.observation_epoch = None if change.turn else change.epoch
        try:
            await self._navigate_waypoint(
                plan,
                waypoint,
                turn_only=change.turn,
                view_pose=not change.turn,
            )
            if preview:
                ready = await preview.finish()
        finally:
            robot.observation_epoch = None
            robot.approach_epoch = None
            if preview:
                self.skills.arrival_scan = None
                await preview.close()
        # FAR controls the arrival yaw. Restore the line of sight before reacquiring.
        state = await self._current(self.skills._localized(moving=True), plan)
        error = math.remainder(change.heading - state['heading'], math.tau)
        if abs(error) > CENTER_RAD:
            if change.turn:
                raise SkillError('object alignment did not converge')
            await self._change_view(
                plan, ViewChange(change.heading, change.stamp, change.epoch, state, True), index
            )
        elif ready and ready[1].confirmed:
            self._target_reference = (ready[0], ready[1].box)
            self.record('approach_preview', plan.revision, waypoint=waypoint.id, latency_s=ready[2])

    async def _first_projection(self, plan, start, previous_stamp, alignment):
        robot = self.skills.robot
        window = getattr(robot, 'capture_window', None)
        since = window.since(start) if self.continuous_search and window else None
        if since is not None:
            # Capture a new synchronized packet. Never reuse the earlier search image or range.
            packet = await self._current(robot.projection_frame(), plan)
            alignment.check_epoch(packet['epoch'])
            if (
                packet.get('cloud_start_stamp', 0) >= since
                and 0 <= packet.get('image_age_s', math.inf) <= 0.35
                and packet['cloud_stamp'] - previous_stamp >= 0.55
                and window.since(start) is not None
            ):
                self.record('capture_dwell_reused', plan.revision, cloud_stamp=packet['cloud_stamp'])
                return packet
        await self._current(asyncio.sleep(0.65), plan)
        return await self._current(robot.projection_frame(), plan)

    async def _sample_object(self, plan, target, previous_stamp, alignment):
        robot = self.skills.robot
        start = await self._current(self.skills._localized(moving=True), plan)
        verifier = self.verifier_for(target)
        verifier.reference = getattr(self, '_target_reference', None)
        preview_reference = verifier.reference if previous_stamp and alignment.allow_steps else None
        self._target_reference = None
        for i in range(4):
            if i:
                await self._current(asyncio.sleep(0.60), plan)
                start = await self._current(self.skills._localized(moving=True), plan)
                packet = await self._current(robot.projection_frame(), plan)
            else:
                packet = await self._first_projection(plan, start, previous_stamp, alignment)
            alignment.check_epoch(packet['epoch'])
            pose, ts = packet['pose'], packet['cloud_stamp']
            if ts - previous_stamp < 0.55:
                continue
            previous_stamp = ts
            qx, qy, qz, qw = pose['orientation_xyzw']
            capture_yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            if abs(math.remainder(capture_yaw - start['heading'], math.tau)) > 0.06:
                continue  # Queued image from before the turn.
            obs = Observation(
                base64.b64decode(packet['jpeg']),
                {},
                tuple(pose['position']),
                start['heading'],
                start['odom_epoch'],
                time.time(),
            )
            # Keep the original semantic decision while it is possible to
            # register this fresh image. Re-detect only at a new or lost view.
            hint = None
            from_preview = False
            if verifier.reference:
                prior, box = verifier.reference
                hint = register_box(prior, obs, box)
                if prior.jpeg == obs.jpeg:
                    continue
                from_preview = bool(hint and verifier.reference is preview_reference)
            if hint:
                detection = Detection(
                    True, hint, 'registered approach preview' if from_preview else 'registered search box'
                )
            else:
                detection = None
                if (
                    not i
                    and verifier.preview
                    and isinstance(self.model, Go2Vision)
                    and alignment.has_visual_bearing
                    and alignment.bearing is not None
                ):
                    detection = await self._current(verifier.preview(target, obs, alignment.bearing), plan)
                if detection and detection.confirmed:
                    verifier.reference = (obs, detection.box)
                    from_preview = True
                else:
                    detection = verifier.first(obs, await self._current(self.model.detect(target, obs), plan))
            state = await self._current(self.skills._localized(moving=True), plan)
            if (
                not 0 <= state['odom_stamp_s'] - ts <= 6
                or math.dist(state['position'], start['position']) > 0.04
                or math.dist(obs.pose, start['position']) > 0.04
                or abs(math.remainder(state['heading'] - start['heading'], math.tau)) > 0.05
            ):
                self.record(
                    'capture_retry', plan.revision, attempt=i + 1, reason='stationary capture pose changed'
                )
                verifier.reference = None
                continue
            image = self.memory.store_image(obs)
            stats = dict(
                target=target,
                fusion_mode=verifier.mode,
                box_1000=detection.box,
                cloud_stamp=ts,
                visual_check=detection.detail,
            )
            directory = getattr(self.memory, 'directory', None)
            if directory is not None:
                path = directory / 'observations' / f'{image}-{ts:.6f}.json'
                try:
                    path.write_text(
                        json.dumps({k: v for k, v in packet.items() if k != 'jpeg'}), encoding='utf8'
                    )
                    stats['cloud_file'] = path.name
                except OSError as exc:
                    self.record('cloud_log_error', plan.revision, reason=str(exc))
            try:
                if not detection.confirmed or not detection.box:
                    raise SkillError('target lost at observation point')
                alignment.check_bearing(detection.box, state)
            except SkillError as exc:
                self.record(
                    'approach_fix',
                    plan.revision,
                    reason=str(exc),
                    image=image,
                    skew_ms=packet['skew_ms'],
                    **stats,
                )
                change = alignment.consider(None, state, ts, sparse=True)
                if change:
                    self._aim_heading = change.heading
                    return change
                verifier.reference = None
                continue
            try:
                xy, n = verifier.locate(packet, detection.box, stats=stats)
            except GroundContradiction as exc:
                self._aim_heading = self._aim_xy = self._target_reference = None
                self.record(
                    'approach_fix',
                    plan.revision,
                    reason=str(exc),
                    image=image,
                    skew_ms=packet['skew_ms'],
                    **stats,
                )
                raise
            except WeakDepth as exc:
                self.record(
                    'approach_fix',
                    plan.revision,
                    reason=str(exc),
                    image=image,
                    skew_ms=packet['skew_ms'],
                    **stats,
                )
                if from_preview:
                    # Check the full scene before using a crop to request a closer view.
                    verifier.reference = None
                    continue
                change = alignment.consider(detection.box, state, ts, sparse=True)
                if change:
                    self._aim_heading = change.heading
                    return change
                continue
            except SkillError as exc:
                self.record(
                    'approach_fix',
                    plan.revision,
                    reason=str(exc),
                    image=image,
                    skew_ms=packet['skew_ms'],
                    **stats,
                )
                if hint:
                    verifier.reference = None
                continue
            m = await self._current(robot.local_map(), plan)
            if m['epoch'] != packet['epoch'] or not any(math.dist(p[:2], xy) < 0.20 for p in m['occupied']):
                raise SkillError('no matching obstacle in current odom map')
            self._aim_xy = xy
            self._aim_heading = target_bearing(state, xy, None)
            self.record(
                'approach_fix',
                plan.revision,
                target_xy=xy,
                returns=n,
                **stats,
                image=image,
                skew_ms=packet['skew_ms'],
                reason='stationary lidar',
            )
            epoch = 'static:' + packet['epoch']
            # Already in range on first sight, without a translation leg.
            if (
                alignment.allow_steps
                and abs(math.dist(state['position'][:2], xy) - self.standoff_m) <= STANDOFF_TOLERANCE_M
            ):
                state, _ = await self._face_target(plan, state, xy, ts, epoch)
            return xy, epoch, ts, state
        raise SkillError('no usable observation or supported approach direction')
