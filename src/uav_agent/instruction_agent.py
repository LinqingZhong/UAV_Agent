from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import math
import time
from collections import Counter, OrderedDict
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial

from .edge import EdgeAgent, PlanChanged
from .exploration import CandidateView, ExplorationMap
from .instructions import (
    EXPLORATION_SKILLS,
    MAP_SKILLS,
    SAVED_MAP_SKILLS,
    VISUAL_TARGET_SKILLS,
    InstructionModel,
    Step,
    parse_steps,
)
from .memory import MissionMemory
from .mission import Assignment, InstructionMission, PlanInbox, Waypoint, parse_bounds, point3
from .models import Detection
from .open_vocabulary import OpenVocabularyDetector
from .photo_range import PhotoRange, estimate_photo_range, horizontal_angle, photo_approach_distance
from .robot import Observation, RobotSkills, RobotUnavailable, SdkRobot, SkillError, UnconfirmedCorridor

# Match the precise EGO waypoint radius when carrying a target into the next leg.
PRECISE_ARRIVAL_M = 0.06


def approach_bearing(
    observation: Observation, box: tuple[int, int, int, int], field_of_view_deg: float
) -> float | None:
    left, top, right, bottom = box
    if max(right - left, bottom - top) > 420 or min(left, top, 1000 - right, 1000 - bottom) < 25:
        return None
    return observation.heading + horizontal_angle(box, field_of_view_deg)


class InstructionAgent(EdgeAgent):
    """Execute an interpreted instruction with locally generated views and the existing SDK skills."""

    exploration_type = ExplorationMap
    initial_rear_view = True
    observation_attempts = 2

    def __init__(
        self,
        skills: RobotSkills,
        model: InstructionModel,
        inbox: PlanInbox,
        memory: MissionMemory,
        *,
        trace_views: bool = False,
        open_detector: OpenVocabularyDetector | None = None,
    ):
        super().__init__(skills, model, inbox, memory)
        self.exploration = self.exploration_type(self.mission, skills.profile.camera_horizontal_fov_deg)
        self._profile_mission = self.mission
        self.map_area_call: dict | None = None
        self.steps: tuple[Step, ...] = ()
        self.results: list[dict] = []
        self.captures: list[dict] = []
        self.actions = 0
        self._continuous_actions = 0
        self._frontier_passed_cells: set[tuple[int, int]] = set()
        self._step_waypoints: dict[int, Waypoint] = {}
        self._step_origins: dict[int, tuple[float, float]] = {}
        self._view_failures = 0
        self._current_attempts: Counter[str] = Counter()
        self._exploration_step: int | None = None
        self._continuous_map_key: tuple | None = None
        self._exploration_limit = self.mission.max_actions
        self._captures_before = 0
        self._search_height: float | None = None
        self._initial_search_scan_done = False
        self._return_route: list[tuple[float, float, float]] = []
        self._view_frames: dict[tuple, dict] = {}
        self._photo_references: dict[int, dict] = {}
        self._range_references: dict[int, list[dict]] = {}
        self._photo_ranges: dict[int, PhotoRange] = {}
        self._approach_targets: dict[int, dict] = {}
        self._approach_failures: Counter[tuple[int, str]] = Counter()
        self._recall_attempted: set[int] = set()
        self._semantic_checks: set[tuple[str, str]] = set()
        self._semantic_attempts: Counter[str] = Counter()
        self._semantic_index: asyncio.Task | None = None
        self._return_reason: str | None = None
        self._deferred_map_save: int | None = None
        self._failed_step: int | None = None
        self.open_detector = open_detector
        self._detector_misses: Counter[tuple[str, str | None, bool]] = Counter()
        self._visual_checks: OrderedDict[tuple, Detection] = OrderedDict()
        self.view_traces: list[dict] | None = [] if trace_views else None

    def _mission_started(self) -> dict:
        return {'instruction': self.mission.instruction}

    def report(self, *, recent: int = 6) -> dict:
        return {
            **super().report(recent=recent),
            'instruction': self.mission.instruction,
            'steps': [asdict(step) for step in self.steps],
            'results': self.results,
            'captures': self.captures,
            'exploration_actions': self.actions + self._continuous_actions,
            'saved_map': self.skills.maps.summary() if self.skills.maps else None,
            **({'map_area': self.map_area_call} if self.map_area_call else {}),
        }

    def _mapping_mission(self, bounds: int | dict | None) -> InstructionMission:
        mission = self._profile_mission
        if bounds is None:
            if mission.map_limited:
                raise SkillError('请指定建图范围，或明确选择全局建图（bounds: 0）')
            lower, upper = mission.lower, mission.upper
        elif bounds == 0:
            lower = upper = None
        else:
            z = None if mission.map_limited else (mission.lower[2], mission.upper[2])
            lower, upper = parse_bounds(bounds, inherited_z=z)
            if any(hi - lo > 25 for lo, hi in zip(lower, upper)):
                raise ValueError('instruction mission bounds span at most 25 m per axis')
        return replace(
            mission, lower=lower, upper=upper, exploration_strategy='frontier', require_observed_free=True
        )

    async def compile(self) -> tuple[Step, ...]:
        steps = parse_steps(await self.model.compile_instruction(self.mission.instruction))
        mission = self._profile_mission
        map_area_call = None
        if any(step.skill == 'map_area' for step in steps):
            if len(steps) != 1:
                raise SkillError('map_area 已包含保存、返航和降落，请作为一条建图任务发送')
            call = steps[0]
            mission = self._mapping_mission(call.bounds)
            if not mission.contains((0, 0, 0)) or not mission.contains((0, 0, mission.takeoff_height)):
                raise SkillError('建图范围必须包含起飞位置和起飞高度')
            map_area_call = dict(
                skill='map_area',
                map_name=call.map_name,
                bounds=0 if mission.map_limited else dict(min_m=mission.lower, max_m=mission.upper),
            )
            steps = (
                Step('start_mapping'),
                Step('continuous_survey'),
                Step('save_map', map_name=call.map_name),
                Step('return_home'),
                Step('land'),
            )
        if any(step.skill == 'continuous_survey' for step in steps) and (
            (map_area_call is None and mission.map_limited) or mission.exploration_strategy != 'frontier'
        ):
            raise SkillError('持续探索需要配置飞行边界并使用 frontier 策略')
        planned_maps = set()
        for step in steps:
            if step.skill in SAVED_MAP_SKILLS:
                if self.skills.maps is None:
                    raise SkillError('map skills require saved_maps.directory in the mission configuration')
                self.skills.require('map3d')
                if step.skill != 'start_mapping':
                    name = self.skills.maps.name(step.map_name)
                    self.skills.maps.validate_name(
                        step.map_name, exists=step.skill == 'load_map' and name not in planned_maps
                    )
                    if step.skill == 'save_map':
                        planned_maps.add(name)
            if step.skill in EXPLORATION_SKILLS:
                self.skills.require('map3d')
            if step.skill in ('takeoff', 'land'):
                self.skills.require('flight')
            if step.skill == 'move' and math.hypot(*step.offset) > mission.max_leg_m:
                raise SkillError('the requested move exceeds the configured maximum leg')
        heights = {step.height_m for step in steps if step.skill == 'takeoff' and step.height_m is not None}
        if (mission.initial_search_scan and 'flight' in self.skills.profile.capabilities
                and any(step.skill in VISUAL_TARGET_SKILLS for step in steps)
                and mission.max_actions < 2 * self._initial_scan_sectors()):
            raise SkillError('exploration.max_actions is too small for the initial 360-degree search scan')
        if len(heights) > 1:
            raise SkillError('the instruction requests conflicting takeoff heights')
        if heights:
            (height,) = heights
            if not mission.contains((0, 0, height)):
                raise SkillError('the requested takeoff height is outside the mission bounds')
            mission = replace(mission, takeoff_height=height)
        self.mission = self.skills.mission = mission
        self.skills.limit_global_survey_height = map_area_call is not None and mission.map_limited
        if isinstance(self.skills.robot, SdkRobot):
            self.skills.robot.include_free = mission.require_observed_free
        elif configure := getattr(self.skills.robot, 'configure_mission', None):
            configure(mission)
        self.map_area_call = map_area_call
        self.steps = steps
        return self.steps

    async def _choose_view(
        self,
        plan: Assignment,
        views: list[CandidateView],
        objective: str,
        trace: dict | None = None,
        *,
        ranked_only: bool = False,
    ) -> CandidateView:
        if len(views) == 1:
            candidate, source = views[0], 'only_eligible'
        elif ranked_only:
            candidate, source = views[0], 'frontier_priority'
        else:
            choices = [view.context() for view in views]
            context = {
                'instruction': self.mission.instruction,
                'explored_views': len(self.exploration.looked),
                'estimated_visible_cells': len(self.exploration.seen),
                'semantic_sightings': self.memory.semantic_sightings(
                    self.device, self.skills.frame.epoch, limit=6
                ),
                'recent': self.memory.context(self.device, 3)['recent'],
            }
            if self.skills.maps is not None:
                context['saved_map'] = self.skills.maps.summary()
            try:
                selected = await self._current(self.model.select(objective, choices, context), plan)
                candidate = next((view for view in views if view.waypoint.id == selected), None)
                if candidate is None:
                    raise ValueError('model selected a view outside the current candidates')
                source = 'edge_model'
            except ValueError:
                candidate, source = views[0], 'nearest_available'
        self.record(
            'view_selected',
            plan.revision,
            source=source,
            candidate_count=len(views),
            candidate_distances_m=[round(view.distance_m, 2) for view in views],
            **candidate.context(),
        )
        if trace is not None:
            trace.update(selected=candidate.waypoint.id, selected_source=source)
        return candidate

    async def _describe(self, plan: Assignment, question: str, id_: str) -> dict:
        observation = await self._current(self.skills.observe(), plan)
        image_id = self.memory.store_image(observation)
        description = await self._current(self.model.describe(question, observation), plan)
        description = description.strip()[:380]
        if not description:
            raise SkillError('visual inspection returned no description')
        capture = {
            'waypoint': id_,
            'image': image_id,
            'description': description,
            'observer_pose_m': observation.pose,
            'heading_rad': observation.heading,
            'camera_stamp_s': observation.camera_stamp,
        }
        self.captures.append(capture)
        self.record('scene_observed', plan.revision, **capture)
        return capture

    def _save_photo(self, plan: Assignment, step: Step, index: int) -> dict:
        self._assert_current(plan)
        evidence = self.evidence[-1]
        subject = step.required_text or step.text
        path = self.memory.save_photo(index, subject, evidence['image'])
        photo = {
            'file': path,
            'target': step.text,
            'required_text': step.required_text,
            'approach_requested': step.approach,
            **evidence,
        }
        reference = self._photo_references.get(index)
        if reference:
            photo['first_view_image'] = reference['image']
            photo['relative_extent'] = round(self._photo_extent(evidence) / self._photo_extent(reference), 3)
        measured = self._photo_ranges.get(index)
        if measured:
            photo['subject_range_m'] = round(measured.estimate_m, 2)
            photo['subject_range_interval_m'] = [round(measured.lower_m, 2), round(measured.upper_m, 2)]
            photo['approach_range_source'] = measured.source
        self.captures.append(photo)
        self.record('photo_saved', plan.revision, **photo)
        return {'status': 'completed', 'photo': photo}

    @staticmethod
    def _photo_extent(view: dict) -> int:
        x1, y1, x2, y2 = view['box_1000']
        return max(x2 - x1, y2 - y1)

    def _subject_is_ready(self, plan: Assignment, step: Step, index: int) -> bool:
        current = self.evidence[-1]
        if current.get('box_1000'):
            sighting = self._remember_sighting(step, current)
            if step.approach:
                self._lock_approach_target(plan, step, index, sighting)
        if not step.approach:
            return True
        if not current.get('box_1000'):
            return False
        limits = self.mission.photo_range_m
        reference = self._photo_references.get(index)
        if reference is None:
            self._photo_references[index] = current
            self.record('photo_approach_reference', plan.revision, step=index + 1, **current)

        measured = None
        range_reference = None
        if self.mission.photo_range_source == 'aligned_depth':
            depth = current.get('subject_depth_m')
            if depth is not None:
                measured = PhotoRange(depth, depth, depth, 'aligned_depth')
        else:
            references = self._range_references.setdefault(index, [])
            for view in references:
                measured = estimate_photo_range(view, current, self.skills.profile.camera_horizontal_fov_deg)
                if measured is not None:
                    range_reference = view
                    break
            left, top, right, bottom = current['box_1000']
            if min(left, top, 1000 - right, 1000 - bottom) >= 25 and all(
                view['image'] != current['image'] for view in references
            ):
                references.append(current)
                # Preserve the first sighting and retain recent baselines after a detour or reframe.
                if len(references) > 12:
                    del references[1]
        if measured:
            self._photo_ranges[index] = measured
        else:
            self._photo_ranges.pop(index, None)
        accepted = measured is not None and measured.within(limits)
        event = 'photo_distance_checked' if step.skill == 'photograph_object' else 'target_distance_checked'
        self.record(
            event,
            plan.revision,
            step=index + 1,
            image=current['image'],
            estimate=asdict(measured) if measured else None,
            target_interval_m=limits,
            accepted=accepted,
            range_reference_image=range_reference['image'] if range_reference else None,
        )
        if reference is None and not accepted:
            self._exploration_limit = min(self.mission.max_actions, self._exploration_limit + 8)
        return accepted

    def _lock_approach_target(self, plan: Assignment, step: Step, index: int, sighting: dict) -> None:
        if index not in self._approach_targets:
            self.record('approach_target_locked', plan.revision, target=step.text, image=sighting['image'])
        self._approach_targets[index] = sighting
        self._approach_failures[index, 'lost'] = 0

    def _locked_target_unavailable(self, plan: Assignment, step: Step, reason: str, captures_before: int) -> dict:
        self.record('approach_target_unavailable', plan.revision, target=step.text, reason=reason)
        return {**self._exploration_result(step, reason, captures_before),
                'target': step.text, 'target_confirmed': True}

    def _remember_view(self, look: tuple, id_: str, target: str) -> None:
        observed = self.memory.latest_observation(self.device, id_, target)
        if observed:
            self._view_frames[look] = observed

    def _subject_bearing(self, look: tuple, step: Step) -> float | None:
        observed = self._view_frames.get(look)
        if not observed or observed.get('target') != step.text or time.time() - observed['observed_at_s'] > 3:
            return None
        box = observed.get('box_1000')
        if not box:
            return None
        confirmed_subject = step.approach and observed.get('confirmed')
        needs_reframe = observed.get('reframe')
        if not (confirmed_subject or needs_reframe):
            return None
        return math.remainder(self._observed_bearing(observed) - math.degrees(self.skills.frame.heading), 360)

    def _observed_bearing(self, observed: dict, *, recenter_edge: bool = False) -> float:
        box = observed['box_1000']
        offset = horizontal_angle(box, self.skills.profile.camera_horizontal_fov_deg)
        bearing = math.degrees(observed['heading_rad'] + offset)
        if recenter_edge and (box[0] < 25 or box[2] > 975):
            bearing += 12 if box[0] < 25 else -12
        return math.remainder(bearing, 360)

    def _remember_sighting(self, step: Step, observed: dict, *, confirmed: bool = True) -> dict:
        target = step.required_text or step.text
        bearing = self._observed_bearing(observed, recenter_edge=not confirmed)
        sighting = {
            'target': target,
            'image': observed['image'],
            'observer_pose_m': observed['observer_pose_m'],
            'bearing_deg': bearing,
            'heading_rad': observed['heading_rad'],
            'confirmed': confirmed,
            'box_1000': observed['box_1000'],
            'subject_depth_m': observed.get('subject_depth_m'),
            'observed_at_s': observed['observed_at_s'],
        }
        if self.skills.frame.epoch is not None:
            self.memory.remember_sighting(self.device, self.skills.frame.epoch, target, sighting)
        return sighting

    async def _recall_visual_target(self, plan: Assignment, step: Step) -> dict | None:
        epoch = self.skills.frame.epoch
        if epoch is None:
            return None
        target = step.required_text or step.text
        matches = self.memory.semantic_sightings(self.device, epoch, target)
        if not matches and self._semantic_index is not None:
            await self._semantic_index
            matches = self.memory.semantic_sightings(self.device, epoch, target)
        if matches:
            return matches[0]
        hints = self.memory.semantic_sightings(self.device, epoch, target, confirmed_only=False, limit=1)
        if hints:
            return hints[0]
        frames = [
            frame for frame in self.memory.observation_frames(self.device) if frame.get('odom_epoch') == epoch
        ]
        for frame in frames[:6] + frames[-6:]:
            sighting = await self._index_visual_target(plan, step, frame)
            if sighting is not None:
                return sighting
        return None

    async def _index_visual_target(self, plan: Assignment, step: Step, frame: dict) -> dict | None:
        target = step.required_text or step.text
        key = target, frame['image']
        if key in self._semantic_checks:
            return None
        self._semantic_checks.add(key)
        self._semantic_attempts[target] += 1
        observation = Observation(
            self.memory.load_image(frame['image']),
            {},
            tuple(frame['observer_pose_m']),
            frame['heading_rad'],
            frame['odom_epoch'],
            frame['observed_at_s'],
        )
        detector = self._visual_detector(step, index_only=True)
        result = await self._current(detector(step.text, observation), plan)
        if result.box and (result.confirmed or result.reframe):
            return self._remember_sighting(
                step, {**frame, 'box_1000': result.box, 'subject_depth_m': None}, confirmed=result.confirmed
            )
        return None

    async def _index_upcoming_target(self, plan: Assignment, look: tuple, index: int) -> None:
        epoch = self.skills.frame.epoch
        frame = self._view_frames.get(look)
        if epoch is None or not frame:
            return
        upcoming = []
        for step in self.steps[index + 1 :]:
            target = step.required_text or step.text
            if (
                step.skill in VISUAL_TARGET_SKILLS
                and (target, frame['image']) not in self._semantic_checks
                and not self.memory.semantic_sightings(self.device, epoch, target, limit=1)
            ):
                upcoming.append(step)
        if upcoming:
            step = min(upcoming, key=lambda item: self._semantic_attempts[item.required_text or item.text])
            try:
                sighting = await self._index_visual_target(plan, step, frame)
                if sighting:
                    event = 'semantic_sighting_indexed' if sighting['confirmed'] else 'semantic_hint_indexed'
                    self.record(event, plan.revision, **sighting)
            except PlanChanged:
                return
            except (SkillError, OSError, ValueError) as exc:
                self.record('semantic_index_unavailable', plan.revision, error=str(exc)[:240])

    async def _revisit_visual_sighting(self, plan: Assignment, sighting: dict, index: int) -> bool:
        frame = self.skills.frame
        state = await self._current(self.skills.get_state(), plan)
        current = frame.to_local(self.skills.navigation_position(state))
        viewpoint = frame.to_local(point3(sighting['observer_pose_m'], 'semantic viewpoint'))
        yaw = math.remainder(sighting['bearing_deg'] - math.degrees(frame.heading), 360)
        ego = state.get('backend') == 'ego_planner'
        self.record('target_recalled', plan.revision, **sighting)
        try:
            if not ego and math.dist(current, viewpoint) > self.mission.max_leg_m:
                candidates = [(math.dist(point, viewpoint), i) for i, point in enumerate(self._return_route)]
                distance, stop = min(candidates, default=(math.inf, 0))
                if distance > 0.35:
                    return False  # No recorded route back to this viewpoint yet.
                await self._follow_return_route(plan, stop)
                current = frame.to_local(self.skills.navigation_position(self.last_state))
            turn_only = math.dist(current, viewpoint) <= 0.22
            await self._navigate_waypoint(
                plan,
                Waypoint(f'recall_{index + 1}', current if turn_only else viewpoint, yaw),
                turn_only=turn_only,
                view_pose=True,
                returning=ego and not turn_only,
            )
            return True
        except RobotUnavailable:
            raise
        except SkillError as exc:
            self.record(
                'recall_revisit_unavailable', plan.revision, target=sighting['target'], error=str(exc)[:240]
            )
            return False

    async def _skip_cached_bearing(self, plan: Assignment, view: CandidateView, step: Step, detector) -> bool:
        key = view.cell, view.orientation
        cached = self._view_frames.get(key)
        if (
            step.skill != 'photograph_object'
            or view.orientation is None
            or not cached
            or cached.get('odom_epoch') != self.skills.frame.epoch
            or time.time() - cached['observed_at_s'] > 120
            or math.dist(self.last_state['position'], cached['observer_pose_m']) > 0.22
        ):
            return False
        jpeg = self.memory.load_image(cached['image'])
        observation = Observation(
            jpeg,
            {},
            tuple(cached['observer_pose_m']),
            cached['heading_rad'],
            self.last_state['odom_epoch'],
            cached['observed_at_s'],
        )
        decision = await self._current(detector(step.text, observation), plan)
        if decision.confirmed or decision.uncertain or decision.box:
            return False
        self.exploration.looked.add(key)
        self.record(
            'cached_view_checked',
            plan.revision,
            waypoint=view.waypoint.id,
            image=cached['image'],
            target=step.text,
        )
        return True

    async def _try_reframe(self, plan: Assignment, step: Step, id_: str, detector) -> bool:
        observed = self.memory.latest_observation(self.device, id_, step.text)
        if not observed or not observed.get('reframe') or self.actions >= self._exploration_limit:
            return False
        box = observed.get('box_1000')
        pitch = self.last_state.get('gimbal_pitch')
        if not box:
            return False
        if abs((box[0] + box[2]) / 2 - 500) > 250:
            frame = self.skills.frame
            aim = math.remainder(
                self._observed_bearing(observed, recenter_edge=True) - math.degrees(frame.heading), 360
            )
            position = frame.to_local(self.skills.navigation_position(self.last_state))
            self._remember_sighting(step, observed, confirmed=False)
            self.actions += 1
            await self._navigate_waypoint(
                plan, Waypoint(id_ + '_frame', position, aim), turn_only=True, view_pose=True
            )
            return await self._inspect_visual_target(plan, id_, step, detector)
        if 'gimbal' not in self.skills.profile.capabilities or pitch is None:
            return False
        top_cut = box[1] < 25
        bottom_cut = box[3] > 975
        if top_cut == bottom_cut:
            return False
        current_pitch = pitch
        try:
            for _ in range(2):
                adjusted = min(
                    math.radians(45),
                    max(math.radians(-20), current_pitch + math.radians(10 if bottom_cut else -10)),
                )
                if abs(adjusted - current_pitch) < math.radians(3) or self.actions >= self._exploration_limit:
                    break
                self.actions += 1
                self.record('camera_reframing', plan.revision, waypoint=id_, pitch_rad=adjusted)
                current_pitch = adjusted
                await self._finish_dispatch(self.skills.aim_camera(adjusted))
                self._assert_current(plan)
                await self._current(asyncio.sleep(0.35), plan)
                if await self._inspect_visual_target(plan, id_, step, detector):
                    return True
                newest = (self.memory.latest_observation(self.device, id_, step.text) or {}).get('box_1000')
                if not newest or (newest[1] < 25) != top_cut or (newest[3] > 975) != bottom_cut:
                    break
            return False
        finally:
            if current_pitch != pitch:
                await self._finish_dispatch(self.skills.aim_camera(pitch))

    async def _preview_photo(self, plan: Assignment, step: Step, detector):
        try:
            observation = await self._current(self.skills.observe(), plan)
        except RobotUnavailable:
            raise
        except SkillError:
            return None
        loop = asyncio.get_running_loop()
        started = loop.time()
        result = await self._current(detector(step.text, observation), plan)
        return observation, result, loop.time() - started

    async def _frame_photo(
        self,
        target: str,
        observation: Observation,
        *,
        required_text: str,
        approach: bool,
        require_full_outline: bool = True,
        index_only: bool = False,
    ) -> Detection:
        options = {} if require_full_outline else {'require_full_outline': False}
        verify = partial(
            self.model.frame_object,
            target,
            observation,
            required_text=required_text,
            approach=approach,
            **options,
        )
        return await self._verify_observation(
            (target, required_text, approach, require_full_outline),
            observation,
            verify,
            index_only=index_only,
        )

    async def _detect_target(
        self, target: str, observation: Observation, *, index_only: bool = False
    ) -> Detection:
        return await self._verify_observation(
            (target, None, False),
            observation,
            partial(self.model.detect, target, observation),
            index_only=index_only,
        )

    def _visual_detector(self, step: Step, *, index_only: bool = False):
        if step.skill == 'photograph_object' or step.required_text:
            return partial(
                self._frame_photo,
                required_text=step.required_text,
                approach=step.approach or index_only,
                require_full_outline=step.require_full_outline,
                index_only=index_only,
            )
        return partial(self._detect_target, index_only=index_only)

    async def _inspect_visual_target(
        self, plan: Assignment, view_id: str, step: Step, detector, *, prechecked=None
    ) -> bool:
        return await self._inspect(
            plan,
            view_id,
            step.text,
            detector=detector,
            prechecked=prechecked,
            confirm_frames=1 if step.skill == 'photograph_object' else 2,
        )

    async def _verify_observation(
        self, subject, observation: Observation, verify, *, index_only: bool = False
    ) -> Detection:
        if self.open_detector is None:
            return await verify()
        key = subject, observation.epoch, hashlib.sha256(observation.jpeg).digest()
        if key in self._visual_checks:
            self._visual_checks.move_to_end(key)
            return self._visual_checks[key]
        result = await self._verify_candidates(subject, observation, verify, index_only=index_only)
        if result.confirmed or not index_only:
            self._visual_checks[key] = result
            if len(self._visual_checks) > 32:
                self._visual_checks.popitem(last=False)
        return result

    async def _verify_candidates(
        self, subject, observation: Observation, verify, *, index_only: bool
    ) -> Detection:
        target = subject[0]
        unresolved = Detection(False, detail='no verified open-vocabulary candidate', uncertain=True)
        try:
            candidates = await self.open_detector.detect(target, observation)
        except (OSError, RuntimeError, ValueError) as exc:
            self.record('open_detection_unavailable', target=target, error=str(exc)[:160])
            return unresolved if index_only else await verify()
        self.record('open_detection_result', target=target, candidate_count=len(candidates),
                    camera_stamp_s=observation.camera_stamp, index_only=index_only)
        reframe = None
        edge_candidate = next(
            (candidate for candidate in candidates if candidate.score >= 0.25 and candidate.near_image_edge),
            None,
        )
        edge_hint = None
        if edge_candidate is not None:
            edge_hint = Detection(
                False,
                edge_candidate.box,
                'object candidate touches the image edge',
                uncertain=True,
                reframe=True,
            )
        for candidate in candidates[: 1 if index_only else 2]:
            self.record(
                'open_detection_candidate',
                target=target,
                label=candidate.label,
                box=candidate.box,
                score=round(candidate.score, 3),
                camera_stamp_s=observation.camera_stamp,
                index_only=index_only,
            )
            result = await verify(suggested_box=candidate.box)
            if result.confirmed:
                self._detector_misses.pop(subject, None)
                return result
            if reframe is None and result.reframe:
                reframe = result
        if index_only:
            return edge_hint or reframe or unresolved
        if reframe is not None or edge_hint is not None:
            return reframe or edge_hint
        self._detector_misses[subject] += 1
        if self._detector_misses[subject] % 3 != 1:
            return unresolved
        return await verify()

    async def _navigate_view(
        self, plan: Assignment, view: CandidateView, step: Step, detector, *, subject_approach=False
    ):
        photo = None
        observed = None
        redirected = False
        retry_at = 0.0
        sampling: Counter[str] = Counter()
        field_of_view = self.skills.profile.camera_horizontal_fov_deg
        leg_start = self.last_state.get('position')
        can_redirect = (
            not subject_approach
            and step.approach
            and not step.required_text
            and view.orientation is None
            and callable(getattr(self.skills.robot, 'replace_goal', None))
            and self.last_state.get('backend') == 'ego_planner'
        )

        def on_approach():
            nonlocal photo
            photo = asyncio.create_task(self._preview_photo(plan, step, detector))

        async def sample_while_moving():
            nonlocal observed
            previous_stamp = None
            previous_hit = None
            while not redirected:
                try:
                    observation = await self._current(self.skills.observe(in_flight=True), plan)
                except SkillError:
                    sampling['observation_rejections'] += 1
                    await asyncio.sleep(0.18)
                    continue
                stamp = observation.camera_stamp
                if stamp is not None and stamp != previous_stamp:
                    sampling['distinct_frames'] += 1
                    previous_stamp = stamp
                    if self.open_detector is not None:
                        try:
                            candidates = await self._current(
                                self.open_detector.detect(step.text, observation), plan
                            )
                        except (OSError, RuntimeError, ValueError) as exc:
                            self.record(
                                'open_detection_unavailable',
                                plan.revision,
                                target=step.text,
                                error=str(exc)[:160],
                            )
                            return
                        detection = Detection(False)
                        candidate = candidates[0] if candidates else None
                        bearing = None
                        if candidate is None:
                            sampling['detector_misses'] += 1
                        elif candidate.score < 0.35:
                            sampling['below_steering_confidence'] += 1
                        else:
                            bearing = approach_bearing(observation, candidate.box, field_of_view)
                            if bearing is None:
                                sampling['boxes_unsuitable_for_approach'] += 1
                        if bearing is None:
                            previous_hit = None
                        else:
                            sampling['eligible_boxes'] += 1
                            if previous_hit is not None:
                                prior_stamp, prior_epoch, prior_bearing = previous_hit
                                if (
                                    prior_epoch == observation.epoch
                                    and 0 < stamp - prior_stamp <= 1.5
                                    and abs(math.remainder(bearing - prior_bearing, math.tau))
                                    <= math.radians(18)
                                ):
                                    detection = Detection(
                                        True, candidate.box, 'consistent open-vocabulary candidates'
                                    )
                                    sampling['agreed_bearings'] += 1
                                    self.record(
                                        'open_detection_track',
                                        plan.revision,
                                        target=step.text,
                                        camera_stamp_s=stamp,
                                        previous_camera_stamp_s=prior_stamp,
                                        score=round(candidate.score, 3),
                                        box=candidate.box,
                                    )
                            previous_hit = stamp, observation.epoch, bearing
                    else:
                        detect = getattr(self.model, 'locate_in_flight', detector)
                        detection = await self._current(detect(step.text, observation), plan)
                    observed = observation, detection
                await asyncio.sleep(0.18)

        def redirect(state, active_position):
            nonlocal observed, retry_at
            clock = asyncio.get_running_loop()
            if observed is None or redirected or clock.time() < retry_at:
                return None
            position = point3(state['position'], 'in-flight position')
            if leg_start is None or math.dist(position, leg_start) < 0.12:
                return None
            observation, detection = observed
            observed = None
            if (
                not detection.confirmed
                or not detection.box
                or observation.epoch != state.get('odom_epoch')
                or clock.time() - observation.metadata['received_monotonic_s'] > 2.5
            ):
                return None
            bearing = approach_bearing(observation, detection.box, field_of_view)
            if bearing is None:
                return None
            leg = min(0.65, self.mission.max_leg_m)
            target = (
                position[0] + leg * math.cos(bearing),
                position[1] + leg * math.sin(bearing),
                active_position[2],
            )
            if math.dist(target, active_position) < 0.30:
                return None
            frame = self.skills.frame
            offset = frame.to_local(target)
            if not self.exploration.contains_view(offset):
                return None
            retry_at = clock.time() + 0.65
            sampling['steering_proposals'] += 1
            return Waypoint(
                view.waypoint.id + '_visual', offset, math.degrees(bearing - frame.heading)
            ), observation

        def on_redirect():
            nonlocal redirected
            redirected = True

        sampler = asyncio.create_task(sample_while_moving()) if can_redirect else None
        try:
            preview_arrival = (
                step.skill == 'photograph_object' and not step.approach and view.orientation is None
            )
            await self._navigate_waypoint(
                plan,
                view.waypoint,
                turn_only=view.orientation is not None,
                on_approach=on_approach if preview_arrival else None,
                view_pose=detector is not None,
                view_height_tolerance_m=0.06 if subject_approach else 0.15,
                redirect=redirect if sampler else None,
                on_redirect=on_redirect if sampler else None,
            )
            if photo is not None:
                preview = await photo
                if preview:
                    observation, detection, _ = preview
                    at_arrival = math.dist(observation.pose, self.last_state['position']) < 0.12
                    aligned = abs(
                        math.remainder(observation.heading - self.last_state['heading'], 2 * math.pi)
                    ) < math.radians(8)
                    if at_arrival and aligned and (detection.confirmed or not detection.uncertain):
                        return preview
            return None
        finally:
            if sampler is not None:
                sampler.cancel()
                await asyncio.gather(sampler, return_exceptions=True)
                if self.open_detector is not None:
                    self.record(
                        'in_flight_vision_summary',
                        plan.revision,
                        waypoint=view.waypoint.id,
                        steering_accepted=redirected,
                        **sampling,
                    )
            if photo is not None:
                if not photo.done():
                    photo.cancel()
                await asyncio.gather(photo, return_exceptions=True)

    async def _frontier_successor(
        self, waypoint: Waypoint, state: dict, height: float, endpoint_margin_m: float
    ) -> tuple[Waypoint, dict] | None:
        if (self.mission.return_time_reserve_s > 0
                and self.deadline - asyncio.get_running_loop().time() <= self.mission.return_time_reserve_s):
            return None
        if self.skills.motion_battery(state) <= self.skills.profile.return_battery_threshold + 1e-7:
            return None
        if self.skills.maps.capture.stop_reason:
            return None
        local_map = await self.skills.read_map()
        if (
            local_map.get('status') != 'ready'
            or local_map.get('free_status') != 'ready'
            or local_map.get('frame_id') != state['odom_frame']
            or (local_map.get('epoch'), local_map.get('free_voxel_m', local_map.get('voxel_m')))
            != self._continuous_map_key
        ):
            return None
        scout = deepcopy(self.exploration)
        scout.visited.update(self._frontier_passed_cells)
        scout.visited.add(scout.cell(waypoint.offset))
        frame = self.skills.frame
        expected = {**state, 'position': list(frame.to_world(waypoint.offset))}
        views = await asyncio.to_thread(
            scout.candidates, frame, expected, local_map, height,
            continuous=True, endpoint_margin_m=endpoint_margin_m,
        )
        # The accumulated slice comes from the received map. The predicted pose only ranks its viewpoints.
        self.exploration.frontier = scout.frontier
        self.exploration.frontier_groups = scout.frontier_groups
        self.exploration.frontier_unknown_cells = scout.frontier_unknown_cells
        # Lookahead runs before the active goal is reached. Rank the next leg from that
        # goal, not from the earlier live pose (which can still be more than max_leg_m
        # from a valid successor). The dispatch path still rechecks live speed, range,
        # map freshness and the complete corridor before it queues any command.
        try:
            velocity = point3(state.get('linear_velocity'), 'velocity')
        except ValueError:
            return None
        speed = math.hypot(*velocity[:2])
        if speed < 0.10:
            return None
        origin = frame.to_world(waypoint.offset)
        for view in views:
            if view.transit:
                continue
            target = frame.to_world(view.waypoint.offset)
            distance = math.dist(origin, target)
            forward = sum(v * (b - a) for v, a, b in zip(velocity[:2], origin[:2], target[:2]))
            if distance > 0 and forward >= 0.6 * speed * distance:
                return view.waypoint, local_map
        return None

    def _record_frontier_passage(self, waypoint: Waypoint, state: dict) -> None:
        position = self.skills.frame.to_local(self.skills.navigation_position(state))
        self._remember_return_waypoint(position)
        self._frontier_passed_cells.add(self.exploration.cell(waypoint.offset))
        self._continuous_actions += 1

    def _save_frontier_diagnostic(self, local_map: dict, height: float, endpoint_margin_m: float,
                                  retry_state: dict) -> dict:
        """Keep replay evidence on the host; the streamed event carries only its small reference."""
        try:
            exploration = self.exploration
            snapshot = dict(
                format='frontier-diagnostic-v1', complete=True,
                captured_monotonic_s=time.monotonic(),
                mission=asdict(self.mission), frame=asdict(self.skills.frame),
                state={**self.last_state, 'position': list(self.skills.navigation_position(self.last_state))},
                local_map=local_map, search_height_m=height, endpoint_margin_m=endpoint_margin_m,
                camera_horizontal_fov_deg=exploration.camera_horizontal_fov_deg,
                frontier=dict(voxel=exploration.frontier.voxel, key=exploration.frontier._key,
                              free=sorted(exploration.frontier.free), occupied=sorted(exploration.frontier.occupied)),
                exploration={name: sorted(getattr(exploration, name)) for name in (
                    'visited', 'looked', 'failed_looks', 'unreachable', 'seen', 'scanned_sectors',
                    'attempted_frontier_legs')},
                retry_state=retry_state,
            )
            for name in ('retry_after', 'observed_neighbors', 'failed_frontier_legs'):
                snapshot['exploration'][name] = sorted(getattr(exploration, name).items())
            raw = json.dumps(snapshot, separators=(',', ':'), allow_nan=False).encode('utf-8')
            if len(raw) > 8 * 1024 * 1024:
                return dict(status='omitted', complete=False, reason='snapshot_exceeds_8_mib', bytes=len(raw))
            checksum = hashlib.sha256(raw).hexdigest()
            relative = f'diagnostics/frontier-{checksum[:20]}.json.gz'
            path = self.memory.directory / relative
            path.parent.mkdir(exist_ok=True)
            compressed = gzip.compress(raw, compresslevel=1, mtime=0)
            path.write_bytes(compressed)
            return dict(status='saved', complete=True, path=relative, json_sha256=checksum,
                        bytes=len(compressed), json_bytes=len(raw))
        except (OSError, TypeError, ValueError) as exc:
            # Evidence collection must never prevent return or landing.
            return dict(status='unavailable', complete=False, error=str(exc)[:200])

    async def _explore_continuously(self, plan: Assignment) -> dict:
        frame = self.skills.frame
        height = None
        error = None
        empty_scans = duplicate_scans = 0
        last_empty_stamp = None
        robot = self.skills.robot
        enable_transit = self.mission.continuous_transit
        if enable_transit is None:
            enable_transit = self.mission.map_limited
        transit = bool(
            self.map_area_call and enable_transit
            and isinstance(robot, SdkRobot) and await self._current(robot.supports_transit(), plan)
        )
        endpoint_margin_m = 0.20 if transit and not self.mission.map_limited else 0.0
        settled_for_finish = False
        self._frontier_passed_cells.clear()
        corridor_rechecks = Counter()
        pending_rechecks = {}
        exhausted_rechecks = set()

        while True:
            try:
                if not self.skills.flight_owned:
                    await self._current(self.skills.verify_map(), plan)
                    await self._takeoff_if_needed(plan)
                    frame = self.skills.frame
                self.last_state = await self._current(self.skills.get_state(), plan)
                remaining = self.deadline - asyncio.get_running_loop().time()
                if 0 < self.mission.return_time_reserve_s and remaining <= self.mission.return_time_reserve_s:
                    reason = 'return_time_reserve_reached'
                    self.record(reason, plan.revision, remaining_s=round(remaining, 2))
                    break
                battery = self.skills.motion_battery(self.last_state)
                threshold = self.skills.profile.return_battery_threshold
                if battery <= threshold + 1e-7:
                    reason = 'return_battery_reserve_reached'
                    break
                if (
                    self.last_state.get('localisation_ok') is not True
                    or self.last_state.get('odom_epoch') != frame.epoch
                ):
                    raise RobotUnavailable(
                        'robot localization unavailable or epoch changed', reason='localization_unavailable'
                    )
                if self.map_area_call and self.skills.maps.capture.stop_reason:
                    reason, error = 'mapping_capture_stopped', self.skills.maps.capture.stop_reason
                    break
                position = frame.to_local(self.skills.navigation_position(self.last_state))
                if height is None:
                    if self.skills.height_reference is not None or self.skills.limit_global_survey_height:
                        height = self.mission.takeoff_height
                    else:
                        height = position[2]
                try:
                    local_map = await self._current(self.skills.read_exploration_map(), plan)
                except RobotUnavailable:
                    raise
                except (OSError, RuntimeError) as exc:
                    raise RobotUnavailable(str(exc), reason='exploration_map_unavailable') from exc
                map_key = local_map.get('epoch'), local_map.get('free_voxel_m', local_map.get('voxel_m'))
                if local_map.get('status') == 'ready' and local_map.get('free_status') == 'ready':
                    if self._continuous_map_key is not None and map_key != self._continuous_map_key:
                        raise RobotUnavailable(
                            'exploration map epoch or resolution changed',
                            reason='exploration_map_unavailable',
                        )
                    self._continuous_map_key = map_key
                heading = math.degrees(self.last_state['heading'] - frame.heading)
                cell = self.exploration.cell(position)
                if cell not in self.exploration.visited:
                    # Reuse transit legs to reach new branches, but keep failures for this map evidence.
                    self.exploration.attempted_frontier_legs.intersection_update(
                        self.exploration.failed_frontier_legs
                    )
                    self.exploration.mark_observed(position, heading, frame, local_map)
                    self._continuous_actions += 1
                    self.record('view_checked', plan.revision, waypoint=f'frontier_view_{cell[0]}_{cell[1]}')
                free_stamp = local_map.get('free_stamp_s')
                valid_stamp = isinstance(free_stamp, (int, float)) and math.isfinite(free_stamp)
                for retry_leg, previous_stamp in list(pending_rechecks.items()):
                    if valid_stamp and free_stamp > previous_stamp:
                        del pending_rechecks[retry_leg]
                        self.exploration.attempted_frontier_legs.discard(retry_leg)
                        self.record('frontier_corridor_recheck', plan.revision, leg=retry_leg,
                                    attempt=corridor_rechecks[retry_leg] + 1,
                                    previous_free_stamp_s=previous_stamp, free_stamp_s=free_stamp)
                blocked_details = {}
                trace = {'actions': self._continuous_actions} if self.view_traces is not None else None
                views = self.exploration.candidates(
                    frame,
                    {**self.last_state, 'position': list(self.skills.navigation_position(self.last_state))},
                    local_map,
                    height,
                    continuous=True,
                    endpoint_margin_m=endpoint_margin_m,
                    blocked_details=blocked_details,
                    trace=trace,
                )
                # A new accumulated slice can clear the general failure cache. A
                # transient corridor retry still needs a newer scan and has its own
                # finite budget, so repeated scan gaps cannot cause an endless loop.
                views = [view for view in views if (cell, view.cell) not in pending_rechecks
                         and (cell, view.cell) not in exhausted_rechecks]
                if trace is not None:
                    self.view_traces.append(trace)
                if not views:
                    if self.map_area_call:
                        if transit and not settled_for_finish:
                            await self._current(self.skills.wait_until_settled(), plan)
                            settled_for_finish = True
                            continue
                        stamp = local_map.get('free_stamp_s')
                        if stamp is not None and last_empty_stamp is not None and stamp <= last_empty_stamp:
                            duplicate_scans += 1
                            if duplicate_scans >= 3:
                                raise RobotUnavailable(
                                    'no fresh LiDAR map to confirm that frontiers are exhausted',
                                    reason='exploration_map_unavailable',
                                )
                        else:
                            last_empty_stamp = stamp
                            duplicate_scans = 0
                            empty_scans += 1
                        if empty_scans < 3:
                            await self._current(asyncio.sleep(0.2), plan)
                            continue
                        if not self.exploration.frontier.free:
                            raise RobotUnavailable(
                                'no observed free cells at the exploration height',
                                reason='exploration_map_unavailable',
                            )
                    reason = (
                        'frontiers_blocked' if self.exploration.frontier_groups else 'frontiers_exhausted'
                    )
                    if reason == 'frontiers_blocked':
                        diagnostic = await asyncio.to_thread(
                            self._save_frontier_diagnostic, local_map, height, endpoint_margin_m,
                            dict(pending=sorted(pending_rechecks.items()),
                                 exhausted=sorted(exhausted_rechecks),
                                 attempts=sorted(corridor_rechecks.items())),
                        )
                        self.record(
                            'frontier_waypoints_blocked', plan.revision, reason=reason,
                            diagnostic_snapshot=diagnostic, **blocked_details
                        )
                    break
                empty_scans = duplicate_scans = 0
                last_empty_stamp = None
                settled_for_finish = False
                view = await self._choose_view(
                    plan, views, 'Explore reachable frontiers', trace, ranked_only=True
                )
                self.active = view.waypoint.id
                self._continuous_actions += 1
                leg = cell, view.cell
                self.exploration.attempted_frontier_legs.add(leg)
                try:
                    if transit:
                        await self._navigate_waypoint(
                            plan, view.waypoint, transit=True,
                            lookahead=partial(
                                self._frontier_successor, height=height, endpoint_margin_m=endpoint_margin_m
                            ),
                            on_handover=self._record_frontier_passage,
                        )
                    else:
                        await self._navigate_waypoint(plan, view.waypoint)
                except RobotUnavailable:
                    raise
                except UnconfirmedCorridor as exc:
                    detail = str(exc)[:240]
                    corridor_rechecks[leg] += 1
                    retry = bool(self.map_area_call and valid_stamp and corridor_rechecks[leg] < 3)
                    if retry:
                        pending_rechecks[leg] = free_stamp
                    else:
                        exhausted_rechecks.add(leg)
                        self.exploration.failed_frontier_legs[leg] = detail
                    self.record('skill_failed', plan.revision, waypoint=self.active, error=detail,
                                retry_on_fresh_scan=retry, corridor_attempt=corridor_rechecks[leg])
                except SkillError as exc:
                    detail = str(exc)[:240]
                    self.exploration.failed_frontier_legs[leg] = detail
                    self.record('skill_failed', plan.revision, waypoint=self.active, error=detail)
            except (OSError, RuntimeError) as exc:
                if height is None and self.map_area_call is None:
                    raise
                reason = exc.reason if isinstance(exc, RobotUnavailable) else 'exploration_interrupted'
                error = str(exc)[:240]
                break

        if height is None:
            height = self.mission.takeoff_height
        global_scope = self.mission.map_limited
        unknown = (
            self.exploration.frontier_unknown_cells
            if global_scope
            else self.exploration.unknown_cells(frame, height)
        )
        complete = reason == 'frontiers_exhausted' and unknown == 0
        save_before_return = self.map_area_call and reason in ('frontiers_exhausted', 'frontiers_blocked')
        if not complete and not save_before_return:
            self._return_reason = reason
            await self.skills.close_maps()
        result = dict(
            status='completed' if complete else 'inconclusive',
            reason=reason,
            coverage_complete=complete,
            remaining_frontier_groups=self.exploration.frontier_groups,
            coverage_scope='lidar_connected_slice' if global_scope else 'task_bounds_slice',
            search_height_m=height,
            view_count=len(self.exploration.visited),
        )
        result['remaining_frontier_unknown_cells' if global_scope else 'remaining_unknown_cells'] = unknown
        if error:
            result['error'] = error
        self.record('frontier_exploration_finished', plan.revision, **result)
        return result

    def _initial_scan_sectors(self) -> int:
        # Overlapping camera views, with turns no larger than 45 degrees.
        return max(8, math.ceil(360 / (0.8 * self.skills.profile.camera_horizontal_fov_deg)))

    async def _initial_search_scan(self, plan: Assignment, step: Step, detector) -> None:
        if (self._initial_search_scan_done or not self.mission.initial_search_scan
                or 'flight' not in self.skills.profile.capabilities):
            return
        sectors = self._initial_scan_sectors()
        if self.actions + 2 * sectors > self._exploration_limit:
            raise SkillError('insufficient exploration budget for a complete initial search scan')
        frame = self.skills.frame
        state = await self._current(self.skills.get_state(), plan)
        initial_heading = math.degrees(state['heading'] - frame.heading)
        self.record('initial_search_scan_started', plan.revision, target=step.text,
                    sectors=sectors, step_deg=360 / sectors, rotation_deg=360)
        for sector in range(sectors):
            state = await self._current(self.skills.get_state(), plan)
            if self.skills.motion_battery(state) <= self.skills.profile.return_battery_threshold:
                raise SkillError('battery reserve reached during initial search scan')
            if self.deadline - asyncio.get_running_loop().time() <= self.mission.return_time_reserve_s:
                raise SkillError('return time reserve reached during initial search scan')
            position = frame.to_local(self.skills.navigation_position(state))
            heading = math.degrees(state['heading'] - frame.heading)
            look = self.exploration.cell(position), round(heading / 90) % 4
            view_id = f'initial_scan_{sector}'
            self.active = view_id
            self.actions += 1
            try:
                matched = await self._inspect_visual_target(plan, view_id, step, detector)
                if matched:
                    for evidence in self.evidence:
                        if evidence.get('box_1000'):
                            self._remember_sighting(step, evidence)
            except RobotUnavailable:
                raise
            except SkillError as exc:
                self.record('initial_scan_observation_unresolved', plan.revision,
                            waypoint=view_id, error=str(exc)[:240])
            self._remember_view(look, view_id, step.text)
            self.exploration.mark_observed(position, heading)
            self.record('initial_search_scan_view', plan.revision, waypoint=view_id,
                        sector=sector, heading_deg=heading, offset_m=position)
            yaw = math.remainder(initial_heading + (sector + 1) * 360 / sectors, 360)
            self.actions += 1
            # Use the existing checked in-place-turn path; no translation fallback.
            await self._navigate_waypoint(
                plan, Waypoint(f'initial_scan_turn_{sector + 1}', position, yaw), turn_only=True
            )
        self._initial_search_scan_done = True
        self.record('initial_search_scan_completed', plan.revision, sectors=sectors, rotation_deg=360)

    def _candidate_views(self, plan, frame, local_map, trace, bearing, retreat):
        return self.exploration.candidates(
            frame,
            {**self.last_state, 'position': list(self.skills.navigation_position(self.last_state))},
            local_map,
            self._search_height,
            trace=trace,
            subject_bearing_deg=bearing,
            retreat_from_subject=retreat,
            map_guidance=self.skills.map_guidance(
                self.last_state, self.exploration, self._search_height
            ),
        )

    def _failed_search_action(self, plan, step):
        self._view_failures += 1
        return False

    async def _explore(self, plan: Assignment, step: Step, index: int) -> dict:
        initial_map = await self._current(self.skills.read_exploration_map(), plan)
        if initial_map.get('status') != 'ready':
            raise SkillError('a fresh occupancy map is required before starting exploration')
        await self._takeoff_if_needed(plan)
        frame = self.skills.frame
        self.last_state = await self._current(self.skills.get_state(), plan)
        if self._search_height is None:
            self._search_height = frame.to_local(self.skills.navigation_position(self.last_state))[2]
        captures_before = self._captures_before
        detector = self._visual_detector(step) if step.skill in VISUAL_TARGET_SKILLS else None
        if detector:
            self.record('visual_detector_selected', plan.revision, target=step.text,
                        detector='owlv2_then_visual_verification' if self.open_detector else 'visual_model_only')
            await self._initial_search_scan(plan, step, detector)
            self.last_state = await self._current(self.skills.get_state(), plan)
        rear_view_pending = (self.initial_rear_view and detector is not None and not self.mission.initial_search_scan
                             and self.mission.exploration_strategy != 'frontier')
        if detector and index not in self._recall_attempted:
            recalled = await self._recall_visual_target(plan, step)
            if recalled is not None:
                if step.approach and recalled.get('confirmed'):
                    self._lock_approach_target(plan, step, index, recalled)
                revisited = await self._revisit_visual_sighting(plan, recalled, index)
                rear_view_pending = rear_view_pending and not revisited
                if revisited:
                    state = self.last_state
                    position = frame.to_local(self.skills.navigation_position(state))
                    heading = math.degrees(state['heading'] - frame.heading)
                    self.exploration.looked.discard((self.exploration.cell(position), round(heading / 90) % 4))
            self._recall_attempted.add(index)
        prechecked = None
        approach_source = None
        approach_view_id = None
        while self.actions < self._exploration_limit:
            self.last_state = await self._current(self.skills.get_state(), plan)
            battery = self.last_state.get('battery_fraction')
            threshold = self.skills.profile.return_battery_threshold
            remaining = self.deadline - asyncio.get_running_loop().time()
            if (
                self.skills.flight_owned
                and 0 < self.mission.return_time_reserve_s
                and remaining <= self.mission.return_time_reserve_s
                and any(item.skill == 'return_home' for item in self.steps[index + 1 :])
            ):
                self._return_reason = 'return_time_reserve_reached'
                self.record(self._return_reason, plan.revision, remaining_s=round(remaining, 2))
                return self._exploration_result(step, self._return_reason, captures_before)
            if (
                self.skills.flight_owned
                and battery is not None
                and (battery <= threshold or math.isclose(battery, threshold, abs_tol=1e-7))
            ):
                self._return_reason = 'return_battery_reserve_reached'
                self.record(
                    self._return_reason,
                    plan.revision,
                    battery_fraction=battery,
                    return_battery_threshold=threshold,
                )
                return self._exploration_result(step, self._return_reason, captures_before)
            local_position = frame.to_local(self.skills.navigation_position(self.last_state))
            local_heading = math.degrees(self.last_state['heading'] - frame.heading)
            local_map = None
            look = self.exploration.cell(local_position), round(local_heading / 90) % 4
            if approach_view_id or index in self._approach_targets or look not in self.exploration.looked:
                id_ = approach_view_id or f'current_{look[0][0]}_{look[0][1]}_{look[1]}'
                approach_view_id = None
                self.active = id_
                self.actions += 1
                try:
                    if detector:
                        matched = await self._inspect_visual_target(
                            plan, id_, step, detector, prechecked=prechecked
                        )
                        if not matched:
                            original_state = self.last_state
                            matched = await self._try_reframe(plan, step, id_, detector)
                            if self.last_state is not original_state:
                                self.exploration.mark_observed(local_position, local_heading)
                                local_position = frame.to_local(
                                    point3(self.last_state['position'], 'position')
                                )
                                local_heading = math.degrees(self.last_state['heading'] - frame.heading)
                                look = self.exploration.cell(local_position), round(local_heading / 90) % 4
                        self._remember_view(look, id_, step.text)
                        if matched:
                            rear_view_pending = False
                            if (step.skill == 'find' and not step.approach) or self._subject_is_ready(
                                plan, step, index
                            ):
                                if step.skill == 'photograph_object':
                                    return self._save_photo(plan, step, index)
                                for evidence in self.evidence:
                                    if evidence.get('box_1000'):
                                        self._remember_sighting(step, evidence)
                                result = {
                                    'status': 'found',
                                    'target': step.text,
                                    'evidence': list(self.evidence),
                                }
                                if step.approach:
                                    distance = self._photo_ranges[index]
                                    result['subject_range_m'] = round(distance.estimate_m, 2)
                                    result['subject_range_interval_m'] = [
                                        round(distance.lower_m, 2),
                                        round(distance.upper_m, 2),
                                    ]
                                self.record('target_found', plan.revision, **result)
                                return result
                    else:
                        await self._describe(plan, step.text, id_)
                    self.exploration.mark_observed(local_position, local_heading)
                    self.covered.add(id_)
                    self.record('view_checked', plan.revision, waypoint=id_)
                    if step.skill == 'survey' and len(self.captures) - captures_before >= step.count:
                        return {'status': 'completed', 'views': self.captures[captures_before:]}
                    local_map = await self._current(self.skills.read_exploration_map(), plan)
                    self.exploration.mark_observed(local_position, local_heading, frame, local_map)
                except RobotUnavailable:
                    raise
                except SkillError as exc:
                    self.failures[id_] += 1
                    self._current_attempts[id_] += 1
                    self.record('skill_failed', plan.revision, waypoint=id_, error=str(exc)[:240])
                    if self._failed_search_action(plan, step):
                        return self._exploration_result(step, 'search_retry_limit', captures_before)
                    if self._current_attempts[id_] < self.observation_attempts:
                        continue
                    self.exploration.mark_observed(local_position, local_heading)
            if self.actions + 2 > self._exploration_limit:
                # Reserve the observation after each navigation. Arriving with no camera budget wastes the leg.
                break
            if local_map is None:
                local_map = await self._current(self.skills.read_exploration_map(), plan)
            trace = (
                {'revision': plan.revision, 'actions': self.actions} if self.view_traces is not None else None
            )
            last_observation = self._view_frames.get(look, {}) if detector else {}
            measured = self._photo_ranges.get(index)
            box = last_observation.get('box_1000')
            oversized = bool(
                box and last_observation.get('reframe') and (box[2] - box[0] >= 900 or box[3] - box[1] >= 900)
            )
            retreat = oversized or (
                measured is not None and measured.estimate_m < self.mission.photo_range_m[0]
            )
            bearing = self._subject_bearing(look, step) if detector else None
            locked = self._approach_targets.get(index)
            if locked and (bearing is None or not (last_observation.get('confirmed') or oversized)):
                self._approach_failures[index, 'lost'] += 1
                attempts = self._approach_failures[index, 'lost']
                if attempts >= 3:
                    return self._locked_target_unavailable(
                        plan, step, 'confirmed_target_not_reacquired', captures_before
                    )
                self.record('approach_target_reacquire', plan.revision, target=step.text, attempt=attempts)
                yaw = math.remainder(locked['bearing_deg'] - math.degrees(frame.heading), 360)
                self.actions += 1
                await self._navigate_waypoint(
                    plan, Waypoint(f'target_recheck_{self.actions}', local_position, yaw), turn_only=True
                )
                approach_view_id = f'target_recheck_{self.actions}'
                prechecked = None
                continue
            approach = None
            approach_checks = {}
            if (
                step.approach
                and bearing is not None
                and (last_observation.get('confirmed') or oversized)
                and approach_source != last_observation['image']
            ):
                approach_source = last_observation['image']
                distance = 0.38 if oversized else 0.65
                if measured and box and not oversized:
                    distance = photo_approach_distance(
                        measured, self.mission.photo_range_m, box, retreat=retreat
                    )
                reference = self._photo_references.get(index, last_observation)
                height = frame.to_local(tuple(reference['observer_pose_m']))[2]
                approach = self.exploration.subject_view(
                    frame,
                    {**self.last_state, 'position': list(self.skills.navigation_position(self.last_state))},
                    local_map,
                    bearing,
                    height_m=height,
                    retreat=retreat,
                    waypoint_id=f'photo_approach_{self.actions}',
                    max_distance_m=distance,
                    diagnostics=approach_checks,
                )
                self.record(
                    'photo_approach_candidate',
                    plan.revision,
                    image=approach_source,
                    available=approach is not None,
                    target=step.text,
                    bearing_deg=bearing,
                    reference_height_m=height,
                    retreat=retreat,
                    checks=approach_checks,
                )
            if locked and approach is None:
                self._approach_failures[index, 'path'] += 1
                attempts = self._approach_failures[index, 'path']
                self.record('approach_path_recheck', plan.revision, target=step.text,
                            attempt=attempts, checks=approach_checks)
                if attempts >= 3:
                    return self._locked_target_unavailable(
                        plan, step, 'confirmed_target_approach_unavailable', captures_before
                    )
                prechecked = None
                await self._current(asyncio.sleep(0.15), plan)
                continue
            rear = None
            if rear_view_pending and bearing is None:
                rear_view_pending = False
                yaw = math.remainder(local_heading + 180, 360)
                direction = round(yaw / 90) % 4
                if (look[0], direction) not in self.exploration.looked:
                    rear = CandidateView(
                        Waypoint(f'rear_view_{index + 1}', local_position, yaw), 0.0, None, look[0], direction
                    )
                    self.record('rear_view_requested', plan.revision, target=step.text, yaw_deg=yaw)
            if approach is not None:
                views = [approach]
                trace = None
            elif rear is not None:
                views = [rear]
                trace = None
            else:
                views = self._candidate_views(plan, frame, local_map, trace, bearing, retreat)
                if trace is not None:
                    self.view_traces.append(trace)
            if not views:
                return self._exploration_result(step, 'reachable_views_exhausted', captures_before)
            try:
                view = await self._choose_view(plan, views, step.text, trace)
            except PlanChanged:
                if trace is not None:
                    trace['superseded'] = True
                raise
            if view is not rear and await self._skip_cached_bearing(plan, view, step, detector):
                continue
            self.active = view.waypoint.id
            self.actions += 1
            prechecked = None
            if (
                detector
                and view.orientation is None
                and (self._semantic_index is None or self._semantic_index.done())
            ):
                self._semantic_index = asyncio.create_task(self._index_upcoming_target(plan, look, index))
            try:
                prechecked = await self._navigate_view(
                    plan, view, step, detector, subject_approach=view is approach
                )
                if view is approach:
                    approach_view_id = view.waypoint.id
                    self._approach_failures[index, 'path'] = 0
                if view.orientation is not None:
                    self.exploration.scanned_sectors.add(self.exploration.sector(view.cell))
            except RobotUnavailable:
                raise
            except UnconfirmedCorridor as exc:
                if view is not approach:
                    self.exploration.retry_after[view.cell] = time.monotonic() + 3.0
                self.record(
                    'view_corridor_unconfirmed', plan.revision, waypoint=self.active, error=str(exc)[:240]
                )
                if self._failed_search_action(plan, step):
                    return self._exploration_result(step, 'search_retry_limit', captures_before)
                if view is approach and locked:
                    self._approach_failures[index, 'path'] += 1
                    if self._approach_failures[index, 'path'] >= 3:
                        return self._locked_target_unavailable(
                            plan, step, 'confirmed_target_approach_unavailable', captures_before
                        )
            except SkillError as exc:
                self.failures[self.active] += 1
                if view.orientation is not None:
                    self.exploration.failed_looks.add((view.cell, view.orientation))
                elif view is not approach:
                    self.exploration.unreachable.add(view.cell)
                self.record('skill_failed', plan.revision, waypoint=self.active, error=str(exc)[:240])
                if self._failed_search_action(plan, step):
                    return self._exploration_result(step, 'search_retry_limit', captures_before)
                if view is approach and locked:
                    self._approach_failures[index, 'path'] += 1
                    if self._approach_failures[index, 'path'] >= 3:
                        return self._locked_target_unavailable(
                            plan, step, 'confirmed_target_approach_unavailable', captures_before
                        )
        return self._exploration_result(step, 'exploration_budget_reached', captures_before)

    def _exploration_result(self, step: Step, reason: str, captures_before: int) -> dict:
        exhausted = reason == 'reachable_views_exhausted' and not self._view_failures
        status = (
            'not_found'
            if step.skill == 'find' and exhausted and not self.mission.map_limited
            else 'inconclusive'
        )
        return {
            'status': status,
            'reason': reason,
            'views': self.captures[captures_before:],
            'visited_cells': len(self.exploration.visited),
            'estimated_visible_cells': len(self.exploration.seen),
        }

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
        # Bounded instructions also need a verified route home after a detour.
        if not self._return_route:
            self._return_route.append(
                (0.0, 0.0, self.mission.takeoff_height if self.skills.flight_owned else 0.0)
            )
        dispatches = self.skills.waypoints_dispatched
        try:
            transit_options = {'transit': True, 'lookahead': lookahead, 'on_handover': on_handover} if transit else {}
            await super()._navigate_waypoint(
                plan,
                waypoint,
                turn_only=turn_only,
                on_approach=on_approach,
                returning=returning,
                recent_reverse=recent_reverse,
                view_pose=view_pose,
                redirect=redirect,
                on_redirect=on_redirect,
                view_height_tolerance_m=view_height_tolerance_m,
                **transit_options,
            )
        except RobotUnavailable:
            raise
        except SkillError:
            if self.skills.waypoints_dispatched > dispatches:
                state = await self._current(self.skills.check_hold(), plan)
                reached = self.skills.frame.to_local(self.skills.navigation_position(state))
                if math.dist(self._return_route[-1], reached) > 0.05:
                    self._remember_return_waypoint(reached)
                    self.record(
                        'partial_waypoint_reached', plan.revision, waypoint=self.active or waypoint.id, offset_m=reached
                    )
            raise
        if not turn_only:
            offset = (
                self.skills.frame.to_local(self.skills.navigation_position(self.last_state))
                if self.last_state.get('reached_view_pose') or redirect or transit
                else waypoint.offset
            )
            self._remember_return_waypoint(offset)

    def _remember_return_waypoint(self, offset: tuple[float, float, float]) -> None:
        for index in range(len(self._return_route) - 1, -1, -1):
            if math.dist(self._return_route[index], offset) <= 0.05:
                del self._return_route[index + 1 :]
                return
        self._return_route.append(offset)

    def _remember_replaced_leg(self, preview, state: dict) -> bool:
        recorded = super()._remember_replaced_leg(preview, state)
        if recorded:
            self._remember_return_waypoint(
                self.skills.frame.to_local(self.skills.navigation_position(state))
            )
        return recorded

    async def _follow_return_route(self, plan: Assignment, stop_index: int = 0) -> None:
        partial_legs = 0
        recovery_rechecked = False
        while len(self._return_route) > stop_index + 1:
            waypoint = Waypoint(f'home_leg_{len(self._return_route) - 1}', self._return_route[-2], 0.0)
            self.active = waypoint.id
            try:
                await self._navigate_waypoint(plan, waypoint)
                partial_legs = 0
                recovery_rechecked = False
            except UnconfirmedCorridor:
                try:
                    recovery, rejoins = await self._current(
                        self.skills.preview_return_recovery(
                            self._return_route[stop_index:-1], allow_progress=partial_legs < 2
                        ),
                        plan,
                    )
                except UnconfirmedCorridor:
                    recovery, rejoins = [], False
                if not recovery:
                    await self._current(self.skills.hold(), plan)
                    self.record('return_replan', plan.revision, waypoint=waypoint.id)
                    await self._navigate_waypoint(plan, waypoint, returning=True)
                    partial_legs = 0
                    recovery_rechecked = False
                    continue
                if len(recovery) > 1:
                    try:
                        await self._navigate_waypoint(plan, waypoint, returning=True)
                    except UnconfirmedCorridor:
                        pass
                    else:
                        partial_legs = 0
                        recovery_rechecked = False
                        continue
                self.record(
                    'return_recovery',
                    plan.revision,
                    blocked=waypoint.id,
                    waypoints=[asdict(point) for point in recovery],
                )
                try:
                    for segment in recovery[:-1] if rejoins else recovery:
                        self.active = segment.id
                        await super()._navigate_waypoint(plan, segment)
                    if rejoins:
                        self.active = recovery[-1].id
                        await self._navigate_waypoint(plan, recovery[-1])
                        partial_legs = 0
                    else:
                        partial_legs += 1
                    recovery_rechecked = False
                except UnconfirmedCorridor:
                    await self._current(self.skills.hold(), plan)
                    if not recovery_rechecked:
                        self.record('return_recovery_recheck', plan.revision, blocked=self.active)
                        recovery_rechecked = True
                        continue
                    self.record('return_replan', plan.revision, waypoint=waypoint.id)
                    self.active = waypoint.id
                    await self._navigate_waypoint(plan, waypoint, returning=True)
                    partial_legs = 0
                    recovery_rechecked = False

    async def _return_by_live_corridor(self, plan: Assignment, home: Waypoint) -> bool:
        position = self.skills.frame.to_local(self.skills.navigation_position(self.last_state))
        distance = math.dist(position, home.offset)
        if distance <= self.skills.profile.arrival_m:
            return True
        try:
            # Check the full corridor before leaving the recorded route.
            await self._current(self.skills.preview(home), plan)
            max_leg = self.mission.max_leg_m
            tracking_margin = min(self.skills.profile.arrival_m, max_leg / 4)
            leg_count = math.ceil(distance / (max_leg - tracking_margin))
            self.record('return_live_corridor', plan.revision, distance_m=distance, legs=leg_count)
            for leg in range(1, leg_count + 1):
                waypoint = home
                if leg < leg_count:
                    offset = tuple(a + (b - a) * leg / leg_count for a, b in zip(position, home.offset))
                    waypoint = Waypoint(f'home_direct_{leg}', offset, home.yaw_deg)
                self.active = waypoint.id
                # Recheck each leg against the latest map before the SDK plans it.
                await self._navigate_waypoint(plan, waypoint)
        except RobotUnavailable:
            raise
        except SkillError as exc:
            self.record('return_live_corridor_unavailable', plan.revision, error=str(exc)[:240])
            return False
        return True

    async def _return_home(self, plan: Assignment) -> dict:
        ego_return = self.last_state.get('backend') == 'ego_planner'
        z = self.mission.takeoff_height if self.last_state.get('airborne') else 0.0
        home = Waypoint('home', (0.0, 0.0, z))
        if ego_return and self.map_area_call and self.mission.map_limited and self.last_state.get('airborne'):
            if await self._return_by_live_corridor(plan, home):
                return {'status': 'completed', 'waypoint': home.id, 'state': self.last_state}
        if not ego_return or (self.map_area_call and self.mission.map_limited):
            await self._follow_return_route(plan)
        position = self.skills.frame.to_local(self.skills.navigation_position(self.last_state))
        distance = math.dist(position, home.offset)
        if distance > self.skills.profile.arrival_m:
            if not ego_return and distance > self.mission.max_leg_m:
                raise SkillError('no known short leg from the current position to the start')
            self.active = home.id
            await self._navigate_waypoint(plan, home, returning=ego_return)
        return {'status': 'completed', 'waypoint': home.id, 'state': self.last_state}

    def _level_height(self, index: int, measured: float) -> float:
        """Keep the last commanded vision height across consecutive level legs."""
        if not self.skills.flight_owned or self.skills.height_reference is None:
            return measured
        target = self.mission.takeoff_height
        for previous in range(index - 1, -1, -1):
            step = self.steps[previous]
            if step.skill in ('wait', 'status', 'inspect'):
                continue
            if step.skill in ('takeoff', 'land'):
                break
            if step.skill != 'move' or previous not in self._step_waypoints or step.transit:
                return measured
            if not any(step.offset):  # A yaw-only step keeps the existing height lock.
                continue
            target = self._step_waypoints[previous].offset[2]
            break
        # Do not turn a level command into a large altitude recovery.
        return target if abs(measured - target) <= min(PRECISE_ARRIVAL_M, self.skills.profile.arrival_m) else measured

    def _reverse_destination(self, index, step, current, destination):
        """Close an immediate, equal out-and-back pair at its measured departure XY."""
        origin = self._step_origins.get(index - 1)
        previous = self._step_waypoints.get(index - 1)
        if (origin is None or previous is None or not self.skills.flight_owned
                or self.skills.height_reference is None or self.last_state.get('backend') != 'ego_planner'):
            return destination
        outbound = self.steps[index - 1]
        if (outbound.skill != 'move' or outbound.transit or step.transit
                or outbound.yaw_deg or step.yaw_deg or step.offset[2] or not any(step.offset[:2])
                or any(a != -b for a, b in zip(outbound.offset, step.offset))):
            return destination
        # Small arrival and heading errors can otherwise become permanent
        # offsets in the return goal. Keep ordinary relative moves unchanged.
        candidate = (*origin, destination[2])
        tolerance = min(PRECISE_ARRIVAL_M, self.skills.profile.arrival_m)
        if (math.dist(current, previous.offset) <= tolerance
                and math.dist(candidate, destination) <= tolerance
                and math.dist(current, candidate) <= self.mission.max_leg_m):
            return candidate
        return destination

    async def _move(self, plan: Assignment, index: int, step: Step) -> dict:
        if step.skill == 'return_home':
            self.last_state = await self._current(self.skills.get_state(), plan)
            return await self._return_home(plan)
        await self._takeoff_if_needed(plan)
        frame = self.skills.frame
        self.last_state = await self._current(self.skills.get_state(), plan)
        current = frame.to_local(self.skills.navigation_position(self.last_state))
        heading = self.last_state['heading'] - frame.heading
        if index not in self._step_waypoints:
            if step.skill == 'return_home':
                z = self.mission.takeoff_height if self.skills.flight_owned else 0.0
                self._step_waypoints[index] = Waypoint('home', (0, 0, z), 0.0)
            else:
                x, y, z = step.offset
                c, s = math.cos(heading), math.sin(heading)
                height = self._level_height(index, current[2]) if not z and (x or y) else current[2] + z
                destination = current[0] + c * x - s * y, current[1] + s * x + c * y, height
                self._step_origins[index] = current[:2]
                destination = self._reverse_destination(index, step, current, destination)
                self._step_waypoints[index] = Waypoint(
                    f'move_{index + 1}',
                    destination,
                    math.remainder(math.degrees(heading) + step.yaw_deg, 360),
                )
        waypoint = self._step_waypoints[index]
        self.active = waypoint.id
        robot = self.skills.robot
        following = self.steps[index + 1] if index + 1 < len(self.steps) else None
        transit = bool(
            step.transit and following and following.skill == 'move' and any(following.offset[:2])
            and not following.offset[2] and not following.yaw_deg
            and isinstance(robot, SdkRobot) and await self._current(robot.supports_transit(), plan)
        )
        transit_options = {'transit': True} if transit else {}
        await self._navigate_waypoint(
            plan,
            waypoint,
            turn_only=step.skill == 'move' and not any(step.offset),
            recent_reverse=step.skill == 'move',
            **transit_options,
        )
        return {'status': 'completed', 'waypoint': waypoint.id, 'state': self.last_state}

    async def _execute_step(self, plan: Assignment, index: int, step: Step) -> dict:
        if self._failed_step is not None and step.skill not in ('return_home', 'land'):
            return {
                'status': 'skipped',
                'reason': 'prerequisite_not_completed',
                'blocked_by_step': self._failed_step,
            }
        continuous = any(item.skill == 'continuous_survey' for item in self.steps)
        if self._return_reason and step.skill not in ('return_home', 'land'):
            if (
                continuous
                and step.skill == 'save_map'
                and self._deferred_map_save is None
                and self.skills.maps is not None
                and self.skills.maps.capture is not None
            ):
                self._deferred_map_save = index
                return {'status': 'deferred'}
            return {'status': 'inconclusive', 'reason': self._return_reason}
        if step.skill == 'continuous_survey':
            if self._exploration_step != index:
                self.exploration = ExplorationMap(self.mission, self.skills.profile.camera_horizontal_fov_deg)
                self._continuous_map_key = None
                self._exploration_step = index
            return await self._explore_continuously(plan)
        if step.skill in SAVED_MAP_SKILLS:
            try:
                return await self._current(self.skills.map_skill(step.skill, step.map_name), plan)
            except SkillError as exc:
                if continuous and step.skill == 'save_map':
                    return {'status': 'inconclusive', 'reason': 'map_save_failed', 'error': str(exc)[:240]}
                raise
        if step.skill in EXPLORATION_SKILLS:
            if self._exploration_step != index:
                self.exploration = self.exploration_type(self.mission, self.skills.profile.camera_horizontal_fov_deg)
                self._current_attempts.clear()
                self._view_failures = 0
                self._exploration_step = index
                self._captures_before = len(self.captures)
                self.evidence = []
                remaining = sum(
                    item.skill in EXPLORATION_SKILLS and item.skill != 'continuous_survey'
                    for item in self.steps[index:]
                )
                budget = self.mission.max_actions - self.actions
                scan_budget = (2 * self._initial_scan_sectors()
                               if step.skill in VISUAL_TARGET_SKILLS and self.mission.initial_search_scan
                               and not self._initial_search_scan_done
                               and 'flight' in self.skills.profile.capabilities else 0)
                self._exploration_limit = self.actions + min(
                    budget, scan_budget + max(0, budget - scan_budget) // remaining
                )
            return await self._explore(plan, step, index)
        if step.skill in ('move', 'return_home'):
            if continuous and step.skill == 'return_home':
                try:
                    self.last_state = await self._current(self.skills.get_state(), plan)
                    if self.last_state.get('grounded') is True:
                        return {'status': 'completed', 'state': self.last_state}
                    self.skills.motion_battery(self.last_state)
                    return await self._return_home(plan)
                except (OSError, RuntimeError) as exc:
                    return {
                        'status': 'inconclusive',
                        'reason': 'return_home_failed',
                        'error': str(exc)[:240],
                        **({'cause': exc.reason} if isinstance(exc, RobotUnavailable) else {}),
                    }
            return await self._move(plan, index, step)
        if step.skill == 'inspect':
            return {'status': 'completed', **await self._describe(plan, step.text, f'inspect_{index + 1}')}
        if step.skill == 'takeoff':
            self.skills.require('flight')
            await self._takeoff_if_needed(plan)
        elif step.skill == 'land':
            self.skills.require('flight')
            if self.skills.flight_owned:
                await self._finish_dispatch(self.skills.land())
                self.cleanup = 'grounded'
        elif step.skill == 'wait':
            loop = asyncio.get_running_loop()
            end = loop.time() + step.seconds
            while loop.time() < end:
                await self._current(asyncio.sleep(min(0.5, end - loop.time())), plan)
                self.last_state = await self._current(self.skills.check_hold(), plan)
        elif step.skill != 'status':
            raise SkillError(f'skill {step.skill} is unavailable')
        self.last_state = await self._current(self.skills.get_state(), plan)
        return {'status': 'completed', 'state': self.last_state}

    async def _initialize_for_run(self) -> None:
        if not self.steps:
            await self._current(self.compile(), self.inbox.current)
        await super()._initialize_for_run()

    async def _search(self, *, coordinated: bool) -> None:
        try:
            await self._execute_instruction()
        finally:
            if self._semantic_index is not None:
                self._semantic_index.cancel()
                await asyncio.gather(self._semantic_index, return_exceptions=True)

    async def _execute_instruction(self) -> None:
        if not self.steps:
            await self._current(self.compile(), self.inbox.current)
        if (any(step.skill == 'continuous_survey' for step in self.steps)
                and self.mission.return_time_reserve_s == 0):
            self.deadline = math.inf
        if self.map_area_call:
            self.record('map_area_planned', **self.map_area_call)
        self.record('instruction_planned', steps=[asdict(step) for step in self.steps])
        while len(self.results) < len(self.steps):
            plan = self.inbox.current
            self._assert_current(plan)
            if plan.mode == 'cancel':
                self.status = 'cancelled'
                return
            if plan.mode == 'hold':
                self.status = 'waiting'
                try:
                    await asyncio.wait_for(self.inbox.after(plan.revision), 0.5)
                except asyncio.TimeoutError:
                    self.last_state = await self.skills.check_hold()
                continue
            index = len(self.results)
            step = self.steps[index]
            self.status = 'executing'
            try:
                if index == 0 and any(step.skill in MAP_SKILLS for step in self.steps):
                    await self._current(self.skills.verify_map(), plan)
                result = await self._execute_step(plan, index, step)
                self._assert_current(plan)
                if (
                    self._failed_step is None
                    and (step.skill == 'photograph_object' or step.approach)
                    and result['status'] in ('inconclusive', 'not_found')
                ):
                    self._failed_step = index + 1
                self.results.append({'skill': step.skill, **result})
                if result['status'] != 'deferred':
                    self.record('instruction_step', plan.revision, step=index + 1, skill=step.skill, **result)
            except PlanChanged:
                self.record(
                    'assignment_superseded',
                    plan.revision,
                    waypoint=self.active,
                    new_revision=self.inbox.current.revision,
                )
            finally:
                self.active = None
        statuses = {result['status'] for result in self.results}
        self.status = next(
            status for status in ('inconclusive', 'not_found', 'found', 'completed') if status in statuses
        )

    async def _finalize_after_flight(self) -> None:
        index = self._deferred_map_save
        plan = self.inbox.current
        if index is None or self.operator_interrupted or self.status == 'cancelled' or plan.mode == 'cancel':
            return
        try:
            state = await self._current(self.skills.get_state(), plan)
            if state.get('grounded') is not True or state.get('armed') is not False:
                raise SkillError('landing is unconfirmed')
            result = await self._current(self.skills.map_skill('save_map', self.steps[index].map_name), plan)
        except PlanChanged:
            return
        except (OSError, RuntimeError) as exc:
            result = {'status': 'inconclusive', 'reason': 'map_save_failed', 'error': str(exc)[:240]}
        self.results[index] = {'skill': 'save_map', **result}
        self.record(
            'instruction_step', plan.revision, step=index + 1, skill='save_map', partial_map=True, **result
        )
