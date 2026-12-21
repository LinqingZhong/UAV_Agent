from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections import Counter, OrderedDict
from dataclasses import asdict, replace
from functools import partial

import numpy as np

from .cloud_vision import bearing_ray, triangulate
from .edge import EdgeAgent, PlanChanged
from .exploration import CandidateView, ExplorationMap
from .instructions import EXPLORATION_SKILLS, MAP_SKILLS, VISUAL_TARGET_SKILLS, InstructionModel, Step, parse_steps
from .memory import MissionMemory
from .mission import Assignment, PlanInbox, Waypoint, point3
from .models import Detection
from .open_vocabulary import OpenVocabularyDetector
from .photo_range import PhotoRange, estimate_photo_range, horizontal_angle, photo_approach_distance
from .robot import Observation, RobotSkills, RobotUnavailable, SkillError, UnconfirmedCorridor


def approach_bearing(observation: Observation, box: tuple[int, int, int, int], field_of_view_deg: float) -> float | None:
    left, top, right, bottom = box
    if max(right-left, bottom-top) > 420 or min(left, top, 1000-right, 1000-bottom) < 25:
        return None
    return observation.heading + horizontal_angle(box, field_of_view_deg)


class InstructionAgent(EdgeAgent):
    """Execute an interpreted instruction with locally generated views and the existing SDK skills."""

    def __init__(self, skills: RobotSkills, model: InstructionModel, inbox: PlanInbox, memory: MissionMemory,
                 *, trace_views: bool = False, open_detector: OpenVocabularyDetector | None = None,
                 overview: dict | None = None):
        super().__init__(skills, model, inbox, memory, open_detector=open_detector)
        self.exploration = ExplorationMap(self.mission, skills.profile.camera_horizontal_fov_deg)
        self.steps: tuple[Step, ...] = ()
        self.results: list[dict] = []
        self.captures: list[dict] = []
        self.actions = 0
        self._step_waypoints: dict[int, Waypoint] = {}
        self._view_failures = 0
        self._current_attempts: Counter[str] = Counter()
        self._exploration_step: int | None = None
        self._exploration_limit = self.mission.max_actions
        self._captures_before = 0
        self._search_height: float | None = None
        self._return_route: list[tuple[float, float, float]] = []
        self._view_frames: dict[tuple, dict] = {}
        self._photo_references: dict[int, dict] = {}
        self._range_references: dict[int, list[dict]] = {}
        self._photo_ranges: dict[int, PhotoRange] = {}
        self._recall_attempted: set[int] = set()
        self._recalled_views: set[tuple] = set()
        self._local_contradictions: dict[tuple, list] = {}
        self._semantic_checks: set[tuple[str, str]] = set()
        self._semantic_attempts: Counter[str] = Counter()
        self._semantic_index: asyncio.Task | None = None
        self._return_reason: str | None = None
        self._failed_step: int | None = None
        self._detector_misses: Counter[tuple[str, str | None, bool]] = Counter()
        self._visual_checks: OrderedDict[tuple, Detection] = OrderedDict()
        self.view_traces: list[dict] | None = [] if trace_views else None
        # Mapping prerequisite (WRP indoor agent): before any visual search, map the reachable area once while the
        # cloud surveys the keyframes, so the search starts from an overview instead of the first nearby look-alike.
        self.overview = overview
        self._survey_tasks: set[asyncio.Task] = set()
        self._survey_slots = asyncio.Semaphore(3)
        self._keyframes: list[dict] = []
        self._map_deadline: float | None = None
        self._mapped_exploration: ExplorationMap | None = None
        # look-alikes rejected by a close-up check: never approached or recalled again ("visit each candidate once")
        self._rejected_xy: list[tuple] = []                 # (x, y, z or None)
        self._object_pass_done = False
        self._object_pass_exhausted = False
        self._closeup_votes: list[tuple] = []
        self._recall_pending = False

    def _mission_started(self) -> dict:
        return {'instruction': self.mission.instruction}

    def report(self, *, recent: int = 6) -> dict:
        return {**super().report(recent=recent), 'instruction': self.mission.instruction,
                'steps': [asdict(step) for step in self.steps], 'results': self.results,
                'captures': self.captures, 'exploration_actions': self.actions}

    async def compile(self) -> tuple[Step, ...]:
        steps = parse_steps(await self.model.compile_instruction(self.mission.instruction))
        for step in steps:
            if step.skill in EXPLORATION_SKILLS:
                self.skills.require('map3d')
            if step.skill in ('takeoff', 'land'):
                self.skills.require('flight')
            if step.skill == 'move' and math.hypot(*step.offset) > self.mission.max_leg_m:
                raise SkillError('the requested move exceeds the configured maximum leg')
        if self.overview:                                   # a find directly followed by a photo of the same object
            steps = tuple(step for i, step in enumerate(steps)
                          if not (step.skill == 'find' and i + 1 < len(steps) and steps[i+1].skill == 'photograph_object'
                                  and steps[i+1].text == step.text))
        if self.overview and self.open_detector is not None and any(step.skill in VISUAL_TARGET_SKILLS for step in steps):
            first = next(i for i, step in enumerate(steps) if step.skill in EXPLORATION_SKILLS)
            if len(steps) >= 8:
                raise SkillError('the instruction leaves no room for the mapping prerequisite')
            steps = steps[:first] + (Step.parse({'skill': 'map_area'}),) + steps[first:]
            self.skills.require('map3d')
        heights = {step.height_m for step in steps if step.skill == 'takeoff' and step.height_m is not None}
        if len(heights) > 1:
            raise SkillError('the instruction requests conflicting takeoff heights')
        if heights:
            height, = heights
            if not self.mission.contains((0, 0, height)):
                raise SkillError('the requested takeoff height is outside the mission bounds')
            self.mission = self.skills.mission = replace(self.mission, takeoff_height=height)
        if hasattr(self.open_detector, 'prepare_queries'):
            await self.open_detector.prepare_queries([step.text for step in steps if step.skill in VISUAL_TARGET_SKILLS],
                                                     self.model)
        self.steps = steps
        return self.steps

    async def _choose_view(self, plan: Assignment, views: list[CandidateView], objective: str,
                           trace: dict | None = None) -> CandidateView:
        if len(views) == 1:
            candidate, source = views[0], 'only_eligible'
        else:
            choices = [view.context() for view in views]
            context = {'instruction': self.mission.instruction, 'explored_views': len(self.exploration.looked),
                       'estimated_visible_cells': len(self.exploration.seen),
                       'semantic_sightings': self.memory.semantic_sightings(self.device, self.skills.frame.epoch, limit=6),
                       'recent': self.memory.context(self.device, 3)['recent']}
            try:
                selected = await self._current(self.model.select(objective, choices, context), plan)
                candidate = next((view for view in views if view.waypoint.id == selected), None)
                if candidate is None:
                    raise ValueError('model selected a view outside the current candidates')
                source = getattr(self.model, 'choice_source', 'edge_model')
            except ValueError:
                candidate, source = views[0], 'nearest_available'
        self.record('view_selected', plan.revision, source=source, candidate_count=len(views),
                    candidate_distances_m=[round(view.distance_m, 2) for view in views], **candidate.context())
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
        capture = {'waypoint': id_, 'image': image_id, 'description': description, 'observer_pose_m': observation.pose,
                   'heading_rad': observation.heading, 'camera_stamp_s': observation.camera_stamp}
        self.captures.append(capture)
        self.record('scene_observed', plan.revision, **capture)
        return capture

    def _save_photo(self, plan: Assignment, step: Step, index: int) -> dict:
        self._assert_current(plan)
        evidence = self.evidence[-1]
        subject = step.required_text or step.text
        path = self.memory.save_photo(index, subject, evidence['image'])
        photo = {'file': path, 'target': step.text, 'required_text': step.required_text,
                 'approach_requested': step.approach, **evidence}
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

    def _depression(self, box, pitch) -> float | None:
        """Angle below the horizon of the box centre (pitch positive looks down; 16:9 image)."""
        if not box or pitch is None:
            return None
        half = math.atan(math.tan(math.radians(self.skills.profile.camera_horizontal_fov_deg / 2)) * 9 / 16)
        return pitch + math.atan(((box[1] + box[3]) / 1000 - 1) * math.tan(half))

    def _object_xy(self, pose, heading: float, box, depth: float | None, pitch=None):
        """Depth-located (x, y, z) of a detection; z is None without a camera pitch."""
        if not box or depth is None:
            return None
        bearing = heading + horizontal_angle(box, self.skills.profile.camera_horizontal_fov_deg)
        down = self._depression(box, pitch)
        reach = depth * math.cos(down) if down is not None else depth
        z = pose[2] - depth * math.sin(down) if down is not None and len(pose) > 2 else None
        return pose[0] + reach * math.cos(bearing), pose[1] + reach * math.sin(bearing), z

    @staticmethod
    def _same_object(a, b) -> bool:
        # depth-located positions scatter ~1 m sideways; the height (logged) scatters as much (one look-alike under a
        # table read -0.4 to 0.5 m), so it does not separate objects
        return math.dist(a[:2], b[:2]) < 1.2

    def _is_rejected(self, xy=None, ray=None) -> bool:
        """A located detection near a rejected look-alike, or a sighting ray passing right by one."""
        for rejected in self._rejected_xy:
            rx, ry = rejected[:2]
            if xy is not None and self._same_object(xy, rejected):
                return True
            if ray is not None:
                (ox, oy), (dx, dy) = ray
                along = (rx - ox) * dx + (ry - oy) * dy
                if along > 0 and abs((rx - ox) * dy - (ry - oy) * dx) < 0.8:
                    return True
        return False

    def _sighting_fresh(self, item: dict, fov: float) -> bool:
        return not self._is_rejected(ray=bearing_ray(item, fov))

    def _reject_contradictions(self, plan, observation: Observation, objects: list[dict]) -> None:
        """Look-alikes seen with a visibly wrong attribute (e.g. a blue handle) in any view are excluded by position, so a
        later view in which that part is hidden cannot promote them."""
        if getattr(self.open_detector, 'compact', False):
            return                                          # compact answers misread parts too often to exclude on
        for item in objects:
            if item.get('match') is False:
                xy = self._object_xy(observation.pose, observation.heading, item['box_1000'],
                                     observation.subject_depth_m(item['box_1000']),
                                     observation.metadata.get('gimbal_pitch_rad'))
                if xy is not None and hasattr(self.open_detector, 'recognize'):
                    frame = observation.epoch, hashlib.sha256(observation.jpeg).digest()
                    corroborated = any(key != frame and any(self._same_object(point, xy) for point in points)
                                       for key, points in self._local_contradictions.items() if key[0] == frame[0])
                    self._local_contradictions.setdefault(frame, []).append(xy)
                    if not corroborated:
                        continue
                self._reject(plan, xy, 'visible contradicting attribute')

    def _reject(self, plan: Assignment | None, xy, why: str) -> None:
        if xy is None or self._is_rejected(xy=xy):
            return
        if 'close-up' in why:
            # a close-up can misread one frame (shadow, trim); two independent votes at one place are required
            votes = [v for v in self._closeup_votes if self._same_object(v, xy)]
            self._closeup_votes.append(tuple(xy))
            if not votes:
                self.record('candidate_doubted', plan.revision if plan else None, xy=_rounded(xy), reason=why)
                return
        self._rejected_xy.append(tuple(xy))
        self._recall_pending = True
        self.record('candidate_rejected', plan.revision if plan else None, xy=_rounded(xy), reason=why)

    async def _final_check(self, plan: Assignment, step: Step) -> bool:
        """Before a photo or a finding is accepted: the cloud re-checks the close-up crop part by part (the edge yes/no
        check and far-away views accept look-alikes, e.g. a yellow toolbox whose blue handle is hidden under a table)."""
        if not (self.overview and hasattr(self.open_detector, 'verify_closeup')) or not self.evidence:
            return True
        current = self.evidence[-1]
        if not current.get('box_1000'):
            return True
        check = await self._current(self.open_detector.verify_closeup(step.text, self.memory.load_image(current['image']),
                                                                      current['box_1000']), plan)
        self.record('final_closeup_checked', plan.revision, image=current['image'], box=current['box_1000'], **check)
        box = current['box_1000']
        if check['match'] is False and max(box[2] - box[0], box[3] - box[1]) < 700:
            self._reject(plan, self._object_xy(current['observer_pose_m'], current['heading_rad'], box,
                                               current.get('subject_depth_m'), current.get('gimbal_pitch_rad')),
                         'final close-up')
        return bool(check['match'])

    async def _center_subject_pitch(self, plan: Assignment, observed: dict) -> None:
        """Keep an approached subject vertically centred with the gimbal (it sinks in the image as the robot closes in)."""
        box = observed.get('box_1000')
        pitch = self.last_state.get('gimbal_pitch')
        if not box or pitch is None or 'gimbal' not in self.skills.profile.capabilities:
            return
        centre = (box[1] + box[3]) / 2
        if 380 <= centre <= 620:
            return
        half_h = math.atan(math.tan(math.radians(self.skills.profile.camera_horizontal_fov_deg / 2)) * 9 / 16)
        offset = math.atan((centre - 500) / 500 * math.tan(half_h))      # positive: below the image centre
        target = min(math.radians(60), max(math.radians(-20), pitch + offset))
        if abs(target - pitch) >= math.radians(3):
            self.record('camera_reframing', plan.revision, pitch_rad=round(target, 3), reason='centre approached subject')
            await self._finish_dispatch(self.skills.aim_camera(target))
            self.last_state = await self._current(self.skills.get_state(), plan)

    def _subject_is_ready(self, plan: Assignment, step: Step, index: int) -> bool:
        current = self.evidence[-1]
        if current.get('box_1000'):
            self._remember_sighting(step, current)
        if not step.approach:
            return True
        if not current.get('box_1000'):
            return False
        limits = self.mission.photo_range_m
        reference = self._photo_references.get(index)
        if reference is None:
            self._photo_references[index] = current
            self.record('photo_approach_reference', plan.revision, step=index+1, **current)

        measured = None
        range_reference = None
        if self.mission.photo_range_source in MEASURED_RANGE:
            depth = current.get('subject_depth_m')
            if depth is not None:
                # A map ray accepts a hit in a face-neighbour of the sampled voxel.
                # Points in those two cells can be sqrt(2² + 1² + 1²) cell widths apart.
                error = math.sqrt(6) * current.get('range_voxel_m', 0.0)
                measured = PhotoRange(depth, max(0.0, depth-error), depth+error, self.mission.photo_range_source)
        else:
            references = self._range_references.setdefault(index, [])
            for view in references:
                measured = estimate_photo_range(view, current, self.skills.profile.camera_horizontal_fov_deg)
                if measured is not None:
                    range_reference = view
                    break
            left, top, right, bottom = current['box_1000']
            if (min(left, top, 1000-right, 1000-bottom) >= 25
                    and all(view['image'] != current['image'] for view in references)):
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
        self.record(event, plan.revision, step=index+1, image=current['image'],
                    estimate=asdict(measured) if measured else None, target_interval_m=limits, accepted=accepted,
                    range_reference_image=range_reference['image'] if range_reference else None)
        if reference is None and not accepted:
            self._exploration_limit = min(self.mission.max_actions, self._exploration_limit + 8)
        return accepted

    def _remember_view(self, look: tuple, id_: str, target: str) -> None:
        observed = self.memory.latest_observation(self.device, id_, target)
        if observed:
            self._view_frames[look] = observed

    def _subject_bearing(self, look: tuple, step: Step) -> float | None:
        observed = self._view_frames.get(look)
        # a cloud detector answers in seconds (detection + close-up check ~8-10 s, the robot holds still meanwhile), so its
        # confirmation is older than an edge one when the bearing is used
        max_age = 20.0 if getattr(self.open_detector, 'authoritative', False) else 3.0
        if not observed or observed.get('target') != step.text or time.time() - observed['observed_at_s'] > max_age:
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

    def _remember_sighting(self, step: Step, observed: dict, *, confirmed: bool = True, **extra) -> dict:
        target = step.required_text or step.text
        bearing = self._observed_bearing(observed, recenter_edge=not confirmed)
        sighting = {'target': target, 'image': observed['image'], 'observer_pose_m': observed['observer_pose_m'],
                    'bearing_deg': bearing, 'heading_rad': observed['heading_rad'], 'confirmed': confirmed,
                    'box_1000': observed['box_1000'], 'subject_depth_m': observed.get('subject_depth_m'),
                    'gimbal_pitch_rad': observed.get('gimbal_pitch_rad'), 'observed_at_s': observed['observed_at_s'], **extra}
        if self.skills.frame.epoch is not None:
            self.memory.remember_sighting(self.device, self.skills.frame.epoch, target, sighting)
        return sighting

    def _recall_key(self, sighting: dict, index: int) -> tuple:
        return (index, self.skills.frame.epoch, self.exploration.cell(sighting['observer_pose_m']),
                round(sighting['bearing_deg'] / 20) % 18)

    async def _recall_visual_target(self, plan: Assignment, step: Step, index: int, *,
                                    confirmed_only: bool = False) -> dict | None:
        epoch = self.skills.frame.epoch
        if epoch is None:
            return None
        target = step.required_text or step.text
        fov = self.skills.profile.camera_horizontal_fov_deg
        fresh = lambda items: [item for item in items if self._sighting_fresh(item, fov)
                               and self._recall_key(item, index) not in self._recalled_views]
        matches = fresh(self.memory.semantic_sightings(self.device, epoch, target, limit=50))
        if not matches and self._semantic_index is not None:
            await self._semantic_index
            matches = fresh(self.memory.semantic_sightings(self.device, epoch, target, limit=50))
        if matches:
            if confirmed_only and step.approach and self.mission.photo_range_source in MEASURED_RANGE:
                lower, upper = self.mission.photo_range_m

                def range_gap(item):
                    depth = item.get('subject_depth_m')
                    return math.inf if depth is None else max(lower - depth, depth - upper, 0.0)

                # All these views passed the appearance check. Break range ties in detector-score order.
                return min(matches, key=range_gap)
            return matches[0]
        if confirmed_only:
            return None
        hints = fresh(self.memory.semantic_sightings(self.device, epoch, target, confirmed_only=False, limit=50))
        if hints:
            return hints[0]
        frames = [frame for frame in self.memory.observation_frames(self.device) if frame.get('odom_epoch') == epoch]
        for frame in frames[:6] + frames[-6:]:
            sighting = await self._index_visual_target(plan, step, frame)
            if sighting is not None and fresh([sighting]):
                return sighting
        return None

    async def _index_visual_target(self, plan: Assignment, step: Step, frame: dict) -> dict | None:
        target = step.required_text or step.text
        key = target, frame['image']
        if key in self._semantic_checks:
            return None
        self._semantic_checks.add(key)
        self._semantic_attempts[target] += 1
        observation = Observation(self.memory.load_image(frame['image']), {}, tuple(frame['observer_pose_m']),
                                  frame['heading_rad'], frame['odom_epoch'], frame['observed_at_s'])
        detector = self._visual_detector(step, index_only=True)
        result = await self._current(detector(step.text, observation), plan)
        if result.box and (result.confirmed or result.reframe):
            return self._remember_sighting(step, {**frame, 'box_1000': result.box, 'subject_depth_m': None},
                                           confirmed=result.confirmed)
        return None

    async def _index_upcoming_target(self, plan: Assignment, look: tuple, index: int) -> None:
        epoch = self.skills.frame.epoch
        frame = self._view_frames.get(look)
        if epoch is None or not frame:
            return
        upcoming = []
        for step in self.steps[index+1:]:
            target = step.required_text or step.text
            if (step.skill in VISUAL_TARGET_SKILLS and (target, frame['image']) not in self._semantic_checks
                    and not self.memory.semantic_sightings(self.device, epoch, target, limit=1)):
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
        self._recalled_views.add(self._recall_key(sighting, index))
        frame = self.skills.frame
        state = await self._current(self.skills.get_state(), plan)
        current = frame.to_local(point3(state['position'], 'position'))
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
                current = frame.to_local(point3(self.last_state['position'], 'position'))
            turn_only = math.dist(current, viewpoint) <= 0.22
            await self._navigate_waypoint(plan, Waypoint(f'recall_{index+1}', current if turn_only else viewpoint, yaw),
                                          turn_only=turn_only, view_pose=True, returning=ego and not turn_only)
            return True
        except RobotUnavailable:
            raise
        except SkillError as exc:
            self.record('recall_revisit_unavailable', plan.revision, target=sighting['target'], error=str(exc)[:240])
            return False

    async def _skip_cached_bearing(self, plan: Assignment, view: CandidateView, step: Step, detector) -> bool:
        key = view.cell, view.orientation
        cached = self._view_frames.get(key)
        if (step.skill != 'photograph_object' or view.orientation is None or not cached
                or cached.get('odom_epoch') != self.skills.frame.epoch
                or time.time() - cached['observed_at_s'] > 120
                or math.dist(self.last_state['position'], cached['observer_pose_m']) > 0.22):
            return False
        jpeg = self.memory.load_image(cached['image'])
        observation = Observation(jpeg, {}, tuple(cached['observer_pose_m']), cached['heading_rad'],
                                  self.last_state['odom_epoch'], cached['observed_at_s'])
        decision = await self._current(detector(step.text, observation), plan)
        if decision.confirmed or decision.uncertain or decision.box:
            return False
        self.exploration.looked.add(key)
        self.record('cached_view_checked', plan.revision, waypoint=view.waypoint.id, image=cached['image'], target=step.text)
        return True

    async def _try_reframe(self, plan: Assignment, step: Step, id_: str, detector) -> bool:
        observed = self.memory.latest_observation(self.device, id_, step.text)
        if not observed or not observed.get('reframe') or self.actions >= self._exploration_limit:
            return False
        box = observed.get('box_1000')
        pitch = self.last_state.get('gimbal_pitch')
        if not box:
            return False
        if abs((box[0] + box[2])/2 - 500) > 250:
            frame = self.skills.frame
            aim = math.remainder(self._observed_bearing(observed, recenter_edge=True) - math.degrees(frame.heading), 360)
            position = frame.to_local(point3(self.last_state['position'], 'position'))
            self._remember_sighting(step, observed, confirmed=False)
            self.actions += 1
            await self._navigate_waypoint(plan, Waypoint(id_+'_frame', position, aim), turn_only=True, view_pose=True)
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
                adjusted = min(math.radians(45), max(math.radians(-20),
                               current_pitch + math.radians(10 if bottom_cut else -10)))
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

    async def _frame_photo(self, target: str, observation: Observation, *, required_text: str, approach: bool,
                           require_full_outline: bool = True, index_only: bool = False) -> Detection:
        options = {} if require_full_outline else {'require_full_outline': False}
        verify = partial(self.model.frame_object, target, observation, required_text=required_text, approach=approach,
                         **options)
        return await self._verify_observation((target, required_text, approach, require_full_outline), observation, verify,
                                              index_only=index_only)

    async def _detect_target(self, target: str, observation: Observation, *, index_only: bool = False) -> Detection:
        return await self._verify_observation((target, None, False), observation,
                                              partial(self.model.detect, target, observation), index_only=index_only)

    def _visual_detector(self, step: Step, *, index_only: bool = False):
        if step.skill == 'photograph_object' or step.required_text:
            return partial(self._frame_photo, required_text=step.required_text,
                           approach=step.approach or index_only, require_full_outline=step.require_full_outline,
                           index_only=index_only)
        return partial(self._detect_target, index_only=index_only)

    async def _inspect_visual_target(self, plan: Assignment, view_id: str, step: Step, detector,
                                     *, prechecked=None) -> bool:
        return await self._inspect(plan, view_id, step.text, detector=detector, prechecked=prechecked,
                                   confirm_frames=1 if step.skill == 'photograph_object' else 2)

    async def _verify_observation(self, subject, observation: Observation, verify, *,
                                  index_only: bool = False) -> Detection:
        if self.open_detector is None:
            return await verify()
        key = subject, observation.epoch, hashlib.sha256(observation.jpeg).digest()
        if key in self._visual_checks:
            self._visual_checks.move_to_end(key)
            return self._visual_checks[key]
        if hasattr(self.open_detector, 'recognize'):
            photo = len(subject) == 4
            result = await self.open_detector.recognize(
                subject[0], observation, photo=photo, required_text=subject[1] or '', approach=subject[2],
                full_outline=photo and subject[3], read_text=getattr(self.model, 'read_text', None),
                margin=getattr(self.model, 'frame_margin', 25))
        else:
            result = await self._verify_candidates(subject, observation, verify, index_only=index_only)
        if result.confirmed or not index_only and not (hasattr(self.open_detector, 'recognize') and result.uncertain):
            self._visual_checks[key] = result
            if len(self._visual_checks) > 32:
                self._visual_checks.popitem(last=False)
        return result

    async def _verify_candidates(self, subject, observation: Observation, verify, *, index_only: bool) -> Detection:
        target = subject[0]
        unresolved = Detection(False, detail='no verified open-vocabulary candidate', uncertain=True)
        try:
            candidates = await self.open_detector.detect(target, observation)
            if getattr(self.open_detector, 'authoritative', False) and hasattr(self.open_detector, 'survey'):
                self._reject_contradictions(None, observation, await self.open_detector.survey(target, observation.jpeg))
        except (OSError, RuntimeError, ValueError) as exc:
            self.record('open_detection_unavailable', target=target, error=str(exc)[:160])
            return unresolved if index_only else await verify()
        reframe = None
        edge_candidate = next((candidate for candidate in candidates
                               if candidate.score >= 0.25 and candidate.near_image_edge), None)
        edge_hint = None
        if edge_candidate is not None:
            edge_hint = Detection(False, edge_candidate.box, 'object candidate touches the image edge',
                                  uncertain=True, reframe=True)
        authoritative = getattr(self.open_detector, 'authoritative', False)
        for candidate in candidates[:1 if index_only else 2]:
            self.record('open_detection_candidate', target=target, label=candidate.label,
                        box=candidate.box, score=round(candidate.score, 3), camera_stamp_s=observation.camera_stamp,
                        index_only=index_only)
            located = self._object_xy(observation.pose, observation.heading, candidate.box,
                                      observation.subject_depth_m(candidate.box),
                                      observation.metadata.get('gimbal_pitch_rad')) if authoritative else None
            if located is not None and self._is_rejected(xy=located):
                self.record('rejected_candidate_skipped', target=target, box=candidate.box, xy=_rounded(located))
                continue
            if authoritative and candidate.score < 0.5:
                # The distinguishing parts are not visible here; the edge yes/no check would accept a look-alike.
                # At an image edge the part may simply be cut off: ask for a reframe (turn / gimbal).
                reframe = reframe or Detection(False, candidate.box, 'distinguishing parts not visible', uncertain=True,
                                               reframe=candidate.near_image_edge)
                continue
            result = await verify(suggested_box=candidate.box)
            box_ = result.box or candidate.box
            if (result.confirmed and authoritative and not index_only and hasattr(self.open_detector, 'verify_closeup')
                    and min(box_[2] - box_[0], box_[3] - box_[1]) >= 40):   # tiny and far: approach first, verify nearer
                # the edge yes/no check accepts look-alikes; the cloud re-checks the zoomed crop part by part
                check = await self.open_detector.verify_closeup(target, observation.jpeg, result.box or candidate.box)
                self.record('closeup_checked', target=target, box=result.box or candidate.box, **check)
                if not check['match']:
                    # too close to judge (the subject fills the frame: shadow and table read as its colours)
                    if check['match'] is False and max(box_[2] - box_[0], box_[3] - box_[1]) < 700:
                        self._reject(None, located, 'close-up')
                    result = Detection(False, result.box, 'close-up: distinguishing parts not confirmed', uncertain=True,
                                       reframe=check['is_item'] and check['match'] is None)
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
        if authoritative or self._detector_misses[subject] % 3 != 1:
            return unresolved
        return await verify()

    async def _navigate_view(self, plan: Assignment, view: CandidateView, step: Step, detector, *, subject_approach=False):
        photo = None
        observed = None
        redirected = False
        retry_at = 0.0
        sampling: Counter[str] = Counter()
        field_of_view = self.skills.profile.camera_horizontal_fov_deg
        leg_start = self.last_state.get('position')
        # in-flight steering samples every frame; with a cloud detector that only queues requests behind each other
        can_redirect = (not subject_approach and step.approach and not hasattr(self.open_detector, 'recognize')
                        and not getattr(self.open_detector, 'authoritative', False)
                        and not step.required_text and view.orientation is None
                        and callable(getattr(self.skills.robot, 'replace_goal', None))
                        and self.last_state.get('backend') == 'ego_planner')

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
                            candidates = await self._current(self.open_detector.detect(step.text, observation), plan)
                        except (OSError, RuntimeError, ValueError) as exc:
                            self.record('open_detection_unavailable', plan.revision, target=step.text, error=str(exc)[:160])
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
                                if (prior_epoch == observation.epoch and 0 < stamp-prior_stamp <= 1.5
                                        and abs(math.remainder(bearing-prior_bearing, math.tau)) <= math.radians(18)):
                                    detection = Detection(True, candidate.box, 'consistent open-vocabulary candidates')
                                    sampling['agreed_bearings'] += 1
                                    self.record('open_detection_track', plan.revision, target=step.text,
                                                camera_stamp_s=stamp, previous_camera_stamp_s=prior_stamp,
                                                score=round(candidate.score, 3), box=candidate.box)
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
            if (not detection.confirmed or not detection.box or observation.epoch != state.get('odom_epoch')
                    or clock.time() - observation.metadata['received_monotonic_s'] > 2.5):
                return None
            bearing = approach_bearing(observation, detection.box, field_of_view)
            if bearing is None:
                return None
            leg = min(0.65, self.mission.max_leg_m)
            target = (position[0] + leg*math.cos(bearing), position[1] + leg*math.sin(bearing), active_position[2])
            if math.dist(target, active_position) < 0.30:
                return None
            frame = self.skills.frame
            offset = frame.to_local(target)
            if not self.mission.contains(offset):
                return None
            retry_at = clock.time() + 0.65
            sampling['steering_proposals'] += 1
            return Waypoint(view.waypoint.id+'_visual', offset, math.degrees(bearing-frame.heading)), observation

        def on_redirect():
            nonlocal redirected
            redirected = True

        sampler = asyncio.create_task(sample_while_moving()) if can_redirect else None
        try:
            preview_arrival = step.skill == 'photograph_object' and not step.approach and view.orientation is None
            await self._navigate_waypoint(plan, view.waypoint, turn_only=view.orientation is not None,
                                          on_approach=on_approach if preview_arrival else None,
                                          view_pose=detector is not None,
                                          view_height_tolerance_m=0.06 if subject_approach else 0.15,
                                          redirect=redirect if sampler else None, on_redirect=on_redirect if sampler else None)
            if photo is not None:
                preview = await photo
                if preview:
                    observation, detection, _ = preview
                    at_arrival = math.dist(observation.pose, self.last_state['position']) < 0.12
                    aligned = abs(math.remainder(observation.heading - self.last_state['heading'], 2*math.pi)) < math.radians(8)
                    if at_arrival and aligned and (detection.confirmed or not detection.uncertain):
                        return preview
            return None
        finally:
            if sampler is not None:
                sampler.cancel()
                await asyncio.gather(sampler, return_exceptions=True)
                if self.open_detector is not None:
                    self.record('in_flight_vision_summary', plan.revision, waypoint=view.waypoint.id,
                                steering_accepted=redirected, **sampling)
            if photo is not None:
                if not photo.done():
                    photo.cancel()
                await asyncio.gather(photo, return_exceptions=True)

    async def _explore(self, plan: Assignment, step: Step, index: int) -> dict:
        initial_map = await self._current(self.skills.read_exploration_map(), plan)
        if initial_map.get('status') != 'ready':
            raise SkillError('a fresh occupancy map is required before starting exploration')
        await self._takeoff_if_needed(plan)
        frame = self.skills.frame
        self.last_state = await self._current(self.skills.get_state(), plan)
        if self._search_height is None:
            self._search_height = frame.to_local(point3(self.last_state['position'], 'search position'))[2]
        captures_before = self._captures_before
        detector = self._visual_detector(step) if step.skill in VISUAL_TARGET_SKILLS else None
        rear_view_pending = detector is not None and self.mission.exploration_strategy != 'frontier'
        revisited = False
        if detector and index not in self._recall_attempted:
            # Rejections made while mapping have already been applied to the ranked sightings below.
            self._recall_pending = False
            recalled = await self._recall_visual_target(plan, step, index)
            if recalled is None and self.overview and not self._object_pass_done:
                recalled = await self._object_pass_then_recall(plan, step, index)
            if recalled is not None:
                revisited = await self._revisit_visual_sighting(plan, recalled, index)
                rear_view_pending = rear_view_pending and not revisited
            self._recall_attempted.add(index)
        prechecked = None
        approach_source = None
        # A recalled view is inspected even when the mapping prerequisite already looked from that cell.
        approach_view_id = f'recall_{index+1}' if revisited else None
        mapping = step.skill == 'map_area'
        while self.actions < self._exploration_limit:
            if detector and self._recall_pending and self.overview and not approach_view_id:
                self._recall_pending = False                  # next candidate from the overview, if any is left
                recalled = await self._recall_visual_target(plan, step, index)
                if recalled is None and not self._object_pass_done:
                    recalled = await self._object_pass_then_recall(plan, step, index)
                if recalled is not None and await self._revisit_visual_sighting(plan, recalled, index):
                    approach_view_id = f'recall_{index+1}_{len(self._rejected_xy)}'
                    approach_source = None
            # complete mapping (default): the whole room first, even once the target is matched
            settled = mapping and not self.overview.get('complete', True) and self._overview_settled(index)
            if mapping and (self._now() >= self._map_deadline or settled):
                return await self._finish_map_area(plan, index, captures_before, 'overview_settled'
                                                   if settled else 'map_time_share_reached')
            self.last_state = await self._current(self.skills.get_state(), plan)
            battery = self.last_state.get('battery_fraction')
            threshold = self.skills.profile.return_battery_threshold
            remaining = self.deadline - self._now()
            if (self.skills.flight_owned and 0 < self.mission.return_time_reserve_s
                    and remaining <= self.mission.return_time_reserve_s
                    and any(item.skill == 'return_home' for item in self.steps[index+1:])):
                self._return_reason = 'return_time_reserve_reached'
                self.record(self._return_reason, plan.revision, remaining_s=round(remaining, 2))
                return self._exploration_result(step, self._return_reason, captures_before)
            if (self.skills.flight_owned and battery is not None
                    and (battery <= threshold or math.isclose(battery, threshold, abs_tol=1e-7))):
                self._return_reason = 'return_battery_reserve_reached'
                self.record(self._return_reason, plan.revision, battery_fraction=battery,
                            return_battery_threshold=threshold)
                return self._exploration_result(step, self._return_reason, captures_before)
            local_position = frame.to_local(point3(self.last_state['position'], 'position'))
            local_heading = math.degrees(self.last_state['heading'] - frame.heading)
            local_map = None
            look = self.exploration.cell(local_position), round(local_heading / 90) % 4
            if approach_view_id or look not in self.exploration.looked:
                id_ = approach_view_id or f'current_{look[0][0]}_{look[0][1]}_{look[1]}'
                approach_view_id = None
                self.active = id_
                self.actions += 1
                try:
                    if detector:
                        matched = await self._inspect_visual_target(plan, id_, step, detector, prechecked=prechecked)
                        if not matched:
                            original_state = self.last_state
                            matched = await self._try_reframe(plan, step, id_, detector)
                            if self.last_state is not original_state:
                                self.exploration.mark_observed(local_position, local_heading)
                                local_position = frame.to_local(point3(self.last_state['position'], 'position'))
                                local_heading = math.degrees(self.last_state['heading'] - frame.heading)
                                look = self.exploration.cell(local_position), round(local_heading / 90) % 4
                        self._remember_view(look, id_, step.text)
                        if matched:
                            rear_view_pending = False
                            if self.overview and step.approach and self.evidence:
                                await self._center_subject_pitch(plan, self.evidence[-1])
                            if (((step.skill == 'find' and not step.approach)
                                    or self._subject_is_ready(plan, step, index)) and await self._final_check(plan, step)):
                                if step.skill == 'photograph_object':
                                    result = self._save_photo(plan, step, index)
                                    if self.overview:
                                        # hold the view for a few more frames: a frame taken right after a gimbal or
                                        # body turn can be stale for downstream consumers (e.g. a scoring camera)
                                        for _ in range(3):
                                            await self._current(asyncio.sleep(0.4), plan)
                                            await self._current(self.skills.observe(), plan)
                                    return result
                                for evidence in self.evidence:
                                    if evidence.get('box_1000'):
                                        self._remember_sighting(step, evidence)
                                result = {'status': 'found', 'target': step.text, 'evidence': list(self.evidence)}
                                if step.approach:
                                    distance = self._photo_ranges[index]
                                    result['subject_range_m'] = round(distance.estimate_m, 2)
                                    result['subject_range_interval_m'] = [round(distance.lower_m, 2),
                                                                         round(distance.upper_m, 2)]
                                self.record('target_found', plan.revision, **result)
                                return result
                    elif mapping:
                        await self._keyframe(plan, id_, index)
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
                    self._view_failures += 1
                    self.failures[id_] += 1
                    self._current_attempts[id_] += 1
                    self.record('skill_failed', plan.revision, waypoint=id_, error=str(exc)[:240])
                    if self._current_attempts[id_] < 2:
                        continue
                    self.exploration.mark_observed(local_position, local_heading)
            if self.actions + 2 > self._exploration_limit:
                # Reserve the observation after each navigation. Arriving with no camera budget wastes the leg.
                break
            if local_map is None:
                local_map = await self._current(self.skills.read_exploration_map(), plan)
            trace = {'revision': plan.revision, 'actions': self.actions} if self.view_traces is not None else None
            last_observation = self._view_frames.get(look, {}) if detector else {}
            measured = self._photo_ranges.get(index)
            box = last_observation.get('box_1000')
            oversized = bool(box and last_observation.get('reframe')
                             and (box[2]-box[0] >= 900 or box[3]-box[1] >= 900))
            retreat = oversized or (measured is not None and measured.lower_m < self.mission.photo_range_m[0])
            bearing = self._subject_bearing(look, step) if detector else None
            approach = None
            if (step.approach and bearing is not None and (last_observation.get('confirmed') or oversized)
                    and approach_source != last_observation['image']):
                approach_source = last_observation['image']
                distance = 0.38 if oversized else 0.65
                if measured and box and not oversized:
                    distance = photo_approach_distance(
                        measured, self.mission.photo_range_m, box, retreat=retreat,
                        # a measured range and a live planner allow full legs instead of 1.5 m steps
                        cap_m=self.mission.max_leg_m if measured.source in MEASURED_RANGE and self.overview else 1.5)
                reference = self._photo_references.get(index, last_observation)
                height = frame.to_local(tuple(reference['observer_pose_m']))[2]
                if (self.overview and measured and measured.source in MEASURED_RANGE and not retreat
                        and self.last_state.get('backend') == 'ego_planner'
                        and measured.estimate_m > self.mission.photo_range_m[1] + 0.5):
                    # depth locates the subject: one planned leg to a view inside the photo range (EGO plans the
                    # detour on the live map, as for a return-home leg), instead of several short checked legs
                    here = frame.to_local(point3(self.last_state['position'], 'position'))
                    world_bearing = math.radians(bearing)
                    subject = (here[0] + measured.estimate_m * math.cos(world_bearing),
                               here[1] + measured.estimate_m * math.sin(world_bearing))
                    # stand-off view: inside the photo range, clear of the mapped obstacles at flight height
                    obstacles = self.exploration._obstacles(frame, local_map)
                    near = obstacles[np.abs(obstacles[:, 2] - height) < 0.45, :2] if len(obstacles) else obstacles
                    goal = None
                    back = math.atan2(here[1] - subject[1], here[0] - subject[0])
                    # inside the photo range with some slack (the depth is the camera's, the task limit may be the body's)
                    far = self.mission.photo_range_m[1]
                    for stand in (far - 0.2, far - 0.45, far):
                        for turn in (0, 20, -20, 40, -40, 60, -60):
                            a_ = back + math.radians(turn)
                            q = (subject[0] + stand * math.cos(a_), subject[1] + stand * math.sin(a_))
                            if not len(near) or np.min(np.hypot(near[:, 0] - q[0], near[:, 1] - q[1])) >= 0.8:
                                goal = (q[0], q[1], height)
                                break
                        if goal:
                            break
                    goal = goal or (subject[0] + (far - 0.2) * math.cos(back), subject[1] + (far - 0.2) * math.sin(back), height)
                    reach = math.dist(here[:2], goal[:2])
                    arrival_bearing = math.degrees(math.atan2(subject[1] - goal[1], subject[0] - goal[0]))
                    self.record('direct_subject_approach', plan.revision, depth_m=round(measured.estimate_m, 2),
                                leg_m=round(reach, 2), goal_offset_m=[round(c, 2) for c in goal],
                                bearing_deg=round(arrival_bearing, 1))
                    self.actions += 1
                    try:
                        await self._navigate_waypoint(plan, Waypoint(f'subject_direct_{self.actions}', goal, arrival_bearing),
                                                      returning=True, view_pose=True)
                        approach_view_id = f'subject_direct_{self.actions}'
                        prechecked = None
                        continue
                    except UnconfirmedCorridor as exc:
                        self.record('direct_subject_approach_failed', plan.revision, error=str(exc)[:200])
                    except SkillError as exc:
                        if isinstance(exc, RobotUnavailable):
                            raise
                        self.record('direct_subject_approach_failed', plan.revision, error=str(exc)[:200])
                approach = self.exploration.subject_view(frame, self.last_state, local_map, bearing, height_m=height,
                                                         retreat=retreat, waypoint_id=f'photo_approach_{self.actions}',
                                                         max_distance_m=distance)
                self.record('photo_approach_candidate', plan.revision, image=approach_source,
                            available=approach is not None, target=step.text, bearing_deg=bearing,
                            reference_height_m=height, retreat=retreat)
            rear = None
            if rear_view_pending and bearing is None:
                rear_view_pending = False
                yaw = math.remainder(local_heading + 180, 360)
                direction = round(yaw / 90) % 4
                if (look[0], direction) not in self.exploration.looked:
                    rear = CandidateView(Waypoint(f'rear_view_{index+1}', local_position, yaw),
                                         0.0, None, look[0], direction)
                    self.record('rear_view_requested', plan.revision, target=step.text, yaw_deg=yaw)
            if approach is not None:
                views = [approach]
                trace = None
            elif rear is not None:
                views = [rear]
                trace = None
            else:
                views = self.exploration.candidates(frame, self.last_state, local_map, self._search_height,
                                                    trace=trace, subject_bearing_deg=bearing, retreat_from_subject=retreat)
                if trace is not None:
                    self.view_traces.append(trace)
            # A transit crosses already inspected space. For an approach photo, revisit a different
            # confirmed sighting first if the planner cannot offer a new view or a direct approach.
            transit_only = bool(views) and step.approach and all(view.transit for view in views)
            if detector and self.overview and (not views or transit_only):
                recalled = await self._recall_visual_target(plan, step, index, confirmed_only=transit_only)
                if recalled is not None:
                    self.actions += 1
                    if await self._revisit_visual_sighting(plan, recalled, index):
                        approach_view_id = f'recall_{index+1}_{self.actions}'
                        prechecked = approach_source = None
                    continue
            if not views:
                if mapping:
                    return await self._finish_map_area(plan, index, captures_before, 'reachable_views_exhausted')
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
            if (detector and view.orientation is None
                    and (self._semantic_index is None or self._semantic_index.done())):
                self._semantic_index = asyncio.create_task(self._index_upcoming_target(plan, look, index))
            try:
                prechecked = await self._navigate_view(plan, view, step, detector, subject_approach=view is approach)
                if view is approach:
                    approach_view_id = view.waypoint.id
                if view.orientation is not None:
                    self.exploration.scanned_sectors.add(self.exploration.sector(view.cell))
            except RobotUnavailable:
                raise
            except UnconfirmedCorridor as exc:
                self._view_failures += 1
                if view is not approach:
                    self.exploration.retry_after[view.cell] = time.monotonic() + 3.0
                self.record('view_corridor_unconfirmed', plan.revision, waypoint=self.active, error=str(exc)[:240])
            except SkillError as exc:
                self._view_failures += 1
                self.failures[self.active] += 1
                if view.orientation is not None:
                    self.exploration.failed_looks.add((view.cell, view.orientation))
                elif view is not approach:
                    self.exploration.unreachable.add(view.cell)
                self.record('skill_failed', plan.revision, waypoint=self.active, error=str(exc)[:240])
        if mapping:
            return await self._finish_map_area(plan, index, captures_before, 'exploration_budget_reached')
        return self._exploration_result(step, 'exploration_budget_reached', captures_before)

    # ------------------------------------------------------------------ mapping prerequisite and cloud survey
    def _upcoming_targets(self, index: int) -> list[Step]:
        return [step for step in self.steps[index+1:] if step.skill in VISUAL_TARGET_SKILLS]

    def _overview_settled(self, index: int) -> bool:
        """Every later visual target already has an attribute-matched sighting from the survey."""
        epoch = self.skills.frame.epoch
        fov = self.skills.profile.camera_horizontal_fov_deg
        targets = self._upcoming_targets(index)
        return bool(targets) and all(
            any(self._sighting_fresh(item, fov)
                for item in self.memory.semantic_sightings(self.device, epoch, step.required_text or step.text, limit=50))
            for step in targets)

    async def _keyframe(self, plan: Assignment, id_: str, index: int) -> None:
        observation = await self._current(self.skills.observe(), plan)
        image_id = self.memory.store_image(observation)
        frame = {'image': image_id, 'waypoint': id_, 'observer_pose_m': observation.pose,
                 'heading_rad': observation.heading, 'observed_at_s': observation.time_s, 'odom_epoch': observation.epoch,
                 'camera_stamp_s': observation.camera_stamp, 'gimbal_pitch_rad': observation.metadata.get('gimbal_pitch_rad')}
        self._keyframes.append(frame)
        self.record('keyframe', plan.revision, **frame)
        for step in self._upcoming_targets(index):
            task = asyncio.create_task(self._survey_keyframe(plan, step, frame, observation))
            self._survey_tasks.add(task)
            task.add_done_callback(self._survey_tasks.discard)

    async def _survey_keyframe(self, plan: Assignment, step: Step, frame: dict, observation: Observation) -> None:
        async with self._survey_slots:
            try:
                objects = await self.open_detector.survey(step.text, observation.jpeg)
            except (OSError, RuntimeError, ValueError) as exc:
                self.record('survey_unavailable', plan.revision, image=frame['image'], error=str(exc)[:200])
                return
        self._reject_contradictions(plan, observation, objects)
        for item in objects:
            box = tuple(item['box_1000'])
            self.record('survey_detection', plan.revision, image=frame['image'], target=step.text, box_1000=box,
                        parts=item['parts'], match=item['match'])
            if item['match'] is False or self.skills.frame.epoch is None:
                continue
            extent = max(box[2] - box[0], box[3] - box[1])
            sighting = self._remember_sighting(step, {**frame, 'box_1000': box, 'subject_depth_m': observation.subject_depth_m(box)},
                                               confirmed=bool(item['match']), score=item.get('score', round(extent / 1000, 3)),
                                               source='local_ov' if hasattr(self.open_detector, 'recognize') else 'cloud_survey')
            self.record('semantic_sighting_indexed' if item['match'] else 'semantic_hint_indexed', plan.revision, **sighting)

    def _furniture(self, frame, local_map: dict) -> list[dict]:
        """Clusters of occupied voxels at furniture height (tables, shelves, boxes; not walls), mission frame."""
        pts = self.exploration._obstacles(frame, local_map)
        if not len(pts):
            return []
        cell = 0.2
        low = pts[(pts[:, 2] > 0.25) & (pts[:, 2] < 1.2)]
        cells = {(int(math.floor(x / cell)), int(math.floor(y / cell))) for x, y in low[:, :2]}
        clusters, seen = [], set()
        for start in cells:
            if start in seen:
                continue
            stack, members = [start], []
            seen.add(start)
            while stack:
                c = stack.pop()
                members.append(c)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        n = (c[0] + dx, c[1] + dy)
                        if n in cells and n not in seen:
                            seen.add(n)
                            stack.append(n)
            xs = [(m[0] + 0.5) * cell for m in members]
            ys = [(m[1] + 0.5) * cell for m in members]
            extent = max(max(xs) - min(xs), max(ys) - min(ys)) + cell
            if len(members) >= 3 and extent <= 4.0:            # longer runs are walls or wall-mounted shelving
                clusters.append({'center': (sum(xs) / len(xs), sum(ys) / len(ys)), 'extent': extent, 'cells': len(members)})
        return clusters

    def _seen_close(self, frame, cluster: dict) -> bool:
        """A keyframe already looked at this cluster from close by (within 1.6 m of its edge, inside 30 deg of the axis)."""
        for k in self._keyframes:
            pose = frame.to_local(tuple(k['observer_pose_m']))
            dx, dy = cluster['center'][0] - pose[0], cluster['center'][1] - pose[1]
            if (math.hypot(dx, dy) < cluster['extent'] / 2 + 1.6
                    and abs(math.remainder(math.atan2(dy, dx) - (k['heading_rad'] - frame.heading), math.tau)) < math.radians(30)):
                return True
        return False

    async def _object_overview(self, plan: Assignment, index: int, budget_s: float) -> int:
        """Close look at every piece of furniture (WRP object-overview pass): far frontier views leave small items on
        tables too small for recognition. Viewpoints ~1.6 m beyond each cluster's edge, camera aimed at table height;
        each view is a keyframe for the cloud survey. Ends when the target is matched or the budget is spent."""
        end = self._now() + budget_s
        frame = self.skills.frame
        visited: list[tuple[float, float]] = []
        failed: list[tuple[tuple[float, float], tuple[float, float]]] = []
        views = 0
        complete = self.overview.get('complete', True)
        while self._now() < end and self.actions < self.mission.max_actions and (complete or not self._overview_settled(index)):
            self.last_state = await self._current(self.skills.get_state(), plan)
            local_map = await self._current(self.skills.read_map(), plan)
            here = frame.to_local(point3(self.last_state['position'], 'position'))
            height = self._search_height or here[2]
            pts = self.exploration._obstacles(frame, local_map)
            near = pts[np.abs(pts[:, 2] - height) < 0.45, :2] if len(pts) else pts
            todo = [c for c in self._furniture(frame, local_map)
                    if not any(math.dist(c['center'], v) < 1.2 for v in visited) and not self._seen_close(frame, c)]
            if not todo:
                self._object_pass_exhausted = True
                break
            # Give untried pieces of furniture their first view before revisiting a failed approach.
            target = min(todo, key=lambda c: (sum(math.dist(c['center'], centre) < 1.2 for centre, _ in failed),
                                              math.dist(c['center'], here[:2])))
            stand = target['extent'] / 2 + 1.6
            back = math.atan2(here[1] - target['center'][1], here[0] - target['center'][0])
            goal = None
            clearance = max(0.8, self.mission.clearance_m, local_map.get('planner_radius_m', 0.0))
            for turn in (0, 30, -30, 60, -60, 90, -90, 135, -135, 180):
                a = back + math.radians(turn)
                q = (target['center'][0] + stand * math.cos(a), target['center'][1] + stand * math.sin(a))
                if not self.mission.contains((*q, height)) or any(math.dist(q, previous) < 0.5 for _, previous in failed):
                    continue
                if not len(near) or float(np.min(np.hypot(near[:, 0] - q[0], near[:, 1] - q[1]))) >= clearance:
                    goal = q
                    break
            if goal is None:
                visited.append(target['center'])
                continue
            yaw = math.degrees(math.atan2(target['center'][1] - goal[1], target['center'][0] - goal[0]))
            self.actions += 1
            id_ = f'object_view_{self.actions}'
            self.record('object_view', plan.revision, center=[round(c, 2) for c in target['center']],
                        extent=round(target['extent'], 2), goal=[round(c, 2) for c in goal])
            try:
                await self._navigate_waypoint(plan, Waypoint(id_, (goal[0], goal[1], height), yaw), returning=True,
                                              view_pose=True)
            except RobotUnavailable:
                raise
            except SkillError as exc:
                failed.append((target['center'], goal))
                self.record('object_view_failed', plan.revision, waypoint=id_, error=str(exc)[:200])
                continue
            visited.append(target['center'])
            pitch = self.last_state.get('gimbal_pitch')
            if 'gimbal' in self.skills.profile.capabilities and pitch is not None:
                aim = math.atan2(height - 0.8, max(0.5, stand))          # table-top height, positive pitch looks down
                if abs(aim - pitch) > math.radians(3):
                    await self._finish_dispatch(self.skills.aim_camera(aim))
            await self._keyframe(plan, id_, index)
            views += 1
            if self._survey_tasks:                                  # let this view's survey finish before deciding
                await self._current(asyncio.wait(set(self._survey_tasks), timeout=10), plan)
        return views

    async def _object_pass_then_recall(self, plan: Assignment, step: Step, index: int) -> dict | None:
        """No usable sighting left (all rejected or none): look at the furniture up close, then recall again.
        Resumable: furniture already seen from close by is skipped; the pass is over once nothing is left to look at."""
        remaining = self.deadline - self._now()
        budget = min(self.overview.get('object_pass_s', 150), 0.5 * remaining)
        self._upcoming_targets = lambda _i, s=step: [s]                  # survey this step's target
        try:
            views = await self._object_overview(plan, index - 1, budget)
        finally:
            del self._upcoming_targets
        self._object_pass_done = self._object_pass_exhausted
        if self._survey_tasks:
            await self._current(asyncio.wait(set(self._survey_tasks), timeout=10), plan)
        self.record('object_overview_done', plan.revision, views=views, budget_s=round(budget, 1), from_step=index + 1)
        return await self._recall_visual_target(plan, step, index)

    async def _finish_map_area(self, plan: Assignment, index: int, captures_before: int, reason: str) -> dict:
        if (reason != 'overview_settled' and self.overview.get('object_pass', True) and not self._object_pass_done
                and self._upcoming_targets(index)):
            remaining = self.deadline - self._now()
            budget = min(self.overview.get('object_pass_s', 150), 0.4 * remaining)
            views = await self._object_overview(plan, index, budget)
            self._object_pass_done = self._object_pass_exhausted
            self.record('object_overview_done', plan.revision, views=views, budget_s=round(budget, 1),
                        settled=self._overview_settled(index))
            if self._overview_settled(index):
                reason = 'overview_settled_after_object_pass'
        if self._survey_tasks:
            await self._current(asyncio.wait(set(self._survey_tasks), timeout=8), plan)
        epoch = self.skills.frame.epoch
        fov = self.skills.profile.camera_horizontal_fov_deg
        objects = {}
        for step in self._upcoming_targets(index):
            target = step.required_text or step.text
            groups: list[dict] = []
            for sighting in self.memory.semantic_sightings(self.device, epoch, target, limit=200, confirmed_only=False):
                ray = bearing_ray(sighting, fov)
                for group in groups:
                    if group['confirmed'] == sighting['confirmed'] and _rays_agree(group['rays'][0], ray):
                        group['rays'].append(ray)
                        break
                else:
                    groups.append({'confirmed': sighting['confirmed'], 'rays': [ray], 'best_image': sighting['image']})
            objects[target] = [{'attributes_match': group['confirmed'], 'views': len(group['rays']),
                                'position_m': triangulate(group['rays']), 'best_image': group['best_image']}
                               for group in groups]
        summary = {'status': 'completed', 'reason': reason, 'keyframes': len(self._keyframes),
                   'visited_cells': len(self.exploration.visited), 'estimated_visible_cells': len(self.exploration.seen),
                   'cloud_calls': getattr(self.open_detector, 'calls', None), 'objects': objects}
        (self.memory.directory / 'overview.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        self.record('area_mapped', plan.revision, **summary)
        self._mapped_exploration = self.exploration
        return summary

    def _exploration_result(self, step: Step, reason: str, captures_before: int) -> dict:
        exhausted = reason == 'reachable_views_exhausted' and not self._view_failures
        status = 'not_found' if step.skill == 'find' and exhausted and not self.mission.map_limited else 'inconclusive'
        return {'status': status, 'reason': reason, 'views': self.captures[captures_before:],
                'visited_cells': len(self.exploration.visited), 'estimated_visible_cells': len(self.exploration.seen)}

    async def _navigate_waypoint(self, plan: Assignment, waypoint: Waypoint, *, turn_only: bool = False,
                                 on_approach=None, returning: bool = False, view_pose: bool = False,
                                 redirect=None, on_redirect=None, view_height_tolerance_m: float = 0.15) -> None:
        if self.mission.map_limited and not self._return_route:
            self._return_route.append((0.0, 0.0, self.mission.takeoff_height if self.skills.flight_owned else 0.0))
        dispatches = self.skills.waypoints_dispatched
        try:
            await super()._navigate_waypoint(plan, waypoint, turn_only=turn_only, on_approach=on_approach,
                                             returning=returning, view_pose=view_pose, redirect=redirect, on_redirect=on_redirect,
                                             view_height_tolerance_m=view_height_tolerance_m)
        except RobotUnavailable:
            raise
        except SkillError:
            if self.mission.map_limited and self.skills.waypoints_dispatched > dispatches:
                state = await self._current(self.skills.check_hold(), plan)
                reached = self.skills.frame.to_local(point3(state['position'], 'position'))
                if math.dist(self._return_route[-1], reached) > 0.05:
                    self._remember_return_waypoint(reached)
                    self.record('partial_waypoint_reached', plan.revision, waypoint=waypoint.id, offset_m=reached)
            raise
        if self.mission.map_limited and not turn_only:
            offset = (self.skills.frame.to_local(point3(self.last_state['position'], 'position'))
                      if self.last_state.get('reached_view_pose') or redirect else waypoint.offset)
            self._remember_return_waypoint(offset)

    def _remember_return_waypoint(self, offset: tuple[float, float, float]) -> None:
        for index in range(len(self._return_route)-1, -1, -1):
            if math.dist(self._return_route[index], offset) <= 0.05:
                del self._return_route[index+1:]
                return
        self._return_route.append(offset)

    def _remember_replaced_leg(self, preview, state: dict) -> bool:
        recorded = super()._remember_replaced_leg(preview, state)
        if recorded and self.mission.map_limited:
            self._remember_return_waypoint(self.skills.frame.to_local(point3(state['position'], 'redirect origin')))
        return recorded

    async def _follow_return_route(self, plan: Assignment, stop_index: int = 0) -> None:
        partial_legs = 0
        recovery_rechecked = False
        while len(self._return_route) > stop_index + 1:
            waypoint = Waypoint(f'home_leg_{len(self._return_route)-1}', self._return_route[-2], 0.0)
            self.active = waypoint.id
            try:
                await self._navigate_waypoint(plan, waypoint)
                partial_legs = 0
                recovery_rechecked = False
            except UnconfirmedCorridor:
                try:
                    recovery, rejoins = await self._current(
                        self.skills.preview_return_recovery(self._return_route[stop_index:-1], allow_progress=partial_legs < 2), plan)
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
                self.record('return_recovery', plan.revision, blocked=waypoint.id,
                            waypoints=[asdict(point) for point in recovery])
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

    async def _return_home(self, plan: Assignment) -> dict:
        ego_return = self.last_state.get('backend') == 'ego_planner'
        if not ego_return:
            await self._follow_return_route(plan)
        z = self.mission.takeoff_height if self.last_state.get('airborne') else 0.0
        home = (0.0, 0.0, z)
        position = self.skills.frame.to_local(point3(self.last_state['position'], 'position'))
        distance = math.dist(position, home)
        if distance > self.skills.profile.arrival_m:
            if not ego_return and distance > self.mission.max_leg_m:
                raise SkillError('no known short leg from the current position to the start')
            self.active = 'home'
            await self._navigate_waypoint(plan, Waypoint('home', home), returning=ego_return)
        return {'status': 'completed', 'waypoint': 'home', 'state': self.last_state}

    async def _move(self, plan: Assignment, index: int, step: Step) -> dict:
        if step.skill == 'return_home':
            self.last_state = await self._current(self.skills.get_state(), plan)
            if self.mission.map_limited or self.last_state.get('backend') == 'ego_planner':
                return await self._return_home(plan)
        await self._takeoff_if_needed(plan)
        frame = self.skills.frame
        self.last_state = await self._current(self.skills.get_state(), plan)
        current = frame.to_local(point3(self.last_state['position'], 'position'))
        heading = self.last_state['heading'] - frame.heading
        if index not in self._step_waypoints:
            if step.skill == 'return_home':
                z = self.mission.takeoff_height if self.skills.flight_owned else 0.0
                self._step_waypoints[index] = Waypoint('home', (0, 0, z), 0.0)
            else:
                x, y, z = step.offset
                c, s = math.cos(heading), math.sin(heading)
                destination = current[0]+c*x-s*y, current[1]+s*x+c*y, current[2]+z
                self._step_waypoints[index] = Waypoint(f'move_{index+1}', destination,
                                                       math.remainder(math.degrees(heading)+step.yaw_deg, 360))
        waypoint = self._step_waypoints[index]
        self.active = waypoint.id
        await self._navigate_waypoint(plan, waypoint, turn_only=step.skill == 'move' and not any(step.offset))
        return {'status': 'completed', 'waypoint': waypoint.id, 'state': self.last_state}

    async def _execute_step(self, plan: Assignment, index: int, step: Step) -> dict:
        if self._failed_step is not None and step.skill not in ('return_home', 'land'):
            return {'status': 'skipped', 'reason': 'prerequisite_not_completed', 'blocked_by_step': self._failed_step}
        if self._return_reason and step.skill not in ('return_home', 'land'):
            return {'status': 'inconclusive', 'reason': self._return_reason}
        if step.skill in EXPLORATION_SKILLS:
            if self._exploration_step != index:
                self.exploration = ExplorationMap(self.mission, self.skills.profile.camera_horizontal_fov_deg)
                self._current_attempts.clear()
                self._view_failures = 0
                self._exploration_step = index
                self._captures_before = len(self.captures)
                self.evidence = []
                if self._mapped_exploration is not None:
                    self.exploration = self._mapped_exploration      # the survey already covered the mapped views
                remaining = sum(item.skill in EXPLORATION_SKILLS for item in self.steps[index:])
                budget = self.mission.max_actions - self.actions
                self._exploration_limit = self.actions + budget // remaining
                if step.skill == 'map_area':
                    share = self.overview.get('share', 0.5)
                    self._exploration_limit = self.actions + max(2, int(budget * share))
                    remaining_s = self.deadline - self._now()
                    # complete mapping: frontier exploration until no frontier is left, within the time share;
                    # the object pass afterwards does the close looking
                    cap = self.overview.get('frontier_max_s', None if self.overview.get('complete', True) else 60)
                    self._map_deadline = self._now() + min(share * remaining_s, cap or math.inf)
            return await self._explore(plan, step, index)
        if step.skill in ('move', 'return_home'):
            return await self._move(plan, index, step)
        if step.skill == 'inspect':
            return {'status': 'completed', **await self._describe(plan, step.text, f'inspect_{index+1}')}
        if step.skill == 'takeoff':
            self.skills.require('flight')
            await self._takeoff_if_needed(plan)
        elif step.skill == 'land':
            self.skills.require('flight')
            if self.skills.flight_owned:
                await self._finish_dispatch(self.skills.land())
                self.cleanup = 'grounded'
        elif step.skill == 'wait':
            end = self._now() + step.seconds
            while self._now() < end:
                await self._current(asyncio.sleep(min(0.5, end-self._now())), plan)
                self.last_state = await self._current(self.skills.check_hold(), plan)
        elif step.skill != 'status':
            raise SkillError(f'skill {step.skill} is unavailable')
        self.last_state = await self._current(self.skills.get_state(), plan)
        return {'status': 'completed', 'state': self.last_state}

    async def _search(self, *, coordinated: bool) -> None:
        try:
            await self._execute_instruction()
        finally:
            for task in list(self._survey_tasks):
                task.cancel()
            await asyncio.gather(*self._survey_tasks, return_exceptions=True)
            if self._semantic_index is not None:
                self._semantic_index.cancel()
                await asyncio.gather(self._semantic_index, return_exceptions=True)

    async def _execute_instruction(self) -> None:
        if not self.steps:
            await self._current(self.compile(), self.inbox.current)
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
                if (self._failed_step is None and (step.skill == 'photograph_object' or step.approach)
                        and result['status'] in ('inconclusive', 'not_found')):
                    self._failed_step = index + 1
                self.results.append({'skill': step.skill, **result})
                self.record('instruction_step', plan.revision, step=index+1, skill=step.skill, **result)
            except PlanChanged:
                self.record('assignment_superseded', plan.revision, waypoint=self.active,
                            new_revision=self.inbox.current.revision)
            finally:
                self.active = None
        statuses = {result['status'] for result in self.results}
        self.status = next(status for status in ('inconclusive', 'not_found', 'found', 'completed') if status in statuses)


MEASURED_RANGE = ('aligned_depth', 'lidar_map')        # per-frame range sources (vs the visual size-change estimate)


def _rounded(point) -> list:
    return [None if c is None else round(c, 2) for c in point]


def _rays_agree(first: tuple, second: tuple, gap_m: float = 0.5) -> bool:
    """Two bearing rays plausibly see the same object: their closest approach in front of both is within gap_m,
    or they are nearly parallel and offset by less than gap_m."""
    (x1, y1), (dx1, dy1) = first
    (x2, y2), (dx2, dy2) = second
    cross = dx1*dy2 - dy1*dx2
    wx, wy = x2 - x1, y2 - y1
    if abs(cross) < 0.17:                               # within ~10 degrees: compare the lateral offset
        return abs(wx*dy1 - wy*dx1) < gap_m and wx*dx1 + wy*dy1 > -gap_m
    t1 = (wx*dy2 - wy*dx2) / cross
    t2 = (wx*dy1 - wy*dx1) / cross
    return 0.2 < t1 < 9 and 0.2 < t2 < 9
