from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import math
import time
from collections import Counter, OrderedDict, defaultdict, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import partial

import numpy as np

from .cloud_vision import CloudVisionDetector, bearing_ray, triangulate
from .edge import EdgeAgent, PlanChanged
from .exploration import CandidateView, CorridorRecovery, ExplorationMap
from .free_space import FreeSpace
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
from .models import Detection, inscription_match
from .open_vocabulary import OpenVocabularyDetector, side_clipped, usable_hint
from .photo_range import PhotoRange, estimate_photo_range, horizontal_angle, photo_approach_distance
from .qwen import ReviewedOwlDetector
from .robot import (
    BoundedReturn,
    Observation,
    PlanBoundsRejected,
    RobotProfile,
    RobotSkills,
    RobotUnavailable,
    SdkRobot,
    SkillError,
    SurveyNotSettled,
    SurveyPlanRejected,
    UnconfirmedCorridor,
)
from .visibility import CameraCoverage, SearchHints, SightLine

# Match the precise EGO waypoint radius when carrying a target into the next leg.
PRECISE_ARRIVAL_M = 0.06


class _ReturnDue(Exception):
    """End verification while there is still time for the planned return."""


def approach_bearing(
    observation: Observation, box: tuple[int, int, int, int], field_of_view_deg: float
) -> float | None:
    left, top, right, bottom = box
    if max(right - left, bottom - top) > 420 or min(left, top, 1000 - right, 1000 - bottom) < 25:
        return None
    return observation.heading + horizontal_angle(box, field_of_view_deg)


@dataclass(frozen=True)
class _EdgeHint:
    target: str
    box: tuple[int, int, int, int]
    pose: tuple[float, float, float]
    bearing: float
    stamp: float | None
    observed_at: float
    epoch: int | None
    revision: int
    source: str
    arrival_time: float | None = None
    arrival_pose: tuple | None = None


@dataclass
class _CandidateHistory:
    """Evidence against one description, shared by its survey and subsequent search."""

    rejected: list[tuple] = field(default_factory=list)
    closeup_votes: list[tuple[tuple, str | None]] = field(default_factory=list)
    recall_pending: bool = False


@dataclass
class _SurveyBattery:
    """Estimate charge for retracing the measured route, including detours."""

    samples: deque[tuple[float, float]] = field(default_factory=deque)
    previous: tuple | None = None
    flown_m: float = 0.0
    shortcuts: dict[tuple, tuple] = field(default_factory=dict)

    def check_rejoin(self, route, frame, local_map, mission) -> None:
        """Remember a single verified leg back to an earlier part of the trail."""
        if len(route) < 3:
            return
        start = route[-1]
        live = None
        distance = 0.0
        for i in range(len(route) - 2, -1, -1):
            end = route[i]
            distance += math.dist(route[i + 1], end)
            direct = math.dist(start, end)
            if not 0.25 <= direct <= mission.max_leg_m or distance < direct + 1.0:
                continue
            if live is None:
                live = FreeSpace(local_map)
                self.shortcuts.pop(start, None)
            if live.supports_leg(frame.to_world(start), frame.to_world(end), clearance_m=mission.clearance_m):
                self.shortcuts[start] = end

    def return_path(self, route: list) -> list:
        if not self.shortcuts:
            return route
        indices = {point: i for i, point in enumerate(route)}
        path = []
        i = len(route) - 1
        while i >= 0:
            path.append(route[i])
            i = min(i - 1, indices.get(self.shortcuts.get(route[i]), i - 1))
        return path[::-1]

    def observe(self, position: tuple, battery: float) -> None:
        if self.previous is not None:
            distance = math.dist(position[:2], self.previous[:2])
            if distance < 0.20:  # Repeated scans at a hold are not additional travel.
                return
            self.flown_m += distance
        self.previous = position
        self.samples.append((self.flown_m, battery))
        # A rapid change just after takeoff should not dominate the whole mission.
        # Average over at least 15 m once available to smooth integer percentages.
        while len(self.samples) > 1 and self.flown_m - self.samples[1][0] >= 15:
            self.samples.popleft()

    def reserve(
        self, battery: float, route: list, extra_m: float, profile: RobotProfile
    ) -> tuple[float, float]:
        route = self.return_path(route)
        backtrack_m = sum(math.dist(a[:2], b[:2]) for a, b in zip(route, route[1:]))
        floor = profile.return_battery_threshold
        if self.flown_m < 10:
            return floor, backtrack_m
        start_m, start_charge = self.samples[0]
        used_per_m = max(0.0, start_charge - battery) / (self.flown_m - start_m)
        # Include the proposed advance and its reverse. Precise stops and corridor
        # rechecks on return can cost roughly twice as much per metre.
        required = used_per_m * (extra_m + 2 * (backtrack_m + extra_m))
        return max(floor, profile.min_battery + required), backtrack_m


class InstructionAgent(EdgeAgent):
    """Execute an interpreted instruction with locally generated views and the existing SDK skills."""

    def __init__(
        self,
        skills: RobotSkills,
        model: InstructionModel,
        inbox: PlanInbox,
        memory: MissionMemory,
        *,
        trace_views: bool = False,
        open_detector: OpenVocabularyDetector | CloudVisionDetector | None = None,
        overview: dict | None = None,
    ):
        super().__init__(skills, model, inbox, memory)
        self.exploration = ExplorationMap(self.mission, skills.profile.camera_horizontal_fov_deg)
        self._profile_mission = self.mission
        self.map_area_call: dict | None = None
        self.steps: tuple[Step, ...] = ()
        self.results: list[dict] = []
        self.captures: list[dict] = []
        self.actions = 0
        self.scan_actions = 0
        self._continuous_actions = 0
        self._survey_battery = _SurveyBattery()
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
        self._return_plan_retry_used = False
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
        self.preview = None
        self._detector_misses: Counter[tuple[str, str | None, bool]] = Counter()
        self._visual_checks: OrderedDict[tuple, Detection] = OrderedDict()
        self._edge_hint: _EdgeHint | None = None
        self._edge_checks: dict[tuple, list[tuple]] = defaultdict(list)
        self._edge_attempts: Counter[tuple] = Counter()
        self._last_edge_stamp: dict[tuple, float] = {}
        self._search_hints: dict[tuple, SearchHints] = defaultdict(SearchHints)
        self._edge_after: dict[str, float] = {}
        self.view_traces: list[dict] | None = [] if trace_views else None
        # The overview and the target check share camera coverage, never flight clearance.
        self.overview = overview
        self._survey_tasks: set[asyncio.Task] = set()
        self._survey_latencies: deque[float] = deque(maxlen=8)
        self._survey_slots = asyncio.Semaphore(3)
        self._keyframes: list[dict] = []
        self._map_deadline: float | None = None
        self._mapped_exploration: ExplorationMap | None = None
        self._search_capture = False
        self._search_mode: str | None = None
        self._object_views: list[tuple[tuple, float]] = []
        # A distractor for one target can be a match for another in the very same keyframe.
        self._candidates: dict[tuple[str, str], _CandidateHistory] = defaultdict(_CandidateHistory)
        self._object_pass_done = False
        self._object_pass_exhausted = False

    def _mission_started(self) -> dict:
        info: dict = {'instruction': self.mission.instruction}
        if isinstance(self.open_detector, ReviewedOwlDetector):
            info['visual_queries'] = dict(self.open_detector.local.queries)
        return info

    def report(self, *, recent: int = 6) -> dict:
        return {
            **super().report(recent=recent),
            'instruction': self.mission.instruction,
            'steps': [step.as_record() for step in self.steps],
            'results': self.results,
            'captures': self.captures,
            'exploration_actions': self.actions + self._continuous_actions,
            'initial_scan_actions': self.scan_actions,
            'search_mode': self._search_mode,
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
        mission = self._profile_mission
        instruction = mission.instruction
        if guide := mission.survey_guide_name:
            suffix = instruction.removeprefix(guide).strip()
            if suffix.startswith((':', '：')):
                instruction = suffix[1:].strip()
            elif not suffix.rstrip('。.!！'):
                instruction = f'全局建图，保存为 {guide}'
            else:
                instruction = '全局建图' + suffix
        steps = parse_steps(await self.model.compile_instruction(instruction))
        if mission.survey_guide_name and not (
            len(steps) == 1 and steps[0].skill == 'map_area' and steps[0].bounds == 0
        ):
            raise SkillError(f'「{mission.survey_guide_name}」仅支持全局建图')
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
            if mission.survey_guide_name:
                map_area_call['survey_guide'] = mission.survey_guide_name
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
        # A map requested alongside takeoff must align on the ground. A newly
        # captured map later in a compound mission is loaded where requested.
        if (
            len(steps) >= 3
            and steps[0].skill == 'takeoff'
            and steps[1].skill == 'load_map'
            and any(s.skill in VISUAL_TARGET_SKILLS for s in steps[2:])
        ):
            steps = (steps[1], steps[0], *steps[2:])
        if self.overview:  # a find directly followed by a photo of the same object
            steps = tuple(
                step
                for i, step in enumerate(steps)
                if not (
                    step.skill == 'find'
                    and i + 1 < len(steps)
                    and steps[i + 1].skill == 'photograph_object'
                    and steps[i + 1].text == step.text
                    and steps[i + 1].required_text == step.required_text
                )
            )
        first = next((i for i, step in enumerate(steps) if step.skill in VISUAL_TARGET_SKILLS), None)
        if first is not None and any(s.skill == 'return_home' for s in steps[first + 1 :]):
            # Only visual searches change the reserve. Continuous surveys keep their own deadlines.
            reserve = max(
                mission.return_time_reserve_s,
                min(30.0, mission.timeout_s / 4) if mission.occlusion_aware else 0,
                (self.overview or {}).get('return_time_reserve_s', 0) if self.open_detector else 0,
            )
            if reserve >= mission.timeout_s:
                raise SkillError('search return time reserve must be shorter than the mission timeout')
            mission = replace(mission, return_time_reserve_s=reserve)
        if first is not None and self.overview and self.open_detector is not None:
            if len(steps) >= 8:
                raise SkillError('the instruction leaves no room for the mapping prerequisite')
            # The internal overview is distinct from the standalone, named survey.
            overview_step = Step('map_area', text='Search from views that reveal new areas.')
            steps = steps[:first] + (overview_step,) + steps[first:]
            self.skills.require('map3d')
        heights = {step.height_m for step in steps if step.skill == 'takeoff' and step.height_m is not None}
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
                source = getattr(self.model, 'selection_source', 'edge_model')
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
            'frame': 'world',
            'height_source': observation.metadata.get('height_source'),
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

    def _is_rejected(self, key: tuple[str, str], xy=None, ray=None) -> bool:
        """A nearby distractor must agree with both the distance and the viewing ray when available."""
        for rejected in self._candidates[key].rejected:
            rx, ry = rejected[:2]
            if xy is not None and not self._same_object(xy, rejected):
                continue
            if ray is None:
                return xy is not None
            (ox, oy), (dx, dy) = ray
            along = (rx - ox) * dx + (ry - oy) * dy
            if along > 0 and abs((rx - ox) * dy - (ry - oy) * dx) < 0.8:
                return True
        return False

    def _sighting_fresh(self, step: Step, item: dict, fov: float) -> bool:
        if item.get('confirmed'):
            # Direct evidence selects the view to recheck. A nearby rejected ray
            # can filter a hint, but cannot overrule a verified identity.
            if item.get('target') != (step.required_text or step.text):
                return False
            if step.required_text and item.get('source') == 'cloud_survey':
                return item.get('inscription_verified') is True
            return True
        key = (step.text, step.required_text)
        if not self._candidates[key].rejected:
            return True
        xy = self._object_xy(
            item['observer_pose_m'],
            item['heading_rad'],
            item['box_1000'],
            item.get('subject_depth_m'),
            item.get('gimbal_pitch_rad'),
        )
        return not self._is_rejected(key, xy=xy, ray=bearing_ray(item, fov))

    def _reject_contradictions(self, key, plan, observation: Observation, objects: list[dict]) -> None:
        """Look-alikes seen with a visibly wrong attribute (e.g. a blue handle) in any view are excluded by position, so a
        later view in which that part is hidden cannot promote them."""
        hint = self._edge_hint
        revision = plan.revision if plan else self.inbox.current.revision
        hints = self._search_hints.get((revision, observation.epoch, *key))
        if hints and hints.focus and observation.epoch == self.skills.frame.epoch:
            frame = self.skills.frame
            for item in objects:
                if item.get('match') is not False:
                    continue
                angle = observation.heading + horizontal_angle(
                    item['box_1000'], self.skills.profile.camera_horizontal_fov_deg
                )
                ray = SightLine(
                    frame.to_local(observation.pose)[:2],
                    angle - frame.heading,
                    observation.time_s,
                    observation.camera_stamp,
                )
                if ray.observed_at >= hints.focus.observed_at and ray.agrees(hints.focus):
                    # Drop the detour, without permanently excluding an OCR location.
                    hints.dismiss()
                    break
        if (
            hint
            and hint.target == key[0]
            and hint.epoch == observation.epoch
            and observation.time_s >= hint.observed_at
            and math.dist(hint.pose, observation.pose) <= 0.35
        ):
            for item in objects:
                box = item['box_1000']
                if item.get('match') is False and side_clipped(box) and (box[0] < 25) == (hint.box[0] < 25):
                    self._edge_hint = None
                    break
        if key[1] or self._cloud_lock(key):
            # A wide OCR miss can exclude this box, never the surrounding location.
            return
        if getattr(self.open_detector, 'compact', False):
            return  # compact answers misread parts too often to exclude on
        for item in objects:
            if item.get('match') is False:
                xy = self._object_xy(
                    observation.pose,
                    observation.heading,
                    item['box_1000'],
                    observation.subject_depth_m(item['box_1000']),
                    observation.metadata.get('gimbal_pitch_rad'),
                )
                self._reject(key, plan, xy, 'visible contradicting attribute')

    def _reject(self, key: tuple[str, str], plan: Assignment | None, xy, why: str, *, image=None) -> None:
        if xy is None or self._is_rejected(key, xy=xy):
            return
        history = self._candidates[key]
        detail = dict(target=key[0], required_text=key[1], xy=_rounded(xy), reason=why)
        if 'close-up' in why:
            # a close-up can misread one frame (shadow, trim); two independent votes at one place are required
            if image is not None and any(prev == image for _, prev in history.closeup_votes):
                return
            votes = any(self._same_object(v, xy) for v, _ in history.closeup_votes)
            history.closeup_votes.append((tuple(xy), image))
            if not votes:
                self.record('candidate_doubted', plan.revision if plan else None, **detail)
                return
        history.rejected.append(tuple(xy))
        history.recall_pending = self._cloud_lock(key) is None
        self.record('candidate_rejected', plan.revision if plan else None, **detail)

    def _cloud_lock(self, key):
        index = self._exploration_step
        if not isinstance(self.open_detector, CloudVisionDetector) or index not in self._approach_targets:
            return None
        step = self.steps[index]
        return self._approach_targets[index] if key == (step.text, step.required_text) else None

    def _lock_error(self, locked, observation, box):
        """Associate detections with the locked object, accounting for camera translation."""
        expected = self._object_xy(
            locked['observer_pose_m'],
            locked['heading_rad'],
            locked['box_1000'],
            locked.get('subject_depth_m'),
            locked.get('gimbal_pitch_rad'),
        )
        bearing = math.radians(locked['bearing_deg'])
        if expected:
            dx, dy = expected[0] - observation.pose[0], expected[1] - observation.pose[1]
            distance = math.hypot(dx, dy)
            measured = observation.subject_depth_m(box)
            if measured is not None and abs(measured - distance) > max(0.6, distance * 0.35):
                return math.inf
            bearing = math.atan2(dy, dx)
        fov = self.skills.profile.camera_horizontal_fov_deg
        actual = observation.heading + horizontal_angle(box, fov)
        error = abs(math.degrees(math.remainder(actual - bearing, math.tau)))
        tolerance = min(24, 10 + (box[2] - box[0]) * fov / 2000)
        return error if error <= tolerance else math.inf

    async def _check_crop(self, key, jpeg, box):
        target, required = key
        options = (
            {'read_text': True} if required and isinstance(self.open_detector, CloudVisionDetector) else {}
        )
        try:
            check = await self.open_detector.verify_closeup(target, jpeg, box, **options)
        except (OSError, RuntimeError, ValueError) as exc:
            self.record('closeup_unavailable', target=target, error=str(exc)[:160])
            return {'match': None, 'is_item': False}
        if options and check['match'] is not False:
            inscription = inscription_match(required, check['parts'], box)
            return {**check, 'match': inscription if check['match'] is True else None}
        return check

    async def _final_check(self, plan: Assignment, step: Step) -> bool:
        """Before a photo or a finding is accepted: the cloud re-checks the close-up crop part by part (the edge yes/no
        check and far-away views accept look-alikes, e.g. a yellow toolbox whose blue handle is hidden under a table)."""
        if not (self.overview and hasattr(self.open_detector, 'verify_closeup')) or not self.evidence:
            return True
        current = self.evidence[-1]
        if not current.get('box_1000'):
            return True
        check = await self._current(
            self._check_crop(
                (step.text, step.required_text), self.memory.load_image(current['image']), current['box_1000']
            ),
            plan,
        )
        self.record(
            'final_closeup_checked', plan.revision, image=current['image'], box=current['box_1000'], **check
        )
        box = current['box_1000']
        if check['match'] is False and max(box[2] - box[0], box[3] - box[1]) < 700:
            self._reject(
                (step.text, step.required_text),
                plan,
                self._object_xy(
                    current['observer_pose_m'],
                    current['heading_rad'],
                    box,
                    current.get('subject_depth_m'),
                    current.get('gimbal_pitch_rad'),
                ),
                'final close-up',
                image=current['image'],
            )
        return bool(check['match'])

    @property
    def _fixed_camera(self) -> bool:
        return (self.last_state.get('gimbal') or {}).get('fixed_mount') is True

    @property
    def _can_aim_camera(self) -> bool:
        return not self._fixed_camera and 'gimbal' in self.skills.profile.capabilities

    def _fixed_camera_height(self, observed: dict, height: float) -> float | None:
        """Move the image toward the unclipped edge without using a partial box as photo evidence."""
        _, top, _, bottom = observed['box_1000']
        if (top < 25) == (bottom > 975) or self.skills.limit_global_survey_height:
            return None
        # A higher camera moves the subject down in the image. Estimate a short
        # step from the spare frame space and the current range, then look again.
        sign = 1 if top < 25 else -1
        spare = (1000 - bottom if sign > 0 else top) / 1000
        depth = observed.get('subject_depth_m')
        if depth is None:
            step = 0.12
        else:
            frame_height = (
                2 * depth * math.tan(math.radians(self.skills.profile.camera_horizontal_fov_deg / 2)) * 9 / 16
            )
            step = min(0.22, frame_height * min(0.14, spare * 0.7))
        low = max(0.5, self.mission.takeoff_height - 0.4)
        high = self.mission.takeoff_height + 0.4
        if not self.mission.map_limited:
            low = max(low, self.mission.lower[2] + self.skills.profile.arrival_m)
            high = min(high, self.mission.upper[2] - self.skills.profile.arrival_m)
        goal = max(low, min(high, height + sign * step))
        if not low <= height <= high or sign * (goal - height) < 0.10:
            return None
        return goal

    async def _center_subject_pitch(self, plan: Assignment, observed: dict) -> None:
        """Keep an approached subject vertically centred with the gimbal (it sinks in the image as the robot closes in)."""
        box = observed.get('box_1000')
        pitch = self.last_state.get('gimbal_pitch')
        if not box or pitch is None or not self._can_aim_camera:
            return
        centre = (box[1] + box[3]) / 2
        if 380 <= centre <= 620:
            return
        half_h = math.atan(math.tan(math.radians(self.skills.profile.camera_horizontal_fov_deg / 2)) * 9 / 16)
        offset = math.atan((centre - 500) / 500 * math.tan(half_h))  # positive: below the image centre
        target = min(math.radians(60), max(math.radians(-20), pitch + offset))
        if abs(target - pitch) >= math.radians(3):
            self.record(
                'camera_reframing',
                plan.revision,
                pitch_rad=round(target, 3),
                reason='centre approached subject',
            )
            await self._finish_dispatch(self.skills.aim_camera(target))
            self.last_state = await self._current(self.skills.get_state(), plan)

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
        mode = self.mission.photo_range_source
        depth = current.get('subject_depth_m')
        if mode != 'visual_estimate' and depth is not None:
            if current.get('depth_source') == 'stereo':
                # Keep the preliminary stereo projection away from the exact-depth
                # direct-leg shortcut. The guard band is a policy margin, not calibration accuracy.
                margin = max(0.10, 0.08 * depth)
                measured = PhotoRange(depth, max(0.0, depth - margin), depth + margin, 'stereo')
            elif mode == 'aligned_depth':
                measured = PhotoRange(depth, depth, depth, 'aligned_depth')
        if mode != 'aligned_depth':
            references = self._range_references.setdefault(index, [])
            if measured is None:
                for view in references:
                    estimate = estimate_photo_range(
                        view,
                        current,
                        self.skills.profile.camera_horizontal_fov_deg,
                        load_image=self.memory.load_image if mode == 'auto' else None,
                    )
                    if estimate is None:
                        continue
                    if measured is None or estimate.source == 'visual_features':
                        measured, range_reference = estimate, view
                    if mode != 'auto' or measured.source == 'visual_features':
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
            range_mode=mode,
            depth_status=current.get('depth_status'),
            depth_fallback=(mode == 'auto' and (not measured or measured.source != 'stereo')),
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
        self._candidates[step.text, step.required_text].recall_pending = False
        self._approach_failures[index, 'lost'] = 0

    def _locked_target_unavailable(
        self, plan: Assignment, step: Step, reason: str, captures_before: int
    ) -> dict:
        self.record('approach_target_unavailable', plan.revision, target=step.text, reason=reason)
        return {
            **self._exploration_result(step, reason, captures_before),
            'target': step.text,
            'target_confirmed': True,
        }

    def _remember_view(self, look: tuple, id_: str, target: str) -> None:
        observed = self.memory.latest_observation(self.device, id_, target)
        if observed:
            self._view_frames[look] = observed

    def _subject_bearing(self, look: tuple, step: Step) -> float | None:
        observed = self._view_frames.get(look)
        # a cloud detector answers in seconds (detection + close-up check ~8-10 s, the robot holds still meanwhile), so its
        # confirmation is older than an edge one when the bearing is used
        max_age = 20.0 if getattr(self.open_detector, 'authoritative', False) else 3.0
        if (
            not observed
            or observed.get('target') != step.text
            or time.time() - observed['observed_at_s'] > max_age
        ):
            return None
        box = observed.get('box_1000')
        if not box:
            return None
        if (
            isinstance(self.open_detector, ReviewedOwlDetector)
            and side_clipped(box)
            and not observed.get('confirmed')
        ):
            # A lateral hint is for an in-place recheck only, never a translation.
            return None
        confirmed_subject = step.approach and observed.get('confirmed')
        needs_reframe = observed.get('reframe')
        if not (confirmed_subject or needs_reframe):
            return None
        return self.skills.frame.local_yaw_deg(math.radians(self._observed_bearing(observed)))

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
        sighting = {
            'target': target,
            'image': observed['image'],
            'frame': 'world',
            'height_source': observed.get('height_source'),
            'observer_pose_m': observed['observer_pose_m'],
            'bearing_deg': bearing,
            'heading_rad': observed['heading_rad'],
            'confirmed': confirmed,
            'box_1000': observed['box_1000'],
            'subject_depth_m': observed.get('subject_depth_m'),
            'gimbal_pitch_rad': observed.get('gimbal_pitch_rad'),
            'observed_at_s': observed['observed_at_s'],
            'camera_stamp_s': observed.get('camera_stamp_s'),
            **extra,
        }
        if self.skills.frame.epoch is not None:
            self.memory.remember_sighting(self.device, self.skills.frame.epoch, target, sighting)
        return sighting

    async def _recall_visual_target(self, plan: Assignment, step: Step) -> dict | None:
        epoch = self.skills.frame.epoch
        if epoch is None:
            return None
        target = step.required_text or step.text
        fov = self.skills.profile.camera_horizontal_fov_deg

        def fresh(items):
            return [item for item in items if self._sighting_fresh(step, item, fov)]

        matches = fresh(self.memory.semantic_sightings(self.device, epoch, target, limit=50))
        if not matches and self._semantic_index is not None:
            await self._semantic_index
            matches = fresh(self.memory.semantic_sightings(self.device, epoch, target, limit=50))
        if matches:
            return matches[0]
        hints = fresh(
            self.memory.semantic_sightings(self.device, epoch, target, confirmed_only=False, limit=50)
        )
        if hints:
            return hints[0]
        frames = [
            frame for frame in self.memory.observation_frames(self.device) if frame.get('odom_epoch') == epoch
        ]
        for frame in frames[:6] + frames[-6:]:
            sighting = await self._index_visual_target(plan, step, frame)
            if sighting is not None and self._sighting_fresh(step, sighting, fov):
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
        yaw = frame.local_yaw_deg(math.radians(sighting['bearing_deg']))
        ego = state.get('backend') == 'ego_planner'
        if self._search_reserve_reached(plan, state):
            return False
        self.record('target_recalled', plan.revision, **sighting)
        if (
            self.overview
            and sighting.get('confirmed')
            and math.dist(current, viewpoint) <= 0.15
            and abs(math.remainder(yaw - frame.local_yaw_deg(state['heading']), 360)) <= 8
        ):
            # Keep a good view. The normal inspection loop still takes a fresh frame.
            self.last_state = state
            self.record('target_view_retained', plan.revision, image=sighting['image'])
            return True
        try:
            if not ego and math.dist(current, viewpoint) > self.mission.max_leg_m:
                candidates = [(math.dist(point, viewpoint), i) for i, point in enumerate(self._return_route)]
                distance, stop = min(candidates, default=(math.inf, 0))
                if distance > 0.35:
                    return False  # No recorded route back to this viewpoint yet.
                await self._follow_return_route(plan, stop)
                current = frame.to_local(self.skills.navigation_position(self.last_state))
            turn_only = math.dist(current, viewpoint) <= 0.22
            if turn_only and self.exploration.turns_blocked(self.exploration.cell(current)):
                return False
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
            or math.dist(self.skills.navigation_position(self.last_state), cached['observer_pose_m']) > 0.22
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

    def _hints(self, plan: Assignment, step: Step) -> SearchHints:
        return self._search_hints[plan.revision, self.skills.frame.epoch, step.text, step.required_text]

    def _note_occlusion(self, plan: Assignment, step: Step, box, observation: Observation):
        frame = self.skills.frame
        if (
            not self.exploration.camera
            or observation.epoch is None
            or observation.epoch != frame.epoch
            or not usable_hint(box)
            or min(box[0], box[1], 1000 - box[2], 1000 - box[3]) < 25
            or self._cloud_lock((step.text, step.required_text))
        ):
            return
        angle = observation.heading + horizontal_angle(box, self.skills.profile.camera_horizontal_fov_deg)
        located = self._object_xy(
            observation.pose,
            observation.heading,
            box,
            observation.subject_depth_m(box),
            observation.metadata.get('gimbal_pitch_rad'),
        )
        if self._is_rejected(
            (step.text, step.required_text),
            xy=located,
            ray=(observation.pose[:2], (math.cos(angle), math.sin(angle))),
        ):
            return
        ray = SightLine(
            frame.to_local(observation.pose)[:2],
            math.remainder(angle - frame.heading, math.tau),
            observation.time_s,
            observation.camera_stamp,
            math.dist(located[:2], observation.pose[:2]) if located else None,
        )
        if self._hints(plan, step).observe(ray):
            self.record(
                'occlusion_hint_repeated',
                plan.revision,
                target=step.text,
                camera_stamp_s=ray.stamp,
                bearing_deg=round(math.degrees(ray.yaw), 1),
                frame='mission',
            )

    def _defer_edge(self, plan: Assignment, step: Step, hint: _EdgeHint):
        # A denied yaw is not a completed inspection. Allow one alternate view
        # from the normal set of corridor-approved exploration neighbours.
        if not self.exploration.camera:
            return
        frame = self.skills.frame
        ray = SightLine(
            frame.to_local(hint.pose)[:2],
            math.remainder(hint.bearing - frame.heading, math.tau),
            hint.observed_at,
            hint.stamp,
        )
        self._hints(plan, step).after_blocked_turn(ray)
        self.record('edge_recheck_deferred', plan.revision, target=step.text, camera_stamp_s=hint.stamp)

    def _offer_edge(self, plan: Assignment, target: str, box: tuple, observation: Observation, source: str):
        if not box or not side_clipped(box) or observation.epoch != self.skills.frame.epoch:
            return
        if not usable_hint(box):
            return
        arrival_time = arrival_pose = None
        if source == 'moving':
            # Called only after a successful leg. Test freshness here, before
            # waiting for the stationary crop review, then guard the hold pose.
            arrival_time = time.time()
            if not 0 <= arrival_time - observation.time_s <= 2.5:
                return
            if 'position' in self.last_state:
                arrival_pose = tuple(self.skills.navigation_position(self.last_state))
                if math.dist(arrival_pose, observation.pose) > 0.35:
                    return
        fov = self.skills.profile.camera_horizontal_fov_deg
        # Aim a little beyond the visible fragment, towards the missing part.
        bearing = (
            observation.heading
            + horizontal_angle(box, fov)
            + math.radians((1 if box[0] < 25 else -1) * fov / 6)
        )
        if self._edge_hint is None or observation.time_s >= self._edge_hint.observed_at:
            self._edge_hint = _EdgeHint(
                target,
                tuple(box),
                observation.pose,
                bearing,
                observation.camera_stamp,
                observation.time_s,
                observation.epoch,
                plan.revision,
                source,
                arrival_time,
                arrival_pose,
            )

    def _edge_view(
        self, plan: Assignment, step: Step, index: int, position: tuple, heading: float
    ) -> CandidateView | None:
        """Consume a hint at a normal planning boundary. Never steer an active leg."""
        hint, self._edge_hint = self._edge_hint, None
        if not hint or self.exploration.recovery or index in self._approach_targets or self._return_reason:
            return None
        targets = self._upcoming_targets(index) if step.skill == 'map_area' else [step]
        frame = self.skills.frame
        moving = hint.source == 'moving'
        if (
            hint.revision != plan.revision
            or hint.epoch != frame.epoch
            or not any(s.text == hint.target for s in targets)
            or not 0 <= time.time() - hint.observed_at <= 20
            or (moving and not 0 <= (hint.arrival_time or time.time()) - hint.observed_at <= 2.5)
            or (moving and hint.arrival_pose is None and time.time() - hint.observed_at > 2.5)
            or (
                hint.arrival_pose is not None
                and math.dist(frame.to_local(hint.arrival_pose), position) > 0.15
            )
            or math.dist(frame.to_local(hint.pose), position) > (0.35 if moving else 0.22)
        ):
            return None
        key = plan.revision, frame.epoch, hint.target
        checked = self._edge_checks[key]
        if self._edge_attempts[key] >= 3 or any(math.dist(point, position) < 0.5 for point in checked):
            return None
        if hint.stamp is not None and hint.stamp <= self._last_edge_stamp.get(key, -math.inf):
            return None
        yaw = frame.local_yaw_deg(hint.bearing)
        error = math.remainder(yaw - heading, 360)
        if abs(error) < 6 or abs(error) > 90:
            return None
        if self.exploration.turns_blocked(self.exploration.cell(position)):
            self._defer_edge(plan, next(s for s in targets if s.text == hint.target), hint)
            return None
        waypoint = Waypoint(f'edge_recheck_{index}_{self.actions}', position, yaw)
        if hint.stamp is not None:
            self._edge_after[waypoint.id] = hint.stamp
            self._last_edge_stamp[key] = hint.stamp
        self.record(
            'edge_recheck_requested',
            plan.revision,
            target=hint.target,
            source=hint.source,
            box=hint.box,
            camera_stamp_s=hint.stamp,
            yaw_delta_deg=round(error, 2),
            waypoint=waypoint.id,
        )
        return CandidateView(
            waypoint, 0.0, None, self.exploration.cell(position), self.exploration.direction(yaw)
        )

    async def _observe_view(self, plan: Assignment, id_: str) -> Observation:
        after = self._edge_after.get(id_)
        for attempt in range(2):
            if attempt:
                await self._current(asyncio.sleep(0.12), plan)
            observation = await super()._observe_view(plan, id_)
            if after is None or (observation.camera_stamp is not None and observation.camera_stamp > after):
                return observation
        raise SkillError('no fresh camera frame after edge recheck turn')

    async def _try_reframe(self, plan: Assignment, step: Step, id_: str, detector) -> bool:
        observed = self.memory.latest_observation(self.device, id_, step.text)
        if not observed or not observed.get('reframe') or self.actions >= self._exploration_limit:
            return False
        box = observed.get('box_1000')
        pitch = self.last_state.get('gimbal_pitch')
        if not box:
            return False
        if isinstance(self.open_detector, ReviewedOwlDetector) and side_clipped(box):
            return False
        if abs((box[0] + box[2]) / 2 - 500) > 250:
            frame = self.skills.frame
            aim = frame.local_yaw_deg(math.radians(self._observed_bearing(observed, recenter_edge=True)))
            position = frame.to_local(self.skills.navigation_position(self.last_state))
            if self.exploration.turns_blocked(self.exploration.cell(position)):
                return False
            self._remember_sighting(step, observed, confirmed=False)
            self.actions += 1
            await self._navigate_waypoint(
                plan, Waypoint(id_ + '_frame', position, aim), turn_only=True, view_pose=True
            )
            return await self._inspect_visual_target(plan, id_, step, detector)
        if not self._can_aim_camera or pitch is None:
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

    async def _verify_before_return(self, plan: Assignment, verify):
        """Bound stationary vision work only. Never cancel a flight command on a vision timeout."""
        if not (
            isinstance(self.open_detector, CloudVisionDetector)
            and self.skills.flight_owned
            and self.mission.return_time_reserve_s
            and any(s.skill == 'return_home' for s in self.steps[len(self.results) + 1 :])
        ):
            return await verify()
        reserve = self._search_return_seconds(self.last_state)
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(verify(), max(0, self.deadline - loop.time() - reserve))
        except asyncio.TimeoutError:
            self._assert_current(plan)
            remaining = self.deadline - loop.time()
            if remaining > reserve:
                raise
            self._return_reason = 'return_time_reserve_reached'
            self.record(
                self._return_reason,
                plan.revision,
                remaining_s=round(remaining, 2),
                required_s=round(reserve, 2),
                during='visual_verification',
            )
            raise _ReturnDue from None

    async def _inspect_visual_target(
        self, plan: Assignment, view_id: str, step: Step, detector, *, prechecked=None
    ) -> bool:
        async def inspect(target, observation):
            result = await detector(target, observation)
            if isinstance(self.open_detector, ReviewedOwlDetector):
                if result.confirmed:
                    self._hints(plan, step).dismiss()
                    if self._edge_hint and self._edge_hint.target == target:
                        self._edge_hint = None
                elif result.box:
                    if result.reframe and side_clipped(result.box):
                        self._offer_edge(plan, target, result.box, observation, 'stationary')
                    elif result.uncertain and self.exploration.camera:
                        left, top, right, bottom = result.box
                        if min(left, top, 1000 - right, 1000 - bottom) >= 25 and not self._cloud_lock(
                            (step.text, step.required_text)
                        ):
                            self._note_occlusion(plan, step, result.box, observation)
                            result = replace(result, reframe=False)
            return result

        return await self._verify_before_return(
            plan,
            partial(
                self._inspect,
                plan,
                view_id,
                step.text,
                detector=inspect,
                prechecked=prechecked,
                confirm_frames=1 if step.skill == 'photograph_object' else 2,
            ),
        )

    async def _verify_observation(
        self, subject, observation: Observation, verify, *, index_only: bool = False
    ) -> Detection:
        if self.open_detector is None:
            return await verify()
        key = subject, observation.epoch, hashlib.sha256(observation.jpeg).digest()
        if getattr(self.open_detector, 'authoritative', False):
            # Re-evaluate a cached match once a later view rules out its location.
            identity = (subject[0], subject[1] or '')
            locked = self._cloud_lock(identity)
            if locked and (
                observation.epoch != self.skills.frame.epoch
                or observation.time_s <= locked['observed_at_s']
                or (
                    locked.get('camera_stamp_s') is not None
                    and observation.camera_stamp is not None
                    and observation.camera_stamp <= locked['camera_stamp_s']
                )
            ):
                return Detection(False, detail='waiting for a fresh locked-target frame', uncertain=True)
            key += (len(self._candidates[identity].rejected), locked['image'] if locked else None)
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
        key = (target, subject[1] or '')
        locked = self._cloud_lock(key)
        unresolved = Detection(False, detail='no verified open-vocabulary candidate', uncertain=True)
        try:
            if isinstance(self.open_detector, CloudVisionDetector):
                objects = await self._survey_objects(target, key[1], observation.jpeg)
                if locked:
                    aligned = [
                        (self._lock_error(locked, observation, obj['box_1000']), obj) for obj in objects
                    ]
                    aligned = [(error, obj) for error, obj in aligned if math.isfinite(error)]
                    if not aligned:
                        self.record('locked_target_not_visible', target=target, candidates=len(objects))
                        return Detection(False, detail='no candidate aligned with locked target')
                    error, obj = min(aligned, key=lambda pair: pair[0])
                    box = obj['box_1000']
                    # A whole-frame miss or an unreadable part is a reason to zoom,
                    # never a reason to switch to another object in the same frame.
                    if obj['match'] is not True:
                        check = await self._check_crop(key, observation.jpeg, box)
                        self.record(
                            'locked_target_crop',
                            target=target,
                            box=box,
                            error_deg=round(error, 2),
                            wide_match=obj['match'],
                            **check,
                        )
                        if check['match'] is not True:
                            if check['match'] is False and max(box[2] - box[0], box[3] - box[1]) < 700:
                                xy = self._object_xy(
                                    observation.pose,
                                    observation.heading,
                                    box,
                                    observation.subject_depth_m(box),
                                    observation.metadata.get('gimbal_pitch_rad'),
                                )
                                self._reject(
                                    key,
                                    None,
                                    xy,
                                    'locked close-up',
                                    image=hashlib.sha256(observation.jpeg).hexdigest(),
                                )
                            return unresolved
                    objects = [{**obj, 'match': True}]
                else:
                    self._reject_contradictions(key, None, observation, objects)
                candidates = self.open_detector.candidates(target, objects)
            else:
                candidates = await self.open_detector.detect(target, observation)
                if getattr(self.open_detector, 'authoritative', False) and hasattr(
                    self.open_detector, 'survey'
                ):
                    self._reject_contradictions(
                        key, None, observation, await self.open_detector.survey(target, observation.jpeg)
                    )
        except (OSError, RuntimeError, ValueError) as exc:
            self.record('open_detection_unavailable', target=target, error=str(exc)[:160])
            if index_only or locked or isinstance(self.open_detector, ReviewedOwlDetector):
                return unresolved
            return await verify()
        self.record(
            'open_detection_result',
            target=target,
            candidate_count=len(candidates),
            camera_stamp_s=observation.camera_stamp,
            index_only=index_only,
        )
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
        authoritative = getattr(self.open_detector, 'authoritative', False)
        if authoritative and not candidates:
            # A successful empty survey is negative evidence for this frame.
            # Unreadable attributes and request failures still remain distinct.
            return Detection(False, detail='no matching candidate in survey')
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
            located = (
                self._object_xy(
                    observation.pose,
                    observation.heading,
                    candidate.box,
                    observation.subject_depth_m(candidate.box),
                    observation.metadata.get('gimbal_pitch_rad'),
                )
                if authoritative
                else None
            )
            ray = None
            if located is not None:
                angle = observation.heading + horizontal_angle(
                    candidate.box, self.skills.profile.camera_horizontal_fov_deg
                )
                ray = observation.pose[:2], (math.cos(angle), math.sin(angle))
            verified_text = (
                key[1] and isinstance(self.open_detector, CloudVisionDetector) and candidate.score >= 0.5
            )
            if (
                not (locked or verified_text)
                and located is not None
                and self._is_rejected(key, xy=located, ray=ray)
            ):
                self.record(
                    'rejected_candidate_skipped', target=target, box=candidate.box, xy=_rounded(located)
                )
                continue
            if (
                isinstance(self.open_detector, ReviewedOwlDetector)
                and not locked
                and side_clipped(candidate.box)
            ):
                # Keep looking for a better centred match in this same frame.
                reframe = Detection(
                    False, candidate.box, 'side of object clipped', uncertain=True, reframe=True
                )
                continue
            if authoritative and candidate.score < 0.5:
                # The distinguishing parts are not visible here; the edge yes/no check would accept a look-alike.
                # At an image edge the part may simply be cut off: ask for a reframe (turn / gimbal).
                reframe = reframe or Detection(
                    False,
                    candidate.box,
                    'distinguishing parts not visible',
                    uncertain=True,
                    reframe=candidate.near_image_edge,
                )
                continue
            result = await verify(suggested_box=candidate.box)
            if not result.confirmed:
                self.record(
                    'candidate_verification_failed',
                    target=target,
                    box=candidate.box,
                    detail=result.detail[:120],
                    reframe=result.reframe,
                )
            box_ = result.box or candidate.box
            if (
                result.confirmed
                and authoritative
                and not index_only
                and hasattr(self.open_detector, 'verify_closeup')
                and min(box_[2] - box_[0], box_[3] - box_[1]) >= 40
            ):  # tiny and far: approach first, verify nearer
                # the edge yes/no check accepts look-alikes; the cloud re-checks the zoomed crop part by part
                check = await self._check_crop(key, observation.jpeg, box_)
                self.record('closeup_checked', target=target, box=result.box or candidate.box, **check)
                if not check['match']:
                    # too close to judge (the subject fills the frame: shadow and table read as its colours)
                    if check['match'] is False and max(box_[2] - box_[0], box_[3] - box_[1]) < 700:
                        self._reject(
                            key, None, located, 'close-up', image=hashlib.sha256(observation.jpeg).hexdigest()
                        )
                    result = Detection(
                        False,
                        result.box,
                        'close-up: distinguishing parts not confirmed',
                        uncertain=True,
                        reframe=check['is_item'] and check['match'] is None,
                    )
            if result.confirmed:
                if located is not None:
                    history = self._candidates[key]
                    history.closeup_votes = [
                        (p, image) for p, image in history.closeup_votes if not self._same_object(p, located)
                    ]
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

    async def _navigate_view(
        self, plan: Assignment, view: CandidateView, step: Step, detector, *, subject_approach=False
    ):
        photo = None
        observed = None
        redirected = False
        retry_at = 0.0
        sampling: Counter[str] = Counter()
        rejections: Counter[str] = Counter()
        tracked_edge = None
        field_of_view = self.skills.profile.camera_horizontal_fov_deg
        leg_start = (
            self.skills.navigation_position(self.last_state) if 'position' in self.last_state else None
        )
        can_redirect = (
            not subject_approach
            and step.approach
            and not getattr(self.open_detector, 'authoritative', False)
            and not step.required_text
            and view.orientation is None
            and callable(getattr(self.skills.robot, 'replace_goal', None))
            and self.last_state.get('backend') == 'ego_planner'
        )

        # Local proposals cannot redirect an active leg or serve as evidence.
        # A stable edge track can request one fresh view after arrival.
        live_targets = []
        if view.orientation is None and isinstance(self.open_detector, ReviewedOwlDetector):
            if step.skill in VISUAL_TARGET_SKILLS:
                live_targets = [step.text]
            elif step.skill == 'map_area':
                live_targets = list(
                    dict.fromkeys(s.text for s in self._upcoming_targets(self._exploration_step))
                )

        def on_approach():
            nonlocal photo
            photo = asyncio.create_task(self._preview_photo(plan, step, detector))

        async def sample_while_moving():
            nonlocal observed, tracked_edge
            previous_stamp = None
            previous_hit = None
            edge_tracks = {}
            while not redirected:
                started = time.monotonic()
                try:
                    observation = await self._current(self.skills.observe(in_flight=True), plan)
                except SkillError as exc:
                    sampling['observation_rejections'] += 1
                    rejections[str(exc)[:160]] += 1
                    await asyncio.sleep(0.18)
                    continue
                stamp = observation.camera_stamp
                if stamp is not None and (previous_stamp is None or stamp > previous_stamp):
                    sampling['distinct_frames'] += 1
                    if 'pose_wait_ms' in observation.metadata:
                        sampling['max_pose_wait_ms'] = max(
                            sampling['max_pose_wait_ms'], round(observation.metadata['pose_wait_ms'])
                        )
                    previous_stamp = stamp
                    if live_targets:
                        for target in live_targets:
                            try:
                                candidates = await self._current(
                                    self.open_detector.detect(target, observation), plan
                                )
                            except (OSError, RuntimeError, ValueError) as exc:
                                self.record(
                                    'open_detection_unavailable',
                                    plan.revision,
                                    target=target,
                                    error=str(exc)[:160],
                                )
                                return
                            edge = next(
                                (
                                    item
                                    for item in candidates
                                    if side_clipped(item.box) and usable_hint(item.box)
                                ),
                                None,
                            )
                            previous = edge_tracks.pop(target, None)
                            if edge is not None and not subject_approach:
                                bearing = observation.heading + horizontal_angle(edge.box, field_of_view)
                                edge_tracks[target] = stamp, observation.epoch, bearing
                                if (
                                    previous
                                    and previous[1] == observation.epoch
                                    and 0 < stamp - previous[0] <= 1.5
                                    and abs(math.remainder(bearing - previous[2], math.tau))
                                    <= math.radians(12)
                                ):
                                    tracked_edge = target, edge.box, observation
                            if candidates:
                                sampling['candidate_frames'] += 1
                                self.record(
                                    'in_flight_candidates',
                                    plan.revision,
                                    target=target,
                                    camera_stamp_s=stamp,
                                    boxes=[
                                        {'box_1000': c.box, 'score': round(c.score, 3), 'query': c.label}
                                        for c in candidates
                                    ],
                                )
                            else:
                                sampling['detector_misses'] += 1
                    elif self.open_detector is not None:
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
                    if can_redirect:
                        observed = observation, detection
                # Keep the local sampler at most one frame in flight without
                # adding the full polling interval on top of GPU inference.
                elapsed = time.monotonic() - started if live_targets else 0
                await asyncio.sleep(max(0, 0.18 - elapsed))

        def redirect(state, active_position):
            nonlocal observed, retry_at
            clock = asyncio.get_running_loop()
            if observed is None or redirected or clock.time() < retry_at:
                return None
            position = self.skills.navigation_position(state)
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
            return Waypoint(view.waypoint.id + '_visual', offset, frame.local_yaw_deg(bearing)), observation

        def on_redirect():
            nonlocal redirected
            redirected = True

        sampler = asyncio.create_task(sample_while_moving()) if can_redirect or live_targets else None
        try:
            preview_arrival = (
                step.skill == 'photograph_object'
                and not step.approach
                and view.orientation is None
                and not view.side_review
            )
            await self._navigate_waypoint(
                plan,
                view.waypoint,
                turn_only=view.orientation is not None,
                on_approach=on_approach if preview_arrival else None,
                view_pose=detector is not None,
                view_height_tolerance_m=0.06 if subject_approach else 0.15,
                redirect=redirect if can_redirect else None,
                on_redirect=on_redirect if can_redirect else None,
            )
            if tracked_edge is not None:
                self._offer_edge(plan, *tracked_edge, source='moving')
            if photo is not None:
                preview = await photo
                if preview:
                    observation, detection, _ = preview
                    at_arrival = (
                        math.dist(observation.pose, self.skills.navigation_position(self.last_state)) < 0.12
                    )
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
                        rejection_reasons=dict(rejections),
                        **sampling,
                    )
            if photo is not None:
                if not photo.done():
                    photo.cancel()
                await asyncio.gather(photo, return_exceptions=True)

    async def _frontier_successor(
        self, waypoint: Waypoint, state: dict, height: float, endpoint_margin_m: float
    ) -> tuple[Waypoint, dict] | None:
        if (
            self.mission.return_time_reserve_s > 0
            and self.deadline - asyncio.get_running_loop().time() <= self.mission.return_time_reserve_s
        ):
            return None
        battery = self.skills.motion_battery(state)
        reserve, _ = self._survey_battery.reserve(
            battery, self._return_route, 2 * self.mission.max_leg_m, self.skills.profile
        )
        if battery <= reserve + 1e-7:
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
        scout.visited.update(scout.survey.passed)
        scout.visited.add(scout.cell(waypoint.offset))
        frame = self.skills.frame
        expected = {**state, 'position': list(frame.to_world(waypoint.offset))}
        views = await asyncio.to_thread(
            scout.candidates,
            frame,
            expected,
            local_map,
            height,
            continuous=True,
            predicted=True,
            endpoint_margin_m=endpoint_margin_m,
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
        if self.mission.map_limited:
            self._survey_battery.observe(position, self.skills.motion_battery(state))
        passed = position if self.mission.map_limited else waypoint.offset
        self.exploration.survey.passed.add(self.exploration.cell(passed))
        self._continuous_actions += 1

    def _save_frontier_diagnostic(
        self, local_map: dict, height: float, endpoint_margin_m: float, retry_state: dict
    ) -> dict:
        """Keep replay evidence on the host; the streamed event carries only its small reference."""
        try:
            exploration = self.exploration
            snapshot = dict(
                format='frontier-diagnostic-v1',
                complete=True,
                captured_monotonic_s=time.monotonic(),
                mission=asdict(self.mission),
                frame=asdict(self.skills.frame),
                state={**self.last_state, 'position': list(self.skills.navigation_position(self.last_state))},
                local_map=local_map,
                search_height_m=height,
                endpoint_margin_m=endpoint_margin_m,
                camera_horizontal_fov_deg=exploration.camera_horizontal_fov_deg,
                frontier=dict(
                    voxel=exploration.frontier.voxel,
                    key=exploration.frontier._key,
                    free=sorted(exploration.frontier.free),
                    occupied=sorted(exploration.frontier.occupied),
                ),
                exploration={
                    name: sorted(getattr(exploration, name))
                    for name in (
                        'visited',
                        'looked',
                        'failed_looks',
                        'unreachable',
                        'seen',
                        'scanned_sectors',
                        'attempted_frontier_legs',
                    )
                },
                survey_probes=[
                    (target, sorted(views)) for target, views in sorted(exploration.survey.probes.items())
                ],
                survey_passed=sorted(exploration.survey.passed),
                survey_anchors=sorted(exploration.survey.anchors),
                survey_aspects=[(t, sorted(v)) for t, v in sorted(exploration.survey.aspects.items())],
                survey_rescans=sorted(exploration.survey.rescans.items()),
                capture_slice=dict(
                    free=sorted(exploration.capture_slice.free),
                    occupied=sorted(exploration.capture_slice.occupied),
                )
                if exploration.capture_slice
                else None,
                survey_range_m=exploration.survey.range_m,
                survey_stamp_s=exploration.survey.last_stamp,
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
            return dict(
                status='saved',
                complete=True,
                path=relative,
                json_sha256=checksum,
                bytes=len(compressed),
                json_bytes=len(raw),
            )
        except (OSError, TypeError, ValueError) as exc:
            # Evidence collection must never prevent return or landing.
            return dict(status='unavailable', complete=False, error=str(exc)[:200])

    async def _retreat_for_survey_scan(self, plan, cell, details, diagnostic) -> bool:
        """Leave a scan gap by reversing one verified leg, never by opening an unknown route."""
        if (
            not self.skills.limit_global_survey_height
            or len(self._return_route) < 2
            or self.exploration.observed_neighbors.get(cell)
        ):
            return False
        previous = self._return_route[-2]
        target = self.exploration.cell(previous)
        if target == cell or not any(
            tuple(check['cell']) == target
            and check.get('detail', '').startswith('incomplete LiDAR free-space coverage')
            for check in details.get('candidates', ())
        ):
            return False
        waypoint = Waypoint(
            'survey_retreat', previous, self.skills.frame.local_yaw_deg(self.last_state['heading'])
        )
        self.active = waypoint.id
        self.skills.survey_frontier = self.exploration.frontier
        try:
            await self._navigate_waypoint(plan, waypoint, recent_reverse=True)
        except UnconfirmedCorridor as exc:
            self.record('survey_retreat_unavailable', plan.revision, error=str(exc))
            return False
        finally:
            self.skills.survey_frontier = None
        # Do not immediately send the vehicle back into the same blind spot.
        self.exploration.retry_after[cell] = time.monotonic() + 12.0
        self._continuous_actions += 1
        self.record(
            'survey_retreat_completed', plan.revision, leg=(cell, target), diagnostic_snapshot=diagnostic
        )
        return True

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
            self.map_area_call
            and enable_transit
            and isinstance(robot, SdkRobot)
            and await self._current(robot.supports_transit(), plan)
        )
        endpoint_margin_m = 0.20 if transit and not self.mission.map_limited else 0.0
        settled_for_finish = False
        settle_retry = False
        before_settle_stamp = None
        last_retreat_views = -1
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
                if self.mission.map_limited:
                    self._survey_battery.observe(position, battery)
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
                heading = frame.local_yaw_deg(self.last_state['heading'])
                cell = self.exploration.cell(position)
                if cell not in self.exploration.visited:
                    # Global routes reopen when the boundary changes, not simply
                    # because a transit stop rounded to a different waypoint cell.
                    if not self.mission.map_limited:
                        self.exploration.attempted_frontier_legs.intersection_update(
                            self.exploration.failed_frontier_legs
                        )
                    self.exploration.mark_observed(
                        position, heading, frame, None if self.mission.map_limited else local_map
                    )
                    self._continuous_actions += 1
                    self.record('view_checked', plan.revision, waypoint=f'frontier_view_{cell[0]}_{cell[1]}')
                free_stamp = local_map.get('free_stamp_s')
                valid_stamp = isinstance(free_stamp, (int, float)) and math.isfinite(free_stamp)
                if before_settle_stamp is not None:
                    if not valid_stamp or free_stamp <= before_settle_stamp:
                        duplicate_scans += 1
                        if duplicate_scans >= 3:
                            raise RobotUnavailable(
                                'no fresh LiDAR scan after survey hold', reason='exploration_map_unavailable'
                            )
                        await self._current(asyncio.sleep(0.2), plan)
                        continue
                    before_settle_stamp = None
                    duplicate_scans = 0
                for retry_leg, previous_stamp in list(pending_rechecks.items()):
                    if valid_stamp and free_stamp > previous_stamp:
                        del pending_rechecks[retry_leg]
                        self.exploration.attempted_frontier_legs.discard(retry_leg)
                        self.record(
                            'frontier_corridor_recheck',
                            plan.revision,
                            leg=retry_leg,
                            attempt=corridor_rechecks[retry_leg] + 1,
                            previous_free_stamp_s=previous_stamp,
                            free_stamp_s=free_stamp,
                        )
                blocked_details = {}
                trace = {'actions': self._continuous_actions} if self.view_traces is not None else None
                if self.map_area_call and self.mission.map_limited:
                    self.exploration.capture_slice = self.skills.maps.capture_slice(
                        self.last_state, local_map, frame.to_world((0, 0, height))[2]
                    )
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
                views = [
                    view
                    for view in views
                    if (cell, view.cell) not in pending_rechecks
                    and (cell, view.cell) not in exhausted_rechecks
                ]
                if trace is not None:
                    self.view_traces.append(trace)
                if self.mission.map_limited and self.exploration.frontier_groups:
                    self._survey_battery.check_rejoin(self._return_route, frame, local_map, self.mission)
                    reserve, backtrack_m = self._survey_battery.reserve(
                        battery, self._return_route, self.mission.max_leg_m, self.skills.profile
                    )
                    if battery <= reserve + 1e-7:
                        reason = 'return_battery_reserve_reached'
                        self.record(
                            reason,
                            plan.revision,
                            battery_fraction=battery,
                            return_battery_threshold=round(reserve, 4),
                            flown_m=round(self._survey_battery.flown_m, 2),
                            backtrack_m=round(backtrack_m, 2),
                        )
                        break
                if self.map_area_call and transit and not settled_for_finish and (not views or settle_retry):
                    # Re-enter the main loop between attempts to recheck the battery,
                    # deadline, localisation and scan. Do not fly a newly visible leg
                    # while the previous hold still needs confirmation.
                    try:
                        motion = await self._current(self.skills.wait_until_settled(survey=True), plan)
                    except SurveyNotSettled as exc:
                        motion = exc.diagnostics
                        self.record('survey_settle_timeout', plan.revision, retry=not settle_retry, **motion)
                        if settle_retry:
                            reason, error = 'survey_settle_timeout', str(exc)
                            break
                        settle_retry = True
                    else:
                        self.record('survey_settled', plan.revision, retried=settle_retry, **(motion or {}))
                        settle_retry = False
                        settled_for_finish = True
                    # LiDAR and odometry share the aircraft clock. Ignore scans
                    # captured during the hold, even if they arrived afterwards.
                    before_settle_stamp = max(
                        free_stamp if valid_stamp else -math.inf,
                        (motion or {}).get('odom_stamp_s', -math.inf),
                    )
                    continue
                if not views:
                    if self.map_area_call:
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
                        survey = self.exploration.survey
                        if self.mission.map_limited and survey.anchors and not survey.connected_free_cells:
                            raise RobotUnavailable(
                                'no measured viewpoint connects to the survey slice',
                                reason='exploration_map_unavailable',
                            )
                    reason = (
                        'frontiers_blocked' if self.exploration.frontier_groups else 'frontiers_exhausted'
                    )
                    if reason == 'frontiers_blocked':
                        diagnostic = await asyncio.to_thread(
                            self._save_frontier_diagnostic,
                            local_map,
                            height,
                            endpoint_margin_m,
                            dict(
                                pending=sorted(pending_rechecks.items()),
                                exhausted=sorted(exhausted_rechecks),
                                attempts=sorted(corridor_rechecks.items()),
                            ),
                        )
                        if (
                            settled_for_finish
                            and valid_stamp
                            and blocked_details.get('backtrack_rejection') != 'frontier_probes_exhausted'
                            and len(self.exploration.visited) > last_retreat_views
                            and await self._retreat_for_survey_scan(plan, cell, blocked_details, diagnostic)
                        ):
                            last_retreat_views = len(self.exploration.visited)
                            empty_scans = duplicate_scans = 0
                            last_empty_stamp = None
                            settled_for_finish = False
                            before_settle_stamp = self.last_state.get('odom_stamp_s', free_stamp)
                            continue
                        self.record(
                            'frontier_waypoints_blocked',
                            plan.revision,
                            reason=reason,
                            diagnostic_snapshot=diagnostic,
                            **blocked_details,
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
                if self.map_area_call and self.mission.map_limited:
                    self.skills.survey_frontier = self.exploration.frontier
                try:
                    if transit and not view.rescan_targets:
                        await self._navigate_waypoint(
                            plan,
                            view.waypoint,
                            transit=True,
                            lookahead=partial(
                                self._frontier_successor, height=height, endpoint_margin_m=endpoint_margin_m
                            ),
                            on_handover=self._record_frontier_passage,
                        )
                    else:
                        await self._navigate_waypoint(plan, view.waypoint)
                    if view.rescan_targets:
                        # Compare the registered scan against its odometry frame,
                        # independent of any relative flight-height reference.
                        measured = point3(self.last_state['position'], 'position')
                        if self.map_area_call and self.skills.maps:
                            captured = await self._current(self.skills.maps.wait_for_rescan(measured), plan)
                            self.record(
                                'survey_rescan_arrived',
                                plan.revision,
                                targets=sorted(view.rescan_targets),
                                registered_scan=captured,
                            )
                        # A thin sightline can be occluded in the wider flight
                        # slice, so pending() alone may miss the measured aspect.
                        origin = self.exploration.frontier.cell(measured)
                        self.exploration.survey.record_rescan(view.rescan_targets, origin=origin)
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
                    self.record(
                        'skill_failed',
                        plan.revision,
                        waypoint=self.active,
                        error=detail,
                        retry_on_fresh_scan=retry,
                        corridor_attempt=corridor_rechecks[leg],
                    )
                except SkillError as exc:
                    detail = str(exc)[:240]
                    self.exploration.failed_frontier_legs[leg] = detail
                    self.record('skill_failed', plan.revision, waypoint=self.active, error=detail)
                finally:
                    self.skills.survey_frontier = None
            except (OSError, RuntimeError) as exc:
                if height is None and self.map_area_call is None:
                    raise
                reason = exc.reason if isinstance(exc, RobotUnavailable) else 'exploration_interrupted'
                error = str(exc)[:240]
                break

        if height is None:
            height = self.mission.takeoff_height
        global_scope = self.mission.map_limited
        preserved_free = 0
        if global_scope and self.map_area_call and reason in ('frontiers_exhausted', 'frontiers_blocked'):
            preserved_free = self.skills.maps.preserve_survey_free(
                self.exploration.frontier, self.last_state, local_map, frame.to_world((0, 0, height))[2]
            )
            if self.skills.maps.capture.stop_reason:
                reason, error = 'mapping_capture_stopped', self.skills.maps.capture.stop_reason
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
        if global_scope:
            survey = self.exploration.survey
            result.update(
                deferred_frontier_unknown_cells=survey.deferred_count,
                disconnected_frontier_unknown_cells=survey.disconnected_unknown_cells,
                connected_free_cells=survey.connected_free_cells,
                rescan_count=survey.rescan_count,
                additional_saved_free_cells=preserved_free,
            )
        if error:
            result['error'] = error
        self.record('frontier_exploration_finished', plan.revision, **result)
        return result

    def _initial_scan_sectors(self) -> int:
        # Overlapping camera views, with turns no larger than 45 degrees.
        return max(8, math.ceil(360 / (0.8 * self.skills.profile.camera_horizontal_fov_deg)))

    @property
    def _has_reference(self) -> bool:
        return self.skills.maps is not None and self.skills.maps.reference is not None

    async def _start_search(self, plan: Assignment) -> None:
        """Choose the map only after the scan, before the first search translation."""
        mode = 'saved_map' if self._has_reference else 'live_mapping'
        if self._search_mode == mode:
            return
        self._search_mode = mode
        self.record(
            'search_mode_selected',
            plan.revision,
            mode=self._search_mode,
            map=self.skills.maps.summary() if self._has_reference else None,
            remaining_actions=self.mission.max_actions - self.actions,
        )
        # Explicit mapping steps own their capture and destination. The frontier map
        # also works on robots with map3d but no registered scan stream.
        if (
            self._has_reference
            or self.skills.maps is None
            or any(item.skill in SAVED_MAP_SKILLS for item in self.steps)
            or not callable(getattr(self.skills.robot, 'survey_scan', None))
        ):
            return
        try:
            await self._current(self.skills.map_skill('start_mapping'), plan)
        except SkillError as exc:
            self.record('search_map_unavailable', plan.revision, error=str(exc)[:240])
        else:
            self._search_capture = True
            self.record('search_mapping_started', plan.revision)

    async def _wait_for_survey(self, plan: Assignment, seconds: float) -> None:
        if self._survey_tasks:
            available = (
                self.deadline
                - asyncio.get_running_loop().time()
                - self._search_return_seconds(self.last_state)
            )
            if available > 0:
                await self._current(
                    asyncio.wait(set(self._survey_tasks), timeout=min(seconds, available)), plan
                )

    async def _takeoff_if_needed(self, plan: Assignment) -> None:
        if (
            not self.skills.flight_owned
            and 'flight' in self.skills.profile.capabilities
            and self.mission.initial_search_scan
            and not self._initial_search_scan_done
            and any(s.skill in VISUAL_TARGET_SKILLS for s in self.steps)
        ):
            state = await self._current(self.skills.get_state(), plan)
            battery = self.skills.motion_battery(state)
            threshold = self.skills.profile.return_battery_threshold
            if battery <= threshold + 1e-7:
                raise SkillError(f'搜索起飞前电量已达返航阈值 {threshold:.0%}')
            estimate = (self.overview or {}).get('scan_battery_estimate', 0)
            if battery - threshold <= estimate:
                self.record(
                    'initial_scan_battery_warning',
                    plan.revision,
                    battery_fraction=battery,
                    return_battery_threshold=threshold,
                    scan_battery_estimate=estimate,
                )
        await super()._takeoff_if_needed(plan)

    def _search_return_seconds(self, state: dict, next_view: CandidateView | None = None) -> float:
        reserve = self.mission.return_time_reserve_s
        if (
            not self.mission.occlusion_aware
            or not reserve
            or not self.skills.flight_owned
            or not self.skills.frame
            or 'position' not in state
        ):
            return reserve
        here = self.skills.frame.to_local(self.skills.navigation_position(state))
        distance = math.hypot(*here[:2])
        if state.get('backend') != 'ego_planner':
            backtrack = sum(math.dist(a, b) for a, b in zip(self._return_route, self._return_route[1:]))
            distance = max(distance, backtrack) + (next_view.distance_m if next_view else 0.0)
        if next_view:
            # Budget for the proposed leg and observation before committing to it.
            reserve += 8.0 + next_view.distance_m / 0.30
            distance = max(distance, math.hypot(*next_view.waypoint.offset[:2]))
        return reserve + distance / 0.35

    def _search_reserve_reached(
        self, plan: Assignment, state: dict, next_view: CandidateView | None = None
    ) -> bool:
        if self._return_reason:
            return True
        if not self.skills.flight_owned:
            return False
        battery = self.skills.motion_battery(state)
        threshold = self.skills.profile.return_battery_threshold
        remaining = self.deadline - asyncio.get_running_loop().time()
        if battery <= threshold + 1e-7:
            self._return_reason = 'return_battery_reserve_reached'
            self.record(
                self._return_reason,
                plan.revision,
                battery_fraction=battery,
                return_battery_threshold=threshold,
            )
        elif any(s.skill == 'return_home' for s in self.steps[len(self.results) + 1 :]):
            reserve = self._search_return_seconds(state, next_view)
            if remaining > reserve:
                return False
            self._return_reason = 'return_time_reserve_reached'
            self.record(
                self._return_reason,
                plan.revision,
                remaining_s=round(remaining, 2),
                required_s=round(reserve, 2),
                next_view=next_view.waypoint.id if next_view else None,
            )
        return self._return_reason is not None

    async def _initial_search_scan(
        self, plan: Assignment, step: Step, detector, *, overview_index: int | None = None
    ) -> None:
        if (
            self._initial_search_scan_done
            or not self.mission.initial_search_scan
            or 'flight' not in self.skills.profile.capabilities
        ):
            return
        sectors = self._initial_scan_sectors()
        frame = self.skills.frame
        state = await self._current(self.skills.get_state(), plan)
        initial_heading = frame.local_yaw_deg(state['heading'])
        self.record(
            'initial_search_scan_started',
            plan.revision,
            target=step.text,
            sectors=sectors,
            step_deg=360 / sectors,
            rotation_deg=360,
        )
        observed = []
        turns = 0
        for sector in range(sectors):
            state = await self._current(self.skills.get_state(), plan)
            if self._search_reserve_reached(plan, state):
                return
            if step.required_text and overview_index is not None and self._overview_settled(overview_index):
                break
            position = frame.to_local(self.skills.navigation_position(state))
            heading = frame.local_yaw_deg(state['heading'])
            look = self.exploration.cell(position), self.exploration.direction(heading)
            view_id = f'initial_scan_{sector}'
            self.active = view_id
            self.scan_actions += 1
            matched = False
            try:
                if overview_index is not None:
                    # Survey these same headings for all upcoming targets before translating.
                    await self._keyframe(plan, view_id, overview_index)
                elif await self._inspect_visual_target(plan, view_id, step, detector):
                    matched = True
                    for evidence in self.evidence:
                        if evidence.get('box_1000'):
                            self._remember_sighting(step, evidence)
                observed.append((position, heading))
            except RobotUnavailable:
                raise
            except SkillError as exc:
                self.record(
                    'initial_scan_observation_unresolved',
                    plan.revision,
                    waypoint=view_id,
                    error=str(exc)[:240],
                )
            self._remember_view(look, view_id, step.text)
            self.record(
                'initial_search_scan_view',
                plan.revision,
                waypoint=view_id,
                sector=sector,
                frame='mission',
                heading_deg=heading,
                offset_m=position,
            )
            # Detection can take seconds. Recheck before dispatching the next turn.
            if self._search_reserve_reached(plan, await self._current(self.skills.get_state(), plan)):
                return
            if step.required_text and (
                matched or (overview_index is not None and self._overview_settled(overview_index))
            ):
                break
            yaw = math.remainder(initial_heading + (sector + 1) * 360 / sectors, 360)
            self.scan_actions += 1
            # Use the existing checked in-place-turn path; no translation fallback.
            await self._navigate_waypoint(
                plan, Waypoint(f'initial_scan_turn_{sector + 1}', position, yaw), turn_only=True
            )
            turns += 1
        self._initial_search_scan_done = True
        local = await self._current(self.skills.read_exploration_map(), plan)
        for position, heading in observed:
            self.exploration.mark_observed(position, heading, frame, local)
        self.record(
            'initial_search_scan_completed',
            plan.revision,
            sectors=len(observed),
            rotation_deg=turns * 360 / sectors,
            scan_actions=self.scan_actions,
            pending_occluded_cells=len(self.exploration.camera.pending) if self.exploration.camera else 0,
            remaining_actions=self.mission.max_actions - self.actions,
        )

    async def _wait_for_search_scan(self, plan: Assignment, mapping: bool) -> bool:
        """Stay in the normal mission loop so a hold, cancellation or reserve always wins."""
        retry = self.exploration.recovery
        now = asyncio.get_running_loop().time()
        available = self.deadline - now - self._search_return_seconds(self.last_state)
        if mapping:
            available = min(available, self._map_deadline - now)
        delay = min(0.35, retry.remaining(), available)
        if delay <= 0:
            return False
        if not retry.waiting:
            self.record(
                'search_corridor_wait',
                plan.revision,
                failures=retry.failures,
                remaining_actions=self.mission.max_actions - self.actions,
                free_stamp_s=retry.last_stamp,
                wait_limit_s=round(retry.remaining(), 2),
            )
            retry.waiting = True
        await self._current(asyncio.sleep(delay), plan)
        return True

    async def _explore(self, plan: Assignment, step: Step, index: int) -> dict:
        initial_map = await self._current(self.skills.read_exploration_map(), plan)
        if initial_map.get('status') != 'ready' and not (
            self.skills.flight_owned and self.exploration.recovery
        ):
            raise SkillError('a fresh occupancy map is required before starting exploration')
        await self._takeoff_if_needed(plan)
        frame = self.skills.frame
        self.last_state = await self._current(self.skills.get_state(), plan)
        if self._search_height is None:
            self._search_height = frame.to_local(self.skills.navigation_position(self.last_state))[2]
        captures_before = self._captures_before
        detector = self._visual_detector(step) if step.skill in VISUAL_TARGET_SKILLS else None
        mapping = step.skill == 'map_area'
        if mapping:
            target = self._upcoming_targets(index)[0]
            await self._initial_search_scan(plan, target, None, overview_index=index)
            if self._return_reason:
                return self._exploration_result(step, self._return_reason, captures_before)
            if self._map_deadline is None:
                # The last heading may still be in the cloud queue when the turn ends.
                if not self._overview_settled(index):
                    await self._wait_for_survey(plan, 8)
                self.last_state = await self._current(self.skills.get_state(), plan)
                if self._search_reserve_reached(plan, self.last_state):
                    return self._exploration_result(step, self._return_reason, captures_before)
                if self._overview_settled(index):
                    return await self._finish_map_area(plan, index, captures_before, 'overview_settled')
                await self._start_search(plan)
                if self._has_reference:
                    # Reuse the ring of images, then spend the entire remaining budget
                    # on the saved-map route and target verification, not another survey.
                    return await self._finish_map_area(plan, index, captures_before, 'saved_map_search')
                now = asyncio.get_running_loop().time()
                self._map_deadline = now + min(
                    self.overview.get('share', 0.5)
                    * max(0, self.deadline - now - self._search_return_seconds(self.last_state)),
                    self.overview.get('frontier_max_s', 60),
                )
        if detector:
            detector_name = 'owlv2_then_visual_verification' if self.open_detector else 'visual_model_only'
            if getattr(self.open_detector, 'authoritative', False):
                detector_name = getattr(self.open_detector, 'detector_name', 'cloud_vision')
            self.record('visual_detector_selected', plan.revision, target=step.text, detector=detector_name)
            await self._initial_search_scan(plan, step, detector)
            self.last_state = await self._current(self.skills.get_state(), plan)
            if self._search_reserve_reached(plan, self.last_state):
                return self._exploration_result(step, self._return_reason, captures_before)
        rear_view_pending = (
            detector is not None
            and not self.mission.initial_search_scan
            and self.mission.exploration_strategy != 'frontier'
        )
        revisited = False
        history = self._candidates[step.text, step.required_text]
        if detector and index not in self._recall_attempted:
            history.recall_pending = False
            recalled = await self._recall_visual_target(plan, step)
            if recalled is None:
                await self._start_search(plan)
            if recalled is None and self.overview and not self._object_pass_done:
                recalled = await self._object_pass_then_recall(plan, step, index)
            if recalled is not None:
                if (step.approach or isinstance(self.open_detector, CloudVisionDetector)) and recalled.get(
                    'confirmed'
                ):
                    self._lock_approach_target(plan, step, index, recalled)
                # A second angle can resolve an obstruction that a replay of
                # exactly the same pose cannot. A confirmed sighting still wins.
                position = frame.to_local(self.skills.navigation_position(self.last_state))
                if recalled.get('confirmed') or not self._hints(plan, step).active(time.time(), position):
                    revisited = await self._revisit_visual_sighting(plan, recalled, index)
                rear_view_pending = rear_view_pending and not revisited
                if revisited:
                    state = self.last_state
                    position = frame.to_local(self.skills.navigation_position(state))
                    heading = frame.local_yaw_deg(state['heading'])
                    self.exploration.looked.discard(
                        (self.exploration.cell(position), self.exploration.direction(heading))
                    )
            self._recall_attempted.add(index)
        prechecked = None
        approach_source = None
        range_rechecked = False
        final_misses = 0
        # A recalled view is inspected even when the mapping prerequisite already looked from that cell.
        approach_view_id = f'recall_{index + 1}' if revisited else None
        while self.actions < self._exploration_limit:
            if detector and history.recall_pending and self.overview and index not in self._approach_targets:
                history.recall_pending = False
                recalled = await self._recall_visual_target(plan, step)
                if recalled is None and not self._object_pass_done:
                    recalled = await self._object_pass_then_recall(plan, step, index)
                if recalled is not None and await self._revisit_visual_sighting(plan, recalled, index):
                    if (
                        step.approach or isinstance(self.open_detector, CloudVisionDetector)
                    ) and recalled.get('confirmed'):
                        self._lock_approach_target(plan, step, index, recalled)
                    approach_view_id = f'recall_{index + 1}_{len(history.rejected)}'
                    approach_source = None
                    prechecked = None
            if mapping and self._overview_settled(index):
                return await self._finish_map_area(
                    plan,
                    index,
                    captures_before,
                    'overview_settled',
                )
            state_read = self.skills.check_hold if self.exploration.recovery else self.skills.get_state
            self.last_state = await self._current(state_read(), plan)
            if self._search_reserve_reached(plan, self.last_state):
                return self._exploration_result(step, self._return_reason, captures_before)
            local_position = frame.to_local(self.skills.navigation_position(self.last_state))
            local_heading = frame.local_yaw_deg(self.last_state['heading'])
            local_map = None
            look = self.exploration.cell(local_position), self.exploration.direction(local_heading)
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
                                    self.skills.navigation_position(self.last_state)
                                )
                                local_heading = frame.local_yaw_deg(self.last_state['heading'])
                                look = (
                                    self.exploration.cell(local_position),
                                    self.exploration.direction(local_heading),
                                )
                        self._remember_view(look, id_, step.text)
                        if matched:
                            rear_view_pending = False
                            if self.overview and step.approach and self.evidence:
                                await self._center_subject_pitch(plan, self.evidence[-1])
                            ready = (step.skill == 'find' and not step.approach) or self._subject_is_ready(
                                plan, step, index
                            )
                            distance = self._photo_ranges.get(index)
                            if (
                                not ready
                                and not range_rechecked
                                and step.skill == 'photograph_object'
                                and self.mission.photo_range_source == 'auto'
                                and distance
                                and self.mission.photo_range_m[0]
                                <= distance.estimate_m
                                <= self.mission.photo_range_m[1]
                            ):
                                # Near a distance boundary, get another depth sample before moving.
                                range_rechecked = True
                                self.record('photo_range_recheck', plan.revision, estimate=asdict(distance))
                                approach_view_id = f'range_recheck_{self.actions}'
                                prechecked = None
                                await self._current(asyncio.sleep(0.35), plan)
                                continue
                            if ready and not await self._verify_before_return(
                                plan, partial(self._final_check, plan, step)
                            ):
                                if step.approach:
                                    # A negative final vote must never request a closer flight leg.
                                    final_misses += 1
                                    if final_misses >= 2:
                                        return self._locked_target_unavailable(
                                            plan, step, 'final_verification_failed', captures_before
                                        )
                                    approach_view_id = f'final_recheck_{self.actions}'
                                    prechecked = None
                                    await self._current(asyncio.sleep(0.35), plan)
                                    continue
                                ready = False
                            if ready:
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
                    elif mapping:
                        tasks = await self._keyframe(plan, id_, index)
                        await self._await_view_results(plan, index, id_, tasks)
                    else:
                        await self._describe(plan, step.text, id_)
                    self.exploration.mark_observed(local_position, local_heading)
                    self.covered.add(id_)
                    self.record('view_checked', plan.revision, waypoint=id_)
                    if step.skill == 'survey' and len(self.captures) - captures_before >= step.count:
                        return {'status': 'completed', 'views': self.captures[captures_before:]}
                    local_map = await self._current(self.skills.read_exploration_map(), plan)
                    self.exploration.mark_observed(local_position, local_heading, frame, local_map)
                    if camera := self.exploration.camera:
                        self.record(
                            'camera_coverage',
                            plan.revision,
                            waypoint=id_,
                            checked_cells=len(camera.checked),
                            pending_occluded_cells=len(camera.pending),
                        )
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
            if mapping and self._overview_settled(index):
                return await self._finish_map_area(plan, index, captures_before, 'overview_settled')
            # Complete the camera observation for a leg that straddled the time limit.
            if mapping and asyncio.get_running_loop().time() >= self._map_deadline:
                return await self._finish_map_area(plan, index, captures_before, 'map_time_share_reached')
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
            fixed_reframe = bool(
                box
                and not (isinstance(self.open_detector, ReviewedOwlDetector) and side_clipped(box))
                and self._fixed_camera
                and step.skill == 'photograph_object'
                and step.require_full_outline
                and last_observation.get('reframe')
                and (box[1] < 25 or box[3] > 975)
                and self.skills.flight_owned
                and self.skills.requires_free_space
            )
            oversized = bool(
                fixed_reframe
                or (
                    box
                    and last_observation.get('reframe')
                    and (box[2] - box[0] >= 900 or box[3] - box[1] >= 900)
                )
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
                yaw = frame.local_yaw_deg(math.radians(locked['bearing_deg']))
                yaw_error = math.remainder(yaw - local_heading, 360)
                # A missed read is often transient. Never request a turn for an already aligned view.
                turn = attempts > 1 and abs(yaw_error) > 5
                self.record(
                    'approach_target_reacquire',
                    plan.revision,
                    target=step.text,
                    attempt=attempts,
                    yaw_error_deg=round(yaw_error, 2),
                    turn=turn,
                )
                if turn:
                    self.actions += 1
                    await self._navigate_waypoint(
                        plan, Waypoint(f'target_recheck_{self.actions}', local_position, yaw), turn_only=True
                    )
                else:
                    await self._current(asyncio.sleep(0.35), plan)
                approach_view_id = f'target_recheck_{self.actions}'
                prechecked = None
                continue
            approach = None
            approach_checks = {}
            if (
                (step.approach or fixed_reframe)
                and bearing is not None
                and (last_observation.get('confirmed') or oversized)
                and approach_source != last_observation['image']
            ):
                approach_source = last_observation['image']
                distance = 0.38 if oversized else 0.65
                if (
                    self.mission.photo_range_source == 'auto'
                    and not oversized
                    and not measured
                    and box
                    and max(box[2] - box[0], box[3] - box[1]) >= 650
                ):
                    # A nearly full portrait needs a baseline for visual ranging, with room to reframe.
                    distance = 0.30
                if measured and box and not oversized:
                    distance = photo_approach_distance(
                        measured,
                        self.mission.photo_range_m,
                        box,
                        retreat=retreat,
                        # a measured depth and a live planner allow full legs instead of 1.5 m steps
                        cap_m=self.mission.max_leg_m
                        if measured.source == 'aligned_depth' and self.overview
                        else 1.5,
                    )
                reference = self._photo_references.get(index, last_observation)
                height = frame.to_local(tuple(reference['observer_pose_m']))[2]
                if self._fixed_camera:
                    height = local_position[2]
                framing_height = (
                    self._fixed_camera_height(last_observation, height) if fixed_reframe else None
                )
                if (
                    self.overview
                    and measured
                    and measured.source == 'aligned_depth'
                    and not retreat
                    and self.last_state.get('backend') == 'ego_planner'
                    and measured.estimate_m > self.mission.photo_range_m[1] + 0.5
                ):
                    # depth locates the subject: one planned leg to a view inside the photo range (EGO plans the
                    # detour on the live map, as for a return-home leg), instead of several short checked legs
                    here = frame.to_local(self.skills.navigation_position(self.last_state))
                    mission_bearing_rad = math.radians(bearing)
                    subject = (
                        here[0] + measured.estimate_m * math.cos(mission_bearing_rad),
                        here[1] + measured.estimate_m * math.sin(mission_bearing_rad),
                    )
                    # stand-off view: inside the photo range, clear of the mapped obstacles at flight height
                    obstacles = self.exploration._obstacles(frame, local_map)
                    near = (
                        obstacles[np.abs(obstacles[:, 2] - height) < 0.45, :2]
                        if len(obstacles)
                        else obstacles
                    )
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
                    goal = goal or (
                        subject[0] + (far - 0.2) * math.cos(back),
                        subject[1] + (far - 0.2) * math.sin(back),
                        height,
                    )
                    reach = math.dist(here[:2], goal[:2])
                    bearing = math.degrees(math.atan2(subject[1] - goal[1], subject[0] - goal[0]))
                    self.record(
                        'direct_subject_approach',
                        plan.revision,
                        frame='mission',
                        depth_m=round(measured.estimate_m, 2),
                        leg_m=round(reach, 2),
                        goal_offset_m=[round(c, 2) for c in goal],
                        bearing_deg=round(bearing, 1),
                    )
                    self.actions += 1
                    try:
                        await self._navigate_waypoint(
                            plan,
                            Waypoint(f'subject_direct_{self.actions}', goal, bearing),
                            returning=True,
                            view_pose=True,
                        )
                        approach_view_id = f'subject_direct_{self.actions}'
                        prechecked = None
                        continue
                    except UnconfirmedCorridor as exc:
                        self.record('direct_subject_approach_failed', plan.revision, error=str(exc)[:200])
                    except SkillError as exc:
                        if isinstance(exc, RobotUnavailable):
                            raise
                        self.record('direct_subject_approach_failed', plan.revision, error=str(exc)[:200])
                approach = self.exploration.subject_view(
                    frame,
                    {**self.last_state, 'position': list(self.skills.navigation_position(self.last_state))},
                    local_map,
                    bearing,
                    height_m=height,
                    retreat=retreat,
                    waypoint_id=f'photo_approach_{self.actions}',
                    max_distance_m=distance,
                    reframe_height_m=framing_height,
                    prefer_vertical=fixed_reframe and box[3] - box[1] < 850,
                    diagnostics=approach_checks,
                )
                if fixed_reframe:
                    self.record(
                        'fixed_camera_reframing',
                        plan.revision,
                        image=approach_source,
                        box_1000=box,
                        subject_depth_m=last_observation.get('subject_depth_m'),
                        height_m=height,
                        requested_height_m=framing_height,
                        selected_offset_m=approach.waypoint.offset if approach else None,
                    )
                self.record(
                    'photo_approach_candidate',
                    plan.revision,
                    image=approach_source,
                    available=approach is not None,
                    frame='mission',
                    target=step.text,
                    bearing_deg=bearing,
                    reference_height_m=height,
                    retreat=retreat,
                    checks=approach_checks,
                )
            if locked and approach is None:
                self._approach_failures[index, 'path'] += 1
                attempts = self._approach_failures[index, 'path']
                self.record(
                    'approach_path_recheck',
                    plan.revision,
                    target=step.text,
                    attempt=attempts,
                    checks=approach_checks,
                )
                if attempts >= 3:
                    return self._locked_target_unavailable(
                        plan, step, 'confirmed_target_approach_unavailable', captures_before
                    )
                prechecked = None
                await self._current(asyncio.sleep(0.15), plan)
                continue
            edge_hint = self._edge_hint
            edge_view = (
                None if approach else self._edge_view(plan, step, index, local_position, local_heading)
            )
            review_ray = None
            if (
                (mapping or detector)
                and self.exploration.camera
                and not self.exploration.recovery
                and not (approach or edge_view or locked)
                and bearing is None
            ):
                for review_step in self._upcoming_targets(index) if mapping else [step]:
                    hints = self._hints(plan, review_step)
                    review_ray = hints.active(time.time(), local_position)
                    if review_ray:
                        break
            rear = None
            if rear_view_pending and bearing is None and edge_view is None and not review_ray:
                rear_view_pending = False
                yaw = math.remainder(local_heading + 180, 360)
                direction = self.exploration.direction(yaw)
                if (
                    not self.exploration.turns_blocked(look[0])
                    and (look[0], direction) not in self.exploration.looked
                ):
                    rear = CandidateView(
                        Waypoint(f'rear_view_{index + 1}', local_position, yaw), 0.0, None, look[0], direction
                    )
                    self.record('rear_view_requested', plan.revision, target=step.text, yaw_deg=yaw)
            if approach is not None:
                views = [approach]
                trace = None
            elif edge_view is not None:
                views = [edge_view]
                trace = None
            elif rear is not None:
                views = [rear]
                trace = None
            else:
                if (mapping or detector) and bearing is None:
                    await self._start_search(plan)
                if self.skills.maps is not None and self.skills.maps.capture is not None:
                    self.exploration.capture_slice = self.skills.maps.capture_slice(
                        self.last_state, local_map, frame.to_world((0, 0, self._search_height))[2]
                    )
                retry = self.exploration.recovery
                if retry and (not retry.remaining() or not retry.updated(local_map)):
                    views = []
                else:
                    views = self.exploration.candidates(
                        frame,
                        {
                            **self.last_state,
                            'position': list(self.skills.navigation_position(self.last_state)),
                        },
                        local_map,
                        self._search_height,
                        trace=trace,
                        subject_bearing_deg=bearing,
                        review_ray=review_ray,
                        retreat_from_subject=retreat,
                        map_guidance=self.skills.map_guidance(
                            self.last_state, self.exploration, self._search_height
                        ),
                    )
                    if trace is not None:
                        self.view_traces.append(trace)
                    if not views and not retry and (mapping or detector) and self.exploration.departure_gap:
                        self.exploration.recovery = CorridorRecovery(last_stamp=local_map.get('free_stamp_s'))
            if not views:
                retry = self.exploration.recovery
                if retry:
                    if await self._wait_for_search_scan(plan, mapping):
                        continue
                    reason = 'search_corridor_unconfirmed'
                    if not mapping:
                        self.record(
                            reason,
                            plan.revision,
                            failures=retry.failures,
                            fresh_scans=retry.scans,
                            remaining_actions=self.mission.max_actions - self.actions,
                        )
                elif self._has_reference and bearing is None:
                    reason = 'saved_map_no_reachable_view'
                else:
                    reason = 'reachable_views_exhausted'
                if mapping:
                    return await self._finish_map_area(plan, index, captures_before, reason)
                return self._exploration_result(step, reason, captures_before)
            try:
                view = await self._choose_view(plan, views, step.text, trace)
            except PlanChanged:
                if trace is not None:
                    trace['superseded'] = True
                raise
            if (
                view is not rear
                and view is not edge_view
                and not view.side_review
                and not view.revealed_cells
                and await self._skip_cached_bearing(plan, view, step, detector)
            ):
                continue
            dispatch_state = await self._current(self.skills.get_state(), plan)
            if self._search_reserve_reached(plan, dispatch_state, view):
                return self._exploration_result(step, self._return_reason, captures_before)
            if view is edge_view:
                held = frame.to_local(self.skills.navigation_position(dispatch_state))
                if (
                    time.time() - edge_hint.observed_at > 20
                    or math.dist(held, local_position) > 0.15
                    or math.dist(held, frame.to_local(edge_hint.pose))
                    > (0.35 if edge_hint.source == 'moving' else 0.22)
                ):
                    self.record('edge_recheck_expired', plan.revision, waypoint=view.waypoint.id)
                    continue
            if view.side_review and hints.active(time.time(), local_position) is not review_ray:
                # A concurrent survey result may have retired or replaced this ray.
                continue
            # A late answer may have arrived while ranking candidates or reading telemetry.
            if mapping and self._overview_settled(index):
                return await self._finish_map_area(plan, index, captures_before, 'overview_settled')
            self.active = view.waypoint.id
            dispatches = self.skills.waypoints_dispatched
            retry = self.exploration.recovery
            if view is edge_view:
                self._edge_attempts[plan.revision, frame.epoch, edge_hint.target] += 1
            if view.side_review:
                hints.attempts += 1
                hints.total += 1
                self.record(
                    'side_review_requested',
                    plan.revision,
                    target=review_step.text,
                    waypoint=self.active,
                    camera_stamp_s=review_ray.stamp,
                    reason='turn_blocked' if hints.blocked_edge else 'repeated_uncertain',
                    attempt=hints.attempts,
                    total=hints.total,
                )
            if retry and view.orientation is None:
                self.record(
                    'search_corridor_replan',
                    plan.revision,
                    waypoint=self.active,
                    offset_m=view.waypoint.offset,
                    distance_m=round(view.distance_m, 2),
                    fresh_scans=retry.scans,
                    retry=view.cell in retry.blocked_until,
                    shortened=view.waypoint.id.startswith('rescan_'),
                )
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
                if view.transit:
                    self.exploration.transit_since_view.add((look[0], view.cell))
                if view is edge_view:
                    self._edge_checks[plan.revision, frame.epoch, edge_hint.target].append(local_position)
                if view is edge_view or view.side_review:
                    # Even if this discrete sector was scanned, verify a new stationary frame.
                    approach_view_id = view.waypoint.id
                    if view.side_review and review_ray.stamp is not None:
                        self._edge_after[approach_view_id] = review_ray.stamp
                    odom_stamp = self.last_state.get('odom_stamp_s')
                    if odom_stamp and approach_view_id in self._edge_after:
                        self._edge_after[approach_view_id] = max(
                            self._edge_after[approach_view_id], odom_stamp
                        )
                    prechecked = None
                if view is approach:
                    range_rechecked = False
                    approach_view_id = view.waypoint.id
                    if fixed_reframe:
                        # Inspect the new composition before revisiting a previous sighting.
                        history.recall_pending = False
                    self._approach_failures[index, 'path'] = 0
                if view.orientation is not None:
                    self.exploration.scanned_sectors.add(self.exploration.sector(view.cell))
            except RobotUnavailable:
                raise
            except UnconfirmedCorridor as exc:
                self._view_failures += 1
                if (mapping or detector) and view is not approach and view.orientation is None:
                    if self.skills.waypoints_dispatched == dispatches:
                        self.actions -= 1  # Preview rejected the leg before it reached the aircraft.
                    retry = self.exploration.recovery = retry or CorridorRecovery()
                    stamp = (
                        exc.free_stamp_s if exc.free_stamp_s is not None else local_map.get('free_stamp_s')
                    )
                    retry.reject(view, stamp)
                elif view is not approach:
                    self.exploration.retry_after[view.cell] = time.monotonic() + 3.0
                self.record(
                    'view_corridor_unconfirmed',
                    plan.revision,
                    waypoint=self.active,
                    error=str(exc)[:240],
                    remaining_actions=self.mission.max_actions - self.actions,
                )
                if view is approach and locked:
                    self._approach_failures[index, 'path'] += 1
                    if self._approach_failures[index, 'path'] >= 3:
                        return self._locked_target_unavailable(
                            plan, step, 'confirmed_target_approach_unavailable', captures_before
                        )
            except SkillError as exc:
                self._view_failures += 1
                self.failures[self.active] += 1
                if view.orientation is not None:
                    self.exploration.failed_looks.add((view.cell, view.orientation))
                    if 'in-place turn clearance blocked' in str(exc):
                        self.exploration.block_turns(view.cell)
                        self.record(
                            'turn_position_blocked',
                            plan.revision,
                            cell=view.cell,
                            waypoint=self.active,
                            error=str(exc)[:240],
                        )
                        if view is edge_view:
                            edge_step = (
                                next(s for s in self._upcoming_targets(index) if s.text == edge_hint.target)
                                if mapping
                                else step
                            )
                            self._defer_edge(plan, edge_step, edge_hint)
                elif view is not approach:
                    self.exploration.unreachable.add(view.cell)
                self.record('skill_failed', plan.revision, waypoint=self.active, error=str(exc)[:240])
                if view is approach and locked:
                    self._approach_failures[index, 'path'] += 1
                    if self._approach_failures[index, 'path'] >= 3:
                        return self._locked_target_unavailable(
                            plan, step, 'confirmed_target_approach_unavailable', captures_before
                        )
        if mapping:
            return await self._finish_map_area(plan, index, captures_before, 'exploration_budget_reached')
        return self._exploration_result(step, 'exploration_budget_reached', captures_before)

    # ------------------------------------------------------------------ mapping prerequisite and cloud survey
    def _upcoming_targets(self, index: int) -> list[Step]:
        return [step for step in self.steps[index + 1 :] if step.skill in VISUAL_TARGET_SKILLS]

    def _overview_settled(self, index: int) -> bool:
        """Stop for the requested inscription while its verified view is available."""
        epoch = self.skills.frame.epoch
        fov = self.skills.profile.camera_horizontal_fov_deg
        targets = self._upcoming_targets(index)
        if targets and targets[0].required_text:
            targets = targets[:1]
        return bool(targets) and all(
            any(
                self._sighting_fresh(step, item, fov)
                for item in self.memory.semantic_sightings(
                    self.device, epoch, step.required_text or step.text, limit=50
                )
            )
            for step in targets
        )

    async def _await_view_results(self, plan, index, waypoint, tasks):
        """Wait only for this stop. Keep the initial ring pipelined and never spend the return reserve."""
        if not tasks:
            return
        loop = asyncio.get_running_loop()
        started = loop.time()
        budget = min(8.0, max(5.0, max(self._survey_latencies, default=0.0) + 1.0))
        end = min(started + budget, self.deadline - self._search_return_seconds(self.last_state))
        if self._map_deadline is not None:
            end = min(end, self._map_deadline)
        pending = set(tasks)
        while pending and loop.time() < end and not self._overview_settled(index):
            _, pending = await self._current(
                asyncio.wait(pending, timeout=max(0, end - loop.time()), return_when=asyncio.FIRST_COMPLETED),
                plan,
            )
        self.record(
            'survey_view_wait',
            plan.revision,
            waypoint=waypoint,
            waited_s=round(loop.time() - started, 3),
            pending=len(pending),
            settled=self._overview_settled(index),
        )

    async def _keyframe(self, plan: Assignment, id_: str, index: int) -> list[asyncio.Task]:
        observation = await self._observe_view(plan, id_)
        image_id = self.memory.store_image(observation)
        frame = {
            'image': image_id,
            'waypoint': id_,
            'observer_pose_m': observation.pose,
            'frame': 'world',
            'height_source': observation.metadata.get('height_source'),
            'heading_rad': observation.heading,
            'observed_at_s': observation.time_s,
            'odom_epoch': observation.epoch,
            'camera_stamp_s': observation.camera_stamp,
            'gimbal_pitch_rad': observation.metadata.get('gimbal_pitch_rad'),
        }
        self._keyframes.append(frame)
        self.record(
            'keyframe',
            plan.revision,
            **frame,
            depth_status=observation.metadata.get('depth_status'),
            depth_projection=observation.metadata.get('depth_projection'),
            depth_valid_cells=observation.metadata.get('depth_valid_cells'),
        )
        tasks = []
        for step in self._upcoming_targets(index):
            task = asyncio.create_task(self._survey_keyframe(plan, step, frame, observation))
            tasks.append(task)
            self._survey_tasks.add(task)
            task.add_done_callback(self._survey_tasks.discard)
        return tasks

    async def _survey_objects(self, target: str, required: str, jpeg: bytes) -> list[dict]:
        options = (
            {'read_text': True} if required and isinstance(self.open_detector, CloudVisionDetector) else {}
        )

        def checked_objects(objects):
            if not required:
                return objects
            checked = []
            for item in objects:
                # Survey results are cached across different inscriptions on the same category.
                text_match = inscription_match(required, item['parts'], item['box_1000'])
                # Both the attributes and the inscription must match on this same box.
                match = False if text_match is False else item['match'] and text_match
                checked.append({**item, 'match': match})
            return checked

        if self.preview is not None:
            started = time.monotonic()

            def publish(objects):
                self.preview.reviewed((target, required), started, jpeg, checked_objects(objects))

            options['on_review'] = publish
        return checked_objects(await self.open_detector.survey(target, jpeg, **options))

    async def _survey_keyframe(
        self, plan: Assignment, step: Step, frame: dict, observation: Observation
    ) -> None:
        started = asyncio.get_running_loop().time()
        async with self._survey_slots:
            try:
                objects = await self._survey_objects(step.text, step.required_text, observation.jpeg)
            except (OSError, RuntimeError, ValueError) as exc:
                self.record('survey_unavailable', plan.revision, image=frame['image'], error=str(exc)[:200])
                return
        if self.inbox.current.revision != plan.revision or observation.epoch != self.skills.frame.epoch:
            return
        self._survey_latencies.append(asyncio.get_running_loop().time() - started)
        self._reject_contradictions((step.text, step.required_text), plan, observation, objects)
        for item in objects:
            box = tuple(item['box_1000'])
            match = item['match']
            if (
                match is True
                and self.exploration.camera
                and step.skill == 'photograph_object'
                and step.require_full_outline
                and item.get('whole') is False
                and min(box[0], box[1], 1000 - box[2], 1000 - box[3]) >= 25
            ):
                # Seeing the correct attribute or text through a gap does not
                # establish that the whole object is visible for a photo.
                match = None
            self.record(
                'survey_detection',
                plan.revision,
                image=frame['image'],
                target=step.text,
                required_text=step.required_text,
                box_1000=box,
                parts=item['parts'],
                match=match,
            )
            if match is False or self.skills.frame.epoch is None:
                continue
            if isinstance(self.open_detector, ReviewedOwlDetector) and side_clipped(box):
                self._offer_edge(plan, step.text, box, observation, 'survey')
                continue
            if isinstance(self.open_detector, ReviewedOwlDetector):
                if match is None:
                    self._note_occlusion(plan, step, box, observation)
                elif match:
                    self._hints(plan, step).dismiss()
            extent = max(box[2] - box[0], box[3] - box[1])
            sighting = self._remember_sighting(
                step,
                {**frame, 'box_1000': box, 'subject_depth_m': observation.subject_depth_m(box)},
                confirmed=bool(match),
                inscription_verified=bool(step.required_text and match),
                score=round(extent / 1000, 3),
                source='cloud_survey',
            )
            self.record(
                'semantic_sighting_indexed' if match else 'semantic_hint_indexed',
                plan.revision,
                **sighting,
            )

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
            if len(members) >= 3 and extent <= 4.0:  # longer runs are walls or wall-mounted shelving
                clusters.append(
                    {
                        'center': (sum(xs) / len(xs), sum(ys) / len(ys)),
                        'extent': extent,
                        'cells': len(members),
                    }
                )
        return clusters

    def _seen_close(self, frame, cluster: dict) -> bool:
        """A keyframe already looked at this cluster from close by (within 1.6 m of its edge, inside 30 deg of the axis)."""
        for k in self._keyframes:
            pose = frame.to_local(tuple(k['observer_pose_m']))
            dx, dy = cluster['center'][0] - pose[0], cluster['center'][1] - pose[1]
            if math.hypot(dx, dy) <= cluster['extent'] / 2 + 1.6 + self.skills.profile.arrival_m and abs(
                math.remainder(math.atan2(dy, dx) - (k['heading_rad'] - frame.heading), math.tau)
            ) < math.radians(30):
                return True
        return False

    def _duplicate_object_view(self, frame, goal: tuple, yaw: float) -> bool:
        # Pose jitter and the next clustering pass can move a nominal stand-off
        # point across a cell boundary. Compare metric poses, including wraparound.
        def close(position, heading):
            return math.dist(position[:2], goal) < 0.30 and abs(math.remainder(heading - yaw, 360)) < 20

        return any(close(p, h) for p, h in self._object_views) or any(
            close(frame.to_local(k['observer_pose_m']), frame.local_yaw_deg(k['heading_rad']))
            for k in self._keyframes
        )

    async def _object_overview(
        self, plan: Assignment, index: int, budget_s: float, *, reserve_actions: int = 0
    ) -> int:
        """Close look at every piece of furniture (WRP object-overview pass): far frontier views leave small items on
        tables too small for recognition. Viewpoints ~1.6 m beyond each cluster's edge, camera aimed at table height;
        each view is a keyframe for the cloud survey. Ends when the target is matched or the budget is spent."""
        loop = asyncio.get_running_loop()
        end = min(loop.time() + budget_s, self.deadline - self._search_return_seconds(self.last_state))
        frame = self.skills.frame
        visited: list[tuple[float, float]] = []
        views = 0
        while (
            self.actions + reserve_actions < self._exploration_limit
            and loop.time() < end
            and not self._overview_settled(index)
        ):
            self.last_state = await self._current(self.skills.get_state(), plan)
            if self._search_reserve_reached(plan, self.last_state):
                break
            local_map = await self._current(self.skills.read_exploration_map(), plan)
            if local_map.get('status') != 'ready':
                break
            try:
                live = FreeSpace(local_map) if self.mission.require_observed_free else None
            except ValueError:
                break
            here = frame.to_local(self.skills.navigation_position(self.last_state))
            height = self._search_height or here[2]
            pts = self.exploration._obstacles(frame, local_map)
            near = pts[np.abs(pts[:, 2] - height) < 0.45, :2] if len(pts) else pts
            todo = [
                c
                for c in self._furniture(frame, local_map)
                if not any(math.dist(c['center'], v) < 1.2 for v in visited)
                and not self._seen_close(frame, c)
            ]
            if not todo:
                self._object_pass_exhausted = True
                break
            target = min(todo, key=lambda c: math.dist(c['center'], here[:2]))
            visited.append(target['center'])
            stand = target['extent'] / 2 + 1.6
            back = math.atan2(here[1] - target['center'][1], here[0] - target['center'][0])
            goal = None
            for turn in (0, 30, -30, 60, -60, 90, -90, 135, -135, 180):
                a = back + math.radians(turn)
                q = (target['center'][0] + stand * math.cos(a), target['center'][1] + stand * math.sin(a))
                offset = (*q, height)
                if (
                    not self.exploration.contains_view(offset)
                    or math.dist(here, offset) > self.mission.max_leg_m
                ):
                    continue
                yaw = math.degrees(math.atan2(target['center'][1] - q[1], target['center'][0] - q[0]))
                if self._duplicate_object_view(frame, q, yaw):
                    # Do not generate a new orbit around an already checked cluster.
                    break
                if len(near) and float(np.min(np.hypot(near[:, 0] - q[0], near[:, 1] - q[1]))) < 0.8:
                    continue
                if live and not live.supports_leg(
                    frame.to_world(here), frame.to_world(offset), clearance_m=self.mission.clearance_m
                ):
                    continue
                goal = q
                break
            if goal is None:
                continue
            id_ = f'object_view_{self.actions + 1}'
            self._object_views.append((goal, yaw))
            self.record(
                'object_view',
                plan.revision,
                frame='mission',
                center=[round(c, 2) for c in target['center']],
                extent=round(target['extent'], 2),
                goal=[round(c, 2) for c in goal],
            )
            dispatches = self.skills.waypoints_dispatched
            try:
                await self._navigate_waypoint(plan, Waypoint(id_, (*goal, height), yaw), view_pose=True)
            except RobotUnavailable:
                raise
            except SkillError as exc:
                if self.skills.waypoints_dispatched > dispatches:
                    self.actions += 1
                self.record('object_view_failed', plan.revision, waypoint=id_, error=str(exc)[:200])
                continue
            self.actions += 1
            pitch = self.last_state.get('gimbal_pitch')
            if self._can_aim_camera and pitch is not None:
                aim = math.atan2(height - 0.8, max(0.5, stand))  # table-top height, positive pitch looks down
                if abs(aim - pitch) > math.radians(3):
                    await self._finish_dispatch(self.skills.aim_camera(aim))
            await self._keyframe(plan, id_, index)
            captured = self._keyframes[-1]
            self.exploration.mark_observed(
                frame.to_local(captured['observer_pose_m']),
                frame.local_yaw_deg(captured['heading_rad']),
                frame,
                local_map,
            )
            views += 1
            await self._wait_for_survey(plan, 10)
        return views

    async def _object_pass_then_recall(self, plan: Assignment, step: Step, index: int) -> dict | None:
        """No usable sighting left (all rejected or none): look at the furniture up close, then recall again.
        Resumable: furniture already seen from close by is skipped; the pass is over once nothing is left to look at."""
        if self._has_reference or not self.overview.get('object_pass', True):
            return None
        remaining = self.deadline - asyncio.get_running_loop().time()
        budget = min(self.overview.get('object_pass_s', 150), 0.5 * remaining)
        # Include the current target and any later ones, just like the initial survey.
        views = await self._object_overview(plan, index - 1, budget, reserve_actions=2)
        self._object_pass_done = self._object_pass_exhausted
        await self._wait_for_survey(plan, 10)
        self.record(
            'object_overview_done', plan.revision, views=views, budget_s=round(budget, 1), from_step=index + 1
        )
        return await self._recall_visual_target(plan, step)

    async def _finish_map_area(self, plan: Assignment, index: int, captures_before: int, reason: str) -> dict:
        if (
            reason != 'overview_settled'
            and not self._has_reference
            and self.overview.get('object_pass', True)
            and not self._object_pass_done
            and self._upcoming_targets(index)
        ):
            remaining = self.deadline - asyncio.get_running_loop().time()
            budget = min(self.overview.get('object_pass_s', 150), 0.4 * remaining)
            views = await self._object_overview(plan, index, budget)
            self._object_pass_done = self._object_pass_exhausted
            self.record(
                'object_overview_done',
                plan.revision,
                views=views,
                budget_s=round(budget, 1),
                settled=self._overview_settled(index),
            )
            if self._overview_settled(index):
                reason = 'overview_settled_after_object_pass'
        if not self._overview_settled(index):
            await self._wait_for_survey(plan, 8)
        epoch = self.skills.frame.epoch
        fov = self.skills.profile.camera_horizontal_fov_deg
        objects = {}
        for step in self._upcoming_targets(index):
            target = step.required_text or step.text
            groups: list[dict] = []
            for sighting in self.memory.semantic_sightings(
                self.device, epoch, target, limit=200, confirmed_only=False
            ):
                if not self._sighting_fresh(step, sighting, fov):
                    continue
                ray = bearing_ray(sighting, fov)
                for group in groups:
                    if group['confirmed'] == sighting['confirmed'] and _rays_agree(group['rays'][0], ray):
                        group['rays'].append(ray)
                        break
                else:
                    groups.append(
                        {'confirmed': sighting['confirmed'], 'rays': [ray], 'best_image': sighting['image']}
                    )
            objects[target] = [
                {
                    'attributes_match': group['confirmed'],
                    'views': len(group['rays']),
                    'position_m': triangulate(group['rays']),
                    'best_image': group['best_image'],
                }
                for group in groups
            ]
        summary = {
            'status': 'completed',
            'reason': reason,
            'keyframes': len(self._keyframes),
            'search_mode': self._search_mode,
            'initial_scan_actions': self.scan_actions,
            'remaining_actions': self.mission.max_actions - self.actions,
            'frame': 'world',
            'visited_cells': len(self.exploration.visited),
            'estimated_visible_cells': len(self.exploration.seen),
            'cloud_calls': getattr(self.open_detector, 'calls', None),
            'objects': objects,
        }
        (self.memory.directory / 'overview.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8'
        )
        self.record('area_mapped', plan.revision, **summary)
        self._mapped_exploration = self.exploration
        return summary

    def _exploration_result(self, step: Step, reason: str, captures_before: int) -> dict:
        pending = len(self.exploration.camera.pending) if self.exploration.camera else 0
        exhausted = reason == 'reachable_views_exhausted' and not self._view_failures and not pending
        status = (
            'not_found'
            if step.skill == 'find' and exhausted and not self.mission.map_limited
            else 'inconclusive'
        )
        return {
            'status': status,
            'reason': reason,
            'views': self.captures[captures_before:],
            'pending_occluded_cells': pending,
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
            transit_options = (
                {'transit': True, 'lookahead': lookahead, 'on_handover': on_handover} if transit else {}
            )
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
        except SkillError as exc:
            if isinstance(exc, PlanBoundsRejected) and not isinstance(exc, SurveyPlanRejected):
                self.record(
                    'mission_bounds_plan_rejected',
                    plan.revision,
                    waypoint=waypoint.id,
                    goal_id=exc.navigation['id'],
                    rejected_bounds=exc.navigation.get('rejected_bounds'),
                )
            if self.skills.waypoints_dispatched > dispatches:
                state = await self._current(self.skills.check_hold(), plan)
                reached = self.skills.frame.to_local(self.skills.navigation_position(state))
                if math.dist(self._return_route[-1], reached) > 0.05:
                    self._remember_return_waypoint(reached)
                    self.record(
                        'partial_waypoint_reached',
                        plan.revision,
                        waypoint=self.active or waypoint.id,
                        offset_m=reached,
                    )
            raise
        if not turn_only:
            # A successful translation (including a recalled or close-up view)
            # changes the departure corridor. Never transfer the old cooldown.
            self.exploration.recovery = None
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
            self._remember_return_waypoint(self.skills.frame.to_local(self.skills.navigation_position(state)))
        return recorded

    async def _navigate_return_leg(self, plan: Assignment, waypoint: Waypoint, *, returning=False) -> None:
        try:
            await self._navigate_waypoint(plan, waypoint, returning=returning)
        except PlanBoundsRejected as exc:
            survey = isinstance(exc, SurveyPlanRejected)
            if self._return_plan_retry_used or survey != self.skills.limit_global_survey_height:
                raise
            if not survey and not isinstance(waypoint, BoundedReturn):
                raise
            settled = await self._current(self.skills.wait_until_settled(survey=True), plan)
            held = await self._current(self.skills.check_hold(), plan)
            start = self.skills.frame.to_local(self.skills.navigation_position(held))
            distance = math.dist(start, waypoint.offset)
            if (
                held.get('mode') != 'OFFBOARD'
                or held.get('backend') != 'ego_planner'
                or (held.get('navigation') or {}).get('state') != 'failed'
                or (held.get('navigation') or {}).get('id') != exc.navigation['id']
                or (held.get('navigation') or {}).get('failure_reason') != exc.navigation['failure_reason']
                or (settled or {}).get('action') == 'warn'
                or not self.mission.contains(start)
                or self.skills.motion_battery(held) <= self.skills.profile.return_battery_threshold + 1e-7
                or distance < 0.5
                or ((survey or waypoint.segmented) and distance > self.mission.max_leg_m)
            ):
                raise
            self._return_plan_retry_used = True
            if not survey and distance > self.mission.max_leg_m:
                self.record(
                    'return_bounds_replan',
                    plan.revision,
                    waypoint=waypoint.id,
                    goal_id=exc.navigation['id'],
                    rejected_bounds=exc.navigation.get('rejected_bounds'),
                    distance_m=distance,
                    max_leg_m=self.mission.max_leg_m,
                )
                await self._return_in_segments(plan, waypoint)
                return
            midpoint = Waypoint(
                'home_midpoint', tuple((a + b) / 2 for a, b in zip(start, waypoint.offset)), waypoint.yaw_deg
            )
            if not survey:
                midpoint = BoundedReturn(
                    midpoint.id, midpoint.offset, midpoint.yaw_deg, segmented=True, retry=True
                )
                waypoint = replace(waypoint, segmented=True, retry=True)
            self.record(
                'return_height_replan' if survey else 'return_bounds_replan',
                plan.revision,
                waypoint=waypoint.id,
                goal_id=exc.navigation['id'],
                rejected_height=exc.navigation.get('rejected_height'),
                rejected_bounds=exc.navigation.get('rejected_bounds'),
                midpoint=midpoint.as_mission_goal(),
            )
            # The shorter route needs positive evidence for the entire corridor and
            # a fresh preview before each dispatch. Never retry a control violation.
            try:
                await self._current(self.skills.preview(waypoint), plan)
                self.active = midpoint.id
                await self._navigate_waypoint(plan, midpoint)
                self.active = waypoint.id
                await self._navigate_waypoint(plan, waypoint)
            except UnconfirmedCorridor as gap:
                raise SkillError(f'return replan lost its verified corridor: {gap}') from gap

    async def _return_in_segments(self, plan: Assignment, home: BoundedReturn) -> None:
        """Replan one short leg at a time against a shrinking copy of the outbound trail."""
        frame = self.skills.frame
        arrival = self.skills.profile.arrival_m
        trail = [frame.to_world(home.offset)]
        trail.extend(frame.to_world(p) for p in self._return_route[1:] if self.mission.contains(p))
        departures = []
        while True:
            self.last_state = await self._current(self.skills.check_hold(), plan)
            start = self.skills.navigation_position(self.last_state)
            if not self.mission.contains(frame.to_local(start)):
                raise RobotUnavailable('return departure outside mission bounds')
            if math.dist(start, trail[0]) <= arrival:
                return
            if any(math.dist(start, p) <= arrival for p in departures):
                raise SkillError('segmented return could not make progress')
            departures.append(start)
            while len(trail) > 1 and math.dist(start, trail[-1]) <= arrival:
                trail.pop()

            recent = []
            for attempt in range(3):
                local = await self._current(self.skills.read_exploration_map(), plan)
                try:
                    free = FreeSpace.from_recent_maps(local, recent)
                except ValueError as exc:
                    raise UnconfirmedCorridor(str(exc)) from exc
                step = await self._current(
                    asyncio.to_thread(
                        free.return_step,
                        start,
                        trail,
                        in_bounds=lambda p: self.mission.contains(frame.to_local(p)),
                        max_leg_m=self.mission.max_leg_m,
                        clearance_m=self.mission.clearance_m,
                        arrival_m=arrival,
                    ),
                    plan,
                )
                if step:
                    break
                recent.append(local)
                if attempt < 2:
                    await self._current(asyncio.sleep(0.15), plan)
            if not step:
                raise UnconfirmedCorridor('no observed return segment inside the mission bounds')
            point, index, kind = step
            final = kind == 'home'
            segment = BoundedReturn(
                home.id if final else f'home_{kind}_{len(departures)}',
                home.offset if final else frame.to_local(point),
                home.yaw_deg,
                segmented=True,
                retry=self._return_plan_retry_used,
            )
            self.active = segment.id
            self.record(
                'return_segment',
                plan.revision,
                strategy=kind,
                waypoint=segment.as_mission_goal(),
                distance_m=math.dist(start, point),
                battery_fraction=self.last_state['battery_fraction'],
                free_stamp_s=local.get('free_stamp_s'),
            )
            # Dispatch always obtains a new scan and pose, independent of route selection.
            await self._navigate_return_leg(plan, segment)
            if final:
                return
            if kind == 'rejoin':
                del trail[index:]
            else:
                del trail[index + 1 :]

    async def _follow_return_route(self, plan: Assignment, stop_index: int = 0) -> None:
        partial_legs = 0
        recovery_rechecked = False
        initial_length = len(self._return_route)
        shortcut_distance = 2 * self.mission.max_leg_m
        while len(self._return_route) > stop_index + 1:
            if stop_index == 0 and not partial_legs and self._survey_battery.shortcuts:
                route = self._survey_battery.return_path(self._return_route)
                if route[-2] != self._return_route[-2]:
                    # Keep the actual trail intact until the shortcut is flown.
                    # Dispatch requires fresh free space, even for an old crossing.
                    shortcut = Waypoint('home_rejoin', route[-2], 0.0)
                    self._survey_battery.shortcuts.pop(route[-1])
                    self.active = shortcut.id
                    try:
                        await self._navigate_return_leg(plan, shortcut)
                    except UnconfirmedCorridor as exc:
                        self.record('return_rejoin_blocked', plan.revision, error=str(exc)[:240])
                    else:
                        self.record('return_rejoined', plan.revision, offset_m=shortcut.offset)
                        continue
            if (
                self.skills.limit_global_survey_height
                and stop_index == 0
                and 2 < len(self._return_route) < initial_length
                and not partial_legs
                and not recovery_rechecked
            ):
                # The full home corridor may only fit in the local scan after backtracking.
                home = Waypoint('home', self._return_route[0], 0.0)
                position = self.skills.frame.to_local(self.skills.navigation_position(self.last_state))
                distance = math.dist(position, home.offset)
                if distance <= shortcut_distance:
                    shortcut_distance = distance - self.mission.spacing_m
                    if await self._return_by_live_corridor(plan, home):
                        return
            waypoint = Waypoint(f'home_leg_{len(self._return_route) - 1}', self._return_route[-2], 0.0)
            self.active = waypoint.id
            try:
                await self._navigate_return_leg(plan, waypoint)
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
                    await self._navigate_return_leg(plan, waypoint, returning=True)
                    partial_legs = 0
                    recovery_rechecked = False
                    continue
                if len(recovery) > 1:
                    try:
                        await self._navigate_return_leg(plan, waypoint, returning=True)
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
                    waypoints=[{**point.as_mission_goal(), 'offset': point.offset} for point in recovery],
                )
                try:
                    for segment in recovery[:-1] if rejoins else recovery:
                        self.active = segment.id
                        await super()._navigate_waypoint(plan, segment)
                    if rejoins:
                        self.active = recovery[-1].id
                        await self._navigate_return_leg(plan, recovery[-1])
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
                    await self._navigate_return_leg(plan, waypoint, returning=True)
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
                await self._navigate_return_leg(plan, waypoint)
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
            if ego_return and not self.mission.map_limited and self.skills.requires_free_space:
                bounded = BoundedReturn(home.id, home.offset)
                dispatches = self.skills.waypoints_dispatched
                try:
                    await self._navigate_return_leg(plan, bounded, returning=True)
                except UnconfirmedCorridor as exc:
                    if self.skills.waypoints_dispatched != dispatches:
                        raise
                    self.record(
                        'return_corridor_blocked',
                        plan.revision,
                        distance_m=distance,
                        clearance_m=self.mission.clearance_m,
                        error=str(exc)[:240],
                    )
                    await self._return_in_segments(plan, bounded)
            else:
                await self._navigate_return_leg(plan, home, returning=ego_return)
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
        return (
            target
            if abs(measured - target) <= min(PRECISE_ARRIVAL_M, self.skills.profile.arrival_m)
            else measured
        )

    def _reverse_destination(self, index, step, current, destination):
        """Close an immediate, equal out-and-back pair at its measured departure XY."""
        origin = self._step_origins.get(index - 1)
        previous = self._step_waypoints.get(index - 1)
        if (
            origin is None
            or previous is None
            or not self.skills.flight_owned
            or self.skills.height_reference is None
            or self.last_state.get('backend') != 'ego_planner'
        ):
            return destination
        outbound = self.steps[index - 1]
        if (
            outbound.skill != 'move'
            or outbound.transit
            or step.transit
            or outbound.yaw_deg
            or step.yaw_deg
            or step.offset[2]
            or not any(step.offset[:2])
            or any(a != -b for a, b in zip(outbound.offset, step.offset))
        ):
            return destination
        # Small arrival and heading errors can otherwise become permanent
        # offsets in the return goal. Keep ordinary relative moves unchanged.
        candidate = (*origin, destination[2])
        tolerance = min(PRECISE_ARRIVAL_M, self.skills.profile.arrival_m)
        if (
            math.dist(current, previous.offset) <= tolerance
            and math.dist(candidate, destination) <= tolerance
            and math.dist(current, candidate) <= self.mission.max_leg_m
        ):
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
            step.transit
            and following
            and following.skill == 'move'
            and any(following.offset[:2])
            and not following.offset[2]
            and not following.yaw_deg
            and isinstance(robot, SdkRobot)
            and await self._current(robot.supports_transit(), plan)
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
                self._survey_battery = _SurveyBattery()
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
                self.exploration = ExplorationMap(self.mission, self.skills.profile.camera_horizontal_fov_deg)
                if (
                    (step.skill in VISUAL_TARGET_SKILLS or step.skill == 'map_area')
                    and self.mission.occlusion_aware
                    and self.mission.exploration_strategy == 'frontier'
                    and not self._has_reference
                ):
                    self.exploration.camera = CameraCoverage()
                self._current_attempts.clear()
                self._view_failures = 0
                self._exploration_step = index
                self._captures_before = len(self.captures)
                self.evidence = []
                if self._mapped_exploration is not None and step.skill in VISUAL_TARGET_SKILLS:
                    # Only the common keyframes have been checked for every target.
                    self.exploration = (
                        deepcopy(self._mapped_exploration)
                        if self._upcoming_targets(index)
                        else self._mapped_exploration
                    )
                remaining = sum(
                    item.skill in EXPLORATION_SKILLS and item.skill != 'continuous_survey'
                    for item in self.steps[index:]
                )
                budget = self.mission.max_actions - self.actions
                allocation = budget // remaining
                if step.skill == 'map_area':
                    # A short mission still needs a chance to verify the subject.
                    allocation = min(int(budget * self.overview.get('share', 0.5)), max(0, budget - 2))
                self._exploration_limit = self.actions + allocation
            try:
                return await self._explore(plan, step, index)
            except _ReturnDue:
                return self._exploration_result(step, self._return_reason, self._captures_before)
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
            for task in list(self._survey_tasks):
                task.cancel()
            await asyncio.gather(*self._survey_tasks, return_exceptions=True)
            if self._semantic_index is not None:
                self._semantic_index.cancel()
                await asyncio.gather(self._semantic_index, return_exceptions=True)

    async def _execute_instruction(self) -> None:
        if not self.steps:
            await self._current(self.compile(), self.inbox.current)
        if (
            any(step.skill == 'continuous_survey' for step in self.steps)
            and self.mission.return_time_reserve_s == 0
        ):
            self.deadline = math.inf
        if self.map_area_call:
            self.record('map_area_planned', **self.map_area_call)
        self.record('instruction_planned', steps=[step.as_record() for step in self.steps])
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
        if (
            self._search_capture
            and self.inbox.current.mode != 'cancel'
            and self.cleanup == 'grounded'
            and self.status != 'cancelled'
            and not self.operator_interrupted
        ):
            maps = self.skills.maps
            await maps.close()
            capture = maps.capture
            try:
                name = time.strftime('search-%Y%m%d-%H%M%S')
                result = await self.skills.map_skill('save_map', name)
                self.record(
                    'search_map_saved',
                    path=result['path'],
                    frames=capture.count,
                    partial=True,
                    stop_reason=capture.stop_reason,
                )
            except SkillError as exc:
                self.record('search_map_unavailable', error=str(exc)[:240])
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


def _rounded(point) -> list:
    return [None if c is None else round(c, 2) for c in point]


def _rays_agree(first: tuple, second: tuple, gap_m: float = 0.5) -> bool:
    """Two bearing rays plausibly see the same object: their closest approach in front of both is within gap_m,
    or they are nearly parallel and offset by less than gap_m."""
    (x1, y1), (dx1, dy1) = first
    (x2, y2), (dx2, dy2) = second
    cross = dx1 * dy2 - dy1 * dx2
    wx, wy = x2 - x1, y2 - y1
    if abs(cross) < 0.17:  # within ~10 degrees: compare the lateral offset
        return abs(wx * dy1 - wy * dx1) < gap_m and wx * dx1 + wy * dy1 > -gap_m
    t1 = (wx * dy2 - wy * dx2) / cross
    t2 = (wx * dy1 - wy * dx1) / cross
    return 0.2 < t1 < 9 and 0.2 < t2 < 9
