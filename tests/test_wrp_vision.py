"""WRP search regression tests, with no network, weights or hardware."""

import asyncio
import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from uav_agent.cli import _visual_skills
from uav_agent.cloud_vision import CloudVisionDetector, TargetSpec
from uav_agent.instruction_agent import InstructionAgent
from uav_agent.instructions import Step
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, InstructionMission, PlanInbox
from uav_agent.models import Detection
from uav_agent.open_vocabulary import OpenVocabularyDetector
from uav_agent.robot import Observation, SkillError
from uav_agent.simulation import SCENES, RoomRobot, simulation_skills
from uav_agent.web_mission import WebProfile, prepare

RED, BLUE = 'red toolbox', 'blue toolbox'
BOX = (350, 300, 650, 600)


class VisionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.memory = MissionMemory(self.root)
        self.addCleanup(self.memory.close)
        self.plan = Assignment(1, 'execute')
        self.model = AsyncMock()
        self.model.compile_instruction.return_value = {
            'steps': [{'skill': 'find', 'object': RED}, {'skill': 'find', 'object': BLUE}]
        }
        self.model.detect.return_value = Detection(True, BOX, 'fixture')
        self.cloud = AsyncMock()
        self.parts = {'body': {'visible': True, 'value': 'blue'}}
        self.cloud.complete.return_value = {
            'objects': [{'bbox_2d': list(BOX), 'parts': self.parts}],
            'is_item': True,
            'parts': self.parts,
        }
        self.detector = CloudVisionDetector(self.cloud)
        self.detector.specs = {
            color + ' toolbox': TargetSpec('toolbox', (('body', color),)) for color in ['red', 'blue']
        }
        mission = InstructionMission.parse({'instruction': 'find both toolboxes'})
        self.robot = RoomRobot(mission, scene=SCENES['toolbox-a'])
        self.agent = InstructionAgent(
            simulation_skills(self.robot, 'SIM', self.root),
            self.model,
            PlanInbox(self.plan),
            self.memory,
            open_detector=self.detector,
            overview={'share': 0.5},
        )

    async def asyncSetUp(self):
        await self.agent.skills.initialize()
        self.agent.deadline = asyncio.get_running_loop().time() + 30
        jpeg, metadata = await self.robot.camera()
        metadata['aligned_depth_mm'] = [[2000] * 20] * 20
        self.obs = Observation(jpeg, metadata, (0, 0, 1), 0, self.agent.skills.frame.epoch, time.time())

    async def test_cloud_ring_match_skips_mapping_and_furniture_pass(self):
        self.model.compile_instruction.return_value = {
            'steps': [{'skill': 'find', 'object': BLUE}, {'skill': 'land'}]
        }
        self.robot.step_s = 0.001
        result = await asyncio.wait_for(self.agent.run(initialized=True), 25)
        self.assertEqual(result['status'], 'found', result)
        self.assertEqual(result['initial_scan_actions'], 16)
        self.assertIsNone(result['search_mode'])
        names = {e['event'] for e in self.memory.context('SIM', 500)['recent']}
        self.assertFalse(names & {'search_mapping_started', 'object_overview_done', 'view_selected'})

    async def test_object_pass_skips_jitter_and_out_of_bounds_without_spending_actions(self):
        agent = self.agent
        agent.steps = (Step('map_area'), Step('find', BLUE))
        agent.mission = agent.exploration.mission = replace(
            agent.mission,
            lower=(-0.4, -0.6, 0),
            upper=(2, 3, 1.4),
            max_leg_m=1.5,
            require_observed_free=False,
        )
        agent._search_height = 0.9
        agent.skills.get_state = AsyncMock(return_value={'position': (0.18, 1.74, 0.9)})
        agent.skills.read_exploration_map = AsyncMock(return_value={'status': 'ready', 'occupied': []})
        agent._furniture = lambda *_: [
            {'center': (-0.5, 3.72), 'extent': 1.0},
            {'center': (0.64, 8.98), 'extent': 3.4},
        ]
        agent._object_views.append(((0.198, 1.742), 109.4))
        self.assertTrue(agent._duplicate_object_view(agent.skills.frame, (0.166, 1.73), 108))
        agent._navigate_waypoint = AsyncMock()
        self.assertEqual(await agent._object_overview(self.plan, 0, 5), 0)
        self.assertEqual(agent.actions, 0)
        agent._navigate_waypoint.assert_not_called()

    async def test_rejecting_blue_during_red_search_still_allows_blue_at_same_position(self):
        self.assertFalse((await self.agent._detect_target(RED, self.obs)).confirmed)
        self.assertTrue((await self.agent._detect_target(BLUE, self.obs)).confirmed)
        self.assertTrue(self.agent._is_rejected((RED, ''), xy=(2, 0, 1)))
        self.assertFalse(self.agent._is_rejected((BLUE, ''), xy=(2, 0, 1)))
        self.model.detect.assert_awaited_once()

    async def test_sign_survey_needs_the_requested_inscription_on_the_same_box(self):
        sign = Step('photograph_object', '路牌', required_text='我在国新院很想你')
        self.detector.specs[sign.text] = TargetSpec('sign', ())
        self.detector.compact = True
        self.cloud.complete.return_value = {
            'objects': [
                {'bbox_2d': [650, 251, 678, 283], 'parts': {'text': {'visible': True, 'value': 'EXIT'}}},
                {'bbox_2d': [100, 100, 200, 200], 'parts': {}},
                {
                    'bbox_2d': list(BOX),
                    'parts': {'text': {'visible': True, 'value': '北 我在国新院 很想你 南'}},
                },
            ]
        }
        frame = dict(
            image=self.memory.store_image(self.obs),
            observer_pose_m=self.obs.pose,
            heading_rad=0,
            observed_at_s=self.obs.time_s,
        )
        with patch.object(self.agent, 'record') as record:
            await self.agent._survey_keyframe(self.plan, sign, frame, self.obs)
        matches = [c.kwargs['match'] for c in record.call_args_list if c.args[0] == 'survey_detection']
        self.assertEqual(matches, [False, None, True])
        rows = self.memory.semantic_sightings('SIM', self.obs.epoch, sign.required_text, confirmed_only=False)
        self.assertEqual([(tuple(r['box_1000']), r['confirmed']) for r in rows], [(BOX, True)])
        self.assertNotIn(sign.required_text, self.cloud.complete.call_args.args[0])
        self.assertFalse(self.agent._sighting_fresh(sign, dict(source='cloud_survey', confirmed=True), 90))

    async def test_partial_label_then_full_match_overrides_an_older_rejected_position(self):
        step = Step('photograph_object', 'parcel', required_text='Depot B204')
        self.agent.steps = (Step('map_area'), step)
        self.detector.specs[step.text] = TargetSpec('parcel', ())
        key = step.text, step.required_text

        async def survey(box, read):
            obs = replace(self.obs, jpeg=self.obs.jpeg + read.encode())
            self.agent.skills.observe = AsyncMock(return_value=obs)
            self.cloud.complete.return_value = {
                'objects': [{'bbox_2d': box, 'parts': {'text': dict(visible=True, value=read)}}]
            }
            await asyncio.gather(*await self.agent._keyframe(self.plan, 'view', 0))

        await survey([830, 300, 1000, 600], 'North\nDepot B\nStation')
        await survey(list(BOX), 'B204')
        hints = self.memory.semantic_sightings('SIM', self.obs.epoch, key[1], confirmed_only=False)
        self.assertEqual([h['confirmed'] for h in hints], [False, False])
        self.assertFalse(self.agent._overview_settled(0))
        self.assertFalse(self.agent._candidates[key].rejected)
        self.agent._reject(key, self.plan, (2, 0, 1), 'historical exclusion')
        await survey(list(BOX), 'Depot B204')
        self.assertTrue(self.agent._overview_settled(0))
        chosen = await self.agent._recall_visual_target(self.plan, step)
        self.assertTrue(chosen['inscription_verified'])
        self.assertEqual(tuple(chosen['box_1000']), BOX)
        self.model.frame_object.return_value = Detection(True, BOX, 'label and outline')
        self.cloud.complete.return_value.update(
            is_item=True, parts={'text': dict(visible=True, value='Depot B204')}
        )
        result = await self.agent._visual_detector(step)(step.text, self.obs)
        self.assertTrue(result.confirmed)
        self.model.frame_object.assert_awaited_once()

    async def test_confirmed_inscription_stops_sweep_for_fresh_verification(self):
        step = Step('photograph_object', 'parcel', required_text='Zone 17')
        self.agent.steps = (Step('map_area'), step)
        self.detector.specs[step.text] = TargetSpec('parcel', ())
        parts = {'text': dict(visible=True, value='Zone 17')}
        self.cloud.complete.return_value = {'objects': [{'bbox_2d': list(BOX), 'parts': parts}]}
        self.agent.skills.observe = AsyncMock(return_value=self.obs)
        self.agent._navigate_waypoint = AsyncMock()
        await self.agent._initial_search_scan(self.plan, step, None, overview_index=0)
        self.assertTrue(self.agent._overview_settled(0))
        self.assertLess(self.agent.scan_actions, 16)
        self.assertFalse(self.agent.captures)

    async def test_parallel_surveys_isolate_sighting_recall_and_rejection(self):
        _, red, blue = await self.agent.compile()
        self.agent.skills.observe = AsyncMock(return_value=self.obs)
        await self.agent._keyframe(self.plan, 'test', 0)
        await asyncio.gather(*self.agent._survey_tasks)
        found = await self.agent._recall_visual_target(self.plan, blue)
        self.assertEqual(found['target'], BLUE)
        self.assertTrue(self.agent._sighting_fresh(blue, found, 72))
        self.assertFalse(self.agent._sighting_fresh(red, found, 72))
        self.assertFalse(self.agent._candidates[(BLUE, '')].recall_pending)
        self.assertTrue(self.agent._candidates[(RED, '')].recall_pending)
        self.assertFalse(self.agent._overview_settled(0))
        self.assertTrue(self.agent._overview_settled(1))

    async def test_closeup_votes_are_separate_for_required_text_and_invalidate_cached_matches(self):
        self.assertTrue((await self.agent._detect_target(BLUE, self.obs)).confirmed)
        for text in ('', 'label B'):
            self.agent._reject((BLUE, text), self.plan, (2, 0, 1), 'close-up')
            self.assertFalse(self.agent._is_rejected((BLUE, text), xy=(2, 0, 1)))
        self.agent._reject((BLUE, ''), self.plan, (2, 0, 1), 'close-up')
        self.assertFalse((await self.agent._detect_target(BLUE, self.obs)).confirmed)
        self.assertFalse(self.agent._is_rejected((BLUE, 'label B'), xy=(2, 0, 1)))

    def test_only_the_nearby_object_along_the_same_ray_is_rejected(self):
        self.agent._reject((BLUE, ''), None, (1.9, -0.97, 0.7), 'visible contradiction')
        ray = ((0, 0), (1, 0))
        self.assertFalse(self.agent._is_rejected((BLUE, ''), xy=(2.1, 0.17, 0.75), ray=ray))
        self.assertTrue(self.agent._is_rejected((BLUE, ''), xy=(2, -1, 0.8), ray=((0, 0), (0.894, -0.447))))

    def test_attribute_mismatch_and_missing_part_are_distinct(self):
        spec = TargetSpec('toolbox', (('body', 'blue'), ('handle', 'black')))
        self.assertIsNone(spec.match(self.parts))
        self.assertFalse(spec.match({**self.parts, 'handle': dict(value='red', visible=True)}))
        self.assertTrue(spec.match({**self.parts, 'handle': dict(value='black', visible=True)}))

    def lock(self, step):
        agent = self.agent
        agent.steps = (Step('map_area'), step)
        agent._exploration_step = 1
        sighting = dict(
            image='prior',
            observer_pose_m=self.obs.pose,
            heading_rad=0,
            bearing_deg=0,
            box_1000=BOX,
            subject_depth_m=2,
            observed_at_s=self.obs.time_s - 1,
            confirmed=True,
        )
        agent._lock_approach_target(self.plan, step, 1, sighting)

    async def test_delayed_confirmation_keeps_the_camera_at_the_current_stop(self):
        self.agent._profile_mission = replace(self.agent.mission, initial_search_scan=False)
        self.model.compile_instruction.return_value = {
            'steps': [{'skill': 'find', 'object': BLUE}, {'skill': 'return_home'}, {'skill': 'land'}]
        }
        response = self.cloud.complete.return_value

        async def delayed(*args, **kwargs):
            await asyncio.sleep(0.08)
            return response

        self.cloud.complete.side_effect = delayed
        result = await asyncio.wait_for(self.agent.run(initialized=True), 12)
        self.assertEqual(result['status'], 'found', result.get('error'))
        events = self.memory.context('SIM', 200)['recent']
        names = [ev['event'] for ev in events]
        self.assertIn('survey_view_wait', names)
        self.assertIn('target_view_retained', names)
        self.assertNotIn('waypoint_submitted', names)
        self.assertEqual(result['cleanup'], 'grounded')

    async def test_view_wait_does_not_block_on_old_frames_or_consume_the_reserve(self):
        self.agent.steps = (Step('map_area'), Step('find', BLUE))
        late = asyncio.create_task(asyncio.sleep(60))
        self.agent._survey_tasks.add(late)
        try:
            fresh = asyncio.create_task(asyncio.sleep(0))
            await asyncio.wait_for(self.agent._await_view_results(self.plan, 0, 'fresh', [fresh]), 1)
            self.agent.mission = replace(self.agent.mission, return_time_reserve_s=31)
            await asyncio.wait_for(self.agent._await_view_results(self.plan, 0, 'late', [late]), 1)
            self.assertFalse(late.done())
        finally:
            late.cancel()
            await asyncio.gather(late, return_exceptions=True)

    async def test_wrong_wide_read_is_rechecked_blind_on_same_box(self):
        step = Step('photograph_object', 'parcel', required_text='B-204', approach=True)
        self.lock(step)
        self.detector.specs['parcel'] = TargetSpec('parcel', ())
        wrong = {'text': dict(visible=True, value='B-209')}
        correct = {'text': dict(visible=True, value='B-204')}
        self.cloud.complete.side_effect = [
            {'objects': [{'bbox_2d': list(BOX), 'parts': wrong}]},
            {'is_item': True, 'parts': correct},
        ]
        self.model.frame_object.return_value = Detection(True, BOX, 'outline and text')
        result = await self.agent._visual_detector(step)(step.text, self.obs)
        self.assertTrue(result.confirmed)
        self.agent.evidence = [dict(image=self.memory.store_image(self.obs), box_1000=BOX)]
        self.assertTrue(await self.agent._final_check(self.plan, step))
        self.assertEqual(self.cloud.complete.await_count, 2)
        self.assertNotIn('B-204', self.cloud.complete.call_args.args[0])
        self.model.frame_object.assert_awaited_once()
        self.assertFalse(self.agent._candidates['parcel', 'B-204'].rejected)

    async def test_unreadable_crop_cannot_confirm_an_inscription(self):
        step = Step('photograph_object', 'parcel', required_text='P300', approach=True)
        self.lock(step)
        self.detector.specs['parcel'] = TargetSpec('parcel', ())
        self.cloud.complete.return_value = {
            'objects': [{'bbox_2d': list(BOX), 'parts': {}}],
            'is_item': True,
            'parts': {},
        }
        result = await self.agent._visual_detector(step)(step.text, self.obs)
        self.assertFalse(result.confirmed)
        self.assertFalse(self.agent._candidates['parcel', 'P300'].rejected)
        self.model.frame_object.assert_not_awaited()

    async def test_color_conflict_never_diverts_lock_to_other_match_or_counts_one_image_twice(self):
        self.lock(Step('find', BLUE, approach=True))
        wrong = {'body': dict(visible=True, value='red')}
        self.cloud.complete.return_value = {
            'objects': [
                {'bbox_2d': [0, 350, 100, 590], 'parts': self.parts},
                {'bbox_2d': list(BOX), 'parts': wrong},
            ],
            'is_item': True,
            'parts': wrong,
        }
        history = self.agent._candidates[BLUE, '']
        for _ in range(2):
            self.agent._visual_checks.clear()
            self.assertFalse((await self.agent._detect_target(BLUE, self.obs)).confirmed)
        self.assertEqual(len(history.closeup_votes), 1)
        self.assertFalse(history.rejected)
        self.assertFalse(history.recall_pending)
        another = replace(self.obs, jpeg=self.obs.jpeg + b'next', time_s=self.obs.time_s + 1)
        self.assertFalse((await self.agent._detect_target(BLUE, another)).confirmed)
        self.assertEqual(len(history.rejected), 1)
        self.assertFalse(history.recall_pending)
        self.model.detect.assert_not_awaited()

    async def test_stale_survey_cannot_invalidate_or_replace_current_evidence(self):
        step = Step('find', BLUE)
        await self.agent._survey_keyframe(Assignment(0, 'execute'), step, {}, self.obs)
        self.assertFalse(self.memory.semantic_sightings('SIM', self.obs.epoch, BLUE))

    async def test_reused_sensor_frame_cannot_reconfirm_lock(self):
        self.lock(Step('find', BLUE))
        self.agent._approach_targets[1]['camera_stamp_s'] = 42
        frame = replace(self.obs, metadata={**self.obs.metadata, 'stamp_s': 42})
        self.assertFalse((await self.agent._detect_target(BLUE, frame)).confirmed)
        self.cloud.complete.assert_not_awaited()

    async def test_slow_cloud_verification_yields_to_return_and_landing(self):
        agent = self.agent
        agent.steps = (Step('find', BLUE), Step('return_home'), Step('land'))
        agent.mission = replace(agent.mission, initial_search_scan=False, return_time_reserve_s=10)
        self.robot.step_s = 0.001
        await agent.skills.takeoff()
        agent.last_state = await agent.skills.get_state()
        agent.deadline = asyncio.get_running_loop().time() + 10.15
        agent._recall_attempted.add(0)

        async def slow(*args, **kwargs):
            await asyncio.sleep(30)

        self.cloud.complete.side_effect = slow
        await asyncio.wait_for(agent._execute_instruction(), timeout=4)
        self.cloud.complete.assert_awaited()
        self.assertEqual(agent.results[0]['reason'], 'return_time_reserve_reached')
        self.assertEqual([r['status'] for r in agent.results[1:]], ['completed', 'completed'])
        self.assertEqual(agent.cleanup, 'grounded')
        self.assertFalse(agent.captures)

    async def test_explicit_mapping_stays_a_single_saved_survey(self):
        self.model.compile_instruction.return_value = {
            'steps': [{'skill': 'map_area', 'map_name': 'room', 'bounds': 0}]
        }
        steps = await self.agent.compile()
        self.assertEqual(
            [s.skill for s in steps],
            ['start_mapping', 'continuous_survey', 'save_map', 'return_home', 'land'],
        )

    async def test_find_and_photo_with_different_text_are_not_combined(self):
        self.model.compile_instruction.return_value = {
            'steps': [
                {'skill': 'find', 'object': 'sign', 'required_text': 'A'},
                {'skill': 'photograph_object', 'object': 'sign', 'required_text': 'B'},
            ]
        }
        steps = await self.agent.compile()
        self.assertEqual([s.required_text for s in steps], ['', 'A', 'B'])

    def profile(self, **config):
        path = self.root / 'profile.json'
        path.write_text(
            json.dumps(
                {
                    'mission': {},
                    'edge': {'model_path': 'unused'},
                    'robots': [{'id': 'SIM', 'capabilities': ['flight', 'camera', 'waypoint', 'map3d']}],
                    **config,
                }
            ),
            encoding='utf-8',
        )
        return WebProfile(path, {('unused', 'cuda:0'): self.model})

    def make_agent(self, profile, mode=None):
        return profile.agent(('127.0.0.1', 1, 'dummy'), 'run', 'search', self.memory, vision_mode=mode)

    async def test_web_switch_is_per_run_and_local_never_needs_cloud_credentials(self):
        raw = {'base_url': 'http://localhost:8133/v1', 'token_env': 'WRP_TEST_TOKEN'}
        profile = self.profile(web_cloud_vision=raw)
        self.assertEqual(profile.vision_mode, 'edge')
        with patch.dict(os.environ, WRP_TEST_TOKEN='test'):
            cloud = self.make_agent(profile, 'cloud_vision')
        with patch.dict(os.environ, clear=True):
            local = self.make_agent(profile)
            explicit = self.make_agent(self.profile(cloud_vision=raw), 'edge')
        self.assertIsNone(local.open_detector)
        self.assertIsNone(explicit.open_detector)
        self.assertIsNone(local.overview)
        self.assertEqual([step.skill for step in await local.compile()], ['find', 'find'])
        self.assertIsInstance(cloud.open_detector, CloudVisionDetector)
        self.assertEqual([step.skill for step in await cloud.compile()], ['map_area', 'find', 'find'])
        self.assertIs(cloud.model, local.model)
        cloud.skills = self.agent.skills
        cloud.open_detector.detect = AsyncMock(side_effect=ConnectionRefusedError())
        with self.assertRaisesRegex(SkillError, '云端视觉预检失败'):
            await prepare(cloud)
        self.assertFalse(cloud.skills.motion_attempted)

    def test_web_rejects_unconfigured_or_invalid_vision_choices(self):
        profile = self.profile()
        for mode in ['cloud_vision', 'unknown', {'base_url': 'http://localhost'}]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.make_agent(profile, mode)
        with self.assertRaises(ValueError):
            self.profile(web_cloud_vision={}, cloud_vision={})

    async def test_web_preflight_shares_cli_configuration_but_not_detector_caches(self):
        raw = dict(
            base_url='http://localhost:8133/v1',
            model='test-model',
            token_env='WRP_TEST_TOKEN',
            compact=True,
            overview={'share': 0.3},
        )
        profile = self.profile(cloud_vision=raw)
        with patch.dict(os.environ, WRP_TEST_TOKEN='fixture'):
            agent = self.make_agent(profile)
            other = self.make_agent(profile)
        self.assertEqual(profile.vision_mode, 'cloud_vision')
        self.assertIsInstance(agent.open_detector, CloudVisionDetector)
        self.assertEqual(agent.open_detector.cloud.token, 'fixture')
        self.assertEqual(agent.open_detector.cloud.model, 'test-model')
        self.assertTrue(agent.open_detector.compact)
        self.assertEqual(agent.overview, {'share': 0.3})
        self.assertIsNot(agent.open_detector, other.open_detector)
        agent.skills = self.agent.skills
        agent.open_detector.detect = AsyncMock(return_value=())
        await prepare(agent)
        agent.open_detector.detect.assert_awaited_once()
        self.assertEqual([step.skill for step in agent.steps], ['map_area', 'find', 'find'])
        self.assertFalse(agent.skills.motion_attempted)

    async def test_web_no_overview_and_legacy_modes(self):
        agent = self.make_agent(
            self.profile(cloud_vision={'base_url': 'http://localhost', 'overview': False})
        )
        self.assertIsNone(agent.overview)
        self.assertEqual([step.skill for step in await agent.compile()], ['find', 'find'])
        self.assertIsNone(self.make_agent(self.profile()).open_detector)
        local = self.make_agent(self.profile(open_vocabulary={'model_path': 'unused'}))
        self.assertIsInstance(local.open_detector, OpenVocabularyDetector)
        self.assertIsNone(local.overview)

    def test_bad_config_is_rejected_before_any_requests(self):
        raw = {'base_url': 'http://localhost'}
        with self.assertRaisesRegex(ValueError, 'either'):
            self.profile(cloud_vision=raw, open_vocabulary={})
        for extra in (
            {'overview': {'share': 0.9}},
            {'overview': []},
            {'compact': 'false'},
            {'base_url': 'file:///tmp'},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                _visual_skills({'cloud_vision': {**raw, **extra}})
        with patch.dict(os.environ, clear=True), self.assertRaisesRegex(ValueError, 'missing environment'):
            self.make_agent(self.profile(cloud_vision={**raw, 'token_env': 'WRP_MISSING'}))
