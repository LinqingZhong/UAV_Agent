"""WRP search regression tests, with no network, weights or hardware."""

import asyncio
import json
import os
import tempfile
import time
import unittest
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from uav_agent.cli import _search, _visual_skills
from uav_agent.cloud_vision import CloudVisionDetector, TargetSpec
from uav_agent.exploration import CandidateView
from uav_agent.instruction_agent import InstructionAgent
from uav_agent.instructions import Step
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, InstructionMission, PlanInbox, Waypoint
from uav_agent.models import Detection
from uav_agent.open_vocabulary import ObjectCandidate, OpenVocabularyDetector, visual_queries
from uav_agent.qwen import QwenAgentModel, ReviewedOwlDetector
from uav_agent.robot import Observation, SkillError
from uav_agent.simulation import SCENES, RoomRobot, simulation_skills
from uav_agent.visibility import CameraCoverage
from uav_agent.vision_preview import VisionPreview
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
                    'open_vocabulary': {'model_path': 'unused'},
                    'cloud_vision': {'base_url': 'http://localhost:8133/v1'},
                    'robots': [{'id': 'SIM', 'capabilities': ['flight', 'camera', 'waypoint', 'map3d']}],
                    **config,
                }
            ),
            encoding='utf-8',
        )
        return WebProfile(path, {})

    def make_agent(self, profile):
        return profile.agent(('127.0.0.1', 1, 'dummy'), 'run', 'Find a blue toolbox', self.memory)

    async def test_web_shares_one_endpoint_and_weights_but_not_run_caches(self):
        raw = dict(base_url='http://localhost:8133/v1', token_env='WRP_TEST_TOKEN', overview={'share': 0.3})
        profile = self.profile(cloud_vision=raw)
        with patch.dict(os.environ, WRP_TEST_TOKEN='fixture'):
            agent = self.make_agent(profile)
            other = self.make_agent(profile)
        self.assertIsInstance(agent.model, QwenAgentModel)
        self.assertIsInstance(agent.open_detector, ReviewedOwlDetector)
        self.assertIsInstance(agent.open_detector.local, OpenVocabularyDetector)
        self.assertIs(agent.model.cloud, agent.open_detector.cloud)
        self.assertEqual(agent.model.cloud.token, 'fixture')
        self.assertEqual(agent.model.cloud.model, 'qwen3.8-27b')
        self.assertEqual(agent.overview, {'share': 0.3})
        self.assertIsNot(agent.open_detector, other.open_detector)
        self.assertIsNot(agent.open_detector.local, other.open_detector.local)
        self.assertIs(agent.open_detector.local.backend, other.open_detector.local.backend)
        self.assertEqual([s.skill for s in await agent.compile()], ['map_area', 'find'])

    async def test_preflight_prepares_english_queries_and_checks_local_inference(self):
        agent = self.make_agent(self.profile())
        agent.skills = self.agent.skills
        agent.model.compile_instruction = AsyncMock(
            return_value={'steps': [{'skill': 'find', 'object': '蓝色工具箱'}]}
        )
        agent.model.cloud.complete = AsyncMock(
            side_effect=[{'ready': True}, {'category': 'toolbox', 'attributes': {'body': 'blue'}}]
        )
        agent.open_detector.local._detect = Mock(return_value=())
        await prepare(agent)
        queries = agent.open_detector.local._detect.call_args.args[1]
        self.assertEqual(queries[0], 'toolbox')
        self.assertIn('a toolbox with a blue body', queries)
        self.assertIn('a partially occluded toolbox', queries)
        self.assertEqual(agent._mission_started()['visual_queries']['蓝色工具箱'], queries)
        self.assertEqual(agent.model.cloud.complete.await_count, 2)
        self.assertFalse(agent.skills.motion_attempted)
        agent.model.cloud.complete = AsyncMock(side_effect=ConnectionRefusedError())
        with self.assertRaisesRegex(SkillError, 'Qwen 预检失败'):
            await prepare(agent)
        self.assertFalse(agent.skills.motion_attempted)

    async def test_cli_checks_both_models_without_motion(self):
        path = self.profile().path
        cfg = json.loads(path.read_text(encoding='utf-8'))
        cfg['robots'][0].update(host='unused', allowed_backends=['room_sim'])
        path.write_text(json.dumps(cfg), encoding='utf-8')
        args = Namespace(
            config=path, instruction='Find a blue toolbox', target=None, execute=False, coordinated=False
        )
        with (
            patch('uav_agent.cli._sdk_endpoint', return_value=()),
            patch('uav_agent.cli.SdkRobot', return_value=self.robot),
            patch('uav_agent.cloud_vision.CloudVision.complete', new_callable=AsyncMock) as cloud,
            patch.object(OpenVocabularyDetector, '_detect', return_value=()) as detect,
        ):
            cloud.side_effect = [{'ready': True}, {'category': 'toolbox', 'attributes': {'body': 'blue'}}] * 2
            self.assertEqual((await _search(args, self.memory))[0]['status'], 'ready')
            self.assertEqual(detect.call_args.args[1], visual_queries('toolbox', (('body', 'blue'),)))
            detect.side_effect = RuntimeError('weights unavailable')
            with self.assertRaisesRegex(SkillError, 'OWLv2 检测预检失败'):
                await _search(args, self.memory)
        self.assertFalse(self.robot.airborne)
        self.assertFalse(self.robot.routes)

    async def test_qwen_select_and_compile_only_accept_allowed_choices(self):
        model = self.make_agent(self.profile()).model
        model.cloud.complete_sync = Mock(side_effect=[{'answer': 2}, {'answer': '3'}, {'answer': '99'}])
        options = [{'id': 'a'}, {'id': 'b'}]
        self.assertEqual(await model.select('target', options, {}), 'b')
        with self.assertRaises(ValueError):
            await model.select('target', options, {})
        with self.assertRaisesRegex(ValueError, 'unsupported action'):
            await model.compile_instruction('mysterious request')

    def configure_owl(self):
        local = OpenVocabularyDetector(
            {'model_path': 'unused', 'queries': {RED: ['toolbox'], BLUE: ['toolbox']}}
        )
        local._detect = Mock(return_value=(ObjectCandidate('toolbox', 0.24, BOX),))
        detector = ReviewedOwlDetector(self.cloud, local)
        detector.specs = self.detector.specs
        self.agent.open_detector = detector
        self.agent.model = QwenAgentModel(detector)
        return detector

    async def test_compound_queries_are_general_and_preserve_manual_overrides(self):
        detector = self.configure_owl()
        detector.specs['消防水带'] = TargetSpec('fire hose', ())
        detector.specs['货运包裹'] = TargetSpec('shipping parcel', ())
        await detector.prepare_queries([BLUE, '消防水带', '货运包裹', '消防水带'])
        queries = detector.local.queries
        self.assertEqual(queries[BLUE], ('toolbox',))
        self.assertIn('a hose at the edge of the image', queries['消防水带'])
        self.assertIn('a partially occluded shipping parcel', queries['货运包裹'])
        self.assertNotIn('water', visual_queries('bottle of water'))
        detector.local._detect.return_value = (
            ObjectCandidate('hose', 0.7, BOX),
            ObjectCandidate('fire hose', 0.4, BOX),
            ObjectCandidate('parcel', 0.5, (0, 0, 300, 300)),
        )
        matches = await detector.detect('消防水带', self.obs)
        self.assertEqual([c.label for c in matches], ['hose'])
        self.cloud.complete.assert_not_awaited()

    async def test_clipped_stationary_view_requests_checked_turn_and_fresh_reinspection(self):
        detector = self.configure_owl()
        step = Step('photograph_object', BLUE)
        self.agent.steps = (step,)
        self.agent.mission = self.agent.exploration.mission = replace(
            self.agent.mission, initial_search_scan=False, exploration_strategy='frontier'
        )
        self.robot.step_s = 0.001
        right = ObjectCandidate('toolbox', 0.21, (890, 350, 1000, 550))
        centre = ObjectCandidate('toolbox', 0.78, BOX)
        detector.local._detect.side_effect = [(right,), (centre,)]
        self.cloud.complete.return_value['whole'] = True
        result = await self.agent._execute_step(self.plan, 0, step)
        self.assertEqual(result['status'], 'completed', result)
        events = self.memory.context('SIM', 200)['recent']
        turns = [e['data'] for e in events if e['event'] == 'edge_recheck_requested']
        self.assertEqual(len(turns), 1)
        self.assertLess(turns[0]['yaw_delta_deg'], 0)
        commands = [e['data'] for e in events if e['event'] == 'waypoint_submitted']
        self.assertEqual(len(commands), 1)
        self.assertTrue(commands[0]['turn_only'])
        frames = [e['data'] for e in events if e['event'] == 'observation']
        self.assertFalse(frames[0]['confirmed'])
        self.assertTrue(frames[-1]['confirmed'])
        self.assertGreater(frames[-1]['camera_stamp_s'], frames[0]['camera_stamp_s'])

    async def test_survey_edge_is_only_a_bounded_turn_hint_not_a_verified_location(self):
        detector = self.configure_owl()
        step = Step('photograph_object', BLUE, required_text='C12')
        mapping = Step('map_area')
        self.agent.steps = (mapping, step)
        detector.local._detect.return_value = (ObjectCandidate('toolbox', 0.2, (0, 300, 140, 640)),)
        self.agent.skills.observe = AsyncMock(return_value=self.obs)
        await asyncio.gather(*await self.agent._keyframe(self.plan, 'first', 0))
        self.assertFalse(self.agent._overview_settled(0))
        self.assertFalse(self.memory.semantic_sightings('SIM', self.obs.epoch, confirmed_only=False))
        pose = self.agent.skills.frame.to_local(self.obs.pose)
        yaw = self.agent.skills.frame.local_yaw_deg(self.obs.heading)
        view = self.agent._edge_view(self.plan, mapping, 0, pose, yaw)
        self.assertEqual(view.waypoint.offset, pose)
        self.assertGreater(view.waypoint.yaw_deg, yaw)
        self.assertIsNotNone(view.orientation)
        with self.assertRaisesRegex(SkillError, 'fresh camera frame'):
            await self.agent._observe_view(self.plan, view.waypoint.id)
        await asyncio.gather(*await self.agent._keyframe(self.plan, 'repeat', 0))
        self.assertIsNone(self.agent._edge_view(self.plan, mapping, 0, pose, yaw))

    async def test_preview_updates_each_box_on_review_without_extra_cloud_calls(self):
        local = self.configure_owl().local
        extra = (10, 20, 160, 150)
        local._detect.return_value = (
            ObjectCandidate('toolbox', 0.24, BOX),
            ObjectCandidate('toolbox', 0.19, extra),
        )
        self.agent.steps = (Step('find', BLUE), Step('return_home'))
        preview = self.agent.preview = VisionPreview(self.agent)
        jpeg = self.obs.jpeg
        expected = [
            dict(target=BLUE, box=BOX, score=0.24, verified=False),
            dict(target=BLUE, box=extra, score=0.19, verified=False),
        ]
        self.assertEqual(preview.detections(jpeg), expected)
        self.cloud.complete.assert_not_awaited()

        async def respond(*args, **kwargs):
            if self.cloud.complete.await_count == 1:
                return {'is_item': True, 'parts': self.parts}
            expected[0]['verified'] = True
            self.assertEqual(preview.detections(jpeg), expected)
            return {'is_item': False}

        self.cloud.complete.side_effect = respond
        await self.agent._survey_objects(BLUE, '', jpeg)
        self.assertEqual(preview.detections(jpeg), expected)
        self.agent.results.append({'skill': 'find', 'status': 'found'})
        self.assertEqual(preview.detections(jpeg), expected[:1])
        self.assertEqual(self.cloud.complete.await_count, 2)

    async def test_preview_only_confirms_the_current_inscription_and_target(self):
        self.configure_owl()
        self.agent.steps = (
            Step('takeoff'),
            Step('map_area'),
            Step('find', BLUE, required_text='A101'),
            Step('photograph_object', BLUE, required_text='B204'),
            Step('find', RED),
        )
        preview = self.agent.preview = VisionPreview(self.agent)
        jpeg = self.obs.jpeg
        self.assertEqual(preview.detections(jpeg), [])
        self.agent.results.append({})
        self.cloud.complete.return_value['parts']['text'] = {'visible': True, 'value': 'B204'}
        await self.agent._survey_objects(BLUE, 'A101', jpeg)
        self.assertFalse(preview.detections(jpeg)[0]['verified'])
        await self.agent._survey_objects(BLUE, 'B204', jpeg)
        self.assertEqual(len(preview.detections(jpeg)), 1)
        self.assertTrue(preview.detections(jpeg)[0]['verified'])
        self.agent.results.append({})
        self.assertFalse(preview.detections(jpeg)[0]['verified'])
        self.agent.results.append({})
        self.assertTrue(preview.detections(jpeg)[0]['verified'])
        self.agent.results.append({})
        self.assertEqual(preview.detections(jpeg)[0]['target'], RED)
        self.assertFalse(preview.detections(jpeg)[0]['verified'])

    async def test_preview_expires_and_rejects_stale_reviews_and_unrelated_frames(self):
        local = self.configure_owl().local
        self.agent.steps = (Step('find', BLUE),)
        preview = self.agent.preview = VisionPreview(self.agent)
        jpeg = self.obs.jpeg
        key = (BLUE, '')
        match = [{'match': True, 'box_1000': BOX}]
        now = time.monotonic()
        preview.reviewed(key, now - 1, jpeg, match)
        similar, _ = await self.robot.camera()
        self.assertNotEqual(jpeg, similar)
        self.assertTrue(preview.detections(similar)[0]['verified'])
        local._detect.return_value = (
            ObjectCandidate('toolbox', 0.65, (280, 300, 580, 600)),
            ObjectCandidate('toolbox', 0.64, (420, 300, 720, 600)),
        )
        pair = preview.detections(similar)
        self.assertEqual(len(pair), 2)
        self.assertLessEqual(sum(item['verified'] for item in pair), 1)
        local._detect.return_value = (ObjectCandidate('toolbox', 0.65, (50, 20, 240, 200)),)
        self.assertFalse(preview.detections(similar)[0]['verified'])
        local._detect.return_value = (ObjectCandidate('toolbox', 0.65, BOX),)
        self.robot.position = (1.9, 0.2, 0.95)
        changed, _ = await self.robot.camera()
        self.assertFalse(preview.detections(changed)[0]['verified'])
        with patch('uav_agent.vision_preview.time.monotonic', return_value=now + 5):
            self.assertFalse(preview.detections(jpeg)[0]['verified'])
        preview.reviewed(key, now, jpeg, [{'match': None, 'box_1000': BOX}])
        preview.reviewed(key, now - 0.5, jpeg, match)
        self.assertFalse(preview.detections(jpeg)[0]['verified'])
        local._detect.return_value = ()
        self.assertEqual(preview.detections(jpeg), [])

    async def test_owl_boxes_only_then_cached_qwen_review_for_survey_and_confirmation(self):
        detector = self.configure_owl()
        self.cloud.complete.return_value['whole'] = True
        self.assertEqual((await detector.detect(BLUE, self.obs))[0].score, 0.24)
        self.cloud.complete.assert_not_awaited()
        self.assertTrue((await self.agent._survey_objects(BLUE, '', self.obs.jpeg))[0]['match'])
        result = await self.agent._detect_target(BLUE, self.obs)
        self.assertTrue(result.confirmed)
        self.assertEqual(result.box, BOX)
        self.assertTrue(
            (await self.agent._frame_photo(BLUE, self.obs, required_text='', approach=False)).confirmed
        )
        self.cloud.complete.assert_awaited_once()
        prompt, crop = self.cloud.complete.await_args.args
        self.assertIn('close-up', prompt)
        self.assertNotIn('blue', prompt)
        self.assertNotEqual(crop, self.obs.jpeg)
        self.assertFalse((await self.agent._detect_target(RED, self.obs)).confirmed)

    async def test_no_cloud_detection_fallback_on_empty_or_failed_local_inference(self):
        detector = self.configure_owl()
        detector.local._detect.side_effect = [(), RuntimeError('unavailable')]
        self.agent.model.detect = AsyncMock()
        for target in (BLUE, RED):
            self.assertFalse((await self.agent._detect_target(target, self.obs)).confirmed)
        self.cloud.complete.assert_not_awaited()
        self.agent.model.detect.assert_not_awaited()

    async def test_owl_ocr_and_full_outline_are_required_on_the_same_crop(self):
        self.configure_owl()
        self.cloud.complete.return_value['parts']['text'] = {'visible': True, 'value': 'B204'}
        result = await self.agent._frame_photo(
            BLUE, self.obs, approach=False, required_text='B204', require_full_outline=True
        )
        self.assertFalse(result.confirmed)
        self.assertTrue(result.reframe)
        result = await self.agent._frame_photo(
            BLUE, self.obs, approach=False, required_text='B204', require_full_outline=False
        )
        self.assertTrue(result.confirmed)
        self.assertFalse(
            (await self.agent._frame_photo(BLUE, self.obs, approach=False, required_text='A101')).confirmed
        )
        self.cloud.complete.assert_awaited_once()
        self.assertNotIn('B204', self.cloud.complete.await_args.args[0])

    async def test_nested_proposals_review_one_real_outer_box_and_keep_the_neighbour(self):
        detector = self.configure_owl()
        boxes = [
            (313, 573, 353, 685),
            (286, 559, 310, 652),
            (286, 557, 357, 713),
            (296, 637, 357, 721),
            (490, 525, 635, 710),
        ]
        # Two fragments, their enclosing proposal, a lower fragment, and another object.
        detector.local._detect.return_value = tuple(
            ObjectCandidate('toolbox', score, box)
            for score, box in zip((0.47, 0.44, 0.42, 0.27, 0.24), boxes)
        )
        objects = await detector.survey(BLUE, self.obs.jpeg)
        self.assertEqual([item['box_1000'] for item in objects], [boxes[2], boxes[-1]])
        self.assertEqual(self.cloud.complete.await_count, 2)

    async def test_moving_hint_must_be_fresh_on_arrival_and_still_at_the_hold_pose(self):
        self.configure_owl()
        step = Step('photograph_object', BLUE)
        obs = replace(self.obs, time_s=time.time() - 5)
        self.agent.last_state = {'position': obs.pose}
        pose = self.agent.skills.frame.to_local(obs.pose)
        box = (0, 200, 140, 570)
        self.agent._offer_edge(self.plan, BLUE, box, obs, 'moving')
        self.assertIsNone(self.agent._edge_hint)
        with patch('uav_agent.instruction_agent.time.time', return_value=obs.time_s + 0.5):
            self.agent._offer_edge(self.plan, BLUE, box, obs, 'moving')
        held = self.agent._edge_hint
        drifted = (pose[0] + 0.25, *pose[1:])
        self.assertIsNone(self.agent._edge_view(self.plan, step, 0, drifted, 0))
        self.agent._edge_hint = held
        self.assertIsNotNone(self.agent._edge_view(self.plan, step, 0, pose, 0))

    async def test_survey_and_stationary_unknowns_share_a_hint_but_never_photo_evidence(self):
        self.configure_owl()
        self.agent.exploration.camera = CameraCoverage()
        step = Step('photograph_object', BLUE, required_text='B204')
        self.agent.steps = (Step('map_area'), step)
        self.agent.skills.observe = AsyncMock(return_value=self.obs)
        await asyncio.gather(*await self.agent._keyframe(self.plan, 'one', 0))
        track = self.agent._hints(self.plan, step)
        self.assertIsNone(track.focus)
        self.agent.skills.observe.return_value = replace(
            self.obs, metadata={'stamp_s': self.obs.camera_stamp + 1}, time_s=time.time()
        )
        ready = await self.agent._inspect_visual_target(
            self.plan, 'second', step, self.agent._visual_detector(step)
        )
        self.assertFalse(ready)
        self.assertFalse(self.agent.evidence)
        self.assertIsNotNone(track.focus)
        self.assertIsNone(self.agent._hints(self.plan, replace(step, required_text='D301')).focus)
        self.assertIsNone(self.agent._hints(replace(self.plan, revision=2), step).focus)
        self.assertFalse(self.agent._overview_settled(0))
        self.agent._reject_contradictions(
            (BLUE, 'B204'),
            self.plan,
            replace(self.obs, time_s=time.time()),
            [{'match': False, 'box_1000': BOX}],
        )
        self.assertIsNone(track.focus)
        self.assertFalse(self.agent._candidates[BLUE, 'B204'].rejected)

    async def test_interior_outline_missing_changes_view_instead_of_locking_or_approaching(self):
        detector = self.configure_owl()
        step = Step('photograph_object', BLUE)
        self.agent.steps = (step,)
        self.agent.mission = self.robot.mission = self.agent.skills.mission = replace(
            self.agent.mission,
            initial_search_scan=False,
            exploration_strategy='frontier',
            occlusion_aware=True,
            require_observed_free=True,
            max_actions=8,
        )
        self.robot.step_s = 0.001
        self.agent._recall_attempted.add(0)
        self.agent.exploration.camera = CameraCoverage()
        self.agent._note_occlusion(self.plan, step, BOX, self.obs)

        async def review(*args, **kwargs):
            # The first close-up confirms the colour but the outline is hidden.
            return {'is_item': True, 'parts': self.parts, 'whole': self.cloud.complete.await_count > 1}

        self.cloud.complete.side_effect = review
        with patch.object(detector, 'detect', new=AsyncMock(return_value=())):
            result = await self.agent._execute_step(self.plan, 0, step)
        self.assertEqual(result['status'], 'completed', result)
        events = self.memory.context('SIM', 100)['recent']
        self.assertNotIn('approach_target_locked', [e['event'] for e in events])
        checks = [e['data'] for e in events if e['event'] == 'side_review_requested']
        self.assertEqual([c['reason'] for c in checks], ['repeated_uncertain'])
        frames = [e['data'] for e in events if e['event'] == 'observation']
        self.assertFalse(frames[0]['confirmed'])
        self.assertFalse(frames[0]['reframe'])
        self.assertTrue(frames[-1]['confirmed'])
        self.assertNotEqual(frames[0]['observer_pose_m'], frames[-1]['observer_pose_m'])
        self.assertEqual(self.robot.metrics()['clearance_violations'], 0)

    async def test_blocked_edge_turn_replans_a_side_view_and_requires_another_picture(self):
        detector = self.configure_owl()
        step = Step('photograph_object', BLUE)
        self.agent.steps = (step,)
        self.agent.mission = self.robot.mission = self.agent.skills.mission = replace(
            self.agent.mission,
            initial_search_scan=False,
            exploration_strategy='frontier',
            occlusion_aware=True,
            require_observed_free=True,
            max_actions=8,
        )
        self.robot.step_s = 0.001
        edge = ObjectCandidate('toolbox', 0.42, (890, 350, 1000, 550))
        center = ObjectCandidate('toolbox', 0.75, BOX)
        detector.local._detect.side_effect = lambda *_: (
            (edge,) if detector.local._detect.call_count == 1 else (center,)
        )
        self.cloud.complete.return_value['whole'] = True
        navigate = self.agent._navigate_waypoint

        async def refuse_turn(plan, waypoint, **options):
            if options.get('turn_only'):
                raise SkillError('in-place turn clearance blocked by occupancy at (0.1, 0.2, 1)')
            return await navigate(plan, waypoint, **options)

        with (
            patch.object(self.agent, '_navigate_waypoint', side_effect=refuse_turn),
            patch.object(detector, 'detect', new=AsyncMock(return_value=())),
        ):
            result = await self.agent._execute_step(self.plan, 0, step)
        events = self.memory.context('SIM', 100)['recent']
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(sum(e['event'] == 'turn_position_blocked' for e in events), 1)
        checks = [e['data'] for e in events if e['event'] == 'side_review_requested']
        self.assertEqual([c['reason'] for c in checks], ['turn_blocked'])
        self.assertEqual(sum(self.agent._edge_attempts.values()), 1)
        self.assertFalse(any(self.agent._edge_checks.values()))
        frames = [e['data'] for e in events if e['event'] == 'observation']
        self.assertFalse(frames[0]['confirmed'])
        self.assertTrue(frames[-1]['confirmed'])
        self.assertGreater(frames[-1]['camera_stamp_s'], frames[0]['camera_stamp_s'])
        self.assertEqual(self.robot.metrics()['clearance_violations'], 0)

    async def test_moving_edge_needs_two_fresh_consistent_frames_and_cannot_redirect(self):
        detector = self.configure_owl()
        step = Step('find', BLUE, approach=True)
        edge = ObjectCandidate('toolbox', 0.22, (0, 330, 100, 640))
        detector.local._detect.return_value = (edge,)
        arrived = asyncio.Event()
        observations = iter([None, 10.0, 10.0, 9.9, 10.3])

        async def observe(*, in_flight):
            self.assertTrue(in_flight)
            stamp = next(observations, 'done')
            if stamp == 'done':
                arrived.set()
                await asyncio.Future()
            if stamp is None:
                raise SkillError('missing capture-time height')
            return replace(self.obs, metadata={'stamp_s': stamp}, time_s=time.time())

        async def navigate(*args, **options):
            self.assertIsNone(options['redirect'])
            await asyncio.wait_for(arrived.wait(), 3)

        self.agent.skills.observe = observe
        self.agent._navigate_waypoint = AsyncMock(side_effect=navigate)
        leg = CandidateView(Waypoint('leg', (0, 1, 1)), 1, None, (0, 1))
        await self.agent._navigate_view(self.plan, leg, step, self.agent._detect_target)
        self.agent._navigate_waypoint.assert_awaited_once()
        self.assertEqual(detector.local._detect.call_count, 2)
        self.cloud.complete.assert_not_awaited()
        events = self.memory.context('SIM', 10)['recent']
        summary = next(e['data'] for e in events if e['event'] == 'in_flight_vision_summary')
        self.assertEqual(summary['rejection_reasons'], {'missing capture-time height': 1})
        self.assertEqual(summary['distinct_frames'], 2)
        pose = self.agent.skills.frame.to_local(self.obs.pose)
        hint = self.agent._edge_hint
        self.assertEqual(hint.source, 'moving')
        for bad in (
            replace(hint, epoch=77),
            replace(hint, revision=9),
            replace(hint, observed_at=0),
            replace(hint, pose=(17, 5, 0)),
        ):
            self.agent._edge_hint = bad
            self.assertIsNone(self.agent._edge_view(self.plan, step, 0, pose, 0))
        self.agent._edge_hint = hint
        view = self.agent._edge_view(self.plan, step, 0, pose, 0)
        self.assertEqual(view.waypoint.offset, pose)
        self.assertIsNotNone(view.orientation)
        self.assertFalse(self.agent.evidence)

    async def test_visible_contradiction_at_edge_cannot_trigger_recheck(self):
        detector = self.configure_owl()
        step = Step('find', RED)
        self.agent.steps = (Step('map_area'), step)
        detector.local._detect.return_value = (ObjectCandidate('toolbox', 0.9, (0, 200, 130, 670)),)
        self.agent._offer_edge(self.plan, RED, (0, 210, 140, 670), self.obs, 'moving')
        self.assertIsNotNone(self.agent._edge_hint)
        self.agent.skills.observe = AsyncMock(return_value=self.obs)
        await asyncio.gather(*await self.agent._keyframe(self.plan, 'wrong-colour', 0))
        self.assertIsNone(self.agent._edge_hint)
        self.assertFalse((await self.agent._detect_target(RED, self.obs)).reframe)

    async def test_edge_turn_never_spends_the_return_battery(self):
        detector = self.configure_owl()
        step = Step('photograph_object', BLUE)
        self.agent.steps = (step, Step('return_home'), Step('land'))
        self.agent.mission = replace(self.agent.mission, initial_search_scan=False)
        self.robot.step_s = 0.001
        self.agent._recall_attempted.add(0)
        detector.local._detect.return_value = (ObjectCandidate('toolbox', 0.8, (0, 200, 130, 670)),)
        state = self.robot.state

        async def read_state():
            data = await state()
            if self.cloud.complete.await_count:
                data['battery_fraction'] = self.agent.skills.profile.return_battery_threshold
            return data

        self.robot.state = read_state
        self.agent._navigate_waypoint = AsyncMock()
        result = await self.agent._execute_step(self.plan, 0, step)
        self.assertEqual(result['reason'], 'return_battery_reserve_reached')
        self.agent._navigate_waypoint.assert_not_awaited()
        self.assertFalse(self.agent.captures)

    async def test_flight_samples_distinct_frames_without_cloud_or_steering(self):
        detector = self.configure_owl()
        self.agent.skills.observe = AsyncMock(return_value=self.obs)
        view = CandidateView(Waypoint('leg', (0, 0.95, 0.95)), 0.95, None, (0, 1))

        async def navigate(*args, **options):
            self.assertIsNone(options['redirect'])
            await asyncio.sleep(0.41)

        self.agent._navigate_waypoint = navigate
        await self.agent._navigate_view(self.plan, view, Step('find', BLUE), self.agent._detect_target)
        self.assertGreaterEqual(self.agent.skills.observe.await_count, 2)
        detector.local._detect.assert_called_once()
        self.cloud.complete.assert_not_awaited()
        events = [e['event'] for e in self.memory.context('SIM', 10)['recent']]
        self.assertIn('in_flight_candidates', events)
        self.assertIn('in_flight_vision_summary', events)

    async def test_no_overview_keeps_owl_and_qwen(self):
        agent = self.make_agent(
            self.profile(cloud_vision={'base_url': 'http://localhost', 'overview': False})
        )
        self.assertIsNone(agent.overview)
        self.assertEqual([step.skill for step in await agent.compile()], ['find'])
        self.assertIsInstance(agent.open_detector, ReviewedOwlDetector)

    def test_bad_config_is_rejected_before_any_requests(self):
        raw = {'base_url': 'http://localhost'}
        with self.assertRaisesRegex(ValueError, 'open_vocabulary'):
            self.profile(cloud_vision=raw, open_vocabulary=None)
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
