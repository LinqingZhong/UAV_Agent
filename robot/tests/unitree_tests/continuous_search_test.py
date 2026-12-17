"""Go2 search pipeline tests with synthetic frames, map and waypoint receipts."""

import asyncio
import base64
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image
from robot_sdk.unitree.gateway import serve
from robot_sdk.unitree.waypoints import Routes

from uav_agent.exploration import CandidateView
from uav_agent.instructions import Step
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, MissionFrame, PlanInbox, Waypoint
from uav_agent.models import Detection
from uav_agent.robot import Observation, RobotProfile, SkillError
from uav_agent.unitree.live_worker import Search, SearchDisplay
from uav_agent.unitree.open_search import OpenSearchMap, search_mission
from uav_agent.unitree.return_route import TransitChanged, transit_pair
from uav_agent.unitree.robot import Go2Skills, UnitreeRobot
from uav_agent.unitree.search_pipeline import ArrivalScan, preplan
from uav_agent.unitree.turn_scan import TurnScan

if __package__:
    from .fleet_sim import GroundRoom
else:
    from fleet_sim import GroundRoom


class LoopbackTests(unittest.TestCase):
    def test_search_dwell_two_distinct_votes_and_return(self):
        class Room(GroundRoom):
            def state(self):
                return dict(super().state(), forwarding=False, motion=dict(velocity_mps=[0, 0, 0]))

            def follow(self, params, cancel, update):
                result = super().follow(params, cancel, update)
                cancel.wait(0.85)  # Emulate the executor's terminal hold.
                return result

            def capture(self):
                stamp, jpeg = super().capture()
                return time.time(), jpeg + str(stamp).encode()

        class Agent(Search):
            def _candidate_views(self, *args):
                return [CandidateView(Waypoint('view', (-0.6, 0, 0), 0), 0.6, None, (-1, 0))]

            async def _ground_conflict(self, *args):
                return False

        class Model:
            async def detect(self, target, obs):
                await asyncio.sleep(0.08)
                visible = obs.pose[0] < -0.45
                return Detection(visible, (150, 200, 450, 700) if visible else None)

        sim = Room()
        sim.room.step_s = 0.01
        routes = Routes(sim)
        routes.drive = routes.lidar = sim
        with (
            serve(routes, 'go2_sim', '127.0.0.1', 0, 'local', sim, sim) as sdk,
            tempfile.TemporaryDirectory() as tmp,
        ):
            threading.Thread(target=sdk.serve_forever, daemon=True).start()
            memory = MissionMemory(Path(tmp))
            try:
                robot = UnitreeRobot(
                    '127.0.0.1', sdk.server_port, 'local', robot_id='go2_sim', execution='live'
                )
                profile = RobotProfile(
                    'go2_sim', frozenset({'waypoint', 'camera', 'map3d'}), frozenset({'unitree'})
                )
                agent = Agent(
                    Go2Skills(robot, profile, sim.room.mission),
                    Model(),
                    PlanInbox(Assignment(1, 'execute')),
                    memory,
                )
                agent.steps = (Step('find', 'box'), Step('return_home'))
                report = asyncio.run(agent.run())
                events = memory.context(profile.id, 100)['recent']
                self.assertEqual(report['status'], 'found', report)
                self.assertEqual(len({e['image'] for e in report['evidence']}), 2)
                names = [e['event'] for e in events]
                self.assertIn('settling_reused', names)
                self.assertLess(names.index('settling_observation'), names.index('waypoint_arrived'))
                self.assertIn('view_preplanned', names)
                self.assertEqual(sim.room.position, sim.room.home)
            finally:
                sdk.shutdown()
                memory.close()


async def current(task, plan):
    return await task


class ContinuousSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.plan = Assignment(1, 'execute')
        self.frame = MissionFrame((0, 0, 0.3), 0, 0)
        self.wp = Waypoint('view_2_0', (1, 0, 0), 0)
        self.state = dict(
            position=(0.94, 0, 0.3),
            heading=0,
            odom_epoch=0,
            odom_stamp_s=10,
            forwarding=False,
            linear_velocity=[0, 0, 0],
            backend='unitree',
            observation_turn=True,
        )
        self.map = dict(
            status='ready',
            frame_id='odom',
            stamp_s=10,
            epoch='map',
            voxel_m=0.15,
            position=self.state['position'],
            occupied=[],
            ground=[(x / 10, 0, 0.075) for x in range(50)],
        )
        self.skills = NS(
            frame=self.frame,
            observe=AsyncMock(side_effect=self.photo),
            read_map=AsyncMock(return_value=self.map),
            robot=NS(transit_pair=None),
            turn_scan=None,
            arrival_scan=None,
        )
        self.mission = search_mission('寻找绿色假树')
        self.agent = NS(
            skills=self.skills,
            last_state=self.state,
            _current=current,
            record=Mock(),
            show_candidate=Mock(),
            exploration=OpenSearchMap(self.mission),
            _search_height=0,
        )
        self.detect = AsyncMock(return_value=Detection(True, (20, 40, 210, 300)))
        self.scan = ArrivalScan(self.agent, self.plan, self.wp, 'tree', self.detect)

    def photo(self, age=0, jpeg=b'jpg'):
        now = time.time()
        return Observation(jpeg, dict(received_unix_s=now - age), self.state['position'], 0, 0, now)

    async def progress(self, stamp, **kwargs):
        state = {**self.state, 'odom_stamp_s': stamp, **kwargs}
        self.agent.last_state = state
        await self.scan.progress({}, state)
        await asyncio.sleep(0)

    async def held(self):
        await self.progress(10)
        await self.progress(10.2)

    async def test_moving_positive_never_counts_as_a_vote(self):
        await self.progress(9.8, position=(0, 0, 0.3), forwarding=True, linear_velocity=[0.2, 0, 0])
        self.assertIsNone(await self.scan.finish())
        self.agent.show_candidate.assert_called_once()
        await self.held()
        vote = await self.scan.finish()
        self.assertTrue(vote[1].confirmed)
        self.assertEqual(self.detect.await_count, 2)
        self.assertIsNot(vote[0], self.detect.await_args_list[0].args[1])

    async def test_cache_before_hold_cannot_supply_a_vote(self):
        self.skills.observe.side_effect = lambda: self.photo(0.23)
        await self.held()
        self.assertIsNone(await self.scan.finish())
        self.detect.assert_not_awaited()
        self.skills.observe.side_effect = self.photo
        await self.progress(10.4)
        self.assertTrue((await self.scan.finish())[1].confirmed)

    async def test_motion_hint_guides_only_new_stationary_inference(self):
        self.agent.track_motion = AsyncMock(return_value=Detection(True, (120, 90, 220, 360)))
        await self.progress(9.8, position=(0, 0, 0.3), forwarding=True, linear_velocity=[0.2, 0, 0])
        self.assertIsNone(await self.scan.finish())
        self.skills.observe.side_effect = lambda: self.photo(jpeg=b'new')
        await self.held()
        obs, result, _ = await self.scan.finish()
        self.assertEqual(result.box, (120, 90, 220, 360))
        self.assertEqual(obs.jpeg, b'new')
        self.agent.track_motion.assert_awaited_once_with(
            'tree', self.scan.hint, self.detect.return_value.box, obs
        )
        self.detect.assert_awaited_once()

    async def test_approach_preview_only_runs_during_stationary_dwell(self):
        self.scan = ArrivalScan(self.agent, self.plan, self.wp, 'tree', self.detect, stationary_only=True)
        await self.progress(9.8, position=(0, 0, 0.3), forwarding=True, linear_velocity=[0.2, 0, 0])
        self.detect.assert_not_awaited()
        await self.held()
        self.assertTrue((await self.scan.finish())[1].confirmed)
        await self.progress(10.3, forwarding=True)
        self.assertIsNone(await self.scan.finish())

    async def test_drift_then_recovery_cannot_reuse_old_vote(self):
        await self.held()
        await self.progress(10.35, heading=0.06)
        await self.progress(10.45)
        self.assertIsNone(await self.scan.finish())

    async def test_no_prefetch_while_forwarding_or_with_stale_odometry(self):
        await self.progress(10)
        await self.progress(10)
        await self.progress(10.3, forwarding=True)
        await self.progress(11)
        self.detect.assert_not_awaited()

    async def test_epoch_changed_at_receipt(self):
        await self.held()
        self.agent.last_state['odom_epoch'] += 1
        self.assertIsNone(await self.scan.finish())

    async def test_inference_does_not_block_poll_or_outlive_cancel(self):
        pending = asyncio.Event()

        async def wait(*args):
            await pending.wait()

        self.detect.side_effect = wait
        await asyncio.wait_for(self.held(), 1)
        self.assertFalse(self.scan.worker.done())
        await self.scan.close()
        self.assertTrue(self.scan.worker.cancelled())

    def test_scan_requires_recent_unambiguous_negative_at_checkpoint(self):
        sweep = TurnScan(self.agent, self.plan, 'yaw_scan', 'tree', self.detect, -1, 0)
        sweep.negative = self.photo()
        self.assertTrue(sweep.clear_at(self.state))
        self.assertFalse(sweep.clear_at(dict(self.state, heading=0.16)))
        sweep.negative = self.photo(0.3)
        self.assertFalse(sweep.clear_at(self.state))
        sweep.negative = self.photo()
        sweep.ambiguous = True
        self.assertFalse(sweep.clear_at(self.state))

    async def test_preplan_isolated_and_revalidated(self):
        search = self.agent.exploration
        candidate = CandidateView(self.wp, 1, None, (2, 0))
        with patch.object(OpenSearchMap, 'candidates', return_value=[candidate]):
            prediction = await preplan(self.agent, self.plan)
        self.assertIs(prediction[0], candidate)
        self.assertFalse(search.visited)
        self.assertEqual(search.coverage.looks, 0)
        agent = Search.__new__(Search)
        agent.exploration, agent.last_state = search, self.state
        agent.record = Mock()
        agent._alternate_hint = None
        with patch('uav_agent.instruction_agent.InstructionAgent._candidate_views', return_value=[candidate]):
            for epoch in ('new', 'map'):
                agent._prediction = prediction
                agent._candidate_views(self.plan, self.frame, dict(self.map, epoch=epoch), None, None, False)
                self.assertEqual(agent._preferred is candidate, epoch == 'map')
                self.assertEqual(agent.record.call_args.args[0], 'view_ranking')

    def pair(self, length=1.4, **overrides):
        return transit_pair(
            self.mission, self.frame, self.state, {**self.map, **overrides}, (2, 0, 0), (2 + length, 0, 0)
        )

    def test_pair_requires_two_supported_bounded_legs(self):
        self.assertIsNotNone(self.pair())
        self.assertIsNone(self.pair(1.71))
        self.assertIsNone(self.pair(stamp_s=8))
        self.assertIsNone(self.pair(occupied=[(2.8, 0, 0.3)]))
        self.assertIsNone(self.pair(ground=self.map['ground'][:22]))
        self.assertIsNone(self.pair(occupied=[(1.4, 0.1, 0.3)]))

    async def test_pair_is_one_job_and_forbidden_during_approach(self):
        robot = UnitreeRobot('127.0.0.1', 1, 'test', robot_id='offline', execution='live')
        pair = robot.transit_pair = self.pair()
        robot._snapshot = AsyncMock(return_value={})
        robot._ready = Mock(return_value=1)
        robot._pose = Mock(return_value=self.state)
        robot.client.follow_waypoints = Mock(return_value={'id': 'owned'})
        robot.approach_epoch = 'static:map'
        with self.assertRaises(SkillError):
            await robot.goal(pair.end, 0)
        robot.client.follow_waypoints.assert_not_called()
        robot.approach_epoch = None
        await robot.goal(pair.end, 0)
        self.assertEqual(robot.client.follow_waypoints.call_args.args[0], [pair.via, pair.end])

    async def test_pair_context_clears_on_cancel(self):
        agent = Search.__new__(Search)
        agent.skills, agent.record = self.skills, Mock()
        agent._navigate_waypoint = AsyncMock(side_effect=asyncio.CancelledError)
        with self.assertRaises(asyncio.CancelledError):
            await agent._through(self.plan, self.pair(), self.wp)
        self.assertIsNone(self.skills.robot.transit_pair)

    async def test_only_intermediate_return_legs_can_request_short_hold(self):
        agent = Search.__new__(Search)
        agent.skills, agent.record, agent._current = self.skills, Mock(), current
        agent.mission, agent.last_state = self.mission, self.state
        self.skills.robot.execution = 'live'
        self.skills.profile = NS(capabilities={'map3d'})
        self.skills.requires_free_space = False
        home, via = (3.4, 0, 0), (2, 0, 0)
        agent._return_route = [home, via, (0.94, 0, 0)]
        self.map['ground'] = []
        requests = []

        async def visit(plan, wp):
            requests.append((wp.offset, self.skills.robot.return_via_target))
            agent.last_state = dict(self.state, position=self.frame.to_world(wp.offset))

        agent._navigate_waypoint = visit
        await agent._follow_return_route(self.plan)
        self.assertEqual(requests, [(via, self.frame.to_world(via)), (home, None)])
        agent._navigate_waypoint = AsyncMock(side_effect=asyncio.CancelledError)
        with self.assertRaises(asyncio.CancelledError):
            await agent._return_leg(self.plan, via, True)
        self.assertIsNone(self.skills.robot.return_via_target)

    async def test_return_batches_once_and_only_retries_a_predispatch_change(self):
        agent = Search.__new__(Search)
        agent.skills, agent.record, agent._current = self.skills, Mock(), current
        agent.mission, agent.last_state = self.mission, self.state
        self.skills.robot.execution = 'live'
        self.skills.profile = NS(capabilities={'map3d'})
        self.skills.requires_free_space = False
        home, via = (3.4, 0, 0), (2, 0, 0)
        agent._return_route = [home, via, (0.94, 0, 0)]
        agent._navigate_waypoint = AsyncMock()
        await agent._follow_return_route(self.plan)
        agent._navigate_waypoint.assert_awaited_once()
        self.assertEqual(agent._navigate_waypoint.await_args.args[1].offset, home)
        agent._navigate_waypoint = AsyncMock(side_effect=[TransitChanged(), None, None])
        await agent._follow_return_route(self.plan)
        self.assertEqual(
            [c.args[1].offset for c in agent._navigate_waypoint.await_args_list], [home, via, home]
        )
        agent._navigate_waypoint = AsyncMock(side_effect=SkillError('lost receipt'))
        with self.assertRaisesRegex(SkillError, 'lost receipt'):
            await agent._follow_return_route(self.plan)
        agent._navigate_waypoint.assert_awaited_once()

    async def test_backtrack_requires_an_observed_direction_and_unique_successor(self):
        agent = Search.__new__(Search)
        agent.skills, agent._current, agent.mission = self.skills, current, self.mission
        agent.exploration, agent.last_state = self.agent.exploration, self.state
        agent.actions, agent._exploration_limit, agent._search_height = 2, 8, 0
        via = CandidateView(Waypoint('backtrack', (2, 0, 0), 0), 1, None, (4, 0), transit=True)
        end = CandidateView(Waypoint('new', (3, 0, 0), 0), 1, None, (6, 0))
        agent.exploration.trail = [via.cell, (2, 0)]
        with patch.object(OpenSearchMap, 'candidates', return_value=[end]) as candidates:
            self.assertIsNone(await agent._after_backtrack(self.plan, via))
            agent.exploration.looked.add((via.cell, 0))
            pair, view = await agent._after_backtrack(self.plan, via)
            self.assertIs(view, end)
            self.assertEqual(pair.via, self.frame.to_world(via.waypoint.offset))
            self.assertEqual(len(agent.exploration.trail), 2)
            candidates.return_value = [end, end]
            self.assertIsNone(await agent._after_backtrack(self.plan, via))

    async def test_ambiguous_stationary_frame_keeps_direction_but_not_moving_vote(self):
        agent = Search.__new__(Search)
        agent.skills, agent.record, agent.memory = self.skills, Mock(), Mock()
        agent.exploration, agent.last_state = self.agent.exploration, self.state
        hint = self.photo()
        await asyncio.sleep(0.01)
        stationary = self.photo(jpeg=b'stationary'), Detection(False, (20, 30, 50, 60), uncertain=True), 0.2
        result = await agent._stationary_search(
            self.plan, self.wp, Step('find', 'box'), self.detect, ready=stationary, moving_hint=hint
        )
        self.assertIs(result, stationary)
        self.assertFalse(result[1].confirmed)
        self.assertIsNone(
            await agent._stationary_search(
                self.plan, self.wp, Step('find', 'box'), self.detect, ready=stationary
            )
        )

    def test_sample_is_a_bounded_thumbnail_and_expires(self):
        display = SearchDisplay()
        buffer = io.BytesIO()
        Image.new('RGB', (800, 450)).save(buffer, 'JPEG')
        self.agent.inspecting = True
        self.agent.candidate_snapshot = (self.photo(jpeg=buffer.getvalue()), (15, 20, 200, 300), '候选')
        result = display.snapshot(self.agent, self.skills)
        with Image.open(io.BytesIO(base64.b64decode(result['sample']['jpeg']))) as image:
            self.assertEqual(image.size, (240, 135))
        with patch('time.time', return_value=time.time() + 5):
            self.assertIsNone(display.snapshot(self.agent, self.skills)['sample'])
