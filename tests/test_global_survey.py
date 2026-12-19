"""Offline regressions for global LiDAR surveys. No SDK or aircraft connection."""

import asyncio
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from robot_sdk.survey_map import Capture

from uav_agent.exploration import ExplorationMap
from uav_agent.free_space import FreeSpace
from uav_agent.frontier import FrontierMap, SurveyCoverage
from uav_agent.instruction_agent import InstructionAgent, _SurveyBattery
from uav_agent.map_skills import MapSkills
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, InstructionMission, MissionFrame, PlanInbox, Waypoint
from uav_agent.models import InternVL
from uav_agent.robot import RobotProfile, RobotSkills, SurveyNotSettled
from uav_agent.simulation import ROOM, FixtureModel, RoomRobot, RoomScene, simulation_skills
from uav_agent.web_mission import prepare


class SurveyCoverageTests(unittest.TestCase):
    def test_disconnected_island_rejoins_through_a_new_doorway(self):
        frontier = FrontierMap(free={(0, 0), (2, 0)})
        coverage = SurveyCoverage()

        def scan(x, predicted=False):
            return coverage.connected_groups(
                frontier, frontier.boundaries(lambda _: True), (x, 0.1, 0.9), predicted=predicted
            )

        self.assertEqual(len(scan(0.1)), 1)
        # The unknown in between borders both groups. It stays in scope.
        self.assertEqual(coverage.disconnected_unknown_cells, 3)
        self.assertEqual(len(scan(0.5, predicted=True)), 1)
        frontier.free.add((1, 0))
        self.assertIn((2, 0), scan(0.1)[0])
        self.assertEqual(coverage.disconnected_unknown_cells, 0)
        self.assertEqual(coverage.connected_free_cells, 3)

    def test_supplementary_scan_is_off_grid_and_resolves_a_deferred_hole_only_on_evidence(self):
        mission = InstructionMission.parse(dict(instruction='survey', exploration=dict(strategy='frontier')))
        exp = ExplorationMap(mission)
        frame = MissionFrame((0, 0, 0), 0, 1)
        f = exp.frontier
        t = (3, 0)
        square = {(x, y) for x in range(-7, 8) for y in range(-7, 8)}
        rim = {p for p in square if max(map(abs, p)) == 7}
        local = dict(
            status='ready',
            frame_id='world',
            free_status='ready',
            free_voxel_m=0.2,
            free=[(*f.center(p), 0.9) for p in square - rim - {t}],
            occupied=[(*f.center(p), 0.9) for p in rim],
        )
        state = dict(position=(0.1, 0.1, 0.9), heading=0)
        exp.survey.edges[t] = {(2, 0), (3, 1), (3, -1), (4, 0)}
        exp.survey.probes[t] = {(-1, 0), (0, 0), (0, 1)}
        exp.survey.aspects[t] = {(0, 0)}
        self.assertFalse(exp.candidates(frame, state, local, 0.9, continuous=True, predicted=True))
        (retry,) = exp.candidates(frame, state, local, 0.9, continuous=True)
        self.assertEqual(retry.rescan_targets, {t})
        point = retry.waypoint.offset
        self.assertTrue(FreeSpace(local).supports_leg(state['position'], point))
        self.assertGreaterEqual(abs(math.atan2(point[1] - 0.1, 0.7 - point[0])), math.pi / 4 - 1e-6)
        self.assertNotEqual(point[:2], tuple(mission.spacing_m * v for v in retry.cell))
        self.assertEqual(exp.frontier_unknown_cells, 1)
        for _ in range(exp.survey.MAX_RESCANS):
            exp.survey.record_rescan(retry.rescan_targets)
        self.assertFalse(exp.candidates(frame, state, local, 0.9, continuous=True))
        self.assertEqual(exp.frontier_unknown_cells, 1)
        local['occupied'].append((*f.center(t), 0.9))
        self.assertFalse(exp.candidates(frame, state, local, 0.9, continuous=True))
        self.assertEqual(exp.frontier_unknown_cells, 0)

    def test_same_session_capture_can_close_a_hole_but_cannot_authorize_a_leg(self):
        mission = InstructionMission.parse(dict(instruction='survey', exploration=dict(strategy='frontier')))
        exp = ExplorationMap(mission)
        frame = MissionFrame((0, 0, 0), 0, 1)
        session = 'a' * 32
        state = dict(
            position=(0.1, 0.1, 0.9),
            heading=0,
            odom_frame='world',
            odom_epoch=1,
            localization_session=session,
        )
        local = dict(
            status='ready',
            frame_id='world',
            epoch=session + ':1',
            free_status='ready',
            free_voxel_m=0.2,
            free=[state['position']],
            occupied=[],
        )
        maps = MapSkills(None, 'SIM', Path.cwd())
        capture = maps.capture = Capture('SIM')
        capture.context = session, 'world', 1
        capture.free = {(x, y, 4) for x in range(-5, 6) for y in range(-5, 6)}
        self.assertIsNone(maps.capture_slice({**state, 'odom_epoch': 2}, local, 0.9))
        self.assertIsNone(maps.capture_slice(state, {**local, 'epoch': 'other:1'}, 0.9))
        self.assertIsNone(maps.capture_slice(state, {**local, 'free_voxel_m': 0.1}, 0.9))
        exp.capture_slice = maps.capture_slice(state, local, 0.9)
        self.assertFalse(exp.candidates(frame, state, local, 0.9, continuous=True))
        self.assertGreater(exp.frontier_unknown_cells, 0)
        self.assertEqual(exp.frontier.free, {(0, 0)})
        capture.points = {t: (*exp.frontier.center(t), 0.9) for t in exp.survey.edges}
        exp.capture_slice = maps.capture_slice(state, local, 0.9)
        self.assertFalse(exp.candidates(frame, state, local, 0.9, continuous=True))
        self.assertEqual(exp.frontier_unknown_cells, 0)
        self.assertEqual(exp.frontier.free, {(0, 0)})
        capture.free.remove((0, 0, 4))
        self.assertEqual(maps.preserve_survey_free(exp.frontier, state, {**local, 'epoch': 'old:1'}, 0.9), 0)
        self.assertEqual(maps.preserve_survey_free(exp.frontier, state, local, 0.9), 1)
        self.assertIn((0, 0, 4), capture.free)
        self.assertEqual(maps.preserve_survey_free(exp.frontier, state, local, 0.9), 0)

    def test_rejoin_requires_live_free_space_and_preserves_the_measured_trail(self):
        mission = InstructionMission.parse(dict(instruction='survey'))
        frame = MissionFrame((2, 4, 0), math.pi / 2, 1)
        route = [(0, 0, 0.9), (0, 1.3, 0.9), (1.3, 1.3, 0.9), (1.3, 0, 0.9)]
        local = dict(
            status='ready',
            free_status='ready',
            free_voxel_m=0.2,
            free=[(x / 10, y / 10, 0.9) for x in range(17, 24) for y in range(38, 55)],
        )
        budget = _SurveyBattery()
        budget.check_rejoin(route, frame, local, mission)
        self.assertEqual(budget.return_path(route), [route[0], route[-1]])
        self.assertEqual(len(route), 4)
        local['occupied'] = [(2, 4.6, 0.9)]
        budget.check_rejoin(route, frame, local, mission)
        self.assertEqual(budget.return_path(route), route)

    def test_lidar_counts_each_unknown_once_across_groups_and_directions(self):
        frontier = FrontierMap(free={(i, 0) for i in range(-4, 5)} | {(0, 1), (1, 1)})
        groups = [{(-4, 0): ((-5, 0),)}, {(4, 0): ((5, 0),)}, {(1, 1): ((2, 1),)}, {(2, 0): ((2, 1),)}]
        args = (0.1, 0.1, 0.9), 0, 72, groups
        self.assertEqual(len(frontier.observations(*args)), 4)
        (sweep,) = frontier.observations(*args, lidar_sweep=True)
        self.assertEqual(sweep.targets, {(-5, 0), (5, 0), (2, 1)})

    def test_only_distinct_measured_close_views_defer_a_target_and_a_new_side_reopens_it(self):
        coverage = SurveyCoverage()
        frontier = FrontierMap(free={(i, 0) for i in range(8)})
        target = (7, 1)
        groups = [{(7, 0): (target,)}]
        live = FreeSpace(dict(status='ready', free_status='ready', free_voxel_m=0.2, free=[[1.5, 0.1, 0.9]]))

        def scan(i, predicted=False, stamp=None):
            return coverage.pending(
                frontier, groups, (0.1 + 0.2 * i, 0.1, 0.9), (i, 0), live, 4, predicted=predicted, stamp=stamp
            )

        self.assertTrue(scan(0, stamp=1))
        first = coverage.gain(frontier, (1, 0), {target})
        self.assertTrue(scan(0, stamp=2))
        self.assertTrue(scan(3, stamp=2))
        self.assertTrue(scan(3, predicted=True))
        self.assertEqual(coverage.probes[target], {(0, 0)})
        self.assertTrue(scan(3))
        self.assertLess(coverage.gain(frontier, (1, 0), {target}), first)
        self.assertEqual(scan(6), [])
        self.assertEqual(coverage.deferred_count, 1)
        self.assertNotIn(target, frontier.free | frontier.occupied)
        groups.append({(0, 0): ((0, 1),)})
        self.assertEqual(scan(6), [groups[-1]])
        frontier.free.add((6, 1))
        groups.append({(6, 1): (target,)})
        self.assertEqual(scan(6), groups)
        self.assertEqual(coverage.deferred_count, 0)

    def test_lidar_extent_changes_only_the_forecast_and_is_capped_by_the_sdk(self):
        coverage = SurveyCoverage()
        frontier = FrontierMap()
        live = FreeSpace(
            dict(
                status='ready', free_status='ready', free_voxel_m=0.2, free=[[0.1, 0.1, 0.9], [4.1, 0.1, 0.9]]
            )
        )
        coverage.pending(frontier, [], (0.1, 0.1, 0.9), (0, 0), live, 4, predicted=False)
        self.assertAlmostEqual(coverage.range_m, 2.8)
        self.assertFalse(frontier.free)
        self.assertFalse(live.supports_leg((0.1, 0.1, 0.9), (1.4, 0.1, 0.9)))

    def test_return_estimate_uses_backtrack_distance_and_never_lowers_the_profile_threshold(self):
        profile = RobotProfile('SIM', frozenset(), frozenset())
        budget = _SurveyBattery()
        route = [(0, 0), (0, 22), (5, 22), (5, 0)]
        budget.observe((0, 0), 0.66)
        self.assertEqual(budget.reserve(0.36, route, 1.5, profile)[0], 0.30)
        budget.observe((65, 0), 0.51)
        budget.observe((0, 0), 0.36)
        budget.observe((0.01, 0), 0.36)
        self.assertEqual(budget.flown_m, 130)
        threshold, distance = budget.reserve(0.36, route, 1.5, profile)
        self.assertEqual(distance, 49)
        self.assertGreater(threshold, 0.36)
        self.assertEqual(budget.reserve(0.36, [(0, 0), (5, 0)], 1.5, profile)[0], 0.30)

    def test_initial_charge_drop_ages_out_of_the_distance_window(self):
        profile = RobotProfile('SIM', frozenset(), frozenset())
        budget = _SurveyBattery()
        route = [(x, 0) for x in range(21)]
        for x, y in route:
            budget.observe((x, y), 0.8 if x < 4 else 0.62)
        self.assertEqual(budget.reserve(0.62, route, 1.5, profile)[0], 0.30)


class GlobalFlightTests(unittest.IsolatedAsyncioTestCase):
    async def test_console_selects_named_survey_only_as_a_command(self):
        path = Path(__file__).resolve().parents[1] / 'examples' / 'harness_owl01.json'
        raw = json.loads(path.read_bytes())['mission']
        self.assertFalse(
            InstructionMission.parse({**raw, 'instruction': '全局建图，保存为 4091全局建图'}).survey_guide_m
        )
        for command, name in (
            ('4091全局建图', '4091全局建图'),
            ('4091全局建图，保存为 demo_01', 'demo_01'),
            ('4091全局建图, 保存为 demo_02', 'demo_02'),
        ):
            with self.subTest(command=command):
                await self.check_named_survey(InstructionMission.parse({**raw, 'instruction': command}), name)

    async def check_named_survey(self, mission, name):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = MissionMemory(root / 'run')
            try:
                model = InternVL('unused')
                model.compile_instruction = AsyncMock(side_effect=model._compile_instruction)
                agent = InstructionAgent(
                    simulation_skills(RoomRobot(mission), 'SIM', root),
                    model,
                    PlanInbox(Assignment(1, 'execute')),
                    memory,
                )
                await agent.compile()
                self.assertEqual(agent.map_area_call['survey_guide'], '4091全局建图')
                self.assertEqual(agent.map_area_call['map_name'], name)
                self.assertTrue(agent.mission.map_limited)
                self.assertTrue(agent.mission.survey_guide_m)
                self.assertTrue(agent.mission.require_observed_free)
            finally:
                memory.close()

    async def test_lookahead_honors_the_longer_return_and_uses_measured_passages(self):
        mission = InstructionMission.parse(dict(instruction='Global survey'))
        skills = RobotSkills(RoomRobot(mission), RobotProfile('SIM', frozenset(), frozenset()), mission)
        skills.frame = MissionFrame((0, 0, 0), 0, 1)
        with tempfile.TemporaryDirectory() as tmp:
            memory = MissionMemory(Path(tmp))
            try:
                agent = InstructionAgent(skills, FixtureModel(), PlanInbox(Assignment(1, 'execute')), memory)
                agent._return_route = [(0, 0, 0.9), (0, 14, 0.9), (2, 14, 0.9)]
                agent._survey_battery.observe((0, 0), 0.50)
                agent._survey_battery.observe((0, 14), 0.41)
                state = dict(position=[2.6, 14, 0.9], battery_fraction=0.40)
                goal = Waypoint('active', (2.95, 14, 0.9))
                self.assertIsNone(await agent._frontier_successor(goal, state, 0.9, 0))
                agent._record_frontier_passage(goal, state)
                self.assertEqual(agent.exploration.survey.passed, {agent.exploration.cell(state['position'])})
                self.assertNotIn(agent.exploration.cell(goal.offset), agent.exploration.survey.passed)
            finally:
                memory.close()

    async def survey(self, scene, *, drain=False, mission=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        memory = MissionMemory(root / 'run')
        self.addCleanup(memory.close)
        if mission is None:
            mission = InstructionMission.parse(dict(instruction='Global survey', takeoff_height_m=0.9))
        robot = RoomRobot(mission, scene=scene, step_s=0.001)
        model = FixtureModel()
        model.compile_instruction = AsyncMock(
            return_value={'steps': [dict(skill='map_area', map_name='survey', bounds=0)]}
        )
        model.warm_up = AsyncMock()
        agent = InstructionAgent(
            simulation_skills(robot, 'SIM', root), model, PlanInbox(Assignment(1, 'execute')), memory
        )
        self.addAsyncCleanup(agent.skills.close_maps)
        if drain:
            read = robot.state

            async def draining():
                state = await read()
                state['battery_fraction'] = 0.64 - 0.014 * abs(robot.position[0])
                return state

            robot.state = draining
        await prepare(agent)
        result = await asyncio.wait_for(agent.run(initialized=True), 25)
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(robot.position, robot.home)
        self.assertEqual(robot.metrics()['clearance_violations'], 0)
        self.assertTrue((root / 'maps' / 'survey.uavmap').is_file())
        return result, memory.context('SIM', 1000)['recent'], agent.exploration

    async def test_reuses_known_corridor_to_finish_both_branches(self):
        result, events, exploration = await self.survey(
            RoomScene((-5, -0.8, 0), (5, 0.8, 1.4), (), None, map_radius_m=1.85)
        )
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(result['results'][1]['remaining_frontier_unknown_cells'], 0)
        self.assertEqual(len(exploration.frontier.free), 400)
        selected = [e['data'] for e in events if e['event'] == 'view_selected']
        self.assertTrue(any(v['transit'] for v in selected))
        self.assertTrue(all(v['lidar_gain'] > 0 for v in selected if not v['transit']))
        self.assertLessEqual(len(selected), 12)

    async def test_pillar_shadow_does_not_trigger_a_room_wide_loop_or_claim_completion(self):
        result, events, exploration = await self.survey(ROOM)
        report = result['results'][1]
        self.assertEqual(report['reason'], 'frontiers_blocked')
        self.assertFalse(report['coverage_complete'])
        self.assertEqual(report['remaining_frontier_unknown_cells'], 4)
        self.assertGreater(report['deferred_frontier_unknown_cells'], 0)
        self.assertEqual(len(exploration.frontier.free), 296)
        self.assertLess(sum(e['event'] == 'view_selected' for e in events), 12)

    async def test_off_grid_rescan_closes_last_hole_and_returns_home(self):
        read = RoomRobot.local_map

        async def partial_scan(robot):
            local = await read(robot)
            # The last missing cell is only visible through a narrow opening.
            x, y, _ = robot.position
            if not (0.2 <= x <= 0.4 and y >= 0.35):
                local['free'] = [p for p in local['free'] if p != [0.5, 0.1, 0.9]]
            return local

        scene = RoomScene((-1, -1, 0), (1, 1, 1.4), (), None, map_radius_m=2.5)
        path = Path(__file__).resolve().parents[1] / 'examples' / 'harness_owl01.json'
        raw = json.loads(path.read_bytes())['mission']
        guided = InstructionMission.parse({**raw, 'instruction': '4091全局建图'})
        for mission in (None, guided):
            with self.subTest(guided=bool(mission)), patch.object(RoomRobot, 'local_map', partial_scan):
                result, events, exploration = await self.survey(scene, mission=mission)
                report = result['results'][1]
                self.assertTrue(report['coverage_complete'], report)
                self.assertEqual(report['rescan_count'], 1)
                self.assertEqual(report['remaining_frontier_unknown_cells'], 0)
                self.assertEqual(len(exploration.frontier.free), 100)
                self.assertEqual(bool(exploration.mission.survey_guide_m), bool(mission))
                self.assertTrue(
                    any(e['event'] == 'view_selected' and e['data'].get('rescan_targets') for e in events)
                )
                arrivals = [e['data'] for e in events if e['event'] == 'survey_rescan_arrived']
                self.assertEqual([a['registered_scan'] for a in arrivals], [True])

    async def test_long_return_budget_stops_before_the_fixed_floor(self):
        result, events, _ = await self.survey(
            RoomScene((-0.6, -0.8, 0), (22, 0.8, 1.4), (), None, map_radius_m=1.85), drain=True
        )
        self.assertEqual(result['results'][1]['reason'], 'return_battery_reserve_reached')
        reserve = next(e['data'] for e in events if e['event'] == 'return_battery_reserve_reached')
        self.assertGreater(reserve['battery_fraction'], 0.3)
        self.assertGreaterEqual(reserve['return_battery_threshold'], reserve['battery_fraction'])

    async def test_survey_poll_includes_request_latency_but_still_rejects_source_gaps(self):
        mission = InstructionMission.parse(dict(instruction='Global survey'))
        skills = RobotSkills(RoomRobot(mission), RobotProfile('SIM', frozenset(), frozenset()), mission)
        skills.frame = MissionFrame((0, 0, 0), 0, 1)
        skills.height_reference = dict(source='vision', frame='world')
        skills.limit_global_survey_height = True
        now = 0.0
        latency = 0.22

        async def sleep(seconds):
            nonlocal now
            now += seconds

        async def read(*, moving):
            await sleep(latency)
            return dict(
                t=now,
                backend='ego_planner',
                mode='OFFBOARD',
                armed=True,
                airborne=True,
                linear_velocity=[0, 0, 0],
                position=[0, 0, 0.9],
                odom_age_s=0,
                odom_frame='world',
                odom_epoch=1,
                odom_stamp_s=now,
                odom_fresh=True,
                vision_fresh=True,
                localisation_ok=True,
                localization_session='same',
                jump_recent=False,
                vision_height=dict(frame='world', epoch=1, stamp_s=now, position=[0, 0, 0.9]),
                height_reference=dict(
                    source='vision', frame='world', epoch=1, ready=True, ground_z_m=0, height_m=0.9
                ),
            )

        with (
            patch('uav_agent.robot.time') as clock,
            patch('uav_agent.robot.asyncio') as loop,
            patch.object(skills, '_localized', read),
        ):
            clock.monotonic.side_effect = lambda: now
            loop.sleep = sleep
            diagnostics = await skills.wait_until_settled(survey=True)
            self.assertEqual(diagnostics['status'], 'stable')
            self.assertLessEqual(diagnostics['max_gap_s'], 0.32)
            latency = 0.37
            with self.assertRaises(SurveyNotSettled) as error:
                await skills.wait_until_settled(survey=True)
            self.assertEqual(error.exception.diagnostics['last_reset'], 'clock_gap')
