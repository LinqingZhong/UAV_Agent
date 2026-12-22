import asyncio
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from uav_agent.exploration import CandidateView, ExplorationMap
from uav_agent.free_space import FreeSpace
from uav_agent.frontier import FrontierMap
from uav_agent.instruction_agent import InstructionAgent
from uav_agent.instructions import Step, action_choices, instruction_clauses, motion_arguments
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, InstructionMission, MissionFrame, PlanInbox, Waypoint
from uav_agent.models import Detection, InternVL
from uav_agent.open_vocabulary import ObjectCandidate, OpenVocabularyDetector
from uav_agent.photo_range import PhotoRange, estimate_photo_range, photo_approach_distance
from uav_agent.robot import (
    BoundedReturn,
    Observation,
    RobotProfile,
    RobotSkills,
    RobotUnavailable,
    SdkRobot,
    SkillError,
    TurnNotSettled,
    UnconfirmedCorridor,
    WaypointPreview,
    segment_distance,
)
from uav_agent.simulation import DENSE, DOORWAY, ROOM, FixtureModel, RoomRobot, RoomScene


class InstructionFixture(FixtureModel):
    def __init__(self, steps):
        self.steps = steps

    async def compile_instruction(self, instruction):
        return {'steps': self.steps}

    async def describe(self, question, observation):
        return 'A synthetic room with obstacles is visible.'


def mission(scene=ROOM, *, budget=28):
    return InstructionMission.parse(
        {
            'instruction': 'Test instruction',
            'bounds': {'min_m': scene.lower, 'max_m': scene.upper},
            'timeout_s': 30,
            'exploration': {'max_actions': budget},
        }
    )


class InstructionHarnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_navigation_control_failure_is_not_a_retryable_waypoint_failure(self):
        agent, _ = self.agent([{'skill': 'land'}])
        state = {
            'airborne': True,
            'navigation': {
                'id': 'goal',
                'state': 'failed',
                'error': 'height boundary exceeded',
                'failure_reason': 'trajectory_bounds_violation',
            },
            'position': [0, 0, 1],
            'heading': 0,
        }
        with patch.object(agent.skills, '_localized', AsyncMock(return_value=state)):
            with self.assertRaises(RobotUnavailable) as error:
                await agent.skills.wait_waypoint({'id': 'goal'}, (0, 0, 1), 0)
        self.assertEqual(error.exception.reason, 'trajectory_bounds_violation')

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.memory = MissionMemory(Path(temporary.name))
        self.addCleanup(self.memory.close)

    def agent(self, steps, spec=None, scene=ROOM, *, initial_scan=False):
        spec = spec or mission(scene)
        # Existing scenarios isolate exploration after orientation; scan tests opt in below.
        spec = replace(spec, initial_search_scan=initial_scan)
        robot = RoomRobot(spec, step_s=0.001, scene=scene)
        profile = RobotProfile(
            'SIM', frozenset({'camera', 'waypoint', 'flight', 'map3d'}), frozenset({'room_sim'})
        )
        agent = InstructionAgent(
            RobotSkills(robot, profile, spec),
            InstructionFixture(steps),
            PlanInbox(Assignment(1, 'execute')),
            self.memory,
        )
        return agent, robot

    def test_initial_search_scan_defaults_on_and_requires_boolean_configuration(self):
        self.assertTrue(InstructionMission.parse({'instruction': 'Find a tree'}).initial_search_scan)
        with self.assertRaisesRegex(ValueError, 'initial_search_scan'):
            InstructionMission.parse(
                {'instruction': 'Find a tree', 'exploration': {'initial_search_scan': 'yes'}}
            )

    async def test_failed_camera_cannot_supply_an_observation_or_start_flight(self):
        agent, robot = self.agent([{'skill': 'inspect'}])
        state = await robot.state()
        state.update(
            camera_source='gimbal',
            gimbal=dict(fault='pitch_out_of_range', feedback_fresh=True, measured_pitch=math.radians(126.3)),
        )
        with (
            patch.object(robot, 'state', AsyncMock(return_value=state)),
            patch.object(robot, 'command', AsyncMock()) as command,
        ):
            with self.assertRaisesRegex(RobotUnavailable, '云台角度越界.*126.3'):
                await agent.skills.initialize()
            state['camera_source'] = 'stereo'
            await agent.skills.initialize()
            state['camera_source'] = 'gimbal'
            state['gimbal']['fault'] = 'feedback_stale'
            with self.assertRaisesRegex(RobotUnavailable, '反馈'):
                await agent.skills.takeoff()
            command.assert_not_called()

    async def test_camera_fault_during_frame_fetch_invalidates_observation(self):
        agent, robot = self.agent([{'skill': 'inspect'}])
        state = await robot.state()
        state.update(camera_source='gimbal', gimbal=dict(fault=None))
        failed = dict(state, gimbal=dict(fault='target_not_reached', measured_pitch=1.25))
        with patch.object(robot, 'state', AsyncMock(side_effect=[state, failed])):
            with self.assertRaisesRegex(RobotUnavailable, '未到达指令角度'):
                await agent.skills.observe()

    async def test_initial_scan_covers_full_circle_with_detector_before_any_translation(self):
        agent, robot = self.agent(
            [{'skill': 'photograph_object', 'object': 'green tree'}, {'skill': 'land'}],
            initial_scan=True,
        )
        headings = []

        class Detector:
            async def detect(self, target, observation):
                headings.append(round(math.degrees(observation.heading)) % 360)
                return (ObjectCandidate('tree', 0.8, (400, 200, 600, 800)),)

        async def reject(*args, **kwargs):
            return Detection(False, detail='not green')

        agent.open_detector = Detector()
        agent.model.frame_object = reject
        with patch.object(ExplorationMap, 'candidates', return_value=[]) as candidates:
            result = await asyncio.wait_for(agent.run(), 20)
        self.assertEqual(set(headings), set(range(0, 360, 45)))
        self.assertEqual(len(robot.routes), 8)
        self.assertTrue(all(route['direct_m'] == 0 for route in robot.routes))
        self.assertTrue(candidates.called)
        events = self.memory.context('SIM', 1000)['recent']
        names = [e['event'] for e in events]
        self.assertIn('initial_search_scan_completed', names)
        self.assertEqual(names.count('initial_search_scan_view'), 8)
        self.assertIn('open_detection_result', names)
        self.assertEqual(result['cleanup'], 'grounded')

    async def test_initial_scan_does_not_stop_at_first_target_and_rechecks_after_circle(self):
        agent, robot = self.agent(
            [{'skill': 'photograph_object', 'object': 'green tree'}, {'skill': 'land'}],
            initial_scan=True,
        )

        async def found(*args, **kwargs):
            return Detection(True, (400, 200, 600, 800), 'green tree')

        agent.model.frame_object = found
        result = await asyncio.wait_for(agent.run(), 20)
        events = self.memory.context('SIM', 1000)['recent']
        names = [e['event'] for e in events]
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(names.count('initial_search_scan_view'), 8)
        self.assertLess(names.index('initial_search_scan_completed'), names.index('photo_saved'))
        self.assertTrue(all(route['direct_m'] == 0 for route in robot.routes))

    async def test_initial_scan_turn_failure_aborts_without_translating(self):
        agent, robot = self.agent([{'skill': 'photograph_object', 'object': 'green tree'}], initial_scan=True)
        goal = robot.goal
        agent.model.frame_object = AsyncMock(return_value=Detection(False))

        async def fail_turn(*args, **kwargs):
            if len(robot.routes) >= 1:
                raise SkillError('turn drift detected')
            return await goal(*args, **kwargs)

        robot.goal = fail_turn
        with patch.object(ExplorationMap, 'candidates', return_value=[]) as candidates:
            result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('turn drift', result['error'])
        self.assertFalse(candidates.called)
        self.assertTrue(all(route['direct_m'] == 0 for route in robot.routes))
        self.assertFalse(robot.armed)

    async def test_search_generates_views_avoids_obstacle_and_returns_home(self):
        agent, robot = self.agent(
            [{'skill': 'find', 'object': 'water bottle'}, {'skill': 'return_home'}, {'skill': 'land'}]
        )
        result = await asyncio.wait_for(agent.run(), 25)
        self.assertEqual(result['status'], 'found')
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(robot.position, robot.home)
        self.assertTrue(
            any(
                event['data'].get('waypoint', '').startswith('home_leg_')
                for event in self.memory.context('SIM', 1000)['recent']
            )
        )
        self.assertEqual(robot.metrics()['clearance_violations'], 0)
        checked = [
            event['data']['waypoint']
            for event in self.memory.context('SIM', 1000)['recent']
            if event['event'] == 'view_checked'
        ]
        self.assertEqual(len(checked), len(set(checked)))

    async def test_move_inspect_and_return_is_a_non_search_mission(self):
        agent, robot = self.agent(
            [
                {'skill': 'move', 'offset_m': [0.25, 0, 0], 'yaw_deg': 30},
                {'skill': 'inspect', 'question': 'What is visible?'},
                {'skill': 'return_home'},
            ]
        )
        result = await asyncio.wait_for(agent.run(), 12)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['results'][0]['state']['position'], [0.25, 0, 0.95])
        self.assertEqual(result['results'][1]['waypoint'], 'inspect_2')

    async def test_takeoff_instruction_uses_requested_height_and_preserves_timed_hold(self):
        instruction = 'take off to the height of 0.95 metre, then keep it for 3 seconds,finally land.'
        spec = replace(mission(), instruction=instruction, takeoff_height=0.65)
        agent, robot = self.agent([], spec)
        agent.model = InternVL('unused')
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(
            [(step['skill'], step['status']) for step in result['results']],
            [('takeoff', 'completed'), ('wait', 'completed'), ('land', 'completed')],
        )
        self.assertAlmostEqual(result['results'][0]['state']['position'][2], 0.95)
        self.assertEqual(result['steps'][1]['seconds'], 3)
        self.assertFalse(robot.airborne)

    def test_level_reverse_closes_only_a_nearby_matching_pair(self):
        agent, _ = self.agent([], replace(mission(), max_leg_m=1.5))
        agent.skills.flight_owned = True
        agent.skills.height_reference = {'source': 'vision'}
        agent.last_state = {'backend': 'ego_planner'}
        back = Step('move', offset=(-1.0, 0.0, 0.0))
        agent.steps = (Step('move', offset=(1.0, 0.0, 0.0)), back)
        agent._step_origins[0] = (0.0, 0.0)
        agent._step_waypoints[0] = Waypoint('move_1', (1.0, 0.0, 0.9))
        current, relative = (1.011, -0.011, 0.902), (0.011, -0.018, 0.9)
        self.assertEqual(agent._reverse_destination(1, back, current, relative), (0.0, 0.0, 0.9))
        for other in (
            replace(back, transit=True),
            replace(back, yaw_deg=30.0),
            replace(back, offset=(-0.95, 0.0, 0.0)),
        ):
            self.assertEqual(agent._reverse_destination(1, other, current, relative), relative)
        self.assertEqual(
            agent._reverse_destination(1, back, (1.05, 0.0, 0.9), (0.05, 0.0, 0.9)), (0.0, 0.0, 0.9)
        )
        self.assertEqual(agent._reverse_destination(1, back, (1.07, 0.0, 0.9), relative), relative)
        self.assertEqual(agent._reverse_destination(1, back, current, (0.07, 0.0, 0.9)), (0.07, 0.0, 0.9))

    def test_level_return_preserves_commanded_vision_height(self):
        agent, _ = self.agent([], replace(mission(), takeoff_height=0.90))
        agent.skills.flight_owned = True
        agent.skills.height_reference = {'source': 'vision'}
        agent.steps = [
            Step('takeoff'),
            Step('wait'),
            Step('move', offset=(1.0, 0.0, 0.0)),
            Step('move', offset=(-1.0, 0.0, 0.0)),
        ]
        self.assertEqual(agent._level_height(2, 0.90034), 0.90)
        agent._step_waypoints[2] = Waypoint('move_3', (1.0, 0.0, 0.90))
        self.assertEqual(agent._level_height(3, 0.9241), 0.90)
        self.assertEqual(agent._level_height(3, 0.95), 0.90)
        self.assertEqual(agent._level_height(3, 0.97), 0.97)
        agent._step_waypoints[2] = Waypoint('move_3', (1.0, 0.0, 1.05))
        self.assertEqual(agent._level_height(3, 1.07), 1.05)
        agent.skills.height_reference = None
        self.assertEqual(agent._level_height(3, 1.07), 1.07)

    async def test_relative_moves_do_not_accumulate_a_changing_px4_height_bias(self):
        agent, robot = self.agent(
            [
                {'skill': 'takeoff', 'height_m': 0.75},
                {'skill': 'move', 'offset_m': [0, 0, 0.15]},
                {'skill': 'move', 'offset_m': [0, 0, -0.15]},
                {'skill': 'move', 'offset_m': [0.35, 0, 0]},
                {'skill': 'move', 'offset_m': [-0.35, 0, 0]},
                {'skill': 'land'},
            ],
            scene=replace(ROOM, obstacles=()),
        )
        read_state, command = robot.state, robot.command

        def reference():
            return {
                'source': 'vision',
                'ready': True,
                'frame': 'world',
                'epoch': 1,
                'ground_z_m': robot.home[2],
                'height_m': robot.position[2] - robot.home[2],
            }

        async def biased_state():
            state = await read_state()
            x, y, z = state['position']
            bias = 0.04 + 0.02 * len(robot.routes) if state['armed'] else 0.20
            return {**state, 'position': [x, y, z + bias], 'height_reference': reference()}

        async def run_command(op, **params):
            job = await command(op, **params)
            if op == 'takeoff':
                job['result']['height_reference'] = reference()
            return job

        robot.state, robot.command = biased_state, run_command
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(len(robot.routes), 4)
        for route, height in zip(robot.routes, (0.90, 0.75, 0.75, 0.75)):
            self.assertAlmostEqual(route['target'][2], height)
        self.assertFalse(robot.armed)

    async def test_search_candidates_use_the_same_height_datum_as_corridor_validation(self):
        agent, robot = self.agent(
            [{'skill': 'find', 'object': 'water bottle'}, {'skill': 'return_home'}, {'skill': 'land'}]
        )
        read_state, command = robot.state, robot.command

        def reference():
            return dict(
                source='vision',
                ready=True,
                frame='world',
                epoch=1,
                ground_z_m=robot.home[2],
                height_m=robot.position[2] - robot.home[2],
            )

        async def biased_state():
            state = await read_state()
            return {
                **state,
                'position': [*state['position'][:2], state['position'][2] + 0.20],
                'height_reference': reference(),
            }

        async def run_command(op, **params):
            job = await command(op, **params)
            if op == 'takeoff':
                job['result']['height_reference'] = reference()
            return job

        robot.state, robot.command = biased_state, run_command
        original = ExplorationMap.candidates
        checked = []

        def candidates(explorer, frame, state, local_map, *args, **kwargs):
            checked.append(state['position'][2])
            self.assertAlmostEqual(state['position'][2], robot.position[2])
            return original(explorer, frame, state, local_map, *args, **kwargs)

        with patch.object(ExplorationMap, 'candidates', candidates):
            result = await asyncio.wait_for(agent.run(), 25)
        self.assertTrue(checked, result)
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(robot.metrics()['clearance_violations'], 0)

    async def test_relative_motion_rejects_missing_or_changed_height_reference(self):
        agent, _ = self.agent([])
        skills = agent.skills
        reference = {
            'source': 'vision',
            'ready': True,
            'frame': 'world',
            'epoch': 1,
            'ground_z_m': -0.10,
            'height_m': 0.75,
        }
        skills.frame = MissionFrame((0, 0, -0.10), 0, 1)
        skills.height_reference = reference
        for changed in (
            None,
            {**reference, 'ready': False},
            {**reference, 'epoch': 2},
            {**reference, 'frame': 'new_world'},
        ):
            with self.subTest(reference=changed), self.assertRaises(RobotUnavailable):
                skills.navigation_position({'position': [0, 0, 0.80], 'height_reference': changed})
        skills.height_reference = None
        self.assertEqual(skills.navigation_position({'position': [0, 0, 0.80]}), (0, 0, 0.80))

    async def test_optional_takeoff_clearance_blocks_before_dispatch(self):
        spec = replace(mission(), takeoff_clearance_m=0.30)
        agent, robot = self.agent([{'skill': 'takeoff'}], spec)

        async def local_map():
            return {
                'status': 'ready',
                'frame_id': 'world',
                'voxel_m': 0.1,
                'occupied': [(0, 0, 0), (0.25, 0, 0.9)],
            }

        robot.local_map = local_map
        result = await asyncio.wait_for(agent.run(), 5)
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('inside the 0.30 m clearance', result['error'])
        self.assertFalse(robot.jobs)

    def test_observed_space_retires_an_old_frontier_and_epoch_resets_the_map(self):
        frontier = FrontierMap()

        def observe(columns, epoch):
            evidence = FreeSpace(
                {
                    'status': 'ready',
                    'free_status': 'ready',
                    'free_voxel_m': 0.2,
                    'occupied': [(0.3, -0.1, 0.9)],
                    'free': [((x + 0.5) * 0.2, (y + 0.5) * 0.2, 0.9) for x in columns for y in (0, 1)],
                }
            )
            frontier.integrate(evidence, 0.9, ('world', epoch))
            return {
                cell: unknown
                for group in frontier.boundaries(lambda other: other[1] in (0, 1))
                for cell, unknown in group.items()
            }

        before = observe(range(2), 1)
        self.assertIn((2, 0), before[(1, 0)])
        after = observe(range(2, 4), 1)
        self.assertNotIn((1, 0), after)
        self.assertIn((4, 0), after[(3, 0)])
        observe(range(4, 6), 2)
        self.assertNotIn((1, 0), frontier.free)

    def test_frontier_view_rejections_distinguish_range_from_unknown_line_of_sight(self):
        frontier = FrontierMap(free={(0, 0), (5, 0), (20, 0)})
        rejected = {}
        options = frontier.observations(
            (0.1, 0.1, 0.9),
            0.0,
            72.0,
            [{(5, 0): ((6, 0),)}, {(20, 0): ((21, 0),)}],
            rejected_groups=rejected,
        )
        self.assertEqual(options, [])
        self.assertEqual(rejected, {'line_of_sight_unconfirmed': [1], 'outside_observation_range': [2]})

    async def test_frontier_filters_live_map_candidates_before_model_selection(self):
        spec = InstructionMission.parse(
            {
                'instruction': 'Find the water bottle',
                'exploration': {'strategy': 'frontier', 'max_leg_m': 1.5},
            }
        )
        agent, robot = self.agent([], spec=spec, scene=DOORWAY)
        await agent.skills.initialize()
        await agent.skills.takeoff()
        try:
            state = await robot.state()
            local_map = await robot.local_map()
            trace = {}
            views = agent.exploration.candidates(agent.skills.frame, state, local_map, 0.95, trace=trace)
            self.assertEqual(trace['branch'], 'occupancy_frontier')
            self.assertTrue(trace['frontier_xy'])
            self.assertGreater(views[0].map_candidate_count, len(views))
            self.assertLessEqual(len(views), 3)
            for candidate in views:
                endpoint = agent.skills.frame.to_world(candidate.waypoint.offset)
                self.assertTrue(FreeSpace(local_map).supports_leg(robot.position, endpoint))
                self.assertGreater(candidate.frontier_unknown_cells, 0)

            if len(views) < 2:
                other = replace(views[0], waypoint=replace(views[0].waypoint, id='another_frontier'))
                views.append(other)
            received = []

            async def select(target, choices, context):
                received.extend(choices)
                return choices[-1]['id']

            agent.model.select = select
            agent.deadline = asyncio.get_running_loop().time() + 5
            chosen = await agent._choose_view(agent.inbox.current, views, 'water bottle', trace)
            self.assertEqual(chosen, views[-1])
            self.assertEqual([item['id'] for item in received], [view.waypoint.id for view in views])
        finally:
            await agent.skills.land()
        self.assertEqual(robot.position, robot.home)

    async def test_return_replans_around_a_gap_in_fresh_free_space(self):
        spec = InstructionMission.parse(
            {'instruction': 'Move forward and return', 'exploration': {'max_leg_m': 1.0, 'clearance_m': 0.5}}
        )
        scene = RoomScene((-0.6, -1.1, 0.0), (1.6, 1.1, 1.4), (), None, map_radius_m=2.5)
        steps = [{'skill': 'move', 'offset_m': [0.9, 0, 0]}, {'skill': 'return_home'}]
        agent, robot = self.agent(steps, spec=spec, scene=scene)
        measured_map = robot.local_map

        async def omit_direct_corridor():
            local = await measured_map()
            if robot.routes and robot.routes[0]['state'] == 'arrived':
                # Exercise local detours when there is no eligible historical corridor.
                agent.skills._flown_corridors.clear()
                local['free'] = [
                    point for point in local['free'] if not (0.35 < point[0] < 0.65 and abs(point[1]) < 0.19)
                ]
            return local

        robot.local_map = omit_direct_corridor
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(robot.position, robot.home)
        recovery = [
            event for event in self.memory.context('SIM', 50)['recent'] if event['event'] == 'return_recovery'
        ]
        self.assertEqual(len(recovery), 1)
        self.assertEqual(len(recovery[0]['data']['waypoints']), 2)
        self.assertGreaterEqual(abs(robot.routes[1]['target'][1]), 0.4)
        self.assertEqual(robot.metrics()['clearance_violations'], 0)

    async def test_return_rejects_previously_flown_corridor_with_new_obstacle(self):
        spec = InstructionMission.parse({'instruction': 'Move forward and return'})
        scene = RoomScene((-0.6, -1.1, 0.0), (1.6, 1.1, 1.4), (), None, map_radius_m=2.5)
        steps = [{'skill': 'move', 'offset_m': [0.9, 0, 0]}, {'skill': 'return_home'}]
        agent, robot = self.agent(steps, spec=spec, scene=scene)
        measured_map = robot.local_map

        async def remove_home_observations():
            local = await measured_map()
            if robot.routes and robot.routes[0]['state'] == 'arrived':
                local['free'] = [point for point in local['free'] if point[0] >= 0.85]
                local['occupied'] = [[0.45, 0, 0.95]]
            return local

        robot.local_map = remove_home_observations
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'blocked')
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(len(robot.routes), 1)
        self.assertIn('a current obstacle blocks', result['error'])

    async def test_return_hands_off_previously_flown_corridor_when_current_free_rays_have_gaps(self):
        spec = InstructionMission.parse({'instruction': 'Move forward and return'})
        scene = RoomScene((-0.6, -1.1, 0.0), (1.6, 1.1, 1.4), (), None, map_radius_m=2.5)
        steps = [{'skill': 'move', 'offset_m': [0.9, 0, 0]}, {'skill': 'return_home'}]
        agent, robot = self.agent(steps, spec=spec, scene=scene)
        measured_map = robot.local_map

        async def gap_in_return_scan():
            local = await measured_map()
            if robot.routes and robot.routes[0]['state'] == 'arrived':
                local['free'] = [point for point in local['free'] if point[0] >= 0.85]
            return local

        robot.local_map = gap_in_return_scan
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(robot.position, robot.home)
        events = self.memory.context('SIM', 50)['recent']
        self.assertTrue(
            any(event['data'].get('map_status') == 'flown_corridor_live_planner' for event in events)
        )

    async def test_explicit_reverse_reuses_recent_verified_corridor_only_without_new_obstacles(self):
        spec = InstructionMission.parse({'instruction': 'Move forward and reverse'})
        scene = RoomScene((-0.6, -1.1, 0.0), (1.6, 1.1, 1.4), (), None, map_radius_m=2.5)
        steps = [{'skill': 'move', 'offset_m': [0.9, 0, 0]}, {'skill': 'move', 'offset_m': [-0.9, 0, 0]}]
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                agent, robot = self.agent(steps, spec=spec, scene=scene)
                measured_map = robot.local_map

                async def gap_in_reverse_scan():
                    local = await measured_map()
                    if robot.routes and robot.routes[0]['state'] == 'arrived':
                        local['free'] = [point for point in local['free'] if point[0] >= 0.85]
                        if blocked:
                            local['occupied'] = [[0.45, 0, 0.95]]
                    return local

                robot.local_map = gap_in_reverse_scan
                result = await asyncio.wait_for(agent.run(), 10)
                self.assertEqual(result['cleanup'], 'grounded')
                self.assertEqual(result['status'], 'blocked' if blocked else 'completed', result)
                self.assertEqual(len(robot.routes), 1 if blocked else 2)

    async def test_ego_return_submits_home_once_beyond_exploration_leg_without_corridor_history(self):
        spec = InstructionMission.parse(
            {'instruction': 'Move twice and return', 'exploration': {'max_leg_m': 0.65}}
        )
        scene = RoomScene((-0.6, -1.1, 0.0), (2.0, 1.1, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent(
            [
                {'skill': 'move', 'offset_m': [0.6, 0, 0]},
                {'skill': 'move', 'offset_m': [0.6, 0, 0]},
                {'skill': 'return_home'},
            ],
            spec=spec,
            scene=scene,
        )
        agent.skills.profile = replace(
            agent.skills.profile, allowed_backends=frozenset({'ego_planner'}), require_planner=True
        )
        measured_map, state = robot.local_map, robot.state

        async def ego_state():
            return {**await state(), 'backend': 'ego_planner'}

        async def gap_in_return_scan():
            local = await measured_map()
            if len(robot.routes) == 2 and robot.routes[-1]['state'] == 'arrived':
                agent.skills._flown_corridors.clear()
                local['free'] = [point for point in local['free'] if point[0] > 1.1]
            return local

        robot.state, robot.local_map = ego_state, gap_in_return_scan
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(robot.position, robot.home)
        arrivals = [
            event['data']
            for event in self.memory.context('SIM', 50)['recent']
            if event['event'] == 'waypoint_submitted'
        ]
        self.assertEqual([event['waypoint'] for event in arrivals], ['move_1', 'move_2', 'home'])
        self.assertEqual(arrivals[-1]['map_status'], 'ego_live_return')

    async def test_bounded_home_replans_once_only_for_an_unstarted_plan_with_clear_corridor(self):
        scene = RoomScene((-1, -1.5, 0), (2.5, 3, 1.4), (), None, map_radius_m=2.5)
        spec = replace(
            mission(scene),
            lower=(-0.4, -0.6, 0),
            upper=(2, 3, 1.4),
            max_leg_m=1.5,
            require_observed_free=True,
        )
        for case in ('clear', 'new_obstacle', 'second_rejection', 'unclassified', 'low_battery'):
            with self.subTest(case=case):
                agent, robot = self.agent([], spec, scene)
                agent.skills.profile = replace(
                    agent.skills.profile, allowed_backends=frozenset({'ego_planner'}), require_planner=True
                )
                state, goal, read = robot.state, robot.goal, robot.local_map

                async def ego_state():
                    data = await state()
                    if case == 'low_battery' and robot.navigation:
                        data['battery_fraction'] = 0.29
                    return dict(data, backend='ego_planner', mode='OFFBOARD')

                async def dispatch(position, yaw):
                    attempts.append(position)
                    if len(attempts) > 1 and case != 'second_rejection':
                        return await goal(position, yaw)
                    robot.navigation = dict(
                        id='refused', state='failed', error='EGO trajectory leaves the mission bounds'
                    )
                    if case != 'unclassified':
                        robot.navigation['failure_reason'] = 'mission_bounds_plan_rejected'
                    return robot.navigation.copy()

                async def current_map():
                    data = await read()
                    if case == 'new_obstacle' and robot.routes:
                        data['occupied'] = [(0.0, 0.0, spec.takeoff_height)]
                    return data

                attempts = []
                robot.state, robot.goal, robot.local_map = ego_state, dispatch, current_map
                await agent.skills.initialize()
                await agent.skills.takeoff()
                try:
                    robot.position = (1.248, -0.557, 0.886)
                    agent.last_state = await agent.skills.get_state()
                    agent.deadline = asyncio.get_running_loop().time() + 8
                    if case == 'clear':
                        result = await agent._return_home(agent.inbox.current)
                        self.assertEqual(result['status'], 'completed')
                        self.assertEqual(attempts[0], attempts[2])
                        self.assertAlmostEqual(attempts[1][0], 0.624)
                        self.assertAlmostEqual(attempts[1][1], -0.2785)
                        self.assertEqual(robot.position, attempts[0])
                    else:
                        with self.assertRaises(SkillError):
                            await agent._return_home(agent.inbox.current)
                        self.assertEqual(len(attempts), 1 if case in ('unclassified', 'low_battery') else 2)
                    self.assertTrue(all(spec.contains(pos) for pos in attempts))
                finally:
                    await agent.skills.land()

    async def bounded_ego_return(self, *, radius=6.0):
        scene = RoomScene((-1, -4, 0), (5, 2, 1.4), (), None, map_radius_m=radius)
        spec = replace(mission(scene), takeoff_height=0.9, max_leg_m=1.5, require_observed_free=True)
        agent, robot = self.agent([], spec, scene)
        agent.skills.profile = replace(agent.skills.profile, allowed_backends=frozenset({'ego_planner'}))
        state = robot.state

        async def ego_state():
            return dict(await state(), backend='ego_planner', mode='OFFBOARD')

        robot.state = ego_state
        await agent.skills.initialize()
        await agent.skills.takeoff()
        self.addAsyncCleanup(agent.skills.land)
        robot.position = (3.66, -2.473, 0.915)
        agent.last_state = await agent.skills.get_state()
        agent.deadline = asyncio.get_running_loop().time() + 12
        return agent, robot

    async def test_bounded_return_detours_before_dispatching_a_blocked_long_home_goal(self):
        for use_trail in (True, False):
            with self.subTest(use_trail=use_trail):
                agent, robot = await self.bounded_ego_return(radius=3 if use_trail else 6)
                home = (0.0, 0.0, 0.9)
                start = robot.position
                # 4.42 m to home, only 0.16 m clearance on the direct line.
                obstacle = (1.92, -1.102, 0.91)
                self.assertAlmostEqual(segment_distance(obstacle, start, home), 0.16, places=2)
                if use_trail:
                    agent._return_route = [home, (1.2, -0.2, 0.9), (2.5, -0.1, 0.9), (3.5, -1.1, 0.9), start]
                read = robot.local_map

                async def blocked():
                    return dict(await read(), occupied=[obstacle])

                robot.local_map = blocked
                result = await agent._return_home(agent.inbox.current)
                self.assertEqual(result['status'], 'completed')
                self.assertEqual(robot.position, home)
                self.assertGreaterEqual(len(robot.routes), 3)
                self.assertNotEqual(robot.routes[0]['target'], home)
                if use_trail:
                    # The earlier anchor is visible but farther away than one leg.
                    expected = tuple((a + b) / 2 for a, b in zip(start, (2.5, -0.1, 0.9)))
                    self.assertLess(math.dist(robot.routes[0]['target'], expected), 1e-6)
                for leg in robot.routes:
                    self.assertLessEqual(leg['direct_m'], agent.mission.max_leg_m)
                    self.assertTrue(agent.mission.contains(leg['target']))
                    self.assertGreaterEqual(
                        segment_distance(obstacle, start, leg['target']), agent.mission.clearance_m
                    )
                    start = leg['target']
                self.assertFalse(agent._return_plan_retry_used)

    async def test_return_without_live_free_evidence_never_dispatches_even_with_a_trail(self):
        agent, robot = await self.bounded_ego_return()
        agent._return_route = [(0, 0, 0.9), (2.5, -2, 0.9), robot.position]
        data = await robot.local_map()
        robot.local_map = AsyncMock(return_value=dict(data, free=[robot.position]))
        with self.assertRaises(UnconfirmedCorridor):
            await agent._return_home(agent.inbox.current)
        self.assertEqual(agent.skills.waypoints_dispatched, 0)
        self.assertEqual(robot.routes, [])

    def test_local_return_detour_respects_rotated_mission_bounds(self):
        frame = MissionFrame((1.0, 2.0, 0.0), math.pi / 2, 1)
        start, home = frame.to_world((2, 0, 0.9)), frame.to_world((0, 0, 0.9))
        free = FreeSpace(
            dict(
                status='ready',
                free_status='ready',
                free_voxel_m=0.2,
                free=[(i / 5, j / 5, 0.9) for i in range(-1, 12) for j in range(7, 24)],
                occupied=[frame.to_world((1, 0, 0.9))],
            )
        )

        def in_bounds(p):
            x, y, z = frame.to_local(p)
            return -0.1 <= x <= 2.1 and -1 <= y <= 0.1 and 0 <= z <= 1.4

        point, _, strategy = free.return_step(
            start, [home], in_bounds=in_bounds, max_leg_m=1.5, clearance_m=0.32, arrival_m=0.08
        )
        self.assertEqual(strategy, 'detour')
        self.assertTrue(in_bounds(point))
        self.assertLess(frame.to_local(point)[1], -0.32)
        self.assertTrue(free.supports_leg(start, point))
        self.assertTrue(free.supports_leg(point, home))

    async def test_long_bounds_rejection_splits_once_and_preserves_aircraft_diagnostics(self):
        agent, robot = await self.bounded_ego_return()
        goal = robot.goal
        attempts = []
        detail = dict(axis_name='z', side='upper', excess_m=0.027, trajectory_id=17)

        async def dispatch(position, yaw):
            attempts.append(position)
            if len(attempts) == 1:
                robot.navigation = dict(
                    id='refused',
                    state='failed',
                    failure_reason='mission_bounds_plan_rejected',
                    rejected_bounds=detail,
                )
                return robot.navigation.copy()
            return await goal(position, yaw)

        robot.goal = dispatch
        result = await agent._return_home(agent.inbox.current)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(attempts[0], attempts[-1])
        self.assertEqual(robot.position, (0, 0, 0.9))
        self.assertGreaterEqual(len(robot.routes), 3)
        self.assertTrue(all(leg['direct_m'] <= agent.mission.max_leg_m for leg in robot.routes))
        events = self.memory.context('SIM', 50)['recent']
        for kind in ('mission_bounds_plan_rejected', 'return_bounds_replan'):
            records = [event['data'] for event in events if event['event'] == kind]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]['rejected_bounds'], detail)
            self.assertEqual(records[0]['goal_id'], 'refused')

    async def test_bounded_segments_recheck_the_map_and_authority_before_dispatch(self):
        for case in ('new_obstacle', 'stale_scan', 'low_battery', 'out_of_bounds', 'mode_change'):
            with self.subTest(case=case):
                agent, robot = await self.bounded_ego_return(radius=2.5)
                read, state = robot.local_map, robot.state
                scans = 0

                async def changing_map():
                    nonlocal scans
                    data = await read()
                    if robot.routes:
                        scans += 1
                        # The next segment has been selected, but has not been submitted.
                        if scans >= 2 and case == 'new_obstacle':
                            data['occupied'] = [robot.position]
                        if scans >= 2 and case == 'stale_scan':
                            data['free_status'] = 'stale'
                    return data

                async def changing_state():
                    data = await state()
                    if scans >= 2:
                        if case == 'mode_change':
                            data['mode'] = 'POSCTL'
                        if case == 'low_battery':
                            data['battery_fraction'] = 0.19
                        if case == 'out_of_bounds':
                            data['position'] = (5.01, 0.0, 0.9)
                    return data

                robot.local_map, robot.state = changing_map, changing_state
                with self.assertRaises(SkillError):
                    await agent._return_home(agent.inbox.current)
                self.assertGreaterEqual(scans, 2)
                self.assertEqual(len(robot.routes), 1)
                self.assertNotEqual(robot.routes[0]['target'], (0, 0, 0.9))

    async def test_segment_preview_uses_measured_distance_and_independent_retry_reserve(self):
        agent, robot = await self.bounded_ego_return()
        target = BoundedReturn('leg', (2.16, -2.473, 0.915), segmented=True)
        state = robot.state

        async def return_battery():
            return dict(await state(), battery_fraction=0.29)

        robot.state = return_battery
        await agent.skills.preview(target)
        with self.assertRaisesRegex(SkillError, 'reserve'):
            await agent.skills.preview(replace(target, retry=True))
        robot.position = (3.68, -2.473, 0.915)
        with self.assertRaisesRegex(SkillError, 'maximum leg'):
            await agent.skills.preview(target)

    async def test_bounded_return_sdk_rejects_expired_or_mismatched_scan_even_if_ready(self):
        agent, robot = await self.bounded_ego_return()
        sdk = object.__new__(SdkRobot)
        data = await robot.local_map()
        state = await robot.state()
        now = state['odom_stamp_s']
        data.update(epoch=f'{robot.localization_session}:1', stamp_s=now, free_stamp_s=now)
        sdk.state, sdk.local_map = AsyncMock(return_value=state), AsyncMock(return_value=data)
        target = BoundedReturn('leg', (2.5, -2.473, 0.915), segmented=True)
        with patch.object(agent.skills, 'robot', sdk):
            await agent.skills.preview(target)
            for change in (dict(stamp_s=now - 1.1), dict(free_stamp_s=now - 0.5), dict(epoch='other:1')):
                sdk.local_map.return_value = {**data, **change}
                with self.assertRaises(SkillError):
                    await agent.skills.preview(target)

    async def test_return_repreviews_when_recovery_candidate_loses_free_space(self):
        spec = InstructionMission.parse({'instruction': 'Move forward and return'})
        scene = RoomScene((-0.6, -1.1, 0.0), (1.6, 1.1, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent(
            [{'skill': 'move', 'offset_m': [0.9, 0, 0]}, {'skill': 'return_home'}], spec=spec, scene=scene
        )
        preview = agent.skills.preview
        rejected = set()

        async def changing_preview(waypoint, **opts):
            if waypoint.id in ('home_leg_1', 'home_rejoin_0') and waypoint.id not in rejected:
                rejected.add(waypoint.id)
                raise UnconfirmedCorridor('free space changed during preview')
            return await preview(waypoint, **opts)

        agent.skills.preview = changing_preview
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(robot.position, robot.home)
        events = self.memory.context('SIM', 50)['recent']
        self.assertTrue(any(event['event'] == 'return_recovery_recheck' for event in events))
        self.assertEqual(len(robot.routes), 2)

    async def test_return_crosses_only_observed_prefix_until_more_of_home_is_visible(self):
        spec = InstructionMission.parse({'instruction': 'Move forward and return'})
        scene = RoomScene((-0.6, -1.1, 0.0), (1.6, 1.1, 1.4), (), None, map_radius_m=2.5)
        steps = [{'skill': 'move', 'offset_m': [0.9, 0, 0]}, {'skill': 'return_home'}]
        agent, robot = self.agent(steps, spec=spec, scene=scene)
        measured_map = robot.local_map

        async def limited_sight():
            local = await measured_map()
            if robot.routes and robot.position[0] > 0.6:
                local['free'] = [point for point in local['free'] if point[0] >= 0.45]
            return local

        robot.local_map = limited_sight
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        self.assertAlmostEqual(robot.routes[1]['target'][0], 0.45)
        self.assertEqual(robot.position, robot.home)

    async def test_arrival_failure_retains_actual_position_for_return(self):
        spec = InstructionMission.parse({'instruction': 'Move forward and return'})
        scene = RoomScene((-0.6, -1, 0), (1.5, 1, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent([], spec=spec, scene=scene)
        measured_state = robot.state
        reported_failure = False

        async def report_failed_arrival():
            nonlocal reported_failure
            state = await measured_state()
            if not reported_failure and state['navigation'].get('state') == 'arrived':
                reported_failure = True
                state['navigation'].update(state='failed', error='arrival rejected')
            return state

        robot.state = report_failed_arrival
        await agent.skills.initialize()
        try:
            await agent.skills.takeoff()
            agent.deadline = asyncio.get_running_loop().time() + 8
            plan = agent.inbox.current
            with self.assertRaisesRegex(SkillError, 'arrival rejected'):
                await agent._navigate_waypoint(plan, Waypoint('outbound', (0.65, 0, 0.95)))
            self.assertAlmostEqual(agent._return_route[-1][0], 0.65)
            returned = await agent._return_home(plan)
            self.assertEqual(returned['status'], 'completed')
        finally:
            await agent.skills.land()
        self.assertEqual(robot.position, robot.home)

    async def test_photo_can_use_a_stable_actual_pose_without_declaring_waypoint_arrival(self):
        spec = InstructionMission.parse({'instruction': 'Move to a photo viewpoint'})
        scene = RoomScene((-0.6, -1, 0), (1.5, 1, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent([], spec=spec, scene=scene)
        measured_state, submit = robot.state, robot.goal

        async def offset_goal(position, yaw, **params):
            return await submit((position[0] - 0.1, *position[1:]), yaw, **params)

        async def wait_for_precision():
            state = await measured_state()
            if state['navigation'].get('state') == 'arrived':
                state['navigation']['state'] = 'executing'
            return state

        robot.goal, robot.state = offset_goal, wait_for_precision
        await agent.skills.initialize()
        try:
            await agent.skills.takeoff()
            agent.deadline = asyncio.get_running_loop().time() + 8
            await agent._navigate_waypoint(
                agent.inbox.current, Waypoint('photo_view', (0.65, 0, 0.95)), view_pose=True
            )
            self.assertAlmostEqual(agent.last_state['position'][0], 0.55)
            self.assertAlmostEqual(agent._return_route[-1][0], 0.55)
            self.assertAlmostEqual(agent.skills._flown_corridors[-1][1][0], 0.55)
            kinds = [event['event'] for event in self.memory.context('SIM', 10)['recent']]
            self.assertIn('view_pose_ready', kinds)
            self.assertNotIn('waypoint_arrived', kinds)
        finally:
            await agent.skills.land()

    async def test_transit_handover_records_actual_passage_and_waits_for_successor(self):
        spec = InstructionMission.parse({'instruction': 'Follow the frontiers'})
        scene = RoomScene((-0.6, -1, 0), (2.0, 1, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent([], spec=spec, scene=scene)
        measured_state = robot.state
        reads = 0
        passed = []

        async def state():
            nonlocal reads
            if robot.navigation.get('id') == 'next':
                reads += 1
                if reads > 1:
                    robot.position = (1.20, 0, 0.95)
                    robot.navigation['state'] = 'arrived'
            return await measured_state()

        async def goal(position, yaw, *, arrival_mode):
            self.assertEqual(arrival_mode, 'transit')
            robot.position = (0.4, 0, 0.95)
            robot.navigation = {'id': 'first', 'state': 'executing'}
            return {'id': 'first', 'arrival_mode': arrival_mode}

        async def validate(candidate, earlier):
            return WaypointPreview(candidate.offset, 0, 'ready', None, robot.position), {'epoch': 1}

        async def queue(preview, context, expected_goal_id):
            self.assertEqual(expected_goal_id, 'first')
            robot.position = (0.51, 0, 0.95)
            robot.navigation = {'id': 'next', 'state': 'executing', 'previous_goal_id': 'first'}
            return {'id': 'next', 'arrival_mode': 'transit'}

        async def lookahead(waypoint, state):
            return (Waypoint('frontier_b', (1.30, 0, 0.95)), {}) if waypoint.id == 'frontier_a' else None

        robot.state, robot.goal, robot.queue_transit_goal = state, goal, queue
        agent.skills.validate_transit_successor = validate
        await agent.skills.initialize()
        try:
            await agent.skills.takeoff()
            agent.deadline = asyncio.get_running_loop().time() + 5
            await agent._navigate_waypoint(
                agent.inbox.current,
                Waypoint('frontier_a', (0.65, 0, 0.95)),
                transit=True,
                lookahead=lookahead,
                on_handover=lambda _, s: passed.append(s['position']),
            )
            self.assertEqual(passed, [[0.51, 0, 0.95]])
            self.assertEqual(agent.last_state['position'], [1.20, 0, 0.95])
            self.assertEqual(agent._return_route[-1], (1.20, 0, 0.95))
            events = self.memory.context('SIM', 20)['recent']
            self.assertEqual(
                [e['data']['waypoint'] for e in events if e['event'] == 'waypoint_passed'], ['frontier_a']
            )
            self.assertEqual(
                [e['data']['waypoint'] for e in events if e['event'] == 'waypoint_arrived'], ['frontier_b']
            )
        finally:
            await agent.skills.land()

    async def test_transit_return_and_verified_corridor_keep_the_physical_height_datum(self):
        spec = InstructionMission.parse({'instruction': 'Move forward and return'})
        scene = RoomScene((-0.6, -1, 0), (1.5, 1, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent([], spec=spec, scene=scene)
        await agent.skills.initialize()
        await agent.skills.takeoff()
        measured_state, submit = robot.state, robot.goal
        reference = dict(
            source='vision', ready=True, frame='world', epoch=agent.skills.frame.epoch, ground_z_m=0.0
        )
        agent.skills.height_reference = reference

        async def biased_state():
            state = await measured_state()
            state['height_reference'] = dict(reference, height_m=state['position'][2])
            state['position'] = [*state['position'][:2], state['position'][2] + 0.1]
            return state

        async def transit_goal(position, yaw, *, arrival_mode=None):
            return await submit(position, yaw)

        robot.state, robot.goal = biased_state, transit_goal
        try:
            agent.deadline = asyncio.get_running_loop().time() + 8
            plan = agent.inbox.current
            await agent._navigate_waypoint(plan, Waypoint('outbound', (0.65, 0, 0.95)), transit=True)
            self.assertAlmostEqual(agent.last_state['position'][2], 1.05)
            self.assertEqual(agent._return_route[-1], (0.65, 0.0, 0.95))
            self.assertAlmostEqual(agent.skills._flown_corridors[-1][1][2], 0.95)
            agent._record_frontier_passage(Waypoint('passed', (0.65, 0, 0.95)), agent.last_state)
            self.assertAlmostEqual(agent._return_route[-1][2], 0.95)
            result = await agent._return_home(plan)
            self.assertEqual(result['status'], 'completed')
        finally:
            await agent.skills.land()

    async def test_continuous_transit_candidates_leave_tracking_margin_at_the_task_boundary(self):
        scene = RoomScene((-0.6, -1, 0), (3.4, 1, 1.4), (), None, map_radius_m=2.5)
        spec = InstructionMission.parse(
            {
                'instruction': 'Follow the frontiers',
                'bounds': {'min_m': [-0.4, -0.6, 0], 'max_m': [2.6, 0.6, 1.4]},
                'exploration': {'strategy': 'frontier'},
            }
        )
        robot = RoomRobot(spec, scene=scene)
        robot.position = (1.95, 0, 0.95)
        frame = MissionFrame((0, 0, 0), 0, 1)
        local_map, state = await robot.local_map(), await robot.state()
        plain, inset = {}, {}
        for trace, margin in ((plain, 0.0), (inset, 0.20)):
            ExplorationMap(spec).candidates(
                frame, state, local_map, continuous=True, trace=trace, endpoint_margin_m=margin
            )
        self.assertTrue(any(x == 2.6 and y == 0 for x, y, _ in plain['grid']))
        self.assertTrue(any(abs(x - 2.4) < 1e-8 and y == 0 for x, y, _ in inset['grid']))
        self.assertFalse(any(x == 2.6 and y == 0 for x, y, _ in inset['grid']))

    async def test_photo_approach_uses_the_subject_bearing_before_saving(self):
        spec = InstructionMission.parse(
            {
                'instruction': 'Fly near a tree and photograph the whole tree',
                'exploration': {'spacing_m': 1.4, 'max_leg_m': 1.5},
            }
        )
        scene = RoomScene((-1.5, -1.5, 0.0), (2.0, 1.5, 1.4), (), None, map_radius_m=2.5)
        steps = [
            {'skill': 'photograph_object', 'object': 'green tree', 'approach': True},
            {'skill': 'return_home'},
        ]
        agent, robot = self.agent(steps, spec=spec, scene=scene)

        async def frame_object(target, observation, required_text='', approach=False):
            self.assertTrue(approach)
            if observation.pose[0] >= 0.55:
                return Detection(True, (410, 225, 590, 635), 'whole tree')
            return Detection(True, (460, 330, 540, 610), 'whole tree, first view')

        agent.model.frame_object = frame_object
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        self.assertTrue(result['captures'][0]['approach_requested'])
        self.assertGreater(result['captures'][0]['relative_extent'], 1.15)
        self.assertEqual(result['captures'][0]['approach_range_source'], 'visual_estimate')
        self.assertAlmostEqual(result['captures'][0]['subject_range_m'], 1.4, places=1)
        self.assertIn('first_view_image', result['captures'][0])
        self.assertGreaterEqual(result['captures'][0]['observer_pose_m'][0], 0.55)
        self.assertTrue(result['captures'][0]['waypoint'].startswith('photo_approach_'))
        self.assertEqual(agent.exploration.cell(tuple(result['captures'][0]['observer_pose_m'])), (0, 0))
        self.assertEqual(robot.position, robot.home)

    async def test_photo_target_seen_before_occlusion_clears_initial_rear_scan(self):
        spec = InstructionMission.parse(
            {'instruction': 'Approach a tree and take a photo', 'exploration': {'max_actions': 8}}
        )
        scene = RoomScene((-1.5, -1.5, 0), (2.0, 1.5, 1.4), (), None, map_radius_m=2.5)
        agent, _ = self.agent(
            [{'skill': 'photograph_object', 'object': 'green tree', 'approach': True}], spec=spec, scene=scene
        )
        poses = []

        async def frame_object(target, observation, required_text='', approach=False):
            poses.append(observation.pose)
            if observation.pose[0] < 0.2 and len(poses) == 1:
                return Detection(True, (460, 330, 540, 610))
            return Detection(False)

        agent.model.frame_object = frame_object
        await asyncio.wait_for(agent.run(), 10)
        self.assertGreater(poses[1][0], 0.4)
        events = self.memory.context('SIM', 100)['recent']
        self.assertNotIn('rear_view_requested', [event['event'] for event in events])

    async def test_confirmed_target_with_no_approach_never_resumes_general_exploration(self):
        agent, robot = self.agent(
            [
                {'skill': 'photograph_object', 'object': 'green tree', 'approach': True},
                {'skill': 'return_home'},
                {'skill': 'land'},
            ]
        )
        agent.model.frame_object = AsyncMock(return_value=Detection(True, (420, 200, 580, 700)))
        with (
            patch.object(ExplorationMap, 'subject_view', return_value=None) as approach,
            patch.object(
                ExplorationMap, 'candidates', side_effect=AssertionError('lost target lock')
            ) as views,
        ):
            result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(approach.call_count, 3)
        views.assert_not_called()
        self.assertEqual(result['results'][0]['reason'], 'confirmed_target_approach_unavailable')
        self.assertTrue(result['results'][0]['target_confirmed'])
        self.assertEqual(robot.position, robot.home)
        self.assertFalse(robot.armed)

    async def test_confirmed_target_retries_temporary_path_rejection_before_photograph(self):
        scene = RoomScene((-1.5, -1.5, 0), (2, 1.5, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent(
            [
                {'skill': 'photograph_object', 'object': 'green tree', 'approach': True},
                {'skill': 'return_home'},
            ],
            scene=scene,
        )

        async def detect(_target, observation, **kwargs):
            box = (410, 225, 590, 635) if observation.pose[0] >= 0.55 else (460, 330, 540, 610)
            return Detection(True, box)

        agent.model.frame_object = detect
        original = ExplorationMap.subject_view
        attempts = 0

        def temporary_rejection(exploration, *args, **kwargs):
            nonlocal attempts
            attempts += 1
            return None if attempts <= 2 else original(exploration, *args, **kwargs)

        with (
            patch.object(ExplorationMap, 'subject_view', temporary_rejection),
            patch.object(ExplorationMap, 'candidates', side_effect=AssertionError('unrelated view')),
        ):
            result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(len(result['captures']), 1)
        self.assertEqual(robot.position, robot.home)

    async def test_confirmed_target_navigation_rejections_do_not_fall_back_to_frontiers(self):
        scene = RoomScene((-1.5, -1.5, 0), (2, 1.5, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent(
            [
                {'skill': 'find', 'object': 'green tree', 'approach': True},
                {'skill': 'return_home'},
                {'skill': 'land'},
            ],
            scene=scene,
        )
        agent.model.detect = AsyncMock(return_value=Detection(True, (420, 200, 580, 700)))
        with (
            patch.object(
                agent, '_navigate_view', AsyncMock(side_effect=UnconfirmedCorridor('fresh scan gap'))
            ) as nav,
            patch.object(ExplorationMap, 'candidates', side_effect=AssertionError('unrelated view')),
        ):
            result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(nav.await_count, 3)
        self.assertEqual(result['results'][0]['reason'], 'confirmed_target_approach_unavailable')
        self.assertFalse(robot.armed)

    async def test_confirmed_target_lost_after_motion_only_rechecks_in_place_then_returns(self):
        scene = RoomScene((-1.5, -1.5, 0), (2, 1.5, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent(
            [
                {'skill': 'photograph_object', 'object': 'green tree', 'approach': True},
                {'skill': 'return_home'},
                {'skill': 'land'},
            ],
            scene=scene,
        )

        async def detect(_target, observation, **kwargs):
            return Detection(
                observation.pose[0] < 0.2, (460, 330, 540, 610) if observation.pose[0] < 0.2 else None
            )

        agent.model.frame_object = detect
        with patch.object(ExplorationMap, 'candidates', side_effect=AssertionError('unrelated view')):
            result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['results'][0]['reason'], 'confirmed_target_not_reacquired')
        events = self.memory.context('SIM', 1000)['recent']
        self.assertEqual(sum(e['event'] == 'approach_target_reacquire' for e in events), 2)
        submitted = [e['data']['waypoint'] for e in events if e['event'] == 'waypoint_submitted']
        self.assertTrue(all(p.startswith(('photo_approach_', 'home_')) for p in submitted), submitted)
        self.assertEqual(robot.position, robot.home)
        self.assertFalse(robot.armed)

    async def test_uncertain_range_rechecks_stereo_before_sending_another_leg(self):
        agent, robot = self.agent(
            [{'skill': 'photograph_object', 'object': 'sign', 'approach': True}],
            spec=replace(mission(), photo_range_source='auto'),
        )
        camera = robot.camera

        async def stereo():
            image, meta = await camera()
            depth = 2900 if agent.model.frame_object.await_count == 0 else 2500
            return image, dict(
                meta,
                depth_source='stereo',
                depth_status='ready',
                depth_rgb_intrinsics=[700, 700, 640, 360],
                width=1280,
                height=720,
                aligned_depth_mm=[[depth] * 64 for _ in range(36)],
            )

        robot.camera = stereo
        agent.model.frame_object = AsyncMock(return_value=Detection(True, (400, 420, 600, 580)))
        with patch.object(agent, '_navigate_waypoint', side_effect=AssertionError('unexpected movement')):
            result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(result['captures'][0]['subject_depth_m'], 2.5)
        events = self.memory.context('SIM', 100)['recent']
        checks = [e['data']['accepted'] for e in events if e['event'] == 'photo_distance_checked']
        self.assertEqual(checks, [False, True])
        self.assertEqual(sum(e['event'] == 'photo_range_recheck' for e in events), 1)

    async def test_final_rejection_does_not_authorize_another_approach_or_a_photo(self):
        agent, _ = self.agent(
            [{'skill': 'photograph_object', 'object': 'sign', 'approach': True}],
            spec=replace(mission(), photo_range_source='aligned_depth'),
        )
        camera = agent.skills.robot.camera

        async def depth():
            image, meta = await camera()
            return image, dict(meta, aligned_depth_mm=[[2000] * 64 for _ in range(36)])

        agent.skills.robot.camera = depth
        agent.model.frame_object = AsyncMock(return_value=Detection(True, (400, 420, 600, 580)))
        with (
            patch.object(agent, '_final_check', AsyncMock(return_value=False)) as verify,
            patch.object(agent, '_navigate_waypoint', side_effect=AssertionError('unexpected movement')),
        ):
            result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(verify.await_count, 2)
        self.assertEqual(result['results'][0]['reason'], 'final_verification_failed')
        self.assertEqual(result['captures'], [])

    def test_subject_approach_reports_clearance_rejection_without_reducing_margin(self):
        spec = replace(mission(), clearance_m=0.70, require_observed_free=False)
        frame = MissionFrame((0, 0, 0), 0, 0)
        state = {'position': [0, 0, 0.95], 'odom_frame': 'world'}
        local = {'status': 'ready', 'frame_id': 'world', 'occupied': [[0.65, 0, 0.95]]}
        checks = {}
        view = ExplorationMap(spec).subject_view(
            frame, state, local, 0, retreat=False, waypoint_id='approach', height_m=0.95, diagnostics=checks
        )
        self.assertIsNone(view)
        self.assertEqual(checks['clearance_m'], 0.70)
        self.assertTrue(checks['candidates'])
        self.assertTrue(all(c['reason'] == 'occupied_clearance' for c in checks['candidates']))

    async def test_yaw_only_turn_uses_current_pose_with_sdk_velocity_status(self):
        agent, robot = self.agent([{'skill': 'move', 'yaw_deg': 35}])
        state = robot.state
        goal = robot.goal
        rejected = False

        async def with_velocity_status():
            return {**await state(), 'velocity': {'active': False}}

        async def busy_once(*args, **kwargs):
            nonlocal rejected
            if kwargs.get('turn_only') and not rejected:
                rejected = True
                raise TurnNotSettled('still settling at turn submission')
            return await goal(*args, **kwargs)

        robot.state, robot.goal = with_velocity_status, busy_once
        result = await asyncio.wait_for(agent.run(), 8)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(robot.routes[0]['direct_m'], 0)
        self.assertTrue(
            any(event['event'] == 'turn_wait_retry' for event in self.memory.context('SIM', 10)['recent'])
        )

    async def test_invalid_instruction_and_stale_map_block_before_motion(self):
        agent, robot = self.agent([{'skill': 'move', 'offset_m': [20, 0, 0]}])
        self.assertEqual((await agent.run())['status'], 'blocked')
        self.assertFalse(robot.jobs)

    async def test_fresh_moving_observation_replaces_the_active_waypoint(self):
        await self.check_visual_goal_replacement()

    async def test_open_vocabulary_replaces_waypoint_only_after_two_distinct_frames(self):
        await self.check_visual_goal_replacement(open_vocabulary=True, repeated_stamp=True)
        await self.check_visual_goal_replacement(open_vocabulary=True)

    async def test_fresh_visual_proposal_can_retry_after_a_transient_corridor_rejection(self):
        await self.check_visual_goal_replacement(open_vocabulary=True, reject_first=True)

    async def check_visual_goal_replacement(
        self, *, open_vocabulary=False, repeated_stamp=False, reject_first=False
    ):
        spec = InstructionMission.parse({'instruction': 'Photograph a tree'})
        scene = RoomScene((-1.6, -1.6, 0), (2, 2, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent([], spec=spec, scene=scene)
        robot.step_s = 0.22 if reject_first else 0.035
        agent.skills.profile = replace(agent.skills.profile, allowed_backends=frozenset({'ego_planner'}))
        state, camera, start = robot.state, robot.camera, robot.goal
        replaced = []
        camera_stamp = None
        detected_stamps = set()
        rejected = False
        preview = agent.skills.preview

        async def preview_visual(waypoint, **options):
            nonlocal rejected
            if reject_first and waypoint.id == 'outbound_visual' and not rejected:
                rejected = True
                raise UnconfirmedCorridor('first visual proposal has no confirmed corridor')
            return await preview(waypoint, **options)

        class Detector:
            async def detect(self, target, observation):
                detected_stamps.add(observation.camera_stamp)
                return (ObjectCandidate('tree', 0.8, (440, 250, 560, 550)),)

        if open_vocabulary:
            agent.open_detector = Detector()

        async def ego_state():
            return {**await state(), 'backend': 'ego_planner'}

        async def stamped_camera():
            nonlocal camera_stamp
            jpeg, meta = await camera()
            if camera_stamp is None or not repeated_stamp:
                camera_stamp = meta['stamp']
            return jpeg, {
                **meta,
                'stamp': camera_stamp,
                'stamp_s': camera_stamp,
                'capture_pose': {
                    'position': robot.position,
                    'heading': robot.heading,
                    'frame': 'world',
                    'epoch': 1,
                },
            }

        async def replace_goal(position, yaw, observation, expected_goal_id):
            self.assertEqual(robot.navigation['id'], expected_goal_id)
            self.assertEqual(robot.navigation['state'], 'executing')
            self.assertGreater(robot.position[1], 0.12)
            self.assertEqual(observation.epoch, 1)
            if open_vocabulary:
                self.assertGreaterEqual(len(detected_stamps), 2)
            replaced.append(expected_goal_id)
            return await start(position, yaw)

        async def detect(_target, _observation):
            return Detection(True, (440, 250, 560, 550))

        robot.state, robot.camera, robot.replace_goal = ego_state, stamped_camera, replace_goal
        agent.skills.preview = preview_visual
        await agent.skills.initialize()
        await agent.skills.takeoff()
        try:
            agent.last_state = await agent.skills.get_state()
            agent.deadline = asyncio.get_running_loop().time() + 8
            view = CandidateView(Waypoint('outbound', (0, 0.95, 0.95)), 0.95, None, (0, 1))
            step = Step('photograph_object', 'tree', approach=True)
            await agent._navigate_view(agent.inbox.current, view, step, detect)
            self.assertEqual(len(replaced), 0 if repeated_stamp else 1)
            self.assertEqual(rejected, reject_first)
            if not repeated_stamp:
                self.assertGreater(robot.position[0], 0.4)
                self.assertTrue(
                    any(
                        e['event'] == 'in_flight_goal_replaced'
                        for e in self.memory.context('SIM', 10)['recent']
                    )
                )
        finally:
            await agent.skills.land()

    async def test_open_vocabulary_uses_a_candidate_box_and_periodically_checks_misses(self):
        agent, _ = self.agent([])
        await agent.skills.initialize()
        observation = await agent.skills.observe()
        calls = []

        class Detector:
            hit = True

            async def detect(self, target, observation):
                if self.hit:
                    return (ObjectCandidate('artificial tree', 0.72, (250, 180, 650, 790)),)
                return ()

        async def verify(target, observation, required_text='', approach=False, *, suggested_box=None):
            calls.append(suggested_box)
            return Detection(bool(suggested_box), suggested_box)

        agent.open_detector = Detector()
        agent.model.frame_object = verify
        result = await agent._frame_photo('tree', observation, required_text='', approach=True)
        self.assertTrue(result.confirmed)
        self.assertEqual(calls, [(250, 180, 650, 790)])
        agent.open_detector.hit = False
        for index in range(4):
            frame = replace(observation, jpeg=observation.jpeg + bytes([index]))
            await agent._frame_photo('tree', frame, required_text='', approach=True)
            await agent._frame_photo('tree', frame, required_text='', approach=True)
        self.assertEqual(calls, [(250, 180, 650, 790), None, None])

    async def test_open_vocabulary_tries_a_distinct_box_and_keeps_background_misses_cheap(self):
        agent, _ = self.agent([])
        await agent.skills.initialize()
        observation = await agent.skills.observe()
        decoy = ObjectCandidate('tree', 0.8, (30, 30, 300, 500))
        duplicate = ObjectCandidate('artificial tree', 0.7, (35, 35, 305, 500))
        target = ObjectCandidate('tree', 0.6, (550, 150, 800, 900))
        detector = OpenVocabularyDetector(
            {'model_path': 'unused', 'queries': {'tree': ['tree', 'artificial tree']}}
        )
        detector._detect = lambda _jpeg, _queries: (decoy, duplicate, target)
        agent.open_detector = detector
        calls = []

        async def verify(_target, _observation, *, suggested_box=None):
            calls.append(suggested_box)
            return Detection(suggested_box == target.box, suggested_box)

        agent.model.detect = verify
        result = await agent._detect_target('tree', observation)
        self.assertTrue(result.confirmed)
        self.assertEqual(calls, [decoy.box, target.box])

        async def photo_verify(
            _target, _observation, required_text='', approach=False, *, suggested_box=None
        ):
            return await verify(_target, _observation, suggested_box=suggested_box)

        agent.model.frame_object = photo_verify
        result = await agent._frame_photo(
            'sign', observation, required_text='exact text', approach=True, index_only=True
        )
        self.assertTrue(result.uncertain)
        self.assertEqual(calls, [decoy.box, target.box])
        await agent._frame_photo('sign', observation, required_text='exact text', approach=True)
        self.assertEqual(calls, [decoy.box, target.box, None])

    async def test_unbounded_search_requires_observed_free_space_before_takeoff(self):
        spec = InstructionMission.parse({'instruction': 'Find a water bottle'})
        agent, robot = self.agent(
            [{'skill': 'takeoff'}, {'skill': 'find', 'object': 'water bottle'}], spec=spec
        )

        async def occupied_only():
            return {'status': 'ready', 'frame_id': 'world', 'occupied': []}

        robot.local_map = occupied_only
        result = await agent.run()
        self.assertTrue(spec.map_limited)
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('observed free space', result['error'])
        self.assertFalse(robot.jobs)

    async def test_target_photos_are_saved_in_order_and_keep_the_exact_sign_text(self):
        text = (
            '飞到一颗绿色的树旁边，拍到整个树，再飞到一颗红色的树旁边，拍到整个树，'
            '再找到一个写着我在国新院很想你的牌子，拍到整个牌子，最后返回起点'
        )
        steps = await InternVL('unused').compile_instruction(text)
        self.assertEqual([step.get('approach') for step in steps['steps'][:2]], [True, True])
        for step in steps['steps'][:2]:
            step['approach'] = False  # This fixture only tests photo order and storage.
        agent, robot = self.agent(steps['steps'])

        async def frame_object(target, observation, required_text='', approach=False):
            return Detection(True, (200, 180, 700, 780), required_text or target)

        agent.model.frame_object = frame_object
        result = await asyncio.wait_for(agent.run(), 12)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(
            [photo['target'] for photo in result['captures']], ['一颗绿色的树', '一颗红色的树', 'a sign']
        )
        self.assertEqual(result['captures'][-1]['visual_check'], '我在国新院很想你')
        for photo in result['captures']:
            saved = self.memory.directory / photo['file']
            self.assertEqual(saved.parent.name, 'photos')
            original = self.memory.directory / 'observations' / (photo['image'] + '.jpg')
            self.assertEqual(saved.read_bytes(), original.read_bytes())
        self.assertEqual(robot.position, robot.home)

    async def test_auto_range_uses_sparse_stereo_then_visual_fallback(self):
        spec = InstructionMission.parse({'instruction': 'Find tree', 'photo_range_source': 'auto'})
        agent, _ = self.agent([], spec=spec)
        await agent.skills.initialize()
        step = Step('photograph_object', 'tree', approach=True)
        grid = [[0] * 64 for _ in range(36)]
        for row in (16, 18, 20):
            for col in (30, 31, 32):
                grid[row][col] = 2200
        meta = dict(
            aligned_depth_mm=grid,
            depth_source='stereo',
            depth_status='ready',
            width=1280,
            height=720,
            depth_rgb_intrinsics=[700, 700, 640, 360],
        )
        obs = Observation(b'', meta, (0, 0, 1), 0, 1, 0)
        box = (420, 350, 580, 650)
        self.assertEqual(obs.subject_depth_m(box), 2.2)
        base = dict(
            observer_pose_m=obs.pose,
            heading_rad=0,
            odom_epoch=1,
            observed_at_s=1,
            box_1000=box,
            image='first',
            subject_depth_m=obs.subject_depth_m(box),
            depth_source='stereo',
        )
        agent.evidence = [base]
        self.assertTrue(agent._subject_is_ready(agent.inbox.current, step, 0))
        self.assertEqual(agent._photo_ranges[0].source, 'stereo')
        meta['depth_status'] = 'no_capture_pitch'
        self.assertIsNone(obs.subject_depth_m(box))
        agent.evidence = [
            {
                **base,
                'image': 'later',
                'observer_pose_m': (0.6, 0, 1),
                'box_1000': (390, 290, 610, 710),
                'subject_depth_m': None,
            }
        ]
        self.assertTrue(agent._subject_is_ready(agent.inbox.current, step, 0))
        self.assertEqual(agent._photo_ranges[0].source, 'visual_estimate')

    async def test_range_photo_requires_measured_in_band_depth(self):
        spec = InstructionMission.parse(
            {'instruction': 'Take a tree photo from 1–2 m', 'photo_distance_m': [1, 2]}
        )
        scene = RoomScene((-1.5, -1.5, 0), (2, 1.5, 1.4), (), None, map_radius_m=2.5)
        steps = [
            {'skill': 'photograph_object', 'object': 'green tree', 'approach': True},
            {'skill': 'return_home'},
        ]
        agent, robot = self.agent(steps, spec=spec, scene=scene)
        camera = robot.camera

        async def camera_with_depth():
            image, meta = await camera()
            depth = 1550 if robot.position[0] >= 0.55 else 2800
            return image, {**meta, 'aligned_depth_mm': [[depth] * 36 for _ in range(32)]}

        async def frame_object(target, observation, required_text='', approach=False):
            return Detection(True, (400, 300, 600, 650), 'complete tree')

        robot.camera = camera_with_depth
        agent.model.frame_object = frame_object
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['captures'][0]['subject_depth_m'], 1.55)
        self.assertGreaterEqual(result['captures'][0]['observer_pose_m'][0], 0.55)

    async def test_find_and_approach_resolves_target_before_hover_and_landing(self):
        text = 'Find a red tree, then fly close to it, then hover for 0.1 seconds, and land.'
        program = await InternVL('unused').compile_instruction(text)
        self.assertEqual(program['steps'][0], {'skill': 'find', 'object': 'a red tree', 'approach': True})
        spec = InstructionMission.parse({'instruction': text, 'photo_distance_m': [1, 2]})
        scene = RoomScene((-1.5, -1.5, 0), (2, 1.5, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent(program['steps'], spec=spec, scene=scene)
        camera = robot.camera

        async def camera_with_depth():
            image, meta = await camera()
            depth = 1550 if robot.position[0] >= 0.55 else 2800
            return image, {**meta, 'aligned_depth_mm': [[depth] * 36 for _ in range(32)]}

        async def detect(target, observation):
            return Detection(True, (400, 300, 600, 650), target)

        robot.camera = camera_with_depth
        agent.model.detect = detect
        result = await asyncio.wait_for(agent.run(), 12)
        self.assertEqual([step['status'] for step in result['results']], ['found', 'completed', 'completed'])
        self.assertEqual(result['results'][0]['subject_range_m'], 1.55)
        self.assertGreaterEqual(result['results'][1]['state']['position'][0], 0.55)
        self.assertFalse(robot.airborne)

    def test_photo_range_rejects_a_larger_image_of_a_still_distant_tree(self):
        reference = {
            'observer_pose_m': (0, 0, 0.95),
            'heading_rad': 0,
            'odom_epoch': 1,
            'box_1000': (466, 97, 534, 341),
        }
        later = {**reference, 'observer_pose_m': (1.414, 0, 0.95), 'box_1000': (460, 82, 540, 369)}
        measured = estimate_photo_range(reference, later, 72)
        self.assertIsNotNone(measured)
        self.assertGreater(measured.lower_m, 2)
        self.assertFalse(measured.within((1, 2)))
        self.assertIsNone(estimate_photo_range(reference, {**later, 'odom_epoch': 2}, 72))

    async def test_photo_range_uses_a_separate_reference_after_camera_pitch_changes(self):
        agent, _ = self.agent([])
        await agent.skills.initialize()
        step = Step('photograph_object', 'tree', approach=True)
        plan = agent.inbox.current
        base = {
            'observer_pose_m': (0, 0, 0.95),
            'heading_rad': 0,
            'odom_epoch': 1,
            'gimbal_pitch_rad': 0.35,
            'box_1000': (450, 200, 550, 480),
            'image': 'first',
            'observed_at_s': 1,
        }
        tilted = {**base, 'observer_pose_m': (0.5, 0, 0.95), 'gimbal_pitch_rad': 0.175, 'image': 'tilted'}
        later = {
            **tilted,
            'observer_pose_m': (1.15, 0, 0.95),
            'box_1000': (420, 200, 580, 610),
            'image': 'later',
        }
        for frame in (base, tilted):
            agent.evidence = [frame]
            self.assertFalse(agent._subject_is_ready(plan, step, 0))
        agent.evidence = [later]
        self.assertTrue(agent._subject_is_ready(plan, step, 0))
        self.assertEqual(
            self.memory.context('SIM', 1)['recent'][0]['data']['range_reference_image'], 'tilted'
        )

    async def test_photo_range_reestablishes_the_baseline_after_a_detour(self):
        agent, _ = self.agent([])
        await agent.skills.initialize()
        step = Step('photograph_object', 'tree', approach=True)
        plan = agent.inbox.current
        first = {
            'observer_pose_m': (0, 0, 0.95),
            'heading_rad': 0.0,
            'odom_epoch': 1,
            'box_1000': (450, 220, 550, 490),
            'image': 'first',
            'observed_at_s': 1,
        }
        detour = {
            **first,
            'observer_pose_m': (0, 2, 0.95),
            'heading_rad': 1.5708,
            'image': 'detour',
            'observed_at_s': 2,
        }
        later = {
            **detour,
            'observer_pose_m': (0, 3.5, 0.95),
            'box_1000': (450, 200, 550, 740),
            'image': 'later',
            'observed_at_s': 3,
        }
        for frame in (first, detour):
            agent.evidence = [frame]
            self.assertFalse(agent._subject_is_ready(plan, step, 0))
        agent.evidence = [later]
        self.assertTrue(agent._subject_is_ready(plan, step, 0))
        self.assertEqual(agent._photo_references[0]['image'], 'first')
        self.assertEqual(
            self.memory.context('SIM', 1)['recent'][0]['data']['range_reference_image'], 'detour'
        )

    def test_large_subject_limits_the_next_photo_approach_leg(self):
        measured = PhotoRange(3.26, 3.02, 3.53, 'visual_estimate')
        box = (306, 212, 402, 873)
        self.assertAlmostEqual(photo_approach_distance(measured, (1, 2), box, retreat=False), 0.586, places=3)
        distant = PhotoRange(6.0, 5.0, 7.0, 'visual_estimate')
        self.assertEqual(photo_approach_distance(distant, (1, 2), (440, 300, 560, 650), retreat=False), 1.5)

    async def test_new_photo_target_revisits_an_earlier_view_from_semantic_memory(self):
        spec = InstructionMission.parse({'instruction': 'Find several photo targets'})
        scene = RoomScene((-1.1, -1.1, 0), (2.5, 1.1, 1.4), (), None, map_radius_m=2.5)
        steps = [
            {'skill': 'photograph_object', 'object': 'tree', 'approach': True},
            {'skill': 'move', 'offset_m': [0.6, 0, 0]},
            {'skill': 'photograph_object', 'object': 'a sign', 'required_text': '我在国新院很想你'},
        ]
        agent, robot = self.agent(steps, spec=spec, scene=scene)

        async def frame_object(target, observation, required_text='', approach=False):
            if target == 'a sign' and observation.pose[0] > 0.1:
                return Detection(False)
            if target == 'tree' and observation.pose[0] < 0.55:
                return Detection(True, (450, 350, 550, 630), 'whole tree, first view')
            if target == 'tree':
                return Detection(True, (410, 225, 590, 635), 'whole tree')
            return Detection(True, (250, 200, 750, 690), required_text or target)

        agent.model.frame_object = frame_object
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        events = self.memory.context('SIM', 50)['recent']
        indexed = next(event for event in events if event['event'] == 'semantic_sighting_indexed')
        recalled = next(event for event in events if event['event'] == 'target_recalled')
        self.assertEqual(recalled['data']['target'], '我在国新院很想你')
        self.assertLess(indexed['seq'], recalled['seq'])
        self.assertFalse(
            any(event['event'] == 'view_selected' and event['seq'] > recalled['seq'] for event in events)
        )
        self.assertAlmostEqual(result['captures'][-1]['observer_pose_m'][0], 0.0)

    async def test_sign_camera_looks_behind_before_resuming_translation(self):
        agent, robot = self.agent(
            [
                {'skill': 'photograph_object', 'object': 'a sign', 'required_text': 'exact text'},
                {'skill': 'return_home'},
            ]
        )

        async def frame_object(target, observation, required_text='', approach=False):
            if abs(observation.heading) > 2.8:
                return Detection(True, (380, 290, 620, 480), required_text)
            return Detection(False)

        agent.model.frame_object = frame_object
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['captures'][0]['visual_check'], 'exact text')
        self.assertAlmostEqual(abs(robot.routes[0]['yaw']), 3.14159, places=4)
        self.assertEqual(robot.routes[0]['path_m'], 0)

    async def test_find_checks_behind_and_requires_two_fresh_frames(self):
        agent, robot = self.agent([{'skill': 'find', 'object': 'water bottle'}])

        async def detect(target, observation):
            return (
                Detection(True, (410, 260, 620, 450)) if abs(observation.heading) > 2.8 else Detection(False)
            )

        agent.model.detect = detect
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'found')
        self.assertEqual(len({frame['camera_stamp_s'] for frame in result['results'][0]['evidence']}), 2)
        self.assertAlmostEqual(abs(robot.routes[0]['yaw']), 3.14159, places=4)
        self.assertEqual(robot.routes[0]['path_m'], 0)

    async def test_clipped_sign_sighting_is_revisited_without_passing_text_verification(self):
        await self.check_clipped_target_revisit('a sign', 'exact text')

    async def test_clipped_crate_uses_the_same_revisit_without_a_text_requirement(self):
        await self.check_clipped_target_revisit('blue crate', '')

    async def check_clipped_target_revisit(self, target_name, text):
        steps = [
            {'skill': 'photograph_object', 'object': 'tree'},
            {'skill': 'move', 'offset_m': [0.6, 0, 0]},
            {
                'skill': 'photograph_object',
                'object': target_name,
                **({'required_text': text} if text else {}),
            },
        ]
        scene = RoomScene((-1.1, -1.1, 0), (2.5, 1.1, 1.4), (), None, map_radius_m=2.5)
        agent, _ = self.agent(steps, scene=scene)
        clipped = (898, 256, 999, 346)
        whole = (410, 260, 630, 450)

        class Detector:
            async def detect(self, target, observation):
                box = clipped if target == target_name and abs(observation.heading) < 0.1 else whole
                return (ObjectCandidate(target, 0.274, box),)

        async def frame_object(target, observation, required_text='', approach=False, *, suggested_box=None):
            return Detection(
                suggested_box == whole, suggested_box, required_text if suggested_box == whole else ''
            )

        agent.open_detector = Detector()
        agent.model.frame_object = frame_object
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        events = self.memory.context('SIM', 50)['recent']
        recalled = next(event['data'] for event in events if event['event'] == 'target_recalled')
        self.assertFalse(recalled['confirmed'])
        self.assertLess(recalled['bearing_deg'], -40)
        self.assertEqual(result['captures'][-1]['visual_check'], text)
        self.assertNotEqual(result['captures'][-1]['image'], recalled['image'])

    async def test_instruction_extracts_requested_text_from_non_sign_objects(self):
        model = InternVL('unused')
        crate = (await model.compile_instruction('找到一个印有「A12」的纸箱，拍到整个纸箱'))['steps'][0]
        bottle = (await model.compile_instruction('Find the bottle labeled "WATER"'))['steps'][0]
        self.assertEqual(
            (crate['skill'], crate['object'], crate['required_text']), ('photograph_object', '纸箱', 'A12')
        )
        self.assertEqual(
            (bottle['skill'], bottle['object'], bottle['required_text']), ('find', 'the bottle', 'WATER')
        )

    async def test_photo_instruction_distinguishes_recognizable_from_whole_subject(self):
        model = InternVL('unused')
        instruction = (
            '靠近一颗绿色的树并拍照，再飞到一颗红色的树旁边并拍下清晰照片，'
            '再找到一个写着我在国新院很想你的牌子并拍下能看清文字的照片，最后返回起点'
        )
        result = (await model.compile_instruction(instruction))['steps']
        self.assertEqual([step['skill'] for step in result], ['photograph_object'] * 3 + ['return_home'])
        self.assertEqual([step['object'] for step in result[:3]], ['一颗绿色的树', '一颗红色的树', 'a sign'])
        self.assertEqual([step['approach'] for step in result[:3]], [True, True, False])
        self.assertTrue(all(not step['require_full_outline'] for step in result[:3]))
        self.assertEqual(result[2]['required_text'], '我在国新院很想你')
        whole = (await model.compile_instruction('Fly near a tree and photograph the entire tree'))['steps'][
            0
        ]
        self.assertTrue(whole['require_full_outline'])

    async def test_photo_accepts_a_nearby_view_and_keeps_an_explicit_interval_strict(self):
        original = {
            'observer_pose_m': (0, 0, 0.95),
            'heading_rad': 0.0,
            'odom_epoch': 1,
            'box_1000': (465, 250, 535, 550),
            'image': 'first',
            'observed_at_s': 1,
        }
        far = {
            **original,
            'observer_pose_m': (1.2, 0, 0.95),
            'box_1000': (459, 215, 541, 575),
            'image': 'far',
            'observed_at_s': 2,
        }
        near = {
            **original,
            'observer_pose_m': (3.0, 0, 0.95),
            'box_1000': (440, 175, 560, 825),
            'image': 'near',
            'observed_at_s': 3,
        }
        step = Step('photograph_object', 'tree', approach=True, require_full_outline=False)
        for settings, accepted in (({}, True), ({'photo_distance_m': (1, 2)}, False)):
            spec = InstructionMission.parse(
                {
                    'instruction': 'Approach a tree and photograph it',
                    'photo_range_source': 'visual_estimate',
                    **settings,
                }
            )
            agent, _ = self.agent([], spec=spec)
            await agent.skills.initialize()
            for sighting in (original, far):
                agent.evidence = [sighting]
                self.assertFalse(agent._subject_is_ready(agent.inbox.current, step, 0))
            agent.evidence = [near]
            self.assertEqual(agent._subject_is_ready(agent.inbox.current, step, 0), accepted)

    async def test_failed_required_photo_skips_later_targets_but_still_returns(self):
        agent, robot = self.agent(
            [
                {'skill': 'photograph_object', 'object': 'green tree'},
                {'skill': 'photograph_object', 'object': 'red tree'},
                {'skill': 'return_home'},
            ],
            spec=mission(budget=4),
        )
        attempted = []

        async def frame_object(target, observation, required_text='', approach=False):
            attempted.append(target)
            return Detection(False)

        agent.model.frame_object = frame_object
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(attempted, ['green tree'])
        self.assertEqual(result['status'], 'inconclusive')
        self.assertEqual(
            [step['status'] for step in result['results']], ['inconclusive', 'skipped', 'completed']
        )
        self.assertEqual(result['results'][1]['blocked_by_step'], 1)
        self.assertEqual(robot.position, robot.home)

    async def test_fixed_camera_reframes_cut_tree_then_checks_depth_on_new_image(self):
        spec = replace(mission(), photo_range_source='auto', require_observed_free=True)
        agent, robot = self.agent(
            [{'skill': 'photograph_object', 'object': 'green tree', 'approach': True}], spec=spec
        )
        agent.skills.profile = replace(
            agent.skills.profile, capabilities=agent.skills.profile.capabilities | {'gimbal'}
        )
        state, camera = robot.state, robot.camera

        async def fixed_state():
            return {**await state(), 'gimbal_pitch': 0.075, 'gimbal': {'fixed_mount': True}}

        async def stereo():
            image, meta = await camera()
            depth = 2179 if robot.position[2] < spec.takeoff_height + 0.09 else 2250
            return image, dict(
                meta,
                depth_source='stereo',
                depth_projection='fixed_mount',
                depth_status='ready',
                aligned_depth_mm=[[depth] * 64 for _ in range(36)],
                width=1280,
                height=720,
                depth_rgb_intrinsics=[700, 700, 640, 360],
            )

        async def tree(target, observation, **kwargs):
            if observation.pose[2] < spec.takeoff_height + 0.09:
                return Detection(False, (494, 0, 605, 827), 'top cut', reframe=True)
            return Detection(True, (430, 50, 570, 950), 'whole tree')

        robot.state, robot.camera, agent.model.frame_object = fixed_state, stereo, tree
        with patch.object(agent.skills, 'aim_camera', side_effect=AssertionError('fixed camera')):
            result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed', result)
        (photo,) = result['captures']
        self.assertEqual(photo['approach_range_source'], 'stereo')
        self.assertEqual(photo['subject_depth_m'], 2.25)
        self.assertGreater(photo['observer_pose_m'][2], spec.takeoff_height)
        self.assertEqual(photo['box_1000'][1], 50)

    async def test_whole_object_photo_adjusts_and_restores_a_supported_gimbal(self):
        agent, robot = self.agent([{'skill': 'photograph_object', 'object': 'green tree'}])
        agent.skills.profile = replace(
            agent.skills.profile, capabilities=agent.skills.profile.capabilities | {'gimbal'}
        )
        state, command = robot.state, robot.command
        pitch = 0.35
        adjustments = []

        async def state_with_gimbal():
            return {**await state(), 'gimbal_pitch': pitch}

        async def command_with_gimbal(operation, **params):
            nonlocal pitch
            if operation != 'set_gimbal':
                return await command(operation, **params)
            pitch = params['pitch']
            adjustments.append(pitch)
            return {'status': 'done', 'result': {'ok': True}}

        async def frame_object(target, observation, required_text='', approach=False):
            if pitch < 0.3:
                return Detection(True, (250, 120, 690, 810))
            return Detection(
                False, (250, 0, 690, 810), 'the subject is too small or near an image edge', reframe=True
            )

        robot.state, robot.command = state_with_gimbal, command_with_gimbal
        agent.model.frame_object = frame_object
        result = await asyncio.wait_for(agent.run(), 8)
        self.assertEqual(result['status'], 'completed')
        self.assertLess(adjustments[0], 0.35)
        self.assertEqual(adjustments[-1], 0.35)
        self.assertTrue((self.memory.directory / result['captures'][0]['file']).exists())

    async def test_exploration_returns_when_battery_enters_reserve(self):
        agent, robot = self.agent([{'skill': 'find', 'object': 'water bottle'}, {'skill': 'return_home'}])
        state = robot.state

        async def low_in_flight():
            return {**await state(), 'battery_fraction': 0.20000000298023224 if robot.airborne else 1.0}

        robot.state = low_in_flight
        result = await asyncio.wait_for(agent.run(), 8)
        self.assertEqual(result['results'][0]['reason'], 'return_battery_reserve_reached')
        self.assertEqual(result['results'][1]['skill'], 'return_home')
        self.assertEqual(result['results'][1]['status'], 'completed')
        self.assertEqual(result['cleanup'], 'grounded')

    async def test_map_limited_corridor_rejects_wall_and_accepts_doorway(self):
        spec = InstructionMission.parse({'instruction': 'Survey the next room'})
        robot = RoomRobot(spec, scene=DOORWAY)
        robot.position = (0.65, 0.0, 0.95)
        free = FreeSpace(await robot.local_map())
        self.assertFalse(free.contains((1.95, 0.0, 0.95)))
        self.assertFalse(free.supports_leg(robot.position, (1.95, 0.0, 0.95)))
        robot.position = (0.65, 1.3, 0.95)
        free = FreeSpace(await robot.local_map())
        self.assertTrue(free.supports_leg(robot.position, (1.95, 1.3, 0.95)))
        self.assertFalse(robot.clear(4.4, 1.3, 0.95))

        agent, robot = self.agent([{'skill': 'find', 'object': 'water bottle'}])

        async def stale_map():
            return {'status': 'stale'}

        robot.local_map = stale_map
        result = await agent.run()
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('fresh occupancy map', result['error'])
        self.assertFalse(robot.jobs)

    async def test_stale_map_reports_planner_heartbeat_loss_after_takeoff(self):
        agent, robot = self.agent([])
        await agent.skills.initialize()
        await agent.skills.takeoff()
        state = robot.state

        async def stopped_planner():
            snapshot = await state()
            snapshot['planner'] = {'ready': False, 'heartbeat_age_s': 2.1, 'cloud_age_s': 0.1}
            return snapshot

        async def waiting_map():
            return {'status': 'waiting'}

        robot.state = stopped_planner
        robot.local_map = waiting_map
        try:
            with self.assertRaisesRegex(RobotUnavailable, r'heartbeat_age_s=2\.100, cloud_age_s=0\.100'):
                await agent.skills.read_exploration_map()
        finally:
            await agent.skills.land()

    async def test_dense_path_never_crosses_inflated_obstacles(self):
        spec = mission(DENSE)
        robot = RoomRobot(spec, step_s=0.001, scene=DENSE)
        await robot.command('takeoff', height_m=0.95)
        await robot.goal((5.2, 0.65, 0.95), 0.0)
        await asyncio.wait_for(robot.active, 6)
        self.assertEqual(robot.navigation['state'], 'arrived')
        self.assertEqual(robot.metrics()['detours'], 1)
        self.assertEqual(robot.metrics()['clearance_violations'], 0)

    def test_corridor_reports_obstacle_clearance_or_missing_scan_coverage(self):
        start, goal = (0.0, 0.0, 1.0), (0.9, 0.0, 1.0)
        local = {
            'status': 'ready',
            'free_status': 'ready',
            'free_voxel_m': 0.2,
            'free': [[x / 10, y, 1.0] for x in (1, 3, 5, 7, 9) for y in (-0.1, 0.1)],
            'occupied': [[0.5, 0.602, 1.0]],
        }
        observed = FreeSpace(local)
        self.assertTrue(observed.supports_leg(start, goal, clearance_m=0.50))
        self.assertIn('known obstacle 0.60 m', observed.corridor_issue(start, goal, clearance_m=0.70))
        partial = FreeSpace({**local, 'free': [point for point in local['free'] if point[1] > 0]})
        self.assertIn(
            'incomplete LiDAR free-space coverage', partial.corridor_issue(start, goal, clearance_m=0.50)
        )

    def test_survey_departure_requires_same_verified_voxel_and_live_corridor(self):
        start, target = (0.08, 0.1, 0.79), (0.88, 0.1, 0.79)
        state = dict(
            backend='ego_planner',
            planner_ready=True,
            mode='OFFBOARD',
            airborne=True,
            localisation_ok=True,
            localization_session='s',
            odom_frame='world',
            odom_epoch=1,
            odom_stamp_s=3.0,
        )
        local = dict(
            status='ready',
            free_status='ready',
            position=start,
            epoch='s:1',
            frame_id='world',
            free_voxel_m=0.2,
            free_stamp_s=3.1,
            occupied=[],
        )
        points = [(0.1, 0.1, 0.9)] + [
            (x, y, 0.7) for x in (0.1, 0.3, 0.5, 0.7, 0.9) for y in (-0.1, 0.1, 0.3) if (x, y) != (0.1, 0.1)
        ]
        frontier = FrontierMap()
        self.assertIsNone(frontier.confirmed_departure(local, state, start))
        frontier.integrate(FreeSpace(dict(local, free=[(0.1, 0.1, 0.7)])), 0.79, ('world', 1, 's:1'))
        cell = frontier.confirmed_departure(local, state, start)
        self.assertEqual(cell, (0, 0, 3))
        self.assertIsNone(frontier.confirmed_departure(dict(local, epoch='s:2'), state, start))
        self.assertIsNone(frontier.confirmed_departure(dict(local, free_stamp_s=1), state, start))
        self.assertIsNone(frontier.confirmed_departure(dict(local, position=target), state, start))
        free = FreeSpace(dict(local, free=points))
        self.assertFalse(free.supports_leg(start, target))
        self.assertIsNone(free.corridor_issue(start, target, clearance_m=0.32, departure_cell=cell))
        for missing in ((0.1, 0.1, 0.9), (0.1, -0.1, 0.7), (0.3, 0.1, 0.7), (0.9, 0.1, 0.7)):
            gap = FreeSpace(dict(local, free=[p for p in points if p != missing]))
            self.assertIsNotNone(gap.corridor_issue(start, target, clearance_m=0.32, departure_cell=cell))
        obstacle = FreeSpace(dict(local, free=points, occupied=[(0.2, 0.1, 0.79)]))
        self.assertIn(
            'known obstacle', obstacle.corridor_issue(start, target, clearance_m=0.32, departure_cell=cell)
        )

    def test_search_prefers_long_frontiers_with_similar_view_coverage(self):
        spec = InstructionMission.parse(
            {'instruction': 'Find a water bottle', 'exploration': {'max_leg_m': 3.0}}
        )
        frame = MissionFrame((0.0, 0.0, 0.0), 0.0, 1)
        position = (0.0, 0.0, 0.95)
        state = {'position': position, 'heading': 0.0, 'odom_frame': 'world'}
        local = {
            'status': 'ready',
            'frame_id': 'world',
            'free_status': 'ready',
            'free_voxel_m': 0.1,
            'occupied': [],
            'free': [[x / 10, y / 10, 0.95] for x in range(-31, 32) for y in range(-13, 14)],
        }
        exploration = ExplorationMap(spec)
        exploration.mark_observed(position, 0.0)
        trace = {}
        views = exploration.candidates(frame, state, local, trace=trace)
        self.assertEqual(trace['branch'], 'long_frontier')
        self.assertTrue(views)
        for view in views:
            self.assertGreaterEqual(view.distance_m, 2.4)
            self.assertLessEqual(view.distance_m, 3.0)
            self.assertTrue(FreeSpace(local).supports_leg(position, view.waypoint.offset))

    def test_subject_approach_reuses_the_reference_height_after_vertical_drift(self):
        spec = mission()
        frame = MissionFrame((0.0, 0.0, 0.0), 0.0, 1)
        state = {'position': (1.0, 0.2, 1.14), 'heading': 0.0, 'odom_frame': 'world'}
        local = {'status': 'ready', 'frame_id': 'world', 'occupied': []}
        view = ExplorationMap(spec).subject_view(
            frame, state, local, 0.0, retreat=False, waypoint_id='approach', height_m=0.95
        )
        self.assertIsNotNone(view)
        self.assertEqual(view.waypoint.offset[2], 0.95)

    async def test_photo_view_waits_for_acceptable_height_before_holding(self):
        agent, robot = self.agent([])
        await agent.skills.initialize()
        await agent.skills.takeoff()
        original_state = robot.state
        loop = asyncio.get_running_loop()
        start = loop.time()

        async def settling_state():
            height = 1.05 if loop.time() - start < 0.85 else 0.99
            return {
                **await original_state(),
                'position': [0.6, 0, height],
                'navigation': {'id': 'camera_view', 'state': 'executing'},
            }

        robot.state = settling_state
        try:
            settled = await agent.skills.wait_waypoint(
                {'id': 'camera_view'},
                (0.6, 0, 0.95),
                0.0,
                view_pose=True,
                view_height_tolerance_m=0.06,
                timeout_s=4,
            )
            self.assertAlmostEqual(settled['position'][2], 0.99)
        finally:
            robot.state = original_state
            await agent.skills.land()

    async def test_budget_never_spends_last_action_on_an_unobserved_leg(self):
        agent, robot = self.agent([{'skill': 'find', 'object': 'water bottle'}], spec=mission(budget=2))
        result = await asyncio.wait_for(agent.run(), 5)
        self.assertEqual(result['status'], 'inconclusive')
        self.assertEqual(result['results'][0]['reason'], 'exploration_budget_reached')
        self.assertEqual(robot.routes, [])

    async def test_hold_and_resume_preserve_current_survey_coverage(self):
        agent, _ = self.agent([{'skill': 'survey', 'views': 3}])
        task = asyncio.create_task(agent.run())
        while not agent.captures:
            await asyncio.sleep(0.01)
        first = agent.captures[0]['waypoint']
        agent.inbox.publish(Assignment(2, 'hold'))
        while agent.status != 'waiting':
            await asyncio.sleep(0.01)
        agent.inbox.publish(Assignment(3, 'execute'))
        result = await asyncio.wait_for(task, 10)
        self.assertEqual(result['status'], 'completed')
        observed = [capture['waypoint'] for capture in result['captures']]
        self.assertEqual(observed[0], first)
        self.assertEqual(len(observed), len(set(observed)))


class ExplorationMemoryTests(unittest.TestCase):
    def test_photo_approach_leaves_tracking_margin_inside_a_hard_boundary(self):
        spec = InstructionMission.parse(
            {
                'instruction': 'Photograph the red tree',
                'bounds': {'min_m': [-0.4, -0.6, 0], 'max_m': [2, 0.6, 1.4]},
            }
        )
        frame = MissionFrame((0.0, 0.0, 0.0), 0.0, 1)
        exploration = ExplorationMap(spec)
        self.assertTrue(spec.contains((1.98, 0, 0.9)))
        self.assertFalse(exploration.contains_view((1.98, 0, 0.9)))
        self.assertTrue(exploration.contains_view((1.89, 0, 0.9)))
        view = exploration.subject_view(
            frame,
            {'position': (1.4, 0, 0.9), 'odom_frame': 'world'},
            {'status': 'ready', 'frame_id': 'world', 'occupied': []},
            0.0,
            retreat=False,
            waypoint_id='closer_photo',
            height_m=0.9,
        )
        self.assertIsNotNone(view)
        self.assertLessEqual(view.waypoint.offset[0], 1.9)

    def test_waypoint_trace_reports_the_actual_shortlist_and_filtered_cells(self):
        spec = mission(DENSE)
        explored = ExplorationMap(spec, visited={(0, 0)})
        frame = MissionFrame((0.0, 0.0, 0.0), 0.0, 1)
        state = {'position': (0.0, 0.0, 0.95), 'heading': 0.0, 'odom_frame': 'world'}
        local_map = {'status': 'ready', 'frame_id': 'world', 'occupied': [[0.65, 0.0, 0.95]]}
        trace = {}
        expected = explored.candidates(frame, state, local_map)
        self.assertEqual(explored.candidates(frame, state, local_map, trace=trace), expected)
        self.assertEqual([item['id'] for item in trace['shortlist']], [view.waypoint.id for view in expected])
        self.assertIn([0.65, 0.0, 'occupied'], trace['grid'])
        self.assertEqual(trace['occupied_xy'], [[0.65, 0.0]])

    def test_explorer_backtracks_through_seen_cells_to_reach_new_cells(self):
        spec = InstructionMission.parse(
            {
                'instruction': 'Survey a corridor',
                'bounds': {'min_m': [-0.1, -0.2, 0], 'max_m': [3, 0.2, 1.4]},
                'exploration': {'spacing_m': 0.65, 'max_leg_m': 0.8},
            }
        )
        explored = ExplorationMap(spec, visited={(0, 0), (1, 0), (2, 0)})
        frame = MissionFrame((0.0, 0.0, 0.0), 0.0, 1)
        state = {'position': (0.0, 0.0, 0.95), 'heading': 0.0, 'odom_frame': 'world'}
        local_map = {'status': 'ready', 'frame_id': 'world', 'occupied': []}
        views = explored.candidates(frame, state, local_map)
        self.assertTrue(views[0].transit)
        self.assertEqual(views[0].cell, (1, 0))

    def test_instruction_clauses_preserve_order_and_signs(self):
        phrases = instruction_clauses(
            'Move forward 0.25 meters, turn left 30 degrees, describe the scene, and return home.'
        )
        self.assertEqual([action_choices(text) for text in phrases], ['4', '4', '3', '7'])
        self.assertEqual(motion_arguments(phrases[0])['offset_m'], [0.25, 0.0, 0.0])
        self.assertEqual(motion_arguments('向右转30度')['yaw_deg'], -30)
        self.assertEqual(motion_arguments('向左移动20厘米')['offset_m'], [0.0, 0.2, 0.0])
        self.assertEqual(motion_arguments('前进 0.5 米')['offset_m'], [0.5, 0.0, 0.0])

    def test_compact_takeoff_and_hold_preserve_both_actions(self):
        model = InternVL('unused')
        for instruction, height in (
            ('起飞悬停3秒。然后降落', None),
            ('请先起飞到90厘米后再悬停3秒，然后降落。', 0.9),
            ('起飞到0.95米悬停3秒，然后降落。', 0.95),
        ):
            with self.subTest(instruction=instruction):
                steps = model._compile_instruction(instruction)['steps']
                self.assertEqual(
                    steps,
                    [
                        {'skill': 'takeoff', 'height_m': height},
                        {'skill': 'wait', 'seconds': 3.0},
                        {'skill': 'land'},
                    ],
                )
        self.assertEqual(instruction_clauses('不要起飞悬停3秒'), ['不要起飞悬停3秒'])
        self.assertEqual(action_choices('不要起飞悬停3秒'), '0')

    def test_hold_before_forward_and_reverse(self):
        model = InternVL('unused')
        for text in (
            '起飞到0.9米的高度，悬停3秒，前进1米。后退1米，然后降落。',
            '起飞到0.9米，原地悬停3秒，前进1米，后退1米，然后降落。',
        ):
            steps = model._compile_instruction(text)['steps']
            self.assertEqual([s['skill'] for s in steps], ['takeoff', 'wait', 'move', 'move', 'land'])
            self.assertEqual(steps[1]['seconds'], 3)
            self.assertEqual([s['offset_m'][0] for s in steps[2:4]], [1, -1])
