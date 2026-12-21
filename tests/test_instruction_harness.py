import asyncio
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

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
from uav_agent.robot import RobotProfile, RobotSkills, RobotUnavailable, SkillError, TurnNotSettled, UnconfirmedCorridor
from uav_agent.simulation import DENSE, DOORWAY, ROOM, FixtureModel, RoomRobot, RoomScene


class InstructionFixture(FixtureModel):
    def __init__(self, steps):
        self.steps = steps

    async def compile_instruction(self, instruction):
        return {'steps': self.steps}

    async def describe(self, question, observation):
        return 'A synthetic room with obstacles is visible.'


def mission(scene=ROOM, *, budget=28):
    return InstructionMission.parse({'instruction': 'Test instruction', 'bounds': {
        'min_m': scene.lower, 'max_m': scene.upper}, 'timeout_s': 30, 'exploration': {'max_actions': budget}})


class InstructionHarnessTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.memory = MissionMemory(Path(temporary.name))
        self.addCleanup(self.memory.close)

    def agent(self, steps, spec=None, scene=ROOM):
        spec = spec or mission(scene)
        robot = RoomRobot(spec, step_s=0.001, scene=scene)
        profile = RobotProfile('SIM', frozenset({'camera', 'waypoint', 'flight', 'map3d'}), frozenset({'room_sim'}))
        agent = InstructionAgent(RobotSkills(robot, profile, spec), InstructionFixture(steps),
                                 PlanInbox(Assignment(1, 'execute')), self.memory)
        return agent, robot

    async def test_search_generates_views_avoids_obstacle_and_returns_home(self):
        agent, robot = self.agent([{'skill': 'find', 'object': 'water bottle'}, {'skill': 'return_home'}, {'skill': 'land'}])
        result = await asyncio.wait_for(agent.run(), 25)
        self.assertEqual(result['status'], 'found')
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(robot.position, robot.home)
        self.assertGreater(robot.metrics()['detours'], 0)
        self.assertEqual(robot.metrics()['clearance_violations'], 0)
        checked = [event['data']['waypoint'] for event in self.memory.context('SIM', 1000)['recent']
                   if event['event'] == 'view_checked']
        self.assertEqual(len(checked), len(set(checked)))

    async def test_move_inspect_and_return_is_a_non_search_mission(self):
        agent, robot = self.agent([{'skill': 'move', 'offset_m': [0.25, 0, 0], 'yaw_deg': 30},
                                   {'skill': 'inspect', 'question': 'What is visible?'}, {'skill': 'return_home'}])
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
        self.assertEqual([(step['skill'], step['status']) for step in result['results']],
                         [('takeoff', 'completed'), ('wait', 'completed'), ('land', 'completed')])
        self.assertAlmostEqual(result['results'][0]['state']['position'][2], 0.95)
        self.assertEqual(result['steps'][1]['seconds'], 3)
        self.assertFalse(robot.airborne)

    async def test_optional_takeoff_clearance_blocks_before_dispatch(self):
        spec = replace(mission(), takeoff_clearance_m=0.30)
        agent, robot = self.agent([{'skill': 'takeoff'}], spec)

        async def local_map():
            return {'status': 'ready', 'frame_id': 'world', 'voxel_m': 0.1,
                    'occupied': [(0, 0, 0), (0.25, 0, 0.9)]}

        robot.local_map = local_map
        result = await asyncio.wait_for(agent.run(), 5)
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('inside the 0.30 m clearance', result['error'])
        self.assertFalse(robot.jobs)

    def test_observed_space_retires_an_old_frontier_and_epoch_resets_the_map(self):
        frontier = FrontierMap()

        def observe(columns, epoch):
            evidence = FreeSpace({'status': 'ready', 'free_status': 'ready', 'free_voxel_m': 0.2,
                                  'occupied': [(0.3, -0.1, 0.9)],
                                  'free': [((x+0.5)*0.2, (y+0.5)*0.2, 0.9)
                                           for x in columns for y in (0, 1)]})
            frontier.integrate(evidence, 0.9, ('world', epoch))
            return {cell: unknown for group in frontier.boundaries(lambda other: other[1] in (0, 1))
                    for cell, unknown in group.items()}

        before = observe(range(2), 1)
        self.assertIn((2, 0), before[(1, 0)])
        after = observe(range(2, 4), 1)
        self.assertNotIn((1, 0), after)
        self.assertIn((4, 0), after[(3, 0)])
        observe(range(4, 6), 2)
        self.assertNotIn((1, 0), frontier.free)

    async def test_frontier_filters_live_map_candidates_before_model_selection(self):
        spec = InstructionMission.parse({'instruction': 'Find the water bottle',
                                         'exploration': {'strategy': 'frontier', 'max_leg_m': 1.5}})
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
        spec = InstructionMission.parse({'instruction': 'Move forward and return',
                                         'exploration': {'max_leg_m': 1.0, 'clearance_m': 0.5}})
        scene = RoomScene((-0.6, -1.1, 0.0), (1.6, 1.1, 1.4), (), None, map_radius_m=2.5)
        steps = [{'skill': 'move', 'offset_m': [0.9, 0, 0]}, {'skill': 'return_home'}]
        agent, robot = self.agent(steps, spec=spec, scene=scene)
        measured_map = robot.local_map

        async def omit_direct_corridor():
            local = await measured_map()
            if robot.routes and robot.routes[0]['state'] == 'arrived':
                # Exercise local detours when there is no eligible historical corridor.
                agent.skills._flown_corridors.clear()
                local['free'] = [point for point in local['free']
                                 if not (0.35 < point[0] < 0.65 and abs(point[1]) < 0.19)]
            return local

        robot.local_map = omit_direct_corridor
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['cleanup'], 'grounded')
        self.assertEqual(robot.position, robot.home)
        recovery = [event for event in self.memory.context('SIM', 50)['recent']
                    if event['event'] == 'return_recovery']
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
        self.assertTrue(any(event['data'].get('map_status') == 'flown_corridor_live_planner' for event in events))

    async def test_ego_return_submits_home_once_beyond_exploration_leg_without_corridor_history(self):
        spec = InstructionMission.parse({'instruction': 'Move twice and return',
                                         'exploration': {'max_leg_m': 0.65}})
        scene = RoomScene((-0.6, -1.1, 0.0), (2.0, 1.1, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent([{'skill': 'move', 'offset_m': [0.6, 0, 0]},
                                  {'skill': 'move', 'offset_m': [0.6, 0, 0]},
                                  {'skill': 'return_home'}], spec=spec, scene=scene)
        agent.skills.profile = replace(agent.skills.profile, allowed_backends=frozenset({'ego_planner'}),
                                       require_planner=True)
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
        arrivals = [event['data'] for event in self.memory.context('SIM', 50)['recent']
                    if event['event'] == 'waypoint_submitted']
        self.assertEqual([event['waypoint'] for event in arrivals], ['move_1', 'move_2', 'home'])
        self.assertEqual(arrivals[-1]['map_status'], 'ego_live_return')

    async def test_return_repreviews_when_recovery_candidate_loses_free_space(self):
        spec = InstructionMission.parse({'instruction': 'Move forward and return'})
        scene = RoomScene((-0.6, -1.1, 0.0), (1.6, 1.1, 1.4), (), None, map_radius_m=2.5)
        agent, robot = self.agent([{'skill': 'move', 'offset_m': [0.9, 0, 0]}, {'skill': 'return_home'}],
                                  spec=spec, scene=scene)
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
            return await submit((position[0]-0.1, *position[1:]), yaw, **params)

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
            await agent._navigate_waypoint(agent.inbox.current, Waypoint('photo_view', (0.65, 0, 0.95)), view_pose=True)
            self.assertAlmostEqual(agent.last_state['position'][0], 0.55)
            self.assertAlmostEqual(agent._return_route[-1][0], 0.55)
            self.assertAlmostEqual(agent.skills._flown_corridors[-1][1][0], 0.55)
            kinds = [event['event'] for event in self.memory.context('SIM', 10)['recent']]
            self.assertIn('view_pose_ready', kinds)
            self.assertNotIn('waypoint_arrived', kinds)
        finally:
            await agent.skills.land()

    async def test_photo_approach_uses_the_subject_bearing_before_saving(self):
        spec = InstructionMission.parse({'instruction': 'Fly near a tree and photograph the whole tree',
                                         'exploration': {'spacing_m': 1.4, 'max_leg_m': 1.5}})
        scene = RoomScene((-1.5, -1.5, 0.0), (2.0, 1.5, 1.4), (), None, map_radius_m=2.5)
        steps = [{'skill': 'photograph_object', 'object': 'green tree', 'approach': True}, {'skill': 'return_home'}]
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
        spec = InstructionMission.parse({'instruction': 'Approach a tree and take a photo',
                                         'exploration': {'max_actions': 8}})
        scene = RoomScene((-1.5, -1.5, 0), (2.0, 1.5, 1.4), (), None, map_radius_m=2.5)
        agent, _ = self.agent([{'skill': 'photograph_object', 'object': 'green tree', 'approach': True}],
                              spec=spec, scene=scene)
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
        self.assertTrue(any(event['event'] == 'turn_wait_retry' for event in self.memory.context('SIM', 10)['recent']))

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

    async def check_visual_goal_replacement(self, *, open_vocabulary=False, repeated_stamp=False, reject_first=False):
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
            return jpeg, {**meta, 'stamp': camera_stamp, 'stamp_s': camera_stamp, 'capture_pose': {
                'position': robot.position, 'heading': robot.heading, 'frame': 'world', 'epoch': 1}}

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
            view = CandidateView(Waypoint('outbound', (0, 0.95, 0.95)), .95, None, (0, 1))
            step = Step('photograph_object', 'tree', approach=True)
            await agent._navigate_view(agent.inbox.current, view, step, detect)
            self.assertEqual(len(replaced), 0 if repeated_stamp else 1)
            self.assertEqual(rejected, reject_first)
            if not repeated_stamp:
                self.assertGreater(robot.position[0], 0.4)
                self.assertTrue(any(e['event'] == 'in_flight_goal_replaced'
                                    for e in self.memory.context('SIM', 10)['recent']))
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

    async def test_search_perception_is_local_by_default_and_never_falls_back_on_a_miss(self):
        from uav_agent.cli import _visual_skills

        detector, _ = _visual_skills({'open_vocabulary': {'model_path': 'unused'},
                                      'cloud_vision': {'base_url': 'unused', 'token_env': 'UNSET_REVIEW_TOKEN'}})
        self.assertIsNone(detector.reviewer)
        agent, _ = self.agent([])
        agent.open_detector = detector
        agent.model.detect = AsyncMock(side_effect=AssertionError('unexpected 1B detection'))
        await agent.skills.initialize()
        observation = await agent.skills.observe()
        detector._detect = lambda _jpeg, _queries: ()
        self.assertFalse((await agent._detect_target('box', observation)).confirmed)
        candidate = ObjectCandidate('box', .83, (210, 230, 640, 710))
        detector._detect = lambda _jpeg, _queries: (candidate,)
        self.assertTrue((await agent._detect_target('box', replace(observation, jpeg=b'next'))).confirmed)
        self.assertEqual(detector.calls, 0)
        self.assertEqual(detector.queries['红色方块'], (detector.red_query,))
        self.assertEqual(detector.thresholds[detector.red_query], detector.red_threshold)

    async def test_opt_in_reviews_only_candidates_and_abstains_on_failure(self):
        from uav_agent.cli import _visual_skills

        cfg = {'open_vocabulary': {'model_path': 'unused', 'threshold': .3},
               'cloud_vision': {'base_url': 'http://localhost:1'}, 'cloud_review': True}
        detector, _ = _visual_skills(cfg)
        self.assertFalse(detector.thresholds)
        detector.reviewer.verify_closeup = AsyncMock()
        detector._detect = lambda _jpeg, _queries: ()
        self.assertFalse((await detector.recognize_image('box', b'empty')).confirmed)
        detector.reviewer.verify_closeup.assert_not_awaited()
        candidates = (ObjectCandidate('box', .8, (40, 100, 230, 500)), ObjectCandidate('box', .7, (510, 40, 800, 700)))
        detector._detect = lambda _jpeg, _queries: candidates
        detector.reviewer.verify_closeup.side_effect = [{'match': False}, {'match': True}]
        result = await detector.recognize_image('box', b'boxes')
        self.assertTrue(result.confirmed)
        self.assertEqual(result.box, candidates[1].box)
        detector.reviewer.verify_closeup.side_effect = TimeoutError('review timeout')
        result = await detector.recognize_image('box', b'another frame')
        self.assertTrue(result.uncertain)
        self.assertFalse(result.confirmed)
        with self.assertRaisesRegex(ValueError, 'base URL'):
            _visual_skills({'cloud_review': True})

    async def test_local_ov_photo_keeps_framing_and_reads_required_text(self):
        from uav_agent.cli import _visual_skills

        detector, _ = _visual_skills({'open_vocabulary': {'model_path': 'unused'}})
        center = ObjectCandidate('sign', .8, (250, 230, 610, 710))
        clipped = ObjectCandidate('sign', .9, (0, 150, 220, 600))
        detector._detect = lambda _jpeg, _queries: (clipped, center)
        reader = AsyncMock(return_value='国新院')
        options = dict(photo=True, full_outline=True, required_text='国新院', read_text=reader)
        result = await detector.recognize_image('sign', b'image', **options)
        self.assertTrue(result.confirmed)
        self.assertEqual(result.box, center.box)
        reader.assert_awaited_once_with(b'image', center.box)
        reader.return_value = '出口'
        self.assertFalse((await detector.recognize_image('sign', b'image', **options)).confirmed)

    async def test_toolbox_identity_requires_both_requested_part_colors(self):
        import io
        from PIL import Image, ImageDraw
        from uav_agent.cli import _visual_skills

        detector, _ = _visual_skills({'open_vocabulary': {'model_path': 'unused'}})
        target = 'the toolbox with a yellow shell and a black handle'
        def candidates(jpeg, queries, minimum=None):
            box = (260, 40, 740, 260) if queries == ('a carrying handle',) else (0, 0, 1000, 1000)
            return (ObjectCandidate(queries[0], .8, box),)
        detector._detect = candidates
        for shell, handle, expected in [('yellow', 'black', True), ('orange', 'black', False),
                                        ('yellow', 'blue', False), ('yellow', 'white', False)]:
            with self.subTest(shell=shell, handle=handle):
                image = Image.new('RGB', (100, 80), 'white')
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 22, 100, 80), fill=shell)
                draw.rectangle((26, 3, 74, 21), fill=handle)
                draw.rectangle((38, 11, 62, 21), fill='white')
                data = io.BytesIO()
                image.save(data, 'PNG')
                result = await detector.recognize_image(target, data.getvalue())
                self.assertEqual(result.confirmed, expected)
                surveyed = await detector.survey(target, data.getvalue())
                self.assertEqual(surveyed[0]['match'], None if handle == 'white' else expected)
                self.assertEqual(detector.calls, 0)

    async def test_furniture_view_tries_another_side_after_no_path(self):
        agent, _ = self.agent([])
        await agent.skills.initialize()
        agent.overview, agent.deadline = {'complete': True}, agent._now() + 5
        agent._search_height = 1.0
        agent.skills.read_map = AsyncMock(return_value={'occupied': [], 'planner_radius_m': 0.9})
        agent._furniture = lambda frame, local_map: [{'center': (2.3, 0), 'extent': 0.4}]
        agent._navigate_waypoint = AsyncMock(side_effect=[SkillError('no collision-free path'), None])
        agent._keyframe = AsyncMock()
        self.assertEqual(await agent._object_overview(agent.inbox.current, 0, 4), 1)
        first, second = [call.args[1] for call in agent._navigate_waypoint.await_args_list]
        self.assertNotEqual(first.offset, second.offset)
        agent._keyframe.assert_awaited_once_with(agent.inbox.current, second.id, 0)

    def test_sign_rays_use_each_cameras_mount_once(self):
        from uav_agent.sign_capture import SignTracker

        tracker = SignTracker(85, 0.60)
        body = {'position': [1.0, 2.0, 0.325], 'heading': 0.0}
        camera = [1.38, 2.0, 0.35]
        for name, meta, expected in [('rover', {'capture_pose': body, 'camera_origin_m': camera}, camera),
                                     ('drone', {'capture_pose': body}, [1.60, 2.0, 0.325])]:
            tracker.locate_box(name, (0.4, 0.4, 0.6, 0.6), (640, 360), meta, 0)
            self.assertEqual(list(tracker.rays[name][1]), expected)

    async def test_moving_camera_uses_the_same_height_for_mapping_slots_and_flight(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from uav_agent.encircle import EncircleTeam

        world = SimpleNamespace(now_sim=lambda: 0.0, done=True, phase={'a': 'airborne', 'b': 'airborne'},
                                _slice=Mock(return_value=None), blind_until=-1)
        robots = {name: AsyncMock() for name in world.phase}
        params = dict(height_m=[1.2, 1.8], radius_m=[1.5, 2.5], hold_s=3, min_angle_deg=140)
        team = EncircleTeam(world, robots, params, Mock())
        team._map_room, team._maybe_hold, team._free = AsyncMock(), Mock(), Mock(return_value=True)
        await team.run(900)
        height = team._map_room.await_args.args[0]
        self.assertAlmostEqual(height, 1.65)
        team.axis = (1, 0)
        for robot in robots.values():
            robot.command.assert_awaited_once_with('takeoff', height_m=height)
            robot.state.return_value = {'position': (2, 0, height), 'gimbal_pitch': 0}
        await team._encircle_step(((0, 0), (0, 0)), height)
        world._slice.assert_called_once_with(height)
        for robot in robots.values():
            self.assertEqual(robot.goal.await_args.args[0][2], height)

    def test_moving_camera_keeps_headroom_in_other_height_bands(self):
        from uav_agent.encircle import EncircleTeam

        for band, expected in [([1.3, 1.5], 1.4), ([1.2, 1.6], 1.45), ([1.2, 2.4], 1.95)]:
            team = EncircleTeam(None, {}, {'height_m': band}, None)
            self.assertAlmostEqual(team._camera_height(), expected)

    async def test_short_sign_photo_reuses_the_widest_readable_board_view(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from uav_agent.sign_capture import SignCaptureTeam

        team = SignCaptureTeam.__new__(SignCaptureTeam)
        team.tracker = SimpleNamespace(estimate=lambda: ((0.0, 0.0), (0.0, 0.0)))
        team.world = SimpleNamespace(step_s=None, now_sim=lambda: 70, done=False)
        team.required_text, team.log = '房间名称', Mock()
        team.facing_samples = [(0.6, 0.5), (1.1, 0.8)]
        team._fly_slots = AsyncMock()
        await team._find_facing(1.5, 120, 120)
        team._fly_slots.assert_not_awaited()
        self.assertEqual(team.axis_angle, 1.1)
        self.assertEqual(team.log.call_args.args[0]['source'], 'readable_board_view')
        class ProbeStarted(Exception):
            pass
        team._fly_slots.side_effect = ProbeStarted()
        for deadline, clock_step in ((900, None), (120, 0.2)):
            with self.subTest(deadline=deadline, clock_step=clock_step):
                team.world.step_s = clock_step
                with self.assertRaises(ProbeStarted):
                    await team._find_facing(1.5, deadline, deadline)

    async def test_sign_survey_uses_a_verified_view_when_no_probe_sees_both_faces(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from uav_agent.sign_capture import SignCaptureTeam

        team = SignCaptureTeam.__new__(SignCaptureTeam)
        team.tracker = SimpleNamespace(estimate=lambda: ((0.0, 0.0), (0.0, 0.0)))
        team.world = SimpleNamespace(step_s=0.2, now_sim=lambda: 100, done=False)
        team.facing_samples = [(0.3, 0.2), (0.9, 0.48)]
        team.required_text, team.names = '房间名称', ['camera-a', 'camera-b']
        team._fly_slots, team._look = AsyncMock(), AsyncMock()
        team._sees, team.log = Mock(return_value=0), Mock()
        with patch('asyncio.sleep', new_callable=AsyncMock):
            await team._find_facing(1.5, 900, 900)
        self.assertEqual(team._fly_slots.await_count, 6)
        self.assertEqual(team.axis_angle, 0.9)

    async def test_fixed_sign_skips_a_camera_pair_with_no_safe_route(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import numpy as np
        from uav_agent.sign_capture import SignCaptureTeam

        team = SignCaptureTeam.__new__(SignCaptureTeam)
        team.p = {'height_m': [1.2, 1.8], 'radius_m': [1.5, 2.5]}
        team.names = ['left', 'right']
        team.world = SimpleNamespace(_slice=lambda _: np.zeros((4, 4), dtype=bool),
                                     planner=SimpleNamespace(ij=lambda _: (2, 2)),
                                     state_of=lambda _: {'position': (4, 4, 1.5)}, to_harness=lambda xyz: xyz,
                                     _checked_plan=Mock(return_value=None))
        self.assertFalse(await team._fly_slots((0.0, 0.0), 0.0, 1.5, 25))
        self.assertIsNone(team.slots)
        team.world._checked_plan.assert_called()

    def test_fixed_sign_reframes_only_after_unreadable_camera_dwell(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from uav_agent.sign_capture import SignCaptureTeam

        team = SignCaptureTeam.__new__(SignCaptureTeam)
        team.names, team.slots = ['A', 'B'], [(2.0, 0.0), (-2.0, 0.0)]
        positions = dict(zip(team.names, team.slots))
        team.world = SimpleNamespace(to_harness=lambda p: p, state_of=lambda v: {'position': positions[v]})
        team.required_text, team.p = '我在国新院很想你', {'hold_s': 3}
        team._air_unreadable_since, team._failed_reading_axes = None, []
        team._sees = Mock(return_value=0)
        team.facing_samples = [(0.01, 0.8), (0.6, 0.7), (1.2, 0.6)]
        new_slots = [(0.72, 1.86), (-0.72, -1.86)]
        team._drone_slots, team.log = Mock(side_effect=[None, new_slots]), Mock()
        team._reframe_inscription((0, 0), 2, 0)
        positions['A'] = (3, 0)
        team._reframe_inscription((0, 0), 2, 10)
        positions['A'] = (2, 0)
        team._sees.return_value = 40
        team._reframe_inscription((0, 0), 2, 20)
        team._sees.return_value = 0
        for time_s in (30, 38.9):
            team._reframe_inscription((0, 0), 2, time_s)
        team._drone_slots.assert_not_called()
        team._reframe_inscription((0, 0), 2, 39)
        self.assertEqual([call.args[1] for call in team._drone_slots.call_args_list], [0.6, 1.2])
        self.assertEqual(team.slots, new_slots)
        self.assertEqual(team.log.call_args.args[0]['what'], 'sign_photo_reframed')

    async def test_fixed_sign_revisits_an_unreadable_ground_camera_view(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from uav_agent.sign_capture import SignCaptureTeam

        team = SignCaptureTeam.__new__(SignCaptureTeam)
        team.world = SimpleNamespace(rover_nav={'ground': SimpleNamespace(state='arrived')},
                                     now_sim=Mock(side_effect=[10, 18, 19, 28, 36, 37]))
        team.names, team.slots = [], []
        team._drone_slots = Mock(return_value=[])
        team.axis_angle = 0.0
        team.p = {'radius_m': [1.5, 2.5], 'hold_s': 3.0}
        team.required_text = '房间名称'
        team.rovers = {'ground': SimpleNamespace(goal=AsyncMock())}
        team.rover_slot, team._rover_failed, team._unreadable_since = (2.0, 0.0), [], None
        team._sees = Mock(side_effect=[0, 0, 40, 0, 0, 0])
        team._rover_slot = Mock(return_value=(0.0, 2.0))
        team._maybe_hold_all, team.log = Mock(), Mock()
        for _ in range(5):
            await team._formation_step(((0.0, 0.0), (0.0, 0.0)), 1.5)
        team._rover_slot.assert_not_called()
        await team._formation_step(((0.0, 0.0), (0.0, 0.0)), 1.5)
        self.assertEqual(team._rover_failed, [(2.0, 0.0)])
        self.assertEqual(team.rover_slot, (0.0, 2.0))

    async def test_fixed_sign_reads_each_camera_and_rechecks_after_box_changes(self):
        from uav_agent.cli import _visual_skills
        from uav_agent.instructions import object_text_requirement
        from uav_agent.sign_capture import SignCaptureTeam

        team = SignCaptureTeam.__new__(SignCaptureTeam)
        team.detector, _ = _visual_skills({'open_vocabulary': {'model_path': 'unused'}})
        team.sign_checked, team.p, team.log = {}, {'target': 'sign'}, lambda event: None
        _, team.required_text = object_text_requirement('找到写有“国新院”的固定路牌')
        team.read_text = AsyncMock(side_effect=['国新院', '出口', '出口'])
        center = ObjectCandidate('sign', .8, (200, 200, 600, 700))
        other = ObjectCandidate('sign', .85, (20, 30, 170, 210))
        from unittest.mock import Mock
        team.detector._detect = Mock(side_effect=lambda jpeg, _queries: (other if jpeg == b'other' else center,))
        self.assertEqual(await team._local_sign_box('camera-a', b'center'), (.2, .2, .6, .7))
        self.assertIsNotNone(await team._local_sign_box('camera-a', b'center'))
        self.assertIsNone(await team._local_sign_box('camera-b', b'center'))
        self.assertIsNone(await team._local_sign_box('camera-a', b'other'))
        self.assertEqual(team.read_text.await_count, 3)
        self.assertEqual(team.detector._detect.call_count, 4)

    async def test_open_vocabulary_tries_a_distinct_box_and_keeps_background_misses_cheap(self):
        agent, _ = self.agent([])
        await agent.skills.initialize()
        observation = await agent.skills.observe()
        decoy = ObjectCandidate('tree', .8, (30, 30, 300, 500))
        duplicate = ObjectCandidate('artificial tree', .7, (35, 35, 305, 500))
        target = ObjectCandidate('tree', .6, (550, 150, 800, 900))
        detector = OpenVocabularyDetector({'model_path': 'unused', 'queries': {'tree': ['tree', 'artificial tree']}})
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

        async def photo_verify(_target, _observation, required_text='', approach=False, *, suggested_box=None):
            return await verify(_target, _observation, suggested_box=suggested_box)

        agent.model.frame_object = photo_verify
        result = await agent._frame_photo('sign', observation, required_text='exact text', approach=True, index_only=True)
        self.assertTrue(result.uncertain)
        self.assertEqual(calls, [decoy.box, target.box])
        await agent._frame_photo('sign', observation, required_text='exact text', approach=True)
        self.assertEqual(calls, [decoy.box, target.box, None])

    async def test_unbounded_search_requires_observed_free_space_before_takeoff(self):
        spec = InstructionMission.parse({'instruction': 'Find a water bottle'})
        agent, robot = self.agent([{'skill': 'takeoff'}, {'skill': 'find', 'object': 'water bottle'}], spec=spec)

        async def occupied_only():
            return {'status': 'ready', 'frame_id': 'world', 'occupied': []}

        robot.local_map = occupied_only
        result = await agent.run()
        self.assertTrue(spec.map_limited)
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('observed free space', result['error'])
        self.assertFalse(robot.jobs)

    async def test_target_photos_are_saved_in_order_and_keep_the_exact_sign_text(self):
        text = ('飞到一颗绿色的树旁边，拍到整个树，再飞到一颗红色的树旁边，拍到整个树，'
                '再找到一个写着我在国新院很想你的牌子，拍到整个牌子，最后返回起点')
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
        self.assertEqual([photo['target'] for photo in result['captures']], ['一颗绿色的树', '一颗红色的树', 'a sign'])
        self.assertEqual(result['captures'][-1]['visual_check'], '我在国新院很想你')
        for photo in result['captures']:
            saved = self.memory.directory / photo['file']
            self.assertEqual(saved.parent.name, 'photos')
            original = self.memory.directory / 'observations' / (photo['image'] + '.jpg')
            self.assertEqual(saved.read_bytes(), original.read_bytes())
        self.assertEqual(robot.position, robot.home)

    async def test_range_photo_requires_measured_in_band_depth(self):
        spec = InstructionMission.parse({'instruction': 'Take a tree photo from 1–2 m', 'photo_distance_m': [1, 2]})
        scene = RoomScene((-1.5, -1.5, 0), (2, 1.5, 1.4), (), None, map_radius_m=2.5)
        steps = [{'skill': 'photograph_object', 'object': 'green tree', 'approach': True}, {'skill': 'return_home'}]
        agent, robot = self.agent(steps, spec=spec, scene=scene)
        camera = robot.camera

        async def camera_with_depth():
            image, meta = await camera()
            depth = 1550 if robot.position[0] >= 0.55 else 2800
            return image, {**meta, 'aligned_depth_mm': [[depth]*36 for _ in range(32)]}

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
            return image, {**meta, 'aligned_depth_mm': [[depth]*36 for _ in range(32)]}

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
        reference = {'observer_pose_m': (0, 0, 0.95), 'heading_rad': 0, 'odom_epoch': 1,
                     'box_1000': (466, 97, 534, 341)}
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
        base = {'observer_pose_m': (0, 0, 0.95), 'heading_rad': 0, 'odom_epoch': 1, 'gimbal_pitch_rad': 0.35,
                'box_1000': (450, 200, 550, 480), 'image': 'first', 'observed_at_s': 1}
        tilted = {**base, 'observer_pose_m': (0.5, 0, 0.95), 'gimbal_pitch_rad': 0.175, 'image': 'tilted'}
        later = {**tilted, 'observer_pose_m': (1.15, 0, 0.95), 'box_1000': (420, 200, 580, 610), 'image': 'later'}
        for frame in (base, tilted):
            agent.evidence = [frame]
            self.assertFalse(agent._subject_is_ready(plan, step, 0))
        agent.evidence = [later]
        self.assertTrue(agent._subject_is_ready(plan, step, 0))
        self.assertEqual(self.memory.context('SIM', 1)['recent'][0]['data']['range_reference_image'], 'tilted')

    async def test_photo_near_the_distance_limit_accounts_for_map_resolution(self):
        spec = InstructionMission.parse({'instruction': 'Photograph the toolbox', 'photo_range_source': 'lidar_map',
                                         'photo_distance_m': (0.4, 2.1)})
        agent, _ = self.agent([], spec=spec)
        await agent.skills.initialize()
        step = Step('photograph_object', 'toolbox', approach=True)
        view = {'observer_pose_m': (0, 0, 1.2), 'heading_rad': 0, 'box_1000': (415, 345, 575, 605),
                'observed_at_s': 1, 'image': 'toolbox', 'range_voxel_m': 0.1}
        for surface_range, accepted in ((2.097, False), (1.75, True), (0.46, False)):
            agent.evidence = [{**view, 'subject_depth_m': surface_range}]
            self.assertEqual(agent._subject_is_ready(agent.inbox.current, step, 0), accepted)

    async def test_photo_range_reestablishes_the_baseline_after_a_detour(self):
        agent, _ = self.agent([])
        await agent.skills.initialize()
        step = Step('photograph_object', 'tree', approach=True)
        plan = agent.inbox.current
        first = {'observer_pose_m': (0, 0, 0.95), 'heading_rad': 0.0, 'odom_epoch': 1,
                 'box_1000': (450, 220, 550, 490), 'image': 'first', 'observed_at_s': 1}
        detour = {**first, 'observer_pose_m': (0, 2, 0.95), 'heading_rad': 1.5708,
                  'image': 'detour', 'observed_at_s': 2}
        later = {**detour, 'observer_pose_m': (0, 3.5, 0.95), 'box_1000': (450, 200, 550, 740),
                 'image': 'later', 'observed_at_s': 3}
        for frame in (first, detour):
            agent.evidence = [frame]
            self.assertFalse(agent._subject_is_ready(plan, step, 0))
        agent.evidence = [later]
        self.assertTrue(agent._subject_is_ready(plan, step, 0))
        self.assertEqual(agent._photo_references[0]['image'], 'first')
        self.assertEqual(self.memory.context('SIM', 1)['recent'][0]['data']['range_reference_image'], 'detour')

    def test_large_subject_limits_the_next_photo_approach_leg(self):
        measured = PhotoRange(3.26, 3.02, 3.53, 'visual_estimate')
        box = (306, 212, 402, 873)
        self.assertAlmostEqual(photo_approach_distance(measured, (1, 2), box, retreat=False), 0.586, places=3)
        distant = PhotoRange(6.0, 5.0, 7.0, 'visual_estimate')
        self.assertEqual(photo_approach_distance(distant, (1, 2), (440, 300, 560, 650), retreat=False), 1.5)

    async def test_search_recalls_other_inspection_views_after_checking_first_hint(self):
        agent, _ = self.agent([])
        await agent.skills.initialize()
        step, plan = Step('photograph_object', text='toolbox'), agent.inbox.current
        hint = {'confirmed': False, 'score': .8, 'observer_pose_m': [0, 0, 1], 'heading_rad': 0,
                'bearing_deg': 10, 'box_1000': [200, 300, 700, 800], 'observed_at_s': 1, 'image': 'A'}
        epoch = agent.skills.frame.epoch
        for item in (hint, dict(hint, score=.2, bearing_deg=90), dict(hint, score=.6, image='B', bearing_deg=90)):
            agent.memory.remember_sighting(agent.device, epoch, step.text, item)
        first = await agent._recall_visual_target(plan, step, 2)
        self.assertEqual((first['image'], first['bearing_deg']), ('A', 10))
        agent._recalled_views.add(agent._recall_key(first, 2))
        second = await agent._recall_visual_target(plan, step, 2)
        self.assertEqual(second['image'], 'B')
        agent._recalled_views.add(agent._recall_key(second, 2))
        self.assertIsNone(await agent._recall_visual_target(plan, step, 2))

    async def test_photo_transit_recall_prefers_a_confirmed_view_near_the_required_range(self):
        spec = replace(mission(), photo_range_source='lidar_map', photo_distance_m=(0.4, 2.1))
        agent, _ = self.agent([], spec)
        await agent.skills.initialize()
        plan, step = agent.inbox.current, Step('photograph_object', text='toolbox', approach=True)
        sample = dict(heading_rad=0.0, bearing_deg=0.0, box_1000=[400, 350, 550, 600], observed_at_s=1)
        for image, x, score, depth, confirmed in [('blocked', 7, .838, 2.237, True), ('far', 2, .814, 7.61, True),
                                                  ('near', 6, .754, 1.994, True), ('hint', 4, .95, 1.5, False)]:
            sighting = dict(sample, image=image, observer_pose_m=[x, 0, 1], score=score, subject_depth_m=depth,
                            confirmed=confirmed)
            self.memory.remember_sighting(agent.device, agent.skills.frame.epoch, step.text, sighting)
        first = await agent._recall_visual_target(plan, step, 2)
        self.assertEqual(first['image'], 'blocked')
        agent._recalled_views.add(agent._recall_key(first, 2))
        for expected in ('near', 'far'):
            next_view = await agent._recall_visual_target(plan, step, 2, confirmed_only=True)
            self.assertEqual(next_view['image'], expected)
            agent._recalled_views.add(agent._recall_key(next_view, 2))
        self.assertIsNone(await agent._recall_visual_target(plan, step, 2, confirmed_only=True))

    async def test_new_photo_target_revisits_an_earlier_view_from_semantic_memory(self):
        spec = InstructionMission.parse({'instruction': 'Find several photo targets'})
        scene = RoomScene((-1.1, -1.1, 0), (2.5, 1.1, 1.4), (), None, map_radius_m=2.5)
        steps = [{'skill': 'photograph_object', 'object': 'tree', 'approach': True},
                 {'skill': 'move', 'offset_m': [0.6, 0, 0]},
                 {'skill': 'photograph_object', 'object': 'a sign', 'required_text': '我在国新院很想你'}]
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
        self.assertFalse(any(event['event'] == 'view_selected' and event['seq'] > recalled['seq'] for event in events))
        self.assertAlmostEqual(result['captures'][-1]['observer_pose_m'][0], 0.0)

    async def test_sign_camera_looks_behind_before_resuming_translation(self):
        agent, robot = self.agent([{'skill': 'photograph_object', 'object': 'a sign', 'required_text': 'exact text'},
                                   {'skill': 'return_home'}])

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
            return Detection(True, (410, 260, 620, 450)) if abs(observation.heading) > 2.8 else Detection(False)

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
        steps = [{'skill': 'photograph_object', 'object': 'tree'}, {'skill': 'move', 'offset_m': [0.6, 0, 0]},
                 {'skill': 'photograph_object', 'object': target_name, **({'required_text': text} if text else {})}]
        scene = RoomScene((-1.1, -1.1, 0), (2.5, 1.1, 1.4), (), None, map_radius_m=2.5)
        agent, _ = self.agent(steps, scene=scene)
        clipped = (898, 256, 999, 346)
        whole = (410, 260, 630, 450)

        class Detector:
            async def detect(self, target, observation):
                box = clipped if target == target_name and abs(observation.heading) < 0.1 else whole
                return (ObjectCandidate(target, .274, box),)

        async def frame_object(target, observation, required_text='', approach=False, *, suggested_box=None):
            return Detection(suggested_box == whole, suggested_box, required_text if suggested_box == whole else '')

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
        self.assertEqual((crate['skill'], crate['object'], crate['required_text']), ('photograph_object', '纸箱', 'A12'))
        self.assertEqual((bottle['skill'], bottle['object'], bottle['required_text']), ('find', 'the bottle', 'WATER'))

    async def test_indoor_search_uses_map_and_local_vision_without_an_auxiliary_model(self):
        from types import SimpleNamespace
        from uav_agent.cli import _search_policy, _visual_skills

        cfg = {'open_vocabulary': {'model_path': 'unused/owlv2'}}
        detector, _ = _visual_skills(cfg)
        policy = _search_policy(detector, cfg)
        self.assertIsNone(policy.auxiliary)
        self.assertIsNone(detector.reviewer)
        self.assertEqual(Path(detector.reader.path), Path('unused/InternVL3_5-1B-HF'))
        steps = (await policy.compile_instruction('Find the bottle labeled "WATER"'))['steps']
        self.assertEqual(steps, [{'skill': 'find', 'object': 'the bottle', 'required_text': 'WATER'}])
        self.assertEqual(await policy.select('the bottle', [{'id': 'best'}, {'id': 'next'}], {}), 'best')
        candidate = ObjectCandidate('a bottle', .8, (250, 180, 600, 650))
        detector.detect_image = AsyncMock(return_value=(candidate,))
        detector.reader.read_text = AsyncMock(return_value='WATER')
        photo = await policy.frame_object('the bottle', SimpleNamespace(jpeg=b'frame'), required_text='WATER')
        self.assertTrue(photo.confirmed)
        detector.reader.read_text.assert_awaited_once_with(b'frame', candidate.box)
        self.assertEqual(policy.text_requests, 0)

    def test_ov_counters_skip_cache_hits_and_count_two_camera_batches_once(self):
        from contextlib import nullcontext
        from io import BytesIO
        from types import SimpleNamespace
        from unittest.mock import Mock
        from PIL import Image
        from uav_agent.encircle import CarDetector
        from uav_agent.open_vocabulary import SearchPerception

        jpeg = BytesIO()
        Image.new('RGB', (80, 40)).save(jpeg, 'JPEG')
        frame = jpeg.getvalue()
        sign = SearchPerception({'model_path': 'unused'})
        moving = CarDetector('unused', ('cart', 'car'))
        for model in (sign, moving):
            model._model = Mock()
            model._model.config.model_type = 'owlv2'
            model._torch = SimpleNamespace(inference_mode=nullcontext)
            model._processor = Mock()
            model._processor.return_value.to.return_value = {}
            empty = SimpleNamespace(tolist=list)
            model._processor.post_process_grounded_object_detection.return_value = [
                {'boxes': empty, 'scores': empty}] * 2
        for _ in range(2):
            sign._detect(frame, (sign.sign_query, sign.written_sign_query))
        self.assertEqual(sign._model.call_count, 2)
        self.assertEqual(sign.settings()['ov_forward_calls'], 2)
        self.assertEqual(sign.settings()['ov_cache_hits'], 1)
        moving.detect_batch([frame, frame])
        self.assertEqual(moving._model.call_count, 1)
        self.assertEqual((moving.forward_calls, moving.image_inputs), (1, 2))

    async def test_only_lettered_candidates_use_the_shared_internvl_reader(self):
        import io
        from unittest.mock import Mock
        from PIL import Image
        from uav_agent.cli import _search_policy, _visual_skills

        root = self.memory.directory
        (root / 'config.json').write_text('{"model_type":"internvl"}')
        cfg = {'edge': {'model_path': str(root), 'device': 'cpu'},
               'open_vocabulary': {'model_path': 'unused/owlv2'}}
        detector, _ = _visual_skills(cfg)
        policy = _search_policy(detector, cfg)
        self.assertIs(detector.reader.vlm, policy.auxiliary)
        self.assertIsNone(policy.auxiliary.model)
        generate = policy.auxiliary._generate = Mock(return_value='A12')
        image = io.BytesIO()
        Image.new('RGB', (800, 600)).save(image, 'JPEG')
        frame = image.getvalue()
        item = ObjectCandidate('a sign', .81, (200, 200, 600, 600))
        await detector.recognize_image('board', frame, candidates=(), required_text='A12')
        await detector.recognize_image('board', frame, candidates=(item,))
        generate.assert_not_called()
        self.assertEqual(detector.settings()['ocr_calls'], 0)
        result = await detector.recognize_image('board', frame, candidates=(item,), required_text='A12')
        self.assertTrue(result.confirmed)
        prompt, _, crop = generate.call_args.args
        self.assertNotIn('A12', prompt)
        self.assertEqual(crop.size, (368, 276))
        self.assertEqual(detector.settings()['ocr_calls'], 1)
        self.assertEqual(detector.settings()['internvl_read_calls'], 1)
        self.assertEqual(detector.settings()['ocr_family'], 'internvl')
        self.assertEqual(detector.settings()['cloud_image_reviews'], 0)

    async def test_reader_rejects_unknown_checkpoint_before_loading_model(self):
        from PIL import Image
        import io
        from uav_agent.models import SceneTextReader

        root = self.memory.directory
        (root / 'config.json').write_text('{"model_type":"unsupported"}')
        image = io.BytesIO()
        Image.new('RGB', (80, 40)).save(image, 'PNG')
        reader = SceneTextReader(root, 'cpu')
        with self.assertRaisesRegex(ValueError, 'unsupported scene text reader'):
            await reader.read_text(image.getvalue(), (0, 0, 1000, 1000))
        self.assertIsNone(reader.vlm)
        self.assertIsNone(reader.model)
        self.assertEqual(reader.calls, 0)

    async def test_rectified_panel_requires_a_complete_independent_transcription(self):
        from uav_agent.open_vocabulary import SearchPerception

        label = SearchPerception.written_sign_query
        detector = SearchPerception({'model_path': 'unused', 'queries': {'board': [label]}})
        candidate = ObjectCandidate(label, .8, (100, 100, 900, 700))
        detector.detect_image = AsyncMock(return_value=(candidate,))
        detector.reader.read_text = AsyncMock(return_value='我在国新')
        detector.reader.read_blue_panel = AsyncMock(return_value='院很想你')
        options = {'required_text': '我在国新院很想你'}
        self.assertFalse((await detector.recognize_image('board', b'frame', **options)).confirmed)
        detector.reader.read_blue_panel.return_value = options['required_text']
        self.assertTrue((await detector.recognize_image('board', b'frame', **options)).confirmed)
        detector.reader.read_text.return_value = options['required_text']
        detector.reader.read_blue_panel.reset_mock()
        self.assertTrue((await detector.recognize_image('board', b'frame', **options)).confirmed)
        detector.reader.read_blue_panel.assert_not_awaited()

    def test_blue_panel_rectification_requires_a_visible_wide_panel(self):
        from PIL import Image, ImageDraw
        from uav_agent.models import SceneTextReader

        frame = Image.new('RGB', (180, 90), 'white')
        box = (0, 0, 1000, 1000)
        self.assertIsNone(SceneTextReader._blue_panel(frame, box))
        ImageDraw.Draw(frame).polygon([(20, 25), (155, 9), (157, 52), (20, 62)], fill='#18396d')
        panel = SceneTextReader._blue_panel(frame, box)
        self.assertGreater(panel.width, 2 * panel.height)

    async def test_photo_instruction_distinguishes_recognizable_from_whole_subject(self):
        model = InternVL('unused')
        instruction = ('靠近一颗绿色的树并拍照，再飞到一颗红色的树旁边并拍下清晰照片，'
                       '再找到一个写着我在国新院很想你的牌子并拍下能看清文字的照片，最后返回起点')
        result = (await model.compile_instruction(instruction))['steps']
        self.assertEqual([step['skill'] for step in result], ['photograph_object'] * 3 + ['return_home'])
        self.assertEqual([step['object'] for step in result[:3]], ['一颗绿色的树', '一颗红色的树', 'a sign'])
        self.assertEqual([step['approach'] for step in result[:3]], [True, True, False])
        self.assertTrue(all(not step['require_full_outline'] for step in result[:3]))
        self.assertEqual(result[2]['required_text'], '我在国新院很想你')
        whole = (await model.compile_instruction('Fly near a tree and photograph the entire tree'))['steps'][0]
        self.assertTrue(whole['require_full_outline'])

    async def test_photo_accepts_a_nearby_view_and_keeps_an_explicit_interval_strict(self):
        original = {'observer_pose_m': (0, 0, 0.95), 'heading_rad': 0.0, 'odom_epoch': 1,
                    'box_1000': (465, 250, 535, 550), 'image': 'first', 'observed_at_s': 1}
        far = {**original, 'observer_pose_m': (1.2, 0, 0.95),
               'box_1000': (459, 215, 541, 575), 'image': 'far', 'observed_at_s': 2}
        near = {**original, 'observer_pose_m': (3.0, 0, 0.95),
                'box_1000': (440, 175, 560, 825), 'image': 'near', 'observed_at_s': 3}
        step = Step('photograph_object', 'tree', approach=True, require_full_outline=False)
        for settings, accepted in (({}, True), ({'photo_distance_m': (1, 2)}, False)):
            spec = InstructionMission.parse({'instruction': 'Approach a tree and photograph it',
                                             'photo_range_source': 'visual_estimate', **settings})
            agent, _ = self.agent([], spec=spec)
            await agent.skills.initialize()
            for sighting in (original, far):
                agent.evidence = [sighting]
                self.assertFalse(agent._subject_is_ready(agent.inbox.current, step, 0))
            agent.evidence = [near]
            self.assertEqual(agent._subject_is_ready(agent.inbox.current, step, 0), accepted)

    async def test_failed_required_photo_skips_later_targets_but_still_returns(self):
        agent, robot = self.agent([{'skill': 'photograph_object', 'object': 'green tree'},
                                   {'skill': 'photograph_object', 'object': 'red tree'},
                                   {'skill': 'return_home'}], spec=mission(budget=4))
        attempted = []

        async def frame_object(target, observation, required_text='', approach=False):
            attempted.append(target)
            return Detection(False)

        agent.model.frame_object = frame_object
        result = await asyncio.wait_for(agent.run(), 10)
        self.assertEqual(attempted, ['green tree'])
        self.assertEqual(result['status'], 'inconclusive')
        self.assertEqual([step['status'] for step in result['results']], ['inconclusive', 'skipped', 'completed'])
        self.assertEqual(result['results'][1]['blocked_by_step'], 1)
        self.assertEqual(robot.position, robot.home)

    async def test_whole_object_photo_adjusts_and_restores_a_supported_gimbal(self):
        agent, robot = self.agent([{'skill': 'photograph_object', 'object': 'green tree'}])
        agent.skills.profile = replace(agent.skills.profile, capabilities=agent.skills.profile.capabilities | {'gimbal'})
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
            return Detection(False, (250, 0, 690, 810), 'the subject is too small or near an image edge', reframe=True)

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
        local = {'status': 'ready', 'free_status': 'ready', 'free_voxel_m': 0.2,
                 'free': [[x/10, y, 1.0] for x in (1, 3, 5, 7, 9) for y in (-0.1, 0.1)],
                 'occupied': [[0.5, 0.602, 1.0]]}
        observed = FreeSpace(local)
        self.assertTrue(observed.supports_leg(start, goal, clearance_m=0.50))
        self.assertIn('known obstacle 0.60 m', observed.corridor_issue(start, goal, clearance_m=0.70))
        partial = FreeSpace({**local, 'free': [point for point in local['free'] if point[1] > 0]})
        self.assertIn('incomplete LiDAR free-space coverage', partial.corridor_issue(start, goal, clearance_m=0.50))

    def test_search_prefers_long_frontiers_with_similar_view_coverage(self):
        spec = InstructionMission.parse({'instruction': 'Find a water bottle', 'exploration': {'max_leg_m': 3.0}})
        frame = MissionFrame((0.0, 0.0, 0.0), 0.0, 1)
        position = (0.0, 0.0, 0.95)
        state = {'position': position, 'heading': 0.0, 'odom_frame': 'world'}
        local = {'status': 'ready', 'frame_id': 'world', 'free_status': 'ready', 'free_voxel_m': 0.1,
                 'occupied': [], 'free': [[x/10, y/10, 0.95] for x in range(-31, 32) for y in range(-13, 14)]}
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
        view = ExplorationMap(spec).subject_view(frame, state, local, 0.0, retreat=False,
                                                 waypoint_id='approach', height_m=0.95)
        self.assertIsNotNone(view)
        self.assertEqual(view.waypoint.offset[2], 0.95)

    def test_exploration_reserves_planner_margin_at_the_observation_position(self):
        spec = replace(mission(), clearance_m=0.45, require_observed_free=True)
        frame = MissionFrame((0, 0, 0), 0, 1)
        state = {'position': (0, 0, 0.95), 'heading': 0, 'odom_frame': 'world'}
        local = {'status': 'ready', 'frame_id': 'world', 'planner_radius_m': 0.90,
                 'occupied': [[0.65, 0.86, 0.95]], 'free_status': 'ready', 'free_voxel_m': 0.1,
                 'free': [[x/10, y/10, 0.95] for x in range(-17, 18) for y in range(-17, 18)]}
        trace = {}
        ExplorationMap(spec).candidates(frame, state, local, trace=trace)
        cells = {(x, y): reason for x, y, reason in trace['grid']}
        self.assertEqual(cells[(0.65, 0.0)], 'occupied')
        self.assertEqual(cells[(1.30, 0.0)], 'eligible')

    async def test_photo_view_waits_for_acceptable_height_before_holding(self):
        agent, robot = self.agent([])
        await agent.skills.initialize()
        await agent.skills.takeoff()
        original_state = robot.state
        loop = asyncio.get_running_loop()
        start = loop.time()

        async def settling_state():
            height = 1.05 if loop.time() - start < 0.85 else 0.99
            return {**await original_state(), 'position': [0.6, 0, height],
                    'navigation': {'id': 'camera_view', 'state': 'executing'}}

        robot.state = settling_state
        try:
            settled = await agent.skills.wait_waypoint({'id': 'camera_view'}, (0.6, 0, 0.95), 0.0,
                                                        view_pose=True, view_height_tolerance_m=0.06, timeout_s=4)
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
        spec = InstructionMission.parse({'instruction': 'Survey a corridor', 'bounds': {
            'min_m': [-0.1, -0.2, 0], 'max_m': [3, 0.2, 1.4]}, 'exploration': {'spacing_m': 0.65, 'max_leg_m': 0.8}})
        explored = ExplorationMap(spec, visited={(0, 0), (1, 0), (2, 0)})
        frame = MissionFrame((0.0, 0.0, 0.0), 0.0, 1)
        state = {'position': (0.0, 0.0, 0.95), 'heading': 0.0, 'odom_frame': 'world'}
        local_map = {'status': 'ready', 'frame_id': 'world', 'occupied': []}
        views = explored.candidates(frame, state, local_map)
        self.assertTrue(views[0].transit)
        self.assertEqual(views[0].cell, (1, 0))

    def test_frontier_backtrack_requires_new_visible_space_at_the_destination(self):
        spec = InstructionMission.parse({'instruction': 'Survey a corridor', 'bounds': {
            'min_m': [-0.1, -0.2, 0], 'max_m': [2, 0.2, 1.4]}, 'exploration': {
                'strategy': 'frontier', 'spacing_m': 0.65, 'max_leg_m': 0.8}})
        explored = ExplorationMap(spec, visited={(0, 0), (1, 0)})
        explored.observed_neighbors[(1, 0)] = ((0, 0), (2, 0))
        explored.looked = {(cell, direction) for cell in explored.visited for direction in range(4)}
        frame = MissionFrame((0.0, 0.0, 0.0), 0.0, 1)
        state = {'position': (0.0, 0.0, 0.95), 'heading': 0.0}
        local_map = {'status': 'ready', 'frame_id': 'world', 'occupied': [], 'free_status': 'ready',
                     'free_voxel_m': 0.1, 'free': [[x/10, y/10, 0.95] for x in range(-8, 28) for y in range(-8, 9)]}
        self.assertTrue(explored.candidates(frame, state, local_map)[0].transit)
        explored.seen.update((x, 0) for x in range(8))
        self.assertEqual(explored.candidates(frame, state, local_map), [])

    def test_instruction_clauses_preserve_order_and_signs(self):
        phrases = instruction_clauses('Move forward 0.25 meters, turn left 30 degrees, describe the scene, and return home.')
        self.assertEqual([action_choices(text) for text in phrases], ['4', '4', '3', '7'])
        self.assertEqual(motion_arguments(phrases[0])['offset_m'], [0.25, 0.0, 0.0])
        self.assertEqual(motion_arguments('向右转30度')['yaw_deg'], -30)
        self.assertEqual(motion_arguments('向左移动20厘米')['offset_m'], [0.0, 0.2, 0.0])
