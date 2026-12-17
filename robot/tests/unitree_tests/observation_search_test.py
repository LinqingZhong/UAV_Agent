"""Only loopback, synthetic camera and simulated chassis."""

import asyncio
import math
import tempfile
import threading
import unittest
from pathlib import Path

from robot_sdk.unitree.gateway import serve
from robot_sdk.unitree.observation_turn import TurnRate
from robot_sdk.unitree.waypoints import Routes, route_params

from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, MissionFrame, PlanInbox
from uav_agent.models import Detection
from uav_agent.robot import RobotProfile
from uav_agent.unitree.exploration import Go2ExplorationMap
from uav_agent.unitree.instruction_agent import Go2InstructionAgent
from uav_agent.unitree.robot import Go2Skills, UnitreeRobot

if __package__:
    from .fleet_sim import GroundRoom
else:
    from fleet_sim import GroundRoom


class OcclusionModel:
    def __init__(self):
        self.samples = []

    async def compile_instruction(self, text):
        return {'steps': [{'skill': 'find', 'object': 'green tree'}, {'skill': 'return_home'}]}

    async def select(self, target, choices, context):
        return choices[0]['id']

    async def detect(self, target, observation):
        self.samples.append((observation.pose, observation.heading))
        visible = abs(observation.pose[1]) > 0.3 and abs(observation.heading) > 0.2
        return Detection(visible, (460, 300, 540, 670), uncertain=not visible)


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.sim = GroundRoom()
        self.routes = Routes(self.sim)
        self.routes.drive = self.sim
        self.routes.lidar = self.sim

    def turn(self, yaw):
        return self.routes.submit(
            dict(points=[[0, 0, 0.3]], frame='map', task_id='turn', execution='live', observe_yaw_rad=yaw)
        )

    def test_search_brakes_earlier_without_changing_final_turns(self):
        for sign in (-1, 1):
            search = TurnRate(search=True)
            normal = TurnRate()
            for c in (search, normal):
                self.assertEqual(c.command(sign * math.radians(74), 1), sign * 0.45)
            self.assertAlmostEqual(search.command(sign * math.radians(8.4), 2), sign * 0.22)
            self.assertEqual(search.command(sign * math.radians(6.9), 2.2), 0)
            self.assertEqual(search.command(sign * math.radians(7.4), 2.3), 0)
            self.assertGreater(abs(normal.command(sign * math.radians(6.9), 2.2)), 0)

    def test_original_anchor_only_for_live_observation_turns(self):
        params = dict(
            points=[[0, 0, 0.3]],
            frame='map',
            task_id='yaw',
            execution='live',
            observe_yaw_rad=0.4,
            search_anchor=[0, 0, 0.3],
        )
        self.assertEqual(route_params(params)['search_anchor'], params['search_anchor'])
        for anchor in ([0.121, 0, 0.3], [True, 0, 0.3], [math.nan, 0, 0.3], [], None):
            with self.assertRaises(ValueError):
                route_params(dict(params, search_anchor=anchor))
        del params['observe_yaw_rad']
        with self.assertRaises(ValueError):
            route_params(params)

    def test_search_gateway_stops_on_cumulative_drift(self):
        # Relative to this waypoint the displacement is 4 cm. Relative to the
        # start of the search it is 13 cm. The gateway must not start a pivot.
        job = self.routes.submit(
            dict(
                points=[[-0.04, 0, 0.3]],
                frame='map',
                task_id='search',
                execution='live',
                observe_yaw_rad=0.5,
                search_anchor=[-0.13, 0, 0.3],
            )
        )
        receipt = self.routes.snapshot(job.id, 1)
        self.assertIn('cumulative', receipt['error']['message'])
        self.assertEqual(self.sim.room.heading, 0)

    def test_shortest_arc_and_settling(self):
        self.sim.room.heading = math.radians(172)
        job = self.turn(math.radians(-172))
        receipt = self.routes.snapshot(job.id, 4)
        self.assertEqual(receipt['phase'], 'succeeded', receipt)
        self.assertLessEqual(
            abs(math.remainder(self.sim.room.heading - math.radians(-172), 2 * math.pi)), math.radians(5)
        )
        self.assertEqual(len(self.sim.room.history), 1)

    def test_cancel_and_no_translation(self):
        job = self.turn(2.0)
        self.routes.cancel(job.id)
        self.assertEqual(self.routes.snapshot(job.id, 1)['phase'], 'canceled')
        self.assertFalse(self.sim.room.routes)

    def test_obstacle_prevents_rotation(self):
        self.sim.read = lambda: dict(
            status='ready', epoch='1', frame_id='odom', voxel_m=0.1, occupied=[[0.25, 0, 0.3]]
        )
        job = self.turn(1.0)
        self.assertIn('clearance', self.routes.snapshot(job.id, 1)['error']['message'])
        self.assertEqual(self.sim.room.heading, 0.0)

    def test_stale_pose_prevents_rotation(self):
        self.sim.odometry = lambda: dict(received_age_s=1.0)
        job = self.turn(1.0)
        self.assertIn('odometry', self.routes.snapshot(job.id, 1)['error']['message'])
        self.assertEqual(self.sim.room.heading, 0.0)

    def test_lease_change_stops_turn(self):
        def lose_lease(rate):
            self.sim.lease_epoch = 'new'

        self.sim.turn = lose_lease
        job = self.turn(1.0)
        self.assertIn('lease', self.routes.snapshot(job.id, 1)['error']['message'])
        self.assertFalse(self.sim.room.routes)

    def test_missing_map_prevents_turn(self):
        self.sim.read = lambda: dict(status='stale')
        job = self.turn(1.0)
        self.assertIn('map', self.routes.snapshot(job.id, 1)['error']['message'])
        self.assertEqual(self.sim.room.heading, 0.0)

    def test_invalid_preview_or_yaw(self):
        for mode, yaw in [('preview', 1.0), ('live', math.nan), ('live', 4.0)]:
            with self.assertRaises(ValueError):
                route_params(
                    dict(points=[[0, 0, 0.3]], frame='map', task_id='a', execution=mode, observe_yaw_rad=yaw)
                )

    def test_no_side_step_through_blocked_corridor(self):
        exp = Go2ExplorationMap(self.sim.room.mission, alternate_bearing_deg=0.0)
        state = dict(position=[0, 0, 0.3], heading=0, backend='unitree', odom_frame='odom')
        frame = MissionFrame((0.0, 0.0, 0.3), 0.0, 0)
        scan = dict(status='ready', frame_id='odom', occupied=[[0, 0.3, 0.3], [0, -0.3, 0.3]])
        views = exp.candidates(frame, state, scan)
        self.assertFalse(any(v.waypoint.id.startswith('side_') for v in views))

    def test_agent_changes_view_before_confirming_and_returns(self):
        with (
            serve(self.routes, 'go2_sim', '127.0.0.1', 0, 'local', self.sim, self.sim) as sdk,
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
                model = OcclusionModel()
                self.sim.room.step_s = 0.01
                agent = Go2InstructionAgent(
                    Go2Skills(robot, profile, self.sim.room.mission),
                    model,
                    PlanInbox(Assignment(1, 'execute')),
                    memory,
                    trace_views=True,
                )
                report = asyncio.run(agent.run())
                self.assertEqual(report['status'], 'found', report)
                self.assertGreaterEqual(len(model.samples), 5)
                self.assertTrue(all(p[1] == 0 for p, h in model.samples[:2]))
                self.assertTrue(all(abs(p[1]) > 0.3 for p, h in model.samples[2:]))
                self.assertAlmostEqual(model.samples[2][1], 0.0)  # before yaw correction
                self.assertTrue(all(abs(h) > 0.2 for p, h in model.samples[-2:]))
                self.assertAlmostEqual(model.samples[-1][1], model.samples[-2][1])
                self.assertEqual(agent.view_traces[0]['branch'], 'alternate_view')
                self.assertEqual(len(report['evidence']), 2)
                self.assertLess(math.dist(self.sim.room.position, self.sim.room.home), 0.01)
                self.assertEqual([j.phase for j in self.routes.jobs.values()], ['succeeded'] * 3)
            finally:
                sdk.shutdown()
                memory.close()

    def test_arrival_and_mid_turn_sightings_need_two_stationary_frames(self):
        from uav_agent.exploration import CandidateView
        from uav_agent.mission import Waypoint

        class SweepAgent(Go2InstructionAgent):
            def _candidate_views(self, *args):
                return [CandidateView(Waypoint('sweep', (-0.6, 0.0, 0.0), 105.0), 0.6, 1.0, (-1, 0))]

        for at_arrival in (True, False):
            sim = GroundRoom()
            sim.room.step_s = 0.01
            routes = Routes(sim)
            routes.drive = routes.lidar = sim
            samples = []

            class Model(OcclusionModel):
                async def detect(self, target, observation):
                    h = math.degrees(observation.heading)
                    samples.append(h)
                    visible = observation.pose[0] < -0.4 and (abs(h) < 6 if at_arrival else 36 < h < 72)
                    return Detection(visible, (450, 300, 550, 750) if visible else None)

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
                    agent = SweepAgent(
                        Go2Skills(robot, profile, sim.room.mission),
                        Model(),
                        PlanInbox(Assignment(1, 'execute')),
                        memory,
                    )
                    report = asyncio.run(agent.run())
                    self.assertEqual(report['status'], 'found', (report, samples))
                    self.assertEqual(len(report['evidence']), 2)
                    self.assertAlmostEqual(samples[-1], samples[-2])
                    self.assertAlmostEqual(samples[2], 0.0)
                    turns = [j for j in routes.jobs.values() if 'observe_yaw_rad' in j.params]
                    if at_arrival:
                        self.assertEqual(len(turns), 0)
                    else:
                        self.assertEqual(len(turns), 2)
                        self.assertEqual(turns[0].params['search_anchor'], turns[1].params['search_anchor'])
                        self.assertGreaterEqual(len(set(round(h) for h in samples[3:-2])), 2)
                        self.assertTrue(36 < samples[-1] < 72)
                    self.assertLess(math.dist(sim.room.position, sim.room.home), 0.01)
                finally:
                    sdk.shutdown()
                    memory.close()
