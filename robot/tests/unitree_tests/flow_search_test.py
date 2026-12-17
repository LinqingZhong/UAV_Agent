"""Offline search, braking and fallback checks. All SDK traffic is loopback."""

import asyncio
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from robot_sdk.unitree.gateway import serve
from robot_sdk.unitree.waypoints import Routes, route_params

from uav_agent.exploration import CandidateView
from uav_agent.instructions import Step
from uav_agent.memory import MissionMemory
from uav_agent.mission import Assignment, MissionFrame, PlanInbox, Waypoint
from uav_agent.models import Detection
from uav_agent.robot import RobotProfile
from uav_agent.unitree.live_worker import Search
from uav_agent.unitree.open_search import FlowSearchMap, handoff_cost, motion_priority, search_mission
from uav_agent.unitree.robot import Go2Skills, UnitreeRobot
from uav_agent.unitree.search_pipeline import clear_negative
from uav_agent.unitree.visual_coverage import VisualCoverage

if __package__:
    from .fleet_sim import GroundRoom
else:
    from fleet_sim import GroundRoom


class SweepGatewayTests(unittest.TestCase):
    def setUp(self):
        self.sim = GroundRoom()
        self.routes = Routes(self.sim)
        self.routes.drive = self.routes.lidar = self.sim
        self.params = dict(
            frame='map',
            task_id='sweep',
            points=[[0, 0, 0.3]],
            execution='live',
            search_anchor=[0, 0, 0.3],
            observe_yaw_rad=math.radians(110),
            sweep_rate_rad_s=0.36,
        )

    def test_requires_bounded_rate_and_search_anchor(self):
        for rate in (None, 0, 0.46, math.inf, math.nan, True):
            with self.assertRaises(ValueError):
                route_params(dict(self.params, sweep_rate_rad_s=rate))
        self.params.pop('search_anchor')
        with self.assertRaises(ValueError):
            route_params(self.params)

    def test_reject_excessive_arc_before_turning(self):
        self.sim.turn = Mock()
        job = self.routes.submit(dict(self.params, observe_yaw_rad=2.6))
        self.assertEqual(self.routes.snapshot(job.id, 1)['phase'], 'failed')
        self.sim.turn.assert_not_called()

    def test_cancel_wins_over_candidate_and_wrong_owner_cannot_brake(self):
        job = self.routes.submit(self.params)
        with self.assertRaises(ValueError):
            self.routes.finish_sweep(job.id, 'other')
        self.assertIsNone(job.sweep_stop)
        self.routes.finish_sweep(job.id, 'sweep')
        self.routes.cancel(job.id)
        self.assertEqual(self.routes.snapshot(job.id, 1)['phase'], 'canceled')

    def test_projected_drift_stops_early_and_holds(self):
        rates = []

        def turn(rate):
            rates.append(rate)
            self.sim.room.heading += 0.20
            if self.sim.room.heading >= 0.98:
                self.sim.room.position = (0.065, 0, 0.3)

        self.sim.turn = turn
        job = self.routes.submit(self.params)
        result = self.routes.snapshot(job.id, 2)
        self.assertEqual(result['phase'], 'succeeded', result)
        self.assertEqual(result['sweep_stop'], 'drift_margin')
        self.assertAlmostEqual(result['sweep_yaw'], 1)
        self.assertTrue(all(0 < rate <= 0.36 for rate in rates))
        self.assertGreaterEqual(result['elapsed_s'], 0.35)

    def test_hard_drift_limit_still_fails(self):
        self.sim.turn = lambda rate: setattr(self.sim.room, 'position', (0.13, 0, 0.3))
        job = self.routes.submit(self.params)
        self.assertEqual(self.routes.snapshot(job.id, 1)['phase'], 'failed')

    def test_no_intermediate_stop_on_clear_arc(self):
        rates = []

        def turn(rate):
            rates.append(rate)
            self.sim.room.heading += 0.15

        self.sim.turn = turn
        self.sim.stop = Mock()
        result = self.routes.snapshot(self.routes.submit(self.params).id, 2)
        self.assertEqual(result['phase'], 'succeeded', result)
        self.assertIsNone(result['sweep_stop'])
        self.assertGreater(math.degrees(self.sim.room.heading), 100)
        self.assertTrue(rates)
        self.assertIsNone(self.routes.finish_sweep(result['id'], 'sweep')['sweep_stop'])


class FlowPolicyTests(unittest.TestCase):
    def test_handoff_prefers_aligned_motion_and_wraps_heading(self):
        def cost(yaw):
            view = CandidateView(Waypoint('test', (-1, 0, 0), yaw), 1, None, (-2, 0))
            return handoff_cost(view, (0, 0, 0), -178)

        self.assertAlmostEqual(cost(-180), 0.10)
        self.assertLess(cost(179), cost(160))

    def test_visibility_wraps_bins_and_preserves_the_closest_return(self):
        coverage = VisualCoverage()
        obstacles = np.array([[1, -0.01, 0], [2, 0.01, 0], [-1, 0, 0], [0, 1, 2], [0.1, 0, 0]])
        args = (0, 0, 0), obstacles, 0.25
        visibility = coverage.visibility(*args)
        front, shadow = coverage.sector_cells(visibility, 0, 60)
        self.assertIn((4, 0), front)
        self.assertIn((6, 0), shadow)
        self.assertIn((12, -1), shadow)
        self.assertIn((12, 1), shadow)
        self.assertEqual((front, shadow), coverage.footprint(args[0], 360, obstacles[::-1], 0.25, 60))
        for yaw in (-180, 180):
            self.assertIn((-10, 0), coverage.sector_cells(visibility, yaw, 60)[1])
        self.assertIn((0, 10), coverage.sector_cells(visibility, 90, 60)[0])
        self.assertFalse(coverage.footprint(args[0], 0, obstacles[:0], 0.25, 60)[1])

    def test_negative_requires_explicit_no_without_evidence(self):
        self.assertTrue(clear_negative(Detection(False, detail=' No ')))
        for detection in (
            Detection(False),
            Detection(False, detail='No', uncertain=True),
            Detection(False, detail='No', reframe=True),
            Detection(True, detail='No'),
            Detection(False, (1, 2, 3, 4), 'No'),
            Detection(False, detail='No target?'),
        ):
            self.assertFalse(clear_negative(detection))

    def test_movement_cost_and_forward_continuity(self):
        direct = motion_priority(10, 1.2, 0, 0)
        self.assertGreater(direct, motion_priority(10, 1.2, 70, 0))
        self.assertGreater(direct, motion_priority(10, 1.2, 0, 45))
        self.assertGreater(motion_priority(10, 1.2, 0, 0, True), direct)

    def test_flow_requires_capability_and_unions_the_swept_area(self):
        frame = MissionFrame((0, 0, 0.3), 0, 0)
        state = dict(position=(1, 0, 0.3), heading=0, backend='unitree', observation_turn=True)
        scan = dict(status='ready', frame_id='odom', voxel_m=0.15, occupied=[])
        search = FlowSearchMap(search_mission('find a tree'))
        search.mark_observed((1, 0, 0), 0, frame, scan)
        search.coverage.moves = 1
        old = search.candidates(frame, state, scan)
        self.assertEqual(abs(old[0].waypoint.yaw_deg), 60)
        state['search_sweep'] = True
        views = search.candidates(frame, state, scan)
        self.assertEqual(abs(views[0].waypoint.yaw_deg), 110)
        self.assertGreater(views[0].new_visible_cells, old[0].new_visible_cells)
        self.assertLess(views[0].new_visible_cells, 2 * old[0].new_visible_cells)

    def test_single_negative_then_candidate_brakes_and_needs_two_stationary_images(self):
        class Room(GroundRoom):
            def capture(self):
                stamp, jpeg = super().capture()
                return time.time(), jpeg + str(stamp).encode()

        class Agent(Search):
            def _candidate_views(self, *args):
                return [CandidateView(Waypoint('sweep', (0, 0, 0), 110), 0, None, (0, 0), orientation=1)]

            async def _ground_conflict(self, *args):
                return False

        class Model:
            async def detect(self, target, obs):
                await asyncio.sleep(0.04)
                if obs.heading < 0.15:
                    return Detection(False, detail='No')
                return Detection(True, (150, 200, 450, 700), 'Yes')

        sim = Room()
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
                agent.steps = (Step('find', 'box'),)
                report = asyncio.run(agent.run())
                events = memory.context(profile.id, 100)['recent']
                names = [e['event'] for e in events]
                self.assertEqual(report['status'], 'found', report)
                self.assertEqual(names.count('clear_negative'), 1)
                self.assertEqual(names.count('observation'), 3)
                self.assertEqual(names.count('sweep_stopped'), 1)
                self.assertEqual(len({e['image'] for e in report['evidence']}), 2)
                self.assertEqual(next(iter(routes.jobs.values())).sweep_stop, 'candidate')
                self.assertLess(sim.room.heading, 1.5)
                self.assertIsNone(robot.sweep_rate)
            finally:
                sdk.shutdown()
                memory.close()
