"""Check the aircraft and Go2 registration boundaries without connecting to any device."""

import subprocess
import sys
import unittest

from uav_agent.cli import _profile
from uav_agent.exploration import ExplorationMap
from uav_agent.fleet_tasks import FleetTasks
from uav_agent.instruction_agent import InstructionAgent
from uav_agent.mission import Assignment, MissionFrame, PlanInbox
from uav_agent.robot import RobotProfile, RobotSkills
from uav_agent.unitree.exploration import Go2ExplorationMap
from uav_agent.unitree.instruction_agent import Go2InstructionAgent
from uav_agent.unitree.robot import Go2Skills, UnitreeRobot

if __package__:
    from .fleet_sim import GroundRoom, SimTasks
else:
    from fleet_sim import GroundRoom, SimTasks


class AgentIsolationTests(unittest.TestCase):
    def setUp(self):
        self.room = GroundRoom().room
        self.flight = RobotProfile(
            'owl', frozenset({'waypoint', 'camera', 'map3d', 'flight'}), frozenset({'ego_planner'})
        )
        self.ground = RobotProfile('go2', frozenset({'waypoint', 'camera', 'map3d'}), frozenset({'unitree'}))
        self.adapter = UnitreeRobot('127.0.0.1', 1, 'unused', robot_id='go2')

    def test_default_imports_do_not_load_go2_strategy(self):
        code = (
            'import sys, uav_agent.cli, uav_agent.fleet_tasks, uav_agent.simulation_viewer; '
            'assert not any(k.startswith("uav_agent.unitree") for k in sys.modules)'
        )
        subprocess.run([sys.executable, '-B', '-c', code], check=True)

    def test_provider_requires_explicit_registration(self):
        raw = dict(id='test', capabilities=['waypoint', 'camera'])
        self.assertEqual(_profile(raw).allowed_backends, {'ego_planner'})
        self.assertEqual(_profile(dict(raw, provider='unitree')).allowed_backends, {'unitree'})
        with self.assertRaises(ValueError):
            _profile(dict(raw, allowed_backends=['unitree']))
        with self.assertRaises(ValueError):
            _profile(dict(raw, provider='unitree', capabilities=['waypoint', 'camera', 'flight']))

    def test_reject_aircraft_and_mixed_profiles(self):
        for robot, profile in (
            (self.room, self.ground),
            (self.adapter, self.flight),
            (self.adapter, RobotProfile('mixed', self.flight.capabilities, frozenset({'unitree'}))),
        ):
            with self.assertRaises(ValueError):
                Go2Skills(robot, profile, self.room.mission)
        with self.assertRaises(TypeError):
            Go2InstructionAgent(RobotSkills(self.room, self.flight, self.room.mission), None, None, None)
        with self.assertRaises(ValueError):
            Go2ExplorationMap(self.room.mission).candidates(
                MissionFrame((0, 0, 0), 0, 0),
                {'position': [0, 0, 0], 'heading': 0, 'backend': 'ego_planner'},
                {'status': 'ready', 'occupied': []},
            )

    def test_fleet_factories_do_not_share_strategy(self):
        self.assertIs(FleetTasks.instruction_type, InstructionAgent)
        self.assertIs(FleetTasks.skills_type, RobotSkills)
        self.assertIs(SimTasks.instruction_type, Go2InstructionAgent)
        self.assertIs(SimTasks.skills_type, Go2Skills)
        for cls, robot, profile, expected in (
            (SimTasks, self.adapter, self.ground, Go2ExplorationMap),
            (FleetTasks, self.room, self.flight, ExplorationMap),
        ):
            skills = cls.skills_type(robot, profile, self.room.mission)
            agent = cls.instruction_type(skills, None, PlanInbox(Assignment(1, 'execute')), None)
            self.assertIs(type(agent.exploration), expected)
        self.assertTrue(InstructionAgent.initial_rear_view)
        self.assertEqual(InstructionAgent.observation_attempts, 2)
        self.assertFalse(Go2InstructionAgent.initial_rear_view)
        self.assertEqual(Go2InstructionAgent.observation_attempts, 1)
