"""Adapt approved fleet skills to the single-device instruction harness."""

from __future__ import annotations

import asyncio
import json
import math
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from .cooperative import FleetTask
from .fleet_frames import FleetFrames, FleetRegion
from .instruction_agent import InstructionAgent
from .map_skills import MapSkills
from .memory import MissionMemory
from .mission import Assignment, InstructionMission, MissionFrame, PlanInbox
from .qwen import QwenAgentModel
from .robot import RobotProfile, RobotSkills, SdkRobot, SkillError


class AssignedModel:
    """System 2 supplies validated skills; the device model still perceives and chooses views."""

    def __init__(self, local, steps):
        self.local, self.steps = local, steps

    def __getattr__(self, name):
        return getattr(self.local, name)

    async def compile_instruction(self, _instruction):
        return {'steps': self.steps}

    async def warm_up(self):
        warm_up = getattr(self.local, 'warm_up', None)
        if warm_up:
            await warm_up()


class ReportingAgent(InstructionAgent):
    emit = None

    def record(self, kind, revision=None, **data):
        super().record(kind, revision, **data)
        if self.emit and kind == 'target_found':
            self.emit(
                self.device,
                kind,
                {**data, 'observer_position': self.skills.navigation_position(self.last_state)},
            )


class InstructionWorker:
    """A device-local model, memory and maps for each assignment.

    Live SDK execution is intentionally rejected here until a peer-aware trajectory
    adapter exists. The ordinary console owns SDK flights through its existing lease.
    This adapter runs the full harness on shared-world simulation ports.
    """

    def __init__(
        self,
        robot,
        profile: RobotProfile,
        mission: InstructionMission,
        model,
        frames: FleetFrames,
        regions: dict[str, FleetRegion],
        operating_area: FleetRegion,
        output: Path,
    ):
        if isinstance(robot, SdkRobot) and not isinstance(self, SdkInstructionWorker):
            raise ValueError('cooperative SDK execution requires a peer-aware trajectory adapter')
        self.robot, self.profile, self.mission, self.model = robot, profile, mission, model
        self.frames, self.regions, self.operating_area, self.output = frames, regions, operating_area, output

    async def state(self):
        return await self.robot.state()

    async def can_navigate(self, destination):
        state = await self.state()
        position = tuple(state['position'])
        if state.get('height_reference') is not None:
            position = (*position[:2], state['height_reference']['ground_z_m'])
        home = MissionFrame(position, state['heading'], state['odom_epoch'])
        previous = self.robot.mission
        try:
            bounds = self.operating_area.mission_bounds(self.frames, self.profile.id, home)
            mission = replace(self.mission, lower=tuple(bounds['min_m']), upper=tuple(bounds['max_m']))
            self.robot.configure_mission(mission)
            self._steps(
                FleetTask('preview', self.profile.id, 'navigate', destination=destination),
                mission,
                home,
                bounds,
                0,
            )
            return True
        except (ValueError, SkillError):
            return False
        finally:
            self.robot.configure_mission(previous)

    async def prepare(self, task: FleetTask, revision: int):
        state = await self.state()
        self.frames.update(self.profile.id, state)
        position = tuple(state['position'])
        if state.get('height_reference') is not None:
            position = (*position[:2], state['height_reference']['ground_z_m'])
        home = MissionFrame(position, state['heading'], state['odom_epoch'])
        region = self.regions[task.region] if task.region else self.operating_area
        if task.skill == 'hold':
            # This assignment compiles to status only. A stationary point has no horizontal axes to align.
            shared = self.frames.to_shared(self.profile.id, position)
            if not region.contains(shared):
                raise ValueError('assigned region excludes launch position')
            bounds = {'min_m': (0, 0, 0), 'max_m': (0, 0, region.upper[2] - shared[2])}
        else:
            bounds = region.mission_bounds(self.frames, self.profile.id, home)
        mission = replace(
            self.mission,
            lower=tuple(bounds['min_m']),
            upper=tuple(bounds['max_m']),
            instruction=f'Fleet assignment {task.id}',
            continuous_transit=False,
            # Peer cancellation can leave the next rectangular assignment at a
            # diagonal heading. Keep the fleet's axis-aligned search policy.
            occlusion_aware=False,
        )
        if not mission.contains((0, 0, 0)):
            raise ValueError('assigned region excludes launch position')
        configure = getattr(self.robot, 'configure_mission', None)
        if configure:
            configure(mission)
        steps = self._steps(task, mission, home, bounds, revision)
        folder = self.output / self.profile.id / f'phase-{revision}'
        memory = MissionMemory(folder)
        maps = MapSkills(self.robot, self.profile.id, folder / 'maps')
        agent = ReportingAgent(
            RobotSkills(self.robot, self.profile, mission, maps=maps),
            AssignedModel(self.model, steps),
            PlanInbox(Assignment(revision, 'execute')),
            memory,
            open_detector=self.model.detector if isinstance(self.model, QwenAgentModel) else None,
        )
        agent.fleet_registration = asdict(self.frames.require(self.profile.id))
        memory.record(self.profile.id, revision, 'fleet_registration', registration=agent.fleet_registration)
        try:
            from .web_mission import prepare

            await prepare(agent)
        except BaseException:
            await agent.skills.close_maps()
            memory.close()
            raise
        return agent

    def _steps(self, task, mission, home, bounds, revision):
        if task.skill == 'map_area':
            return [{'skill': 'map_area', 'bounds': bounds, 'map_name': f'region-{revision}'}]
        if task.skill == 'find':
            return [{'skill': 'find', 'object': task.target}, {'skill': 'return_home'}, {'skill': 'land'}]
        if task.skill == 'hold':
            return [{'skill': 'status'}]
        point = home.to_local(self.frames.to_local(self.profile.id, task.destination))
        if not mission.contains(point) or abs(point[2] - mission.takeoff_height) > 0.01:
            raise ValueError('rendezvous point outside operating area or survey altitude')
        start = home.to_world((0, 0, mission.takeoff_height))
        destination = home.to_world(point)
        planner = getattr(self.robot, 'navigation_path', None)
        if planner is None:
            raise ValueError('rendezvous requires a route planner')
        path = planner(destination, start)
        if len(path) > 4:
            raise ValueError('rendezvous exceeds this assignment leg budget')
        steps = [{'skill': 'takeoff', 'height_m': mission.takeoff_height}]
        previous = (0, 0, mission.takeoff_height)
        for destination in path:
            local = home.to_local(destination)
            offset = tuple(a - b for a, b in zip(local, previous))
            if math.dist(local, previous) > 1e-6:
                steps.append({'skill': 'move', 'offset_m': offset})
            previous = local
        return [*steps, {'skill': 'wait', 'seconds': 0.2}, {'skill': 'return_home'}, {'skill': 'land'}]

    async def execute(self, prepared, emit):
        prepared.emit = emit
        try:
            result = await prepared.run(initialized=True)
        except asyncio.CancelledError:
            # EdgeAgent.run finishes bounded flight cleanup before it propagates cancellation.
            result = prepared.report()
        return {**result, 'fleet_registration': prepared.fleet_registration}

    async def discard(self, prepared):
        await prepared.skills.close_maps()
        prepared.memory.close()


class SdkInstructionWorker(InstructionWorker):
    """Partitioned flights use the SDK's hard trajectory bounds and shared ownership API.

    A region is a reserved volume for the whole flight, including return/landing.
    Cross-region rendezvous is refused until SDK peer trajectory avoidance exists.
    """

    async def can_navigate(self, destination):
        return False

    async def prepare(self, task, revision):
        from robot_sdk.flight_ownership import verify_operator_api

        if task.skill not in ('map_area', 'find', 'hold'):
            raise ValueError('SDK cooperative flights currently require disjoint reserved regions')
        health = await asyncio.to_thread(verify_operator_api, self.robot.client)
        if health.get('trajectory_bounds_api') != 1:
            raise ValueError('SDK hard trajectory bounds are required for partitioned flight')
        state = await self.state()
        if not state.get('grounded') or state.get('armed') is not False:
            raise ValueError('partitioned flight requires grounded disarmed aircraft')
        battery = state.get('battery_fraction')
        if type(battery) not in (int, float) or not max(0.30, self.profile.min_battery) <= battery <= 1:
            raise ValueError('partitioned flight preflight battery is below takeoff minimum')
        prepared = await super().prepare(task, revision)
        prepared.fleet_owner_attempted = False
        prepared.fleet_owner_file = prepared.memory.directory / 'ownership.json'
        return prepared

    async def acquire(self, prepared):
        from robot_sdk.client import RobotClientError

        client = self.robot.client
        client.agent_run = uuid.uuid4().hex
        prepared.fleet_owner_attempted = True
        owner = dict(device=self.profile.id, run_id=client.agent_run, status='acquiring')
        prepared.fleet_owner_file.write_text(json.dumps(owner), encoding='utf-8')
        prepared.memory.record(self.profile.id, 0, 'flight_ownership_requested', run_id=client.agent_run)
        # Shield the request: cleanup must run after any in-flight acquire request.
        task = asyncio.create_task(asyncio.to_thread(client.operator, 'acquire'))
        try:
            await asyncio.shield(task)
        except RobotClientError as exc:
            if exc.status == 400:
                prepared.fleet_owner_attempted = False
                prepared.fleet_owner_file.write_text(
                    json.dumps({**owner, 'status': 'rejected'}), encoding='utf-8'
                )
                client.agent_run = None
            raise
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def discard(self, prepared):
        from robot_sdk.flight_ownership import recover_flight

        client = self.robot.client
        try:
            if prepared.fleet_owner_attempted:
                try:
                    await asyncio.to_thread(recover_flight, client)
                except Exception as exc:
                    prepared.memory.record(
                        self.profile.id,
                        0,
                        'flight_ownership_unverified',
                        run_id=client.agent_run,
                        error=str(exc),
                    )
                    raise
                else:
                    prepared.fleet_owner_file.write_text(
                        json.dumps(
                            {'device': self.profile.id, 'run_id': client.agent_run, 'status': 'released'}
                        ),
                        encoding='utf-8',
                    )
                    client.agent_run = None
        finally:
            await super().discard(prepared)
