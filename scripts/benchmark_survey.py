"""Offline comparison of global survey planners on a recorded OWL map.

Run with src and robot on PYTHONPATH. The recorded room is only the sensor
simulator and evaluation mask. Supply a ground pose in its world coordinates.
By default capture starts on the ground, with another scan at each decision.
The default loop estimates return distance. Use --agent to include the
simulated return and landing, or --stream to also vary capture timing.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from robot_sdk.survey_map import CELL_M, Capture, SavedMap, Scan

from uav_agent.exploration import ExplorationMap
from uav_agent.frontier import FrontierMap
from uav_agent.instruction_agent import _SurveyBattery
from uav_agent.map_skills import MapSkills
from uav_agent.mission import InstructionMission, MissionFrame
from uav_agent.robot import RobotProfile

SESSION = 'a' * 32


class RecordedRoom:
    def __init__(self, source: SavedMap, height: float):
        self.cloud = source.points
        self.height = height
        self.layer = math.floor(height / CELL_M)
        self.mask = FrontierMap(voxel=CELL_M)
        self.occupied = self.cloud[np.abs(self.cloud[:, 2] - height) <= 0.32]
        self.mask.occupied = {self.mask.cell(p) for p in self.occupied if abs(p[2] - height) <= 0.28}
        cells = {(int(x), int(y)) for x, y, z in source.free if z == self.layer}
        self.mask.free = cells - self.mask.occupied
        self.free = (np.array([(*cell, self.layer) for cell in sorted(cells)]) + 0.5) * CELL_M
        self.resolution = 0.08
        self.solid = np.unique(np.floor(self.cloud / self.resolution).astype(int), axis=0)

    def local(self, position, radius, stamp):
        origin = self.mask.cell(position)

        def visible(points):
            close = points[np.linalg.norm(points - position, axis=1) <= radius]
            return [p.tolist() for p in close if self.mask._visible(origin, self.mask.cell(p))]

        return dict(
            status='ready',
            frame_id='world',
            epoch=f'{SESSION}:1',
            free_status='ready',
            free_voxel_m=CELL_M,
            free_stamp_s=stamp,
            free=visible(self.free),
            occupied=visible(self.occupied),
        )

    def scan(self, position):
        # Sample each line of sight up to its first occluding voxel. Only allocate
        # a local 8 m cube around the sensor even for a large reference map.
        origin = np.asarray(position) + (0, 0, 0.1)
        delta = self.cloud - origin
        lengths = np.linalg.norm(delta, axis=1)
        use = np.flatnonzero((lengths <= 8) & (lengths > 0.2))
        visible = np.ones(len(use), dtype=bool)
        center = np.floor(origin / self.resolution).astype(int)
        radius = math.ceil(8 / self.resolution) + 1
        solid = np.zeros((2 * radius + 1,) * 3, dtype=bool)
        voxels = self.solid - center
        voxels = voxels[(np.abs(voxels) <= radius).all(axis=1)]
        solid[tuple((voxels + radius).T)] = True
        for d in np.arange(0.16, 8, 0.075):
            ids = np.flatnonzero(visible & (lengths[use] > d + 0.12))
            ix = use[ids]
            xyz = origin + delta[ix] * (d / lengths[ix])[:, None]
            cells = np.floor(xyz / self.resolution).astype(int) - center + radius
            visible[ids[solid[tuple(cells.T)]]] = False
        points = self.cloud[use[visible]]
        points = points[:: max(1, math.ceil(len(points) / 8192))]
        return origin, points


def trial(room, mission, frame, radius, *, airborne_start=False, midpoint=False, verbose=False):
    exp = ExplorationMap(mission)
    maps = MapSkills(None, 'SIM', Path.cwd())
    capture = maps.capture = Capture('SIM')
    budget = _SurveyBattery()
    profile = RobotProfile('SIM', frozenset(), frozenset())
    origin = room.mask.cell(frame.position)
    if origin not in room.mask.free:
        raise ValueError('Launch pose is outside the reference free space')
    reference = room.mask.distances([{origin: ()}])
    offset, yaw = (0, 0, mission.takeoff_height), 0
    route = [offset]
    distance = turns = 0.0
    transit = 0

    def register(position, *, rescan=False):
        sensor, hits = room.scan(position)
        capture.ingest(
            Scan((SESSION, 'world', 1), capture.count + 1, position, frame.world_yaw_rad(yaw), sensor, hits),
            full_rays=rescan,
        )
        if capture.stop_reason:
            raise ValueError(capture.stop_reason)

    if not airborne_start:
        register(frame.position)
    rescan = False
    for step in range(151):
        position = frame.to_world(offset)
        local = room.local(position, radius, step + 1)
        register(position, rescan=rescan)
        exp.mark_observed(offset, yaw)
        state = dict(
            position=position,
            heading=frame.world_yaw_rad(yaw),
            localization_session=SESSION,
            odom_frame='world',
            odom_epoch=1,
        )
        exp.capture_slice = maps.capture_slice(state, local, position[2])
        if exp.capture_slice is None:
            raise ValueError('No matching scan context')
        views = exp.candidates(frame, state, local, mission.takeoff_height, continuous=True)
        charge = 0.75 - 0.003 * distance
        budget.observe(offset, charge)
        if exp.frontier_groups:
            budget.check_rejoin(route, frame, local, mission)
        reserve, backtrack = budget.reserve(charge, route, mission.max_leg_m, profile)
        if not views:
            reason = 'blocked' if exp.frontier_groups else 'exhausted'
            break
        if charge <= reserve or step == 150:
            reason = 'reserve' if charge <= reserve else 'limit'
            break
        view = views[0]
        if verbose:
            print(step, view.cell, exp.frontier_unknown_cells, view.context(), flush=True)
        rescan = bool(view.rescan_targets)
        if rescan:
            destination = frame.to_world(view.waypoint.offset)
            # The pre-region planner counts rescans without a measured aspect.
            if hasattr(exp, 'regions'):
                exp.survey.record_rescan(view.rescan_targets, origin=exp.frontier.cell(destination))
            else:
                exp.survey.record_rescan(view.rescan_targets)
        exp.attempted_frontier_legs.add((exp.cell(offset), view.cell))
        distance += view.distance_m
        transit += int(view.transit)
        turns += abs(math.remainder(view.waypoint.yaw_deg - yaw, 360))
        offset, yaw = view.waypoint.offset, view.waypoint.yaw_deg
        if midpoint:
            register(tuple((a + b) / 2 for a, b in zip(position, frame.to_world(offset))))
        if offset in route:
            route = route[: route.index(offset) + 1]
        else:
            route.append(offset)
    layer = exp.capture_slice
    observed = (exp.frontier.free | layer.free) - (exp.frontier.occupied | layer.occupied)
    connected = FrontierMap(free=observed).distances([{origin: ()}]) if origin in observed else {}
    return dict(
        guide=mission.survey_guide_name,
        rescans=exp.survey.rescan_count,
        remaining_targets=sorted(exp.survey.edges)[:16],
        airborne_start=airborne_start,
        midpoint=midpoint,
        radius_m=radius,
        yaw_rad=frame.heading,
        reason=reason,
        legs=step,
        transits=transit,
        exploration_m=round(distance, 2),
        estimated_return_m=round(backtrack, 2),
        turn_deg=round(turns),
        unresolved=exp.frontier_unknown_cells,
        reference_cells=len(reference),
        missing=len(reference.keys() - connected.keys()),
    )


async def agent_trial(room, mission, frame, radius, *, stream):
    """Exercise map_area, the SDK map file, return and landing in a temporary simulation."""
    import asyncio
    import time
    from tempfile import TemporaryDirectory
    from unittest.mock import AsyncMock

    from uav_agent.instruction_agent import InstructionAgent
    from uav_agent.memory import MissionMemory
    from uav_agent.mission import Assignment, PlanInbox
    from uav_agent.simulation import FixtureModel, RoomRobot, RoomScene, simulation_skills
    from uav_agent.web_mission import prepare

    class ReplayRobot(RoomRobot):
        last_scan_at = None
        maps = None

        async def local_map(self):
            if not stream and self.maps and self.maps.capture and self.position != self.last_scan_at:
                self.maps.capture.ingest(await self.maps.read_scan())
                self.last_scan_at = self.position
            return dict(
                room.local(self.position, radius, time.time()), epoch=f'{self.localization_session}:1'
            )

        async def survey_scan(self):
            sensor, hits = room.scan(self.position)
            return dict(
                status='ready',
                stamp_s=time.monotonic(),
                origin=sensor.tolist(),
                context=dict(session=self.localization_session, frame='world', epoch=1),
                position=self.position,
                heading=self.heading,
                points=hits.tolist(),
            )

        async def state(self):
            state = await super().state()
            state['battery_fraction'] = 0.75 - 0.003 * sum(r['path_m'] for r in self.routes)
            return state

    extent = np.max(np.abs(room.cloud - frame.position), axis=0) + 1
    robot = ReplayRobot(
        mission,
        step_s=0.001,
        start=frame.position,
        scene=RoomScene(tuple(-extent), tuple(extent), (), None, map_radius_m=radius),
    )
    robot.heading = frame.heading
    robot.configure_mission(mission)
    model = FixtureModel()
    model.compile_instruction = AsyncMock(
        return_value={'steps': [dict(skill='map_area', map_name='survey', bounds=0)]}
    )
    model.warm_up = AsyncMock()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        memory = MissionMemory(root / 'run')
        skills = simulation_skills(robot, 'SIM', root)
        robot.maps = skills.maps
        if not stream:
            # Deliver the next registered scan at arrival instead of polling on wall time.
            robot.maps._start_task = lambda: None

            async def capture_rescan(position):
                scan = await robot.maps.read_scan()
                robot.maps.capture.ingest(scan, full_rays=True)
                robot.last_scan_at = position
                return not robot.maps.capture.stop_reason

            robot.maps.wait_for_rescan = capture_rescan
        agent = InstructionAgent(skills, model, PlanInbox(Assignment(1, 'execute')), memory)
        try:
            await prepare(agent)
            result = await asyncio.wait_for(agent.run(initialized=True), 240)
            if (agent.map_area_call or {}).get('survey_guide') != mission.survey_guide_name:
                raise ValueError('Compiled mission did not retain the selected guide')
            events = memory.context('SIM', 10000)['recent']
            rescans = [e['data'] for e in events if e['event'] == 'survey_rescan_arrived']
            stops = [frame.to_world((0, 0, mission.takeoff_height))]
            for event in events:
                if event['event'] == 'frontier_exploration_finished':
                    break
                if event['event'] == 'waypoint_arrived':
                    stops.append(event['data']['state']['position'])
            saved = root / 'maps' / 'survey.uavmap'
            missing = None
            if saved.exists():
                recorded = SavedMap.decode(saved.read_bytes())
                cells = {(x, y) for x, y, z in recorded.free if z == room.layer}
                start = room.mask.cell(frame.position)
                ref = room.mask.distances([{start: ()}])
                missing = len(ref.keys() - cells)
            return dict(
                guide=mission.survey_guide_name,
                rescans=agent.exploration.survey.rescan_count,
                registered_rescans=sum(r['registered_scan'] for r in rescans),
                radius_m=radius,
                yaw_rad=frame.heading,
                stream=stream,
                status=result['status'],
                cleanup=result['cleanup'],
                legs=len(stops) - 1,
                exploration_m=round(sum(math.dist(a, b) for a, b in zip(stops, stops[1:])), 2),
                total_m=robot.metrics()['distance_traveled_m'],
                home_error_m=math.dist(robot.position, robot.home),
                unresolved=agent.exploration.frontier_unknown_cells,
                remaining_targets=sorted(agent.exploration.survey.edges)[:16],
                saved_missing=missing,
            )
        finally:
            await skills.close_maps()
            memory.close()


def main():
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map', type=Path)
    parser.add_argument('--origin', type=float, nargs=3, required=True)
    parser.add_argument('--yaw', type=float, nargs='+', required=True, help='world headings in radians')
    parser.add_argument('--radius', type=float, nargs='+', default=[3.0, 2.5])
    parser.add_argument('--airborne-start', action='store_true', help='omit initial ground scan')
    parser.add_argument(
        '--midpoint', action='store_true', help='add one registered scan halfway along each leg'
    )
    parser.add_argument('--profile', type=Path, default=Path('examples/harness_owl01.json'))
    parser.add_argument('--guide', help='exact profile guide name, e.g. 4091全局建图')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--agent', action='store_true', help='include capture, saving, return and landing')
    parser.add_argument(
        '--stream', action='store_true', help='use asynchronous agent capture (timing dependent)'
    )
    args = parser.parse_args()
    if (args.agent or args.stream) and (args.airborne_start or args.midpoint):
        parser.error(
            'The agent manages its own scans. Use --airborne-start and --midpoint in planner mode only.'
        )
    config = json.loads(args.profile.read_bytes())['mission']
    mission = InstructionMission.parse({**config, 'instruction': args.guide or '全局建图', 'bounds': None})
    if mission.survey_guide_name != args.guide or mission.exploration_strategy != 'frontier':
        parser.error('Expected a frontier mission with the requested guide from the profile')
    room = RecordedRoom(SavedMap.decode(args.map.read_bytes()), args.origin[2] + mission.takeoff_height)
    for yaw in args.yaw:
        frame = MissionFrame(tuple(args.origin), yaw, 1)
        for radius in args.radius:
            if args.agent or args.stream:
                print(
                    json.dumps(asyncio.run(agent_trial(room, mission, frame, radius, stream=args.stream))),
                    flush=True,
                )
                continue
            result = trial(
                room,
                mission,
                frame,
                radius,
                airborne_start=args.airborne_start,
                midpoint=args.midpoint,
                verbose=args.verbose,
            )
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
