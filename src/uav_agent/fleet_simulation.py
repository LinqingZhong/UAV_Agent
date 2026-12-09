"""Several independent odometry systems in one physical room, with swept peer checks."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
import uuid
from pathlib import Path

from .cooperative import CooperativeHarness
from .fleet_frames import FleetFrames, FleetRegion, localization_context
from .fleet_mapping import merge_surveys
from .fleet_worker import InstructionWorker
from .memory import MissionMemory
from .mission import InstructionMission
from .models import CloudChat, InternVL
from .robot import RobotProfile, SkillError, segment_distance
from .simulation import FixtureModel, Obstacle, RoomRobot, RoomScene


class SharedWorld:
    def __init__(self, separation_m=0.8):
        self.separation_m = separation_m
        self.robots = {}
        self.origins = {}
        self.minimum_distance_m = math.inf
        self.rejected_segments = 0

    def shared(self, device, point):
        return tuple(a + b for a, b in zip(self.origins[device], point))

    def guard(self, device, start, end):
        start, end = self.shared(device, start), self.shared(device, end)
        for other, robot in self.robots.items():
            if other == device:
                continue
            position = self.shared(other, robot.position)
            distance = segment_distance(position, start, end)
            if distance < self.separation_m:
                self.rejected_segments += 1
                raise SkillError(f'peer separation blocked by {other}: {distance:.3f} m')
            self.minimum_distance_m = min(self.minimum_distance_m, distance)


class FleetFixtureModel(FixtureModel):
    async def describe(self, _question, _observation):
        return 'Simulated room fixture.'


class SharedRoomRobot(RoomRobot):
    def clear(self, x, y, z):
        return super().clear(x, y, z) and not any(
            obstacle.overlaps(x, y, z, self.mission.clearance_m + 0.05) for obstacle in self.OBSTACLES
        )

    def _clear_segment(self, start, end):
        return super()._clear_segment(start, end) and not any(
            obstacle.intersects(start, end, self.mission.clearance_m + 0.05) for obstacle in self.OBSTACLES
        )

    def navigation_path(self, destination, start):
        """Fixture planner; all swept segments also pass the shared-world guard."""
        path = self._path(destination, origin=start)
        route = []
        current = start
        while path:
            index = max(i for i, point in enumerate(path) if self._clear_segment(current, point))
            endpoint = path[index]
            count = max(1, math.ceil(math.dist(current, endpoint) / self.mission.max_leg_m))
            route.extend(
                tuple(a + (b - a) * k / count for a, b in zip(current, endpoint)) for k in range(1, count + 1)
            )
            current, path = endpoint, path[index + 1 :]
        return route

    async def velocity(self, vx, vy, vz, yaw_rate, duration):
        if not self.armed or not 0 < duration <= 0.6:
            raise SkillError('simulated velocity needs flight and a bounded command lease')
        if (
            any(not math.isfinite(v) for v in (vx, vy, vz, yaw_rate))
            or math.hypot(vx, vy) > 0.3
            or abs(vz) > 0.22
            or abs(yaw_rate) > math.radians(30)
        ):
            raise SkillError('invalid simulated velocity')
        count = max(1, math.ceil(duration / 0.05))
        for _ in range(count):
            dt = duration / count
            c, s = math.cos(self.heading), math.sin(self.heading)
            point = (
                self.position[0] + (c * vx - s * vy) * dt,
                self.position[1] + (s * vx + c * vy) * dt,
                self.position[2] + vz * dt,
            )
            if not self._clear_segment(self.position, point):
                raise SkillError('simulated velocity corridor blocked')
            self.motion_guard(self.position, point)
            self.position = point
            self.heading += yaw_rate * dt
            self.history.append(point)
            await asyncio.sleep(self.step_s)


def build_fleet(output: Path, memory: MissionMemory, *, cloud=None, edge_factory=FleetFixtureModel):
    operating = FleetRegion.parse('room', {'min_m': [-1, -2, 0], 'max_m': [5.5, 2, 1.4]})
    regions = {
        name: FleetRegion.parse(name, bounds)
        for name, bounds in {
            'west': {'min_m': [-0.8, -1.6, 0], 'max_m': [1.4, 1.6, 1.4]},
            'east': {'min_m': [2.4, -1.6, 0], 'max_m': [5.2, 1.6, 1.4]},
        }.items()
    }
    origins = {'OWL-01': (0, 0, 0), 'OWL-02': (3.4, 0, 0)}
    frames, world = FleetFrames(), SharedWorld()
    workers = {}
    for device, origin in origins.items():
        mission = InstructionMission.parse(
            {
                'instruction': '查看状态',
                'bounds': {'min_m': [-1, -2, 0], 'max_m': [6, 2, 1.4]},
                'takeoff_height_m': 0.95,
                'timeout_s': 150,
                'exploration': {
                    'strategy': 'frontier',
                    'spacing_m': 0.65,
                    'max_leg_m': 1.5,
                    'max_actions': 36,
                },
            }
        )
        x, y, z = origin
        scene = RoomScene(
            tuple(a - b for a, b in zip(operating.lower, origin)),
            tuple(a - b for a, b in zip(operating.upper, origin)),
            (Obstacle(0.7 - x, -0.3 - y, 1.0 - x, 0.3 - y, 1.25 - z),),
            (4.25 - x, -y, 0.95 - z),
            visibility_m=1.3,
            map_radius_m=1.6,
        )
        robot = SharedRoomRobot(
            mission, scene=scene, step_s=0.002, motion_guard=lambda a, b, key=device: world.guard(key, a, b)
        )
        world.robots[device], world.origins[device] = robot, origin
        profile = RobotProfile(
            device, frozenset({'flight', 'camera', 'map3d', 'waypoint'}), frozenset({'room_sim'})
        )
        workers[device] = InstructionWorker(
            robot, profile, mission, edge_factory(), frames, regions, operating, output
        )
    harness = CooperativeHarness(workers, frames, regions, memory, model=cloud)
    return harness, world


async def initialize_frames(harness, world):
    for device, worker in harness.workers.items():
        state = await worker.state()
        harness.frames.update(device, state)
        harness.frames.register(
            device,
            (*world.origins[device], 0),
            context=localization_context(state),
            source='shared-room simulation ground truth',
        )


async def run_scenario(output: Path, *, scenario='mapping', cloud=None, edge_factory=FleetFixtureModel):
    memory = MissionMemory(output)
    harness, world = build_fleet(output, memory, cloud=cloud, edge_factory=edge_factory)
    result = {
        'scenario': scenario,
        'simulation_only': True,
        'phases': [],
        'models': {
            'cloud': getattr(cloud, 'model', None),
            'edge': {key: type(worker.model).__name__ for key, worker in harness.workers.items()},
        },
    }
    try:
        await initialize_frames(harness, world)
        if scenario in ('mapping', 'all'):
            phase = await harness.execute(await harness.plan('map'))
            result['phases'].append(phase)
            if phase['status'] != 'completed':
                return result
            from robot_sdk.survey_map import SavedMap

            surveys = {}
            for key, report in phase['reports'].items():
                path = (report.get('saved_map') or {}).get('path')
                if path:
                    surveys[key] = SavedMap.decode(Path(path).read_bytes())
            await harness.refresh()
            contexts = {key: phase['reports'][key]['fleet_registration']['context'] for key in surveys}
            if len(surveys) != len(harness.workers):
                raise ValueError('one or more workers did not produce a readable survey')
            merged = merge_surveys(surveys, harness.frames, contexts)
            path = merged.save(output / 'maps', 'fleet-room')
            result['shared_map'] = {
                'path': str(path),
                'points': len(merged.points),
                'free_cells': len(merged.free),
                'coverage_complete': False,
                'scope': 'assigned regions; separation buffer is not flown',
            }
        if scenario in ('search', 'all'):
            phase = await harness.execute(
                await harness.plan('search', target='a blue water bottle'), stop_on_detection=True
            )
            result['phases'].append(phase)
            if phase['status'] == 'completed' and harness.detections:
                found = harness.detections[0]
                destinations = await harness.rendezvous(found['device'], found['position_shared'])
                missing = sorted(set(harness.workers) - {found['device']} - set(destinations))
                if missing:
                    result['rendezvous_unassigned'] = missing
                if not destinations:
                    result['rendezvous'] = 'unavailable; all workers remain grounded'
                    return result
                phase = await harness.execute(await harness.plan('rendezvous', destinations=destinations))
                result['phases'].append(phase)
        result['poses'] = harness.frames.snapshot()
        result['relative_pose'] = harness.frames.relative('OWL-01', 'OWL-02')
        return result
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        # Even a fixture failure or Ctrl+C leaves no background navigation tasks.
        for worker in harness.workers.values():
            await worker.robot.hold()
            if (await worker.state()).get('armed'):
                await worker.robot.command('land')
        result['grounded'] = {
            key: (await worker.state())['grounded'] for key, worker in harness.workers.items()
        }
        result['minimum_peer_distance_m'] = (
            world.minimum_distance_m if math.isfinite(world.minimum_distance_m) else None
        )
        result['peer_rejections'] = world.rejected_segments
        result['status'] = (
            'completed'
            if (
                not result.get('error')
                and result['phases']
                and all(phase['status'] == 'completed' for phase in result['phases'])
            )
            else 'blocked'
        )
        if result.get('rendezvous_unassigned') and result['status'] == 'completed':
            result['status'] = 'partial'
        output.mkdir(parents=True, exist_ok=True)
        (output / 'fleet-result.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        memory.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Shared-room cooperative harness; no SDK connections')
    parser.add_argument('--scenario', choices=('mapping', 'search', 'all'), default='all')
    parser.add_argument('--output', type=Path, default=Path('outputs/fleet-simulation'))
    parser.add_argument('--cloud-url')
    parser.add_argument('--cloud-model', default='qwen3.8-27b')
    parser.add_argument('--edge-model', help='optional InternVL path; a separate model wrapper per device')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    cloud = CloudChat(args.cloud_url, args.cloud_model) if args.cloud_url else None
    factory = (lambda: InternVL(args.edge_model, args.device)) if args.edge_model else FleetFixtureModel
    output = args.output / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])
    result = asyncio.run(run_scenario(output, scenario=args.scenario, cloud=cloud, edge_factory=factory))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
