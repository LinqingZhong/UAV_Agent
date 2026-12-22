"""Preflight or execute disjoint-region SDK missions using existing profiles and leases."""

import argparse
import asyncio
import json
import time
import uuid
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from .cli import read_json
from .connections import fleet_specs, sdk_endpoint
from .cooperative import CooperativeHarness
from .fleet_frames import FleetFrames, FleetRegion, localization_context
from .fleet_worker import SdkInstructionWorker
from .memory import MissionMemory
from .mission import InstructionMission
from .models import CloudChat
from .robot import SdkRobot
from .web_mission import WebProfile


def configuration(path):
    config = read_json(path)
    if config.get('phase') not in ('map', 'search'):
        raise ValueError('SDK cooperative phase must be map or search')
    paths = config.get('profiles')
    if not isinstance(paths, list) or not 1 <= len(paths) <= 16:
        raise ValueError('provide 1–16 existing device profiles')
    profiles, models = {}, {}
    for name in paths:
        profile = WebProfile((path.parent / name).resolve(), models)
        if profile.device in profiles:
            raise ValueError('duplicate profile device')
        profiles[profile.device] = profile
    regions = {key: FleetRegion.parse(key, bounds) for key, bounds in config['regions'].items()}
    if not regions:
        raise ValueError('at least one reserved region is required')
    operating = FleetRegion.parse('operating', config['operating_bounds'])
    if any(
        not operating.contains(point) for region in regions.values() for point in (region.lower, region.upper)
    ):
        raise ValueError('reserved region outside operating bounds')
    return config, profiles, regions, operating


async def run(args):
    config, profiles, regions, operating = configuration(args.config.resolve())
    if args.validate_config:
        return {
            'status': 'configuration_valid',
            'devices': list(profiles),
            'missing_registrations': [
                key
                for key in profiles
                if not (config.get('registrations', {}).get(key) or {}).get('map_pose')
            ],
        }
    frames = FleetFrames()
    output = args.output / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])
    memory = MissionMemory(output)
    try:
        with ExitStack() as connections:
            specs = fleet_specs(args.fleet_config)
            workers = {}
            for key, profile in profiles.items():
                endpoint = sdk_endpoint({'id': key}, specs, connections, execute=args.execute)
                robot = SdkRobot(*endpoint, include_free=True)
                mission = InstructionMission.parse({**profile.mission, 'instruction': 'cooperative task'})
                model, _ = profile.new_model()
                workers[key] = SdkInstructionWorker(
                    robot, profile.profile, mission, model, frames, regions, operating, output
                )
                frames.update(key, await robot.state())
            if args.snapshot:
                return {
                    'status': 'snapshot',
                    'devices': {
                        key: {
                            'context': localization_context(state),
                            'position': state['position'],
                            'heading': state['heading'],
                            'grounded': state['grounded'],
                            'armed': state['armed'],
                        }
                        for key, state in frames.states.items()
                    },
                }
            for key in workers:
                registration = config.get('registrations', {}).get(key) or {}
                if not registration.get('map_pose') or not registration.get('context'):
                    raise ValueError(f'{key}: set measured map_pose and current snapshot context')
                frames.register(
                    key,
                    registration['map_pose'],
                    context=registration['context'],
                    uncertainty_m=registration.get('uncertainty_m', 0),
                    source='mission config',
                )
            settings = config.get('cloud')
            cloud = CloudChat(settings['base_url'], settings['model']) if settings else None
            harness = CooperativeHarness(
                workers, frames, regions, memory, model=cloud, separation_m=config.get('separation_m', 0.8)
            )
            plan = await harness.plan(config['phase'], target=config.get('target', ''))
            if args.execute:
                result = await harness.execute(plan, stop_on_detection=config['phase'] == 'search')
            else:
                prepared = {}
                try:
                    for key, task in plan.items():
                        await harness.refresh()
                        prepared[key] = await workers[key].prepare(task, 1)
                    result = {
                        'status': 'ready',
                        'assignments': {key: asdict(task) for key, task in plan.items()},
                        'motion_sent': False,
                    }
                finally:
                    for key, agent in prepared.items():
                        await workers[key].discard(agent)
            (output / 'fleet-result.json').write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8'
            )
            return {**result, 'output': str(output)}
    finally:
        memory.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--fleet-config', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/fleet-missions'))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--execute', action='store_true', help='execute the prepared partitioned flights')
    modes.add_argument('--snapshot', action='store_true', help='read current device localization contexts')
    modes.add_argument(
        '--validate-config', action='store_true', help='validate files without connecting devices'
    )
    args = parser.parse_args(argv)
    result = asyncio.run(run(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] in ('ready', 'completed', 'snapshot', 'configuration_valid') else 2


if __name__ == '__main__':
    raise SystemExit(main())
