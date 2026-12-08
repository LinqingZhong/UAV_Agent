"""Read-only SDK/map validation. This module never submits motion commands."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .connections import fleet_specs, sdk_endpoint
from .map_skills import MapSkills
from .robot import SdkRobot


async def check(args) -> dict:
    from robot_sdk.survey_registration import apply, heading

    with ExitStack() as connections:
        endpoint = sdk_endpoint(
            {'id': args.device}, fleet_specs(args.fleet_config), connections, execute=True
        )
        robot = SdkRobot(*endpoint)
        maps = MapSkills(robot, args.device, args.directory, localization_timeout_s=args.timeout)
        registrations = []
        try:
            for _ in range(args.samples):
                started = time.monotonic()
                await maps.load_map(args.map)
                # Snapshot the pose between two session checks; reject a reset during inspection.
                state = await robot.state()
                maps.check_context(state)
                scan = await maps.read_scan()
                quality = await asyncio.to_thread(maps.registrar.diagnostics, scan.points, maps.transform)
                maps.check_context(await robot.state())
                registrations.append(
                    dict(
                        elapsed_s=round(time.monotonic() - started, 3),
                        transform=maps.transform.tolist(),
                        quality=quality,
                        odometry_position=state['position'],
                        map_position=apply(maps.transform, state['position']).tolist(),
                        map_heading_deg=math.degrees(
                            math.remainder(state['heading'] + heading(maps.transform), math.tau)
                        ),
                        state={
                            key: state.get(key)
                            for key in (
                                'armed',
                                'grounded',
                                'mode',
                                'backend',
                                'odom_epoch',
                                'odom_frame',
                                'localization_session',
                            )
                        },
                    )
                )
            origins = np.asarray([item['transform'] for item in registrations])[:, :3, 3]
            result = dict(
                device=args.device,
                map=maps.summary(),
                registrations=registrations,
                alignment_origin_spread_m=float(
                    np.max(np.linalg.norm(origins - origins.mean(axis=0), axis=1))
                ),
                absolute_accuracy_verified=False,
            )
            if args.reference_position is not None:
                result['reference_position_error_m'] = math.dist(
                    registrations[-1]['map_position'], args.reference_position
                )
                result['absolute_accuracy_verified'] = True
            return result
        finally:
            await maps.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--map', required=True)
    parser.add_argument('--fleet-config', type=Path)
    parser.add_argument('--samples', type=int, choices=range(1, 6), default=3)
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--reference-position', nargs=3, type=float)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        result = asyncio.run(check(args))
    except (ValueError, RuntimeError, OSError) as exc:
        result = {'device': args.device, 'status': 'failed', 'error': str(exc)}
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + '\n', encoding='utf-8')
    print(content)
    return 1 if result.get('status') == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())
