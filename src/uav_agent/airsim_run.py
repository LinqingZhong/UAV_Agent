"""Exercise AirSimRobot using the built-in CPU room, a local SimpleFlight scene or the WRP benchmark.

  python -m uav_agent.airsim_run mission --backend local --output outputs/room --record

  cd /shared2/wrp_uav/bench_1204   # benchmark snapshot (cases, launcher, evaluator)
  PYTHONPATH=$PWD:/shared2/wrp_uav/real_uav_agent/src:/shared2/wrp_uav/real_uav_agent/robot \\
    python -m uav_agent.airsim_run mission --case indoor_toolbox_search --port 59211 --gpu 0 \\
      --edge-model /data/wrp/models/InternVL3_5-1B-HF --cloud-vision-url http://127.0.0.1:18000/v1 --output OUT
  ... python -m uav_agent.airsim_run nav-test --port 59211 --gpu 0 --output OUT [--ground 0.35] [--obstacle]

The launcher adds the LiDAR (INDOOR_LIDAR=1); no map is loaded, everything comes from the scans.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
import traceback
from contextlib import AsyncExitStack, closing
from pathlib import Path

import numpy as np

from .airsim_robot import AirSimRobot, AirSimWorld
from .indoor_benchmark import IndoorBenchmark, indoor_case


def _environment(args):
    if args.backend != 'wrp':
        case = indoor_case(args.case, args.cmd)
        pitch = case['scene']['camera']['pitch_rad']
        if args.backend == 'local':
            from .indoor_local import LocalScene

            scene = LocalScene(args.cmd, pitch)
        else:
            from .indoor_rpc import RpcScene

            scene = RpcScene(args.cmd, args.port, pitch, args.target_actor)
        return case, IndoorBenchmark(scene, case, args.ground)
    path = Path('benchmark/cases') / f'{args.case}.json'
    if not path.is_file():
        raise FileNotFoundError(
            f'{path} not found. Set --benchmark-root to the WRP project or use --backend local'
        )
    os.environ['INDOOR_LIDAR'] = '1'
    from benchmark import BenchmarkEnv

    return json.loads(path.read_text(encoding='utf-8-sig')), BenchmarkEnv(
        case=path.as_posix(), port=args.port, gpu=args.gpu
    )


def _lidar_client(env, port: int):
    if isinstance(env, IndoorBenchmark):
        return env.scene.sensor
    import airsim

    client = airsim.MultirotorClient(ip='127.0.0.1', port=port)
    client.confirmConnection()
    return client


def _body_radius(case: str) -> float:
    return 0.25 if 'encircle' in case else 0.65


def _start_world(world, resources):
    task = asyncio.create_task(world.run())

    async def finish():
        # Drain the simulator loop before closing the recorder, database or RPC session.
        world.done = True
        await task

    resources.push_async_callback(finish)
    return task


async def _cancel(task):
    if not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _wait_ready(world: AirSimWorld, timeout=30.0) -> None:
    end = time.time() + timeout
    while time.time() < end and not world.done:
        if (
            world.floor_ned is not None
            and world.map is not None
            and world.map.scans > 3
            and all(p != 'grounding' for p in world.phase.values())
        ):
            return
        await asyncio.sleep(0.1)
    raise RuntimeError(world.error or 'LiDAR map / grounding not ready')


# ------------------------------------------------------------------------------------------------ navigation test
async def nav_test(args) -> dict:
    """Fly across the room through the EGO-style backend; optionally drop an obstacle onto the route mid-flight."""
    case, env = _environment(args)
    out = {'case': args.case, 'ground_height_m': args.ground, 'obstacle': args.obstacle}
    async with AsyncExitStack() as resources:
        resources.enter_context(env)
        obs = env.reset()
        client = _lidar_client(env, args.port)
        vehicles = list(obs.vehicles)[:1]
        world = AirSimWorld(
            env,
            client,
            vehicles,
            ground_height_m=args.ground,
            body_radius_m=_body_radius(args.case),
            profiles=case['scene'].get('vehicle_profiles', {}),
            log=lambda rec: print(json.dumps(rec), flush=True),
        )
        task = _start_world(world, resources)
        await _wait_ready(world)
        robot = AirSimRobot(world, vehicles[0])
        if args.ground is None:
            job = await robot.command('takeoff', height_m=1.3)
            while not world.done and world.jobs[job['id']]['status'] == 'running':
                await asyncio.sleep(0.1)
            if world.done:
                raise RuntimeError(world.error or 'episode ended before takeoff')
        await asyncio.sleep(1.5)
        start = (await robot.state())['position']
        if args.legs:  # timing of short harness-style legs (with turns)
            legs, here = [], list(start)
            for k, (dist, turn) in enumerate(
                [(1.0, 0), (2.0, 90), (3.0, -90), (1.0, 180), (2.0, 90), (0.0, 90)]
            ):
                heading = (await robot.state())['heading'] + math.radians(turn)
                goal = (here[0] + dist * math.cos(heading), here[1] + dist * math.sin(heading), here[2])
                t_leg = time.time()
                await robot.goal(goal, heading, turn_only=dist == 0)
                trace = []
                while True:
                    st = await robot.state()
                    v_ = st.get('velocity') or [0, 0, 0]
                    trace.append(
                        (
                            round(time.time() - t_leg, 2),
                            round(math.dist(st['position'][:2], goal[:2]), 3),
                            round(math.hypot(v_[0], v_[1]), 2),
                            round(math.degrees(math.remainder(heading - st['heading'], math.tau)), 1),
                        )
                    )
                    if (
                        world.done
                        or st['navigation'].get('state') in ('arrived', 'failed')
                        or time.time() - t_leg > 30
                    ):
                        break
                    await asyncio.sleep(0.05)
                legs.append(
                    {
                        'dist_m': dist,
                        'turn_deg': turn,
                        's': round(time.time() - t_leg, 2),
                        'state': st['navigation'].get('state'),
                        'trace': trace[::3],
                    }
                )
                here = list(st['position'])
            out['legs'] = legs
            out['success'] = (
                all(leg['state'] == 'arrived' for leg in legs)
                and not world.error
                and not st.get('has_collided')
            )
            world.done = True
            await asyncio.gather(task, return_exceptions=True)
            return out
        goal = (
            start[0] + args.distance,
            start[1] - args.lateral,
            1.3 if args.ground is None else args.ground,
        )
        goal = _free_goal(world, goal)
        t0 = time.time()
        await robot.goal(goal, 0.0)
        dropped = None
        track = []
        while True:
            st = await robot.state()
            track.append([round(c, 2) for c in st['position']])
            if args.obstacle and dropped is None and math.dist(st['position'][:2], start[:2]) > 1.5:
                dropped = _drop_obstacle(client, world, st['position'], goal)
                resources.callback(client.simDestroyObject, dropped['name'])
                out['dropped_at'] = dropped
            if (
                st['navigation'].get('state') == 'failed'
                and 'no collision-free path' in st['navigation'].get('error', '')
                and not out.get('goal_repicked')
            ):
                # the goal turned out to be inside an obstacle margin once the map grew: pick a feasible one once
                goal = _free_goal(world, goal)
                out['goal_repicked'] = [round(c, 2) for c in goal]
                await robot.goal(goal, 0.0)
                await asyncio.sleep(0.3)
                continue
            if world.done or st['navigation'].get('state') in ('arrived', 'failed'):
                break
            if time.time() - t0 > 60:
                break
            await asyncio.sleep(0.2)
        _debug_render(world, track, dropped, goal, args.output / f'nav_debug_{int(time.time())}.png')
        collision = client.simGetCollisionInfo(vehicle_name=vehicles[0])
        out['collision_object'] = collision.object_name if collision.has_collided else None
        if dropped:
            out['obstacle_scale'] = str(client.simGetObjectScale(dropped['name']))
        out['world_error'] = world.error
        out['episode_done'] = bool(world.obs.done)
        tt = sorted(world.tick_times)
        out['tick_s'] = (
            {'median': tt[len(tt) // 2], 'p90': tt[int(len(tt) * 0.9)], 'max': tt[-1], 'n': len(tt)}
            if tt
            else None
        )
        out.update(
            nav_state=st['navigation'],
            time_s=round(time.time() - t0, 1),
            final=st['position'],
            goal=goal,
            replans=world.nav[vehicles[0]].replans,
            events=[e for e in world.events if e['what'] != 'path'][-20:],
            collided=st.get('has_collided'),
            track=track[::3],
            map_scans=world.map.scans,
        )
        if dropped:
            out['obstacle_contact'] = out.get('collision_object') == dropped['name']
        out['success'] = (
            st['navigation'].get('state') == 'arrived'
            and not world.error
            and not collision.has_collided
            and not out['collided']
            and (not args.obstacle or dropped is not None)
        )
        world.done = True
        await asyncio.gather(task, return_exceptions=True)
    return out


def _free_goal(world: AirSimWorld, goal) -> tuple:
    """Nearest cell to the requested test goal that the planner accepts (test goals are arbitrary points)."""
    blocked = world._slice(goal[2])
    gi, gj = world.planner.ij(goal)
    best = None
    for di in range(-10, 11):
        for dj in range(-10, 11):
            i, j = gi + di, gj + dj
            if 0 <= i < blocked.shape[0] and 0 <= j < blocked.shape[1] and not blocked[i, j]:
                d = di * di + dj * dj
                if best is None or d < best[0]:
                    best = (d, world.planner.xy((i, j)))
    return (best[1][0], best[1][1], goal[2]) if best else goal


def _debug_render(world: AirSimWorld, track, dropped, goal, path: Path, scale=6) -> None:
    """Top-down slice (raw occupancy dark, planner inflation grey), replanned paths (green), flown track (blue)."""
    from PIL import Image, ImageDraw

    planner = world.planner
    z = track[-1][2] if track else 1.3
    inflated = world._slice(z)
    raw = planner.raw
    img = np.full(raw.shape + (3,), 240, np.uint8)
    img[inflated] = (190, 190, 190)
    img[raw] = (40, 40, 40)
    pil = Image.fromarray(np.ascontiguousarray(np.transpose(img, (1, 0, 2))[::-1])).resize(
        (raw.shape[0] * scale, raw.shape[1] * scale), Image.NEAREST
    )
    d = ImageDraw.Draw(pil)

    def px(x, y):
        i, j = planner.ij((x, y))
        return (i + 0.5) * scale, (raw.shape[1] - 1 - j + 0.5) * scale

    for e in world.events:
        if e.get('path'):
            d.line([px(*q) for q in e['path']], fill=(40, 170, 60), width=2)
    if len(track) > 1:
        d.line([px(*q[:2]) for q in track], fill=(30, 80, 220), width=2)
    if dropped:
        u, w = px(*dropped['xy'])
        d.ellipse([u - 5, w - 5, u + 5, w + 5], outline=(220, 30, 30), width=2)
    u, w = px(*goal[:2])
    d.rectangle([u - 4, w - 4, u + 4, w + 4], outline=(200, 0, 200), width=2)
    xs = [px(*q[:2]) for q in track] + ([px(*dropped['xy'])] if dropped else []) + [px(*goal[:2])]
    box = (
        max(0, min(x for x, _ in xs) - 120),
        max(0, min(y for _, y in xs) - 120),
        min(pil.width, max(x for x, _ in xs) + 120),
        min(pil.height, max(y for _, y in xs) + 120),
    )
    pil.crop(tuple(int(b) for b in box)).save(path)


def _drop_obstacle(client, world: AirSimWorld, position, goal) -> dict:
    """Spawn a 0.6 x 0.6 x 2.2 m box 3 m ahead on the straight route (unseen until then): ~1.7 m of free travel."""
    d = math.dist(position[:2], goal[:2])
    if d < 0.001:
        raise ValueError('obstacle test needs a longer route')
    ux, uy = (goal[0] - position[0]) / d, (goal[1] - position[1]) / d
    x, y = position[0] + 3.0 * ux, position[1] + 3.0 * uy
    z_height = position[2]
    if isinstance(world.env, IndoorBenchmark) and hasattr(client, 'spawn_obstacle'):
        name = client.spawn_obstacle(x, -y)
    else:
        import airsim

        ned = airsim.Vector3r(x, -y, world.floor_ned - z_height)
        with world.client_lock:
            name = client.simSpawnObject(
                'wrp_obstacle',
                'Cube',
                airsim.Pose(ned, airsim.to_quaternion(0, 0, 0)),
                airsim.Vector3r(0.6, 0.6, 2.2),
                physics_enabled=False,
            )
            if not name:
                raise RuntimeError('AirSim could not spawn Cube')
    return {'name': name, 'xy': [round(x, 2), round(y, 2)], 't': time.time()}


# ------------------------------------------------------------------------------------------------ instruction mission
def _instruction(case: dict, override: str | None) -> str:
    return override or ' '.join(item['message'] for item in case['initial_task']['input'])


async def mission(args, model) -> dict:
    from .cli import _directory, _visual_skills
    from .instruction_agent import InstructionAgent
    from .memory import MissionMemory
    from .mission import Assignment, InstructionMission, PlanInbox
    from .robot import RobotProfile, RobotSkills

    case, env = _environment(args)
    deadline = (case.get('inspection') or case.get('encirclement') or {}).get('deadline_s', 180)
    memory = MissionMemory(_directory(args.output))
    summary = {
        'case': args.case,
        'instruction': _instruction(case, args.instruction),
        'memory': str(memory.directory),
        'ground_height_m': args.ground,
    }
    async with AsyncExitStack() as resources:
        resources.enter_context(closing(memory))
        resources.enter_context(env)
        obs = env.reset()
        t_sim0 = obs.time_s
        client = _lidar_client(env, args.port)
        vehicles = list(obs.vehicles)
        world = AirSimWorld(
            env,
            client,
            vehicles,
            ground_height_m=args.ground,
            body_radius_m=_body_radius(args.case),
            profiles=case['scene'].get('vehicle_profiles', {}),
            log=lambda rec: memory.record('airsim', 0, 'world', **rec),
        )
        if args.record:
            from .airsim_record import Recorder

            world.recorder = Recorder(memory.directory / 'rec')
            resources.callback(world.recorder.close)
        world_task = _start_world(world, resources)
        await _wait_ready(world)
        for v in vehicles:  # the case's initial camera pitch
            world.pitch_deg[v] = math.degrees(case['scene']['camera'].get('pitch_rad', 0.0))
        photo_max = args.photo_max_distance
        if args.cloud_vision_url and not args.instruction and not args.no_normalize and args.edge_model:
            from .cloud_vision import CloudVision, normalize_instruction

            normalized = await normalize_instruction(
                CloudVision(args.cloud_vision_url, args.cloud_model), summary['instruction']
            )
            summary['normalized'] = normalized
            summary['instruction'] = normalized['instruction']
            if normalized['photo_max_distance_m']:
                # the task limit is measured from the vehicle, the depth from the camera 0.5 m ahead of it
                # (and to the subject's front face, up to ~0.3 m before its centre); 0.1 m of margin. A photo at 1.71 m
                # depth (front face) was 2.5+ m from the vehicle for the evaluator
                photo_max = min(photo_max, normalized['photo_max_distance_m'] - 0.5 - 0.3 - 0.1)
        flight = args.ground is None
        caps = {'waypoint', 'camera', 'gimbal', 'map3d'} | ({'flight'} if flight else set())
        # the depth image of the same camera stands in for the OWL gimbal camera's aligned range
        spec = {
            'instruction': summary['instruction'],
            'timeout_s': max(20, deadline - 8),
            'takeoff_height_m': args.height,
            'photo_max_distance_m': photo_max,
            'photo_range_source': 'aligned_depth',
            'photo_distance_m': [0.4, photo_max],
            'exploration': {
                'strategy': 'frontier',
                'spacing_m': 0.65,
                'max_leg_m': 3.0,
                'max_actions': 400,
                # straight-corridor check of the harness; the backend planner keeps the body margin
                'clearance_m': 0.45,
            },
        }
        instruction_mission = InstructionMission.parse(spec)
        profile = RobotProfile(
            vehicles[0],
            frozenset(caps),
            frozenset({'ego_planner'}),
            True,
            0.2,
            40.0,
            arrival_m=0.10,
            camera_horizontal_fov_deg=85.0,
        )
        detector, overview = (None, None)
        if args.cloud_vision_url:
            detector, overview = _visual_skills(
                {
                    'cloud_vision': {
                        'base_url': args.cloud_vision_url,
                        'model': args.cloud_model,
                        'compact': args.compact,
                        'overview': False if args.no_overview else {'share': args.overview_share},
                    }
                }
            )
        elif args.backend == 'local' and not args.edge_model:
            detector = model
            overview = None if args.no_overview else {'share': args.overview_share}
        skills = RobotSkills(AirSimRobot(world, vehicles[0]), profile, instruction_mission)
        agent = InstructionAgent(
            skills,
            model,
            PlanInbox(Assignment(1, 'execute')),
            memory,
            open_detector=detector,
            overview=overview,
        )
        try:
            steps = await agent.compile()
            if args.full_outline:  # the evaluator only counts a fully framed target
                from dataclasses import replace as _replace

                agent.steps = tuple(
                    _replace(st, require_full_outline=True) if st.skill == 'photograph_object' else st
                    for st in steps
                )
            summary['compiled_steps'] = [st.__dict__ for st in agent.steps]
        except Exception as exc:  # noqa: BLE001
            return {**summary, 'success': False, 'compile_error': repr(exc)}
        agent_task = asyncio.create_task(agent.run())
        resources.push_async_callback(_cancel, agent_task)
        done, _ = await asyncio.wait({agent_task, world_task}, return_when=asyncio.FIRST_COMPLETED)
        if agent_task in done:
            summary['harness'] = agent_task.result()
            # the evaluator keeps sampling while the episode runs; give it the last frames, then stop
            world.done = True
        else:
            await _cancel(agent_task)
            summary['harness'] = agent.report()
            summary['harness_interrupted'] = 'simulation deadline'
        await asyncio.gather(world_task, return_exceptions=True)
        if world.error:
            raise RuntimeError(world.error)
        rep = env.result(summary['harness']) if isinstance(env, IndoorBenchmark) else env.result()
        summary.update(
            success=bool(rep.get('success')),
            sim_time_s=round(world.obs.time_s - t_sim0, 1),
            evaluator_report=rep,
            replans=sum(1 for e in world.events if e['what'] == 'replan'),
            no_path=sum(1 for e in world.events if e['what'] == 'no_path'),
            lidar_scans=world.map.scans,
        )
    return summary


async def encircle(args) -> dict:
    """indoor_encirclement through the team skill (encircle.py) on two SDK-contract robots."""
    from .cloud_vision import CloudVision
    from .encircle import EncircleTeam, parse_task

    case, env = _environment(args)
    task = _instruction(case, args.instruction)
    if args.cloud_vision_url:
        params = await parse_task(CloudVision(args.cloud_vision_url, args.cloud_model), task)
    else:
        params = dict(case['encirclement'])
    deadline = (case.get('encirclement') or {}).get('deadline_s', 120)
    events = []
    summary = {'case': args.case, 'task': task, 'parsed': params}
    async with AsyncExitStack() as resources:
        resources.enter_context(env)
        obs = env.reset()
        t_sim0 = obs.time_s
        client = _lidar_client(env, args.port)
        vehicles = list(obs.vehicles)
        world = AirSimWorld(
            env,
            client,
            vehicles,
            body_radius_m=_body_radius(args.case),
            profiles=case['scene'].get('vehicle_profiles', {}),
            max_speed=0.78,
            log=events.append,
        )
        world_task = _start_world(world, resources)
        await _wait_ready(world, 45)
        for v in vehicles:
            world.pitch_deg[v] = math.degrees(case['scene']['camera'].get('pitch_rad', 0.0))
        world.camera_source = 'direct'
        robots = {v: AirSimRobot(world, v) for v in vehicles}
        team = EncircleTeam(world, robots, params, events.append)
        team_task = asyncio.create_task(team.run(deadline))
        resources.push_async_callback(_cancel, team_task)
        await asyncio.wait({team_task, world_task}, return_when=asyncio.FIRST_COMPLETED)
        world.done = True
        team_task.cancel()
        await asyncio.gather(team_task, world_task, return_exceptions=True)
        if not team_task.cancelled():
            team_task.result()
        world_task.result()
        rep = env.result()
        summary.update(
            success=bool(rep.get('success')),
            sim_time_s=round(world.obs.time_s - t_sim0, 1),
            evaluator_report=rep,
            events=[e for e in events if e.get('what') not in ('replan', 'path')][-40:],
            world_error=world.error,
            replans=sum(1 for e in world.events if e['what'] == 'replan'),
        )
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('nav-test', 'mission', 'encircle'):
        c = sub.add_parser(name)
        c.add_argument(
            '--case', default='indoor_encirclement' if name == 'encircle' else 'indoor_toolbox_search'
        )
        c.add_argument(
            '--backend',
            choices=('wrp', 'local', 'airsim'),
            default='wrp',
            help='external WRP benchmark, self-contained CPU room, or a running AirSim scene',
        )
        c.add_argument('--benchmark-root', type=Path, help='WRP checkout containing benchmark/cases')
        c.add_argument('--target-actor', help='AirSim scene object name for independent scoring')
        c.add_argument('--port', type=int)
        c.add_argument('--gpu', type=int, default=0)
        c.add_argument('--output', type=Path, required=True)
        c.add_argument(
            '--ground', type=float, help='ground-robot mode: fixed body height in metres (detours only)'
        )
        c.add_argument('--rounds', type=int, default=1)
    t = sub.choices['nav-test']
    t.add_argument(
        '--obstacle', action='store_true', help='drop an unseen obstacle onto the route mid-flight'
    )
    t.add_argument('--distance', type=float, default=6.0)
    t.add_argument('--legs', action='store_true', help='time a sequence of short legs and turns instead')
    t.add_argument(
        '--lateral', type=float, default=0.0, help='goal offset to the right (m), e.g. into open floor'
    )
    e = sub.choices['encircle']
    e.add_argument('--instruction', help='override the case task text')
    e.add_argument('--cloud-vision-url')
    e.add_argument('--cloud-model', default='qwen3.8-27b')
    m = sub.choices['mission']
    m.add_argument('--instruction', help='override the case task text')
    m.add_argument('--edge-model')
    m.add_argument('--device', default='cuda:0')
    m.add_argument('--cloud-vision-url')
    m.add_argument('--cloud-model', default='qwen3.8-27b')
    m.add_argument('--no-overview', action='store_true')
    m.add_argument(
        '--compact', action='store_true', help='compact cloud detection answers (faster, less accurate)'
    )
    m.add_argument('--no-normalize', action='store_true', help='pass the case text to the parser unchanged')
    m.add_argument('--overview-share', type=float, default=0.25)
    m.add_argument('--height', type=float, default=1.3)
    m.add_argument(
        '--partial-outline',
        dest='full_outline',
        action='store_false',
        help='accept photos with the subject cut by the frame (the harness default)',
    )
    m.add_argument('--photo-max-distance', type=float, default=2.3)
    m.add_argument(
        '--record', action='store_true', help='record frames, pose, path and LiDAR map for a review video'
    )
    a = p.parse_args(argv)
    if a.rounds < 1:
        p.error('--rounds must be positive')
    if a.backend != 'local' and (a.port is None or not 1 <= a.port <= 65535):
        p.error('--port is required for wrp and airsim')
    if a.backend == 'airsim' and a.cmd != 'nav-test' and not a.target_actor:
        p.error('--target-actor is required for direct AirSim scoring')
    if a.cmd == 'encircle':
        if a.ground is not None:
            p.error('encircle requires two simulated aircraft')
        if a.backend == 'wrp' and not a.cloud_vision_url:
            a.cloud_vision_url = 'http://127.0.0.1:18000/v1'
        if a.instruction and not a.cloud_vision_url:
            p.error('a custom encircle instruction requires --cloud-vision-url')
    if a.cmd == 'mission':
        if a.backend == 'airsim' and not a.edge_model:
            p.error('direct AirSim mission requires --edge-model')
        if a.backend != 'local' and not a.edge_model:
            a.edge_model = '/data/wrp/models/InternVL3_5-1B-HF'
        if a.instruction and not a.edge_model:
            p.error('a custom mission instruction requires --edge-model')
        if not 0.1 <= a.overview_share <= 0.8:
            p.error('--overview-share must be 0.1-0.8')
    if not a.case or Path(a.case).name != a.case or a.case in ('.', '..'):
        p.error('provide a case name without directories')
    if a.cmd == 'nav-test' and a.legs and a.obstacle:
        p.error('choose --legs or --obstacle')
    if a.backend != 'airsim' and a.target_actor:
        p.error('--target-actor requires --backend airsim')
    a.output = a.output.resolve()
    if a.backend == 'wrp' and not a.benchmark_root and (Path.cwd() / 'benchmark' / 'cases').is_dir():
        a.benchmark_root = Path.cwd()
    if a.benchmark_root:
        if a.backend != 'wrp' or not (a.benchmark_root / 'benchmark' / 'cases').is_dir():
            p.error('--benchmark-root must point to a WRP checkout and requires --backend wrp')
        # WRP launch scripts and scene paths are relative to its checkout.
        original = Path.cwd()
        if a.cmd == 'mission' and a.edge_model:
            a.edge_model = str(Path(a.edge_model).resolve())
        root = str(a.benchmark_root.resolve())
        sys.path.insert(0, root)
        try:
            os.chdir(root)
            return _rounds(a)
        finally:
            os.chdir(original)
            sys.path.remove(root)
    return _rounds(a)


def _rounds(a):
    a.output.mkdir(parents=True, exist_ok=True)
    model = None
    if a.cmd == 'mission' and a.edge_model:
        from .models import InternVL

        model = InternVL(a.edge_model, a.device)
        model.frame_margin = 60  # the evaluator's object box is tighter-checked than a loose detection box
    failed = False
    for k in range(1, a.rounds + 1):
        try:
            if a.cmd == 'mission' and not a.edge_model:
                from .indoor_local import LocalVision

                model = LocalVision(a.ground is not None)
            runner = {
                'nav-test': lambda: nav_test(a),
                'mission': lambda: mission(a, model),
                'encircle': lambda: encircle(a),
            }[a.cmd]
            result = asyncio.run(runner())
        except Exception as exc:  # noqa: BLE001
            result = {'error': repr(exc), 'tb': traceback.format_exc()}
        result['backend'] = a.backend
        result['case'] = a.case
        if a.cmd == 'mission':
            result['vision'] = (
                'cloud' if a.cloud_vision_url else ('edge' if a.edge_model else 'local_fixture')
            )
        failed |= 'error' in result or not result.get('success')
        (a.output / f'round_{k:02d}.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding='utf-8'
        )
        if result.get('legs'):
            print(
                json.dumps([{k: v for k, v in leg.items() if k != 'trace'} for leg in result['legs']]),
                flush=True,
            )
            print(json.dumps(result['legs'][0]['trace']), flush=True)
        brief = {
            key: result.get(key)
            for key in (
                'success',
                'sim_time_s',
                'nav_state',
                'time_s',
                'replans',
                'error',
                'obstacle_contact',
                'collision_object',
                'compile_error',
                'tick_s',
            )
        }
        print(json.dumps({'round': k, **brief}, ensure_ascii=False), flush=True)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
