"""Run the real-robot harness on the WRP AirSim indoor benchmark (System 0 = airsim_robot.AirSimRobot).

  cd /shared2/wrp_uav/bench_1204   # benchmark snapshot (cases, launcher, evaluator)
  PYTHONPATH=$PWD:/shared2/wrp_uav/real_uav_agent/src:/shared2/wrp_uav/real_uav_agent/robot \\
    python -m uav_agent.airsim_run mission --case indoor_toolbox_search --port 59211 --gpu 0 \\
      --cloud-vision-url http://127.0.0.1:18000/v1 --output OUT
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
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .airsim_robot import AirSimRobot, AirSimWorld


def _case(case: str) -> dict:
    """Case JSON with its scene resolved (newer cases name a shared file in benchmark/scenes/)."""
    data = json.loads(Path(f'benchmark/cases/{case}.json').read_text())
    if isinstance(data.get('scene'), str):
        data['scene'] = json.loads(Path(f"benchmark/scenes/{data['scene']}.json").read_text())
    return data


def _profiles(case: str) -> dict:
    return _case(case)['scene'].get('vehicle_profiles', {})


def _env(case: str, port: int, gpu: int):
    os.environ['INDOOR_LIDAR'] = '1'
    from benchmark import BenchmarkEnv
    return BenchmarkEnv(case=f'benchmark/cases/{case}.json', port=port, gpu=gpu)


@contextmanager
def _scored_episode(env, summary):
    """Keep a finished evaluator report if the simulator's teardown fails."""
    finished = False
    try:
        with env:
            yield
            finished = True
    except Exception as exc:
        report = summary.get('evaluator_report') or {}
        if not finished or type(report.get('success')) is not bool:
            raise
        summary['cleanup_error'] = repr(exc)
        summary['cleanup_traceback'] = traceback.format_exc()


def _lidar_client(port: int):
    import airsim
    client = airsim.MultirotorClient(ip='127.0.0.1', port=port)
    client.confirmConnection()
    return client


def _body_radius(case: str) -> float:
    return 0.25 if 'encircle' in case else 0.65


async def _wait_ready(world: AirSimWorld, timeout=30.0) -> None:
    end = time.time() + timeout
    while time.time() < end and not world.done:
        if (world.floor_ned is not None and world.map is not None and world.map.scans > 3
                and all(p != "grounding" for p in world.phase.values())):
            return
        await asyncio.sleep(0.1)
    raise RuntimeError('LiDAR map / grounding not ready')


# ------------------------------------------------------------------------------------------------ navigation test
async def nav_test(args) -> dict:
    """Fly across the room through the EGO-style backend; optionally drop an obstacle onto the route mid-flight."""
    env = _env(args.case, args.port, args.gpu)
    out = {'case': args.case, 'ground_height_m': args.ground, 'obstacle': args.obstacle}
    with env:
        obs = env.reset()
        client = _lidar_client(args.port)
        vehicles = list(obs.vehicles)[:1]
        world = AirSimWorld(env, client, vehicles, ground_height_m=args.ground, body_radius_m=_body_radius(args.case),
                            profiles=_profiles(args.case), log=lambda rec: print(json.dumps(rec), flush=True))
        task = asyncio.create_task(world.run())
        await _wait_ready(world)
        robot = AirSimRobot(world, vehicles[0])
        state = await robot.state()
        if args.ground is None:
            job = await robot.command('takeoff', height_m=1.3)
            while world.jobs[job['id']]['status'] == 'running':
                await asyncio.sleep(0.1)
        await asyncio.sleep(1.5)
        start = (await robot.state())['position']
        if args.legs:                                        # timing of short harness-style legs (with turns)
            legs, here = [], list(start)
            for k, (dist, turn) in enumerate([(1.0, 0), (2.0, 90), (3.0, -90), (1.0, 180), (2.0, 90), (0.0, 90)]):
                heading = (await robot.state())['heading'] + math.radians(turn)
                goal = (here[0] + dist * math.cos(heading), here[1] + dist * math.sin(heading), here[2])
                t_leg = time.time()
                g = await robot.goal(goal, heading, turn_only=dist == 0)
                trace = []
                while True:
                    st = await robot.state()
                    v_ = st.get('velocity') or [0, 0, 0]
                    trace.append((round(time.time() - t_leg, 2), round(math.dist(st['position'][:2], goal[:2]), 3),
                                  round(math.hypot(v_[0], v_[1]), 2),
                                  round(math.degrees(math.remainder(heading - st['heading'], math.tau)), 1)))
                    if st['navigation'].get('state') in ('arrived', 'failed') or time.time() - t_leg > 30:
                        break
                    await asyncio.sleep(0.05)
                legs.append({'dist_m': dist, 'turn_deg': turn, 's': round(time.time() - t_leg, 2), 'state': st['navigation'].get('state'),
                             'trace': trace[::3]})
                here = list(st['position'])
            out['legs'] = legs
            world.done = True
            await asyncio.gather(task, return_exceptions=True)
            return out
        goal = (start[0] + args.distance, start[1] - args.lateral, 1.3 if args.ground is None else args.ground)
        goal = _free_goal(world, goal)
        t0 = time.time()
        nav = await robot.goal(goal, 0.0)
        dropped = None
        track = []
        while True:
            st = await robot.state()
            track.append([round(c, 2) for c in st['position']])
            if args.obstacle and dropped is None and math.dist(st['position'][:2], start[:2]) > 1.5:
                dropped = _drop_obstacle(client, world, st['position'], goal)
                out['dropped_at'] = dropped
            if (st['navigation'].get('state') == 'failed' and 'no collision-free path' in st['navigation'].get('error', '')
                    and not out.get('goal_repicked')):
                # the goal turned out to be inside an obstacle margin once the map grew: pick a feasible one once
                goal = _free_goal(world, goal)
                out['goal_repicked'] = [round(c, 2) for c in goal]
                await robot.goal(goal, 0.0)
                await asyncio.sleep(0.3)
                continue
            if st['navigation'].get('state') in ('arrived', 'failed'):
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
        out['tick_s'] = {'median': tt[len(tt)//2], 'p90': tt[int(len(tt)*0.9)], 'max': tt[-1], 'n': len(tt)} if tt else None
        out.update(nav_state=st['navigation'], time_s=round(time.time() - t0, 1), final=st['position'], goal=goal,
                   replans=world.nav[vehicles[0]].replans, events=[e for e in world.events if e['what'] != 'path'][-20:], collided=st.get('has_collided'),
                   track=track[::3], map_scans=world.map.scans)
        if dropped:
            out['obstacle_contact'] = out.get('collision_object') == dropped['name']
        world.done = True
        await asyncio.gather(task, return_exceptions=True)
        if dropped:                                         # spawned actors survive env.reset: remove it
            client.simDestroyObject(dropped['name'])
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
        (raw.shape[0] * scale, raw.shape[1] * scale), Image.NEAREST)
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
    box = (max(0, min(x for x, _ in xs) - 120), max(0, min(y for _, y in xs) - 120),
           min(pil.width, max(x for x, _ in xs) + 120), min(pil.height, max(y for _, y in xs) + 120))
    pil.crop(tuple(int(b) for b in box)).save(path)


def _drop_obstacle(client, world: AirSimWorld, position, goal) -> dict:
    """Spawn a 0.6 x 0.6 x 2.2 m box 3 m ahead on the straight route (unseen until then): ~1.7 m of free travel."""
    import airsim
    d = math.dist(position[:2], goal[:2])
    ux, uy = (goal[0] - position[0]) / d, (goal[1] - position[1]) / d
    x, y = position[0] + 3.0 * ux, position[1] + 3.0 * uy
    z_height = position[2]
    ned = airsim.Vector3r(x, -y, world.floor_ned - z_height)
    with world.client_lock:
        name = client.simSpawnObject('wrp_obstacle', 'Cube', airsim.Pose(ned, airsim.to_quaternion(0, 0, 0)),
                                     airsim.Vector3r(0.6, 0.6, 2.2), physics_enabled=False)
    return {'name': name, 'xy': [round(x, 2), round(y, 2)], 't': time.time()}


# ------------------------------------------------------------------------------------------------ instruction mission
def _instruction(case: dict, override: str | None) -> str:
    return override or ' '.join(item['message'] for item in case['initial_task']['input'])


async def mission(args, model) -> dict:
    from .cli import _configured_vision, _search_policy
    from .instruction_agent import InstructionAgent
    from .memory import MissionMemory
    from .mission import Assignment, InstructionMission, PlanInbox
    from .robot import RobotProfile, RobotSkills

    case = _case(args.case)
    deadline = (case.get('inspection') or case.get('encirclement') or {}).get('deadline_s', 180)
    env = _env(args.case, args.port, args.gpu)
    memory = MissionMemory(args.output / time.strftime('%Y%m%d-%H%M%S'))
    summary = {'case': args.case, 'instruction': _instruction(case, args.instruction), 'memory': str(memory.directory),
               'ground_height_m': args.ground}
    with _scored_episode(env, summary):
        obs = env.reset()
        t_sim0 = obs.time_s
        client = _lidar_client(args.port)
        # An indoor inspection can include a stationary ground vehicle as scenery.
        ground_vehicles = case['scene'].get('ground_vehicles') or {}
        vehicles = [name for name in obs.vehicles if name not in ground_vehicles]
        world = AirSimWorld(env, client, vehicles, ground_height_m=args.ground, body_radius_m=_body_radius(args.case),
                            profiles=_profiles(args.case), inspection_grid=True,
                            log=lambda rec: memory.record('airsim', 0, 'world', **rec))
        if args.range_source == 'lidar_map':
            configured = json.loads(await asyncio.to_thread(client.getSettingsString)).get('Vehicles', {})
            for vehicle in vehicles:
                camera = configured.get(vehicle, {}).get('Cameras', {}).get(case['scene']['camera']['name'])
                if camera:
                    world.inspection_camera_mounts[vehicle] = [float(camera.get(axis, 0)) for axis in ('X', 'Y', 'Z')]
        if args.record:
            from .airsim_record import Recorder
            world.recorder = Recorder(memory.directory / 'rec')
        world.depth_enabled = args.range_source == 'aligned_depth'
        world_task = asyncio.create_task(world.run())
        await _wait_ready(world)
        for v in vehicles:                                  # the case's initial camera pitch
            world.pitch_deg[v] = math.degrees(case['scene']['camera'].get('pitch_rad', 0.0))
        if args.cloud_vision_url and not args.instruction and not args.no_normalize:
            from .cloud_vision import CloudVision, normalize_instruction
            normalized = await normalize_instruction(CloudVision(args.cloud_vision_url, args.cloud_model),
                                                     summary['instruction'])
            summary['normalized'] = normalized
            summary['instruction'] = normalized['instruction']
            if normalized['photo_max_distance_m']:
                # the task limit is measured from the vehicle to the subject's centre; the map ray starts at the vehicle
                # and stops at the subject's near face (up to ~0.3 m before its centre); 0.1 m of margin
                camera = 0.5 if args.range_source == 'aligned_depth' else 0.0     # depth is measured from the camera
                args.photo_max_distance = min(args.photo_max_distance,
                                              normalized['photo_max_distance_m'] - camera - 0.3 - 0.1)
        flight = args.ground is None
        caps = {'waypoint', 'camera', 'gimbal', 'map3d'} | ({'flight'} if flight else set())
        # no depth camera: the subject's range is the camera ray against the LiDAR map (map_range.py)
        spec = {'instruction': summary['instruction'], 'timeout_s': max(20, deadline - 8), 'takeoff_height_m': args.height,
                'photo_max_distance_m': args.photo_max_distance, 'photo_range_source': args.range_source,
                'photo_distance_m': [0.4, args.photo_max_distance],
                'exploration': {'strategy': 'frontier', 'spacing_m': 0.65, 'max_leg_m': 3.0, 'max_actions': 400,
                                # straight-corridor check of the harness; the backend planner keeps the body margin
                                'clearance_m': 0.45}}
        instruction_mission = InstructionMission.parse(spec)
        profile = RobotProfile(vehicles[0], frozenset(caps), frozenset({'ego_planner'}), True, 0.2, 40.0,
                               arrival_m=0.10, camera_horizontal_fov_deg=85.0)
        config = {'edge': {'model_path': args.edge_model, 'device': args.device},
                  'cloud_vision': {'base_url': args.cloud_vision_url, 'model': args.cloud_model},
                  'overview': False if args.no_overview else {'share': args.overview_share}}
        detector, overview = _configured_vision(config, args)
        if model is None:
            model = _search_policy(detector, config)
            model.frame_margin = 60
        await asyncio.to_thread(detector._load)
        skills = RobotSkills(AirSimRobot(world, vehicles[0]), profile, instruction_mission)
        agent = InstructionAgent(skills, model, PlanInbox(Assignment(1, 'execute')), memory, open_detector=detector,
                                 overview=overview)
        try:
            steps = await agent.compile()
            if args.full_outline:                           # the evaluator only counts a fully framed target
                from dataclasses import replace as _replace
                agent.steps = tuple(_replace(st, require_full_outline=True) if st.skill == 'photograph_object' else st
                                    for st in steps)
            summary['compiled_steps'] = [st.__dict__ for st in agent.steps]
        except Exception as exc:                            # noqa: BLE001
            summary['compile_error'] = repr(exc)
        agent_task = asyncio.create_task(agent.run(clock=world.now_sim, started_at=t_sim0))
        done, _ = await asyncio.wait({agent_task, world_task}, return_when=asyncio.FIRST_COMPLETED)
        if agent_task in done:
            summary['harness'] = agent_task.result()
            # the evaluator keeps sampling while the episode runs; give it the last frames, then stop
            world.done = True
        else:
            agent_task.cancel()
            await asyncio.gather(agent_task, return_exceptions=True)
            summary['harness'] = agent.report()
            summary['harness_interrupted'] = 'simulation deadline'
        summary['perception'] = detector.settings()
        if hasattr(model, 'choice_source'):
            summary['planner'] = {'view_selection': model.choice_source, 'text_requests': model.text_requests,
                                  'auxiliary_model_loaded': model.auxiliary is not None and model.auxiliary.model is not None}
        await asyncio.gather(world_task, return_exceptions=True)
        rep = env.result()
        summary.update(success=bool(rep.get('success')), sim_time_s=round(world.obs.time_s - t_sim0, 1),
                       evaluator_report=rep, replans=sum(1 for e in world.events if e['what'] == 'replan'),
                       no_path=sum(1 for e in world.events if e['what'] == 'no_path'), lidar_scans=world.map.scans)
        if world.recorder is not None:
            world.recorder.close()
    memory.close()
    return summary


async def encircle(args) -> dict:
    """indoor_encirclement / owl_sign_encirclement through the team skills (encircle.py, sign_capture.py) on
    SDK-contract robots; ground robots in the scene join as RoverPort."""
    from .cloud_vision import CloudVision
    from .encircle import EncircleTeam, parse_task

    case = _case(args.case)
    task = _instruction(case, args.instruction)
    cloud = CloudVision(args.cloud_vision_url, args.cloud_model)
    params = await parse_task(cloud, task)
    deadline = (case.get('encirclement') or {}).get('deadline_s', 120)
    env = _env(args.case, args.port, args.gpu)
    events = []
    summary = {'case': args.case, 'task': task, 'parsed': params}
    with _scored_episode(env, summary):
        obs = env.reset()
        t_sim0 = obs.time_s
        client = _lidar_client(args.port)
        rovers = {v: (case['scene'].get('ground_vehicles') or {}).get(v, {}) for v in obs.vehicles
                  if v in (case['scene'].get('ground_vehicles') or {})}
        vehicles = [v for v in obs.vehicles if v not in rovers]
        world = AirSimWorld(env, client, vehicles, body_radius_m=_body_radius(args.case), profiles=_profiles(args.case),
                            max_speed=0.78, log=events.append, rovers=rovers, inspection_grid=True)
        world.step_s = args.clock_step
        world.team_events = events
        world.camera_source = 'direct'                      # before the loop starts: no observation images at all
        if args.record:
            from .airsim_record import Recorder
            summary['record_dir'] = str(args.output / time.strftime('rec_%Y%m%d-%H%M%S'))
            world.recorder = Recorder(Path(summary['record_dir']))
        world_task = asyncio.create_task(world.run())
        await _wait_ready(world, 45)
        for v in vehicles:
            world.pitch_deg[v] = math.degrees(case['scene']['camera'].get('pitch_rad', 0.0))
        robots = {v: AirSimRobot(world, v) for v in vehicles}
        # the scene mounts the camera ahead of the body (benchmark default 0.6 m): the marker rays start there
        mount = (case['scene'].get('indoor_encirclement') or {}).get('camera_mount_local_x_m', 0.6)
        options = dict(camera_offset_m=mount, map_budget_s=args.map_budget)
        fixed_sign = (case['id'] in ('owl_sign_encirclement', 'owl_sign_encirclement_unlimited')
                      and ('路牌' in task or '标牌' in task or 'sign' in task.lower()))
        if rovers and fixed_sign:
            from .cli import _configured_vision
            from .instructions import object_text_requirement
            from .open_vocabulary import SearchPerception
            from .sign_capture import RoverPort, SignCaptureTeam
            inscription = next((match for sentence in task.replace('。', '\n').splitlines()
                                if (match := object_text_requirement(sentence))), None)
            queries = [SearchPerception.sign_query]
            if (inscription and any('\u3400' <= char <= '\u9fff' for char in inscription[1])
                    and ('蓝' in task or 'blue' in task.lower()) and ('白' in task or 'white' in task.lower())):
                queries.insert(0, SearchPerception.written_sign_query)
            detector, _ = _configured_vision({
                'edge': {'model_path': args.edge_model, 'device': args.device},
                'open_vocabulary': {'queries': {params['target']: queries}},
                'cloud_vision': {'base_url': args.cloud_vision_url, 'model': args.cloud_model}}, args)
            await asyncio.to_thread(detector._load)
            team = SignCaptureTeam(world, robots, {r: RoverPort(world, r) for r in rovers}, params, events.append,
                                   detector=detector, required_text=inscription[1] if inscription else '',
                                   read_text=detector.reader.read_text, **options)
        else:
            from .encircle import CarDetector
            detector = CarDetector(args.detector_model or '/shared2/wrp_uav/models/owlv2-base-patch16-ensemble',
                                   tuple(params['detector_queries']), device=args.device)
            await asyncio.to_thread(detector._load)
            options.update(detector=detector, cloud=cloud if args.cloud_review else None)
            if rovers:
                from .sign_capture import RoverPort, SignCaptureTeam
                team = SignCaptureTeam(world, robots, {r: RoverPort(world, r) for r in rovers}, params,
                                       events.append, **options)
            else:
                world.tracking_moving_target = True
                team = EncircleTeam(world, robots, params, events.append, **options)
        team_task = asyncio.create_task(team.run(deadline))
        await asyncio.wait({team_task, world_task}, return_when=asyncio.FIRST_COMPLETED)
        world.done = True
        team_task.cancel()
        outcome = await asyncio.gather(team_task, world_task, return_exceptions=True)
        summary['team_result'] = outcome[0] if not isinstance(outcome[0], BaseException) else None
        if hasattr(detector, 'settings'):
            summary['perception'] = detector.settings()
        else:
            summary['perception'] = {'weights': detector.path, 'threshold': detector.threshold,
                                     'ov_forward_calls': detector.forward_calls, 'ov_image_inputs': detector.image_inputs,
                                     'internvl_read_calls': 0,
                                     'cloud_review': bool(args.cloud_review), 'cloud_image_reviews': cloud.image_calls}
        if isinstance(outcome[0], BaseException) and not isinstance(outcome[0], asyncio.CancelledError):
            summary['team_error'] = ''.join(traceback.format_exception(type(outcome[0]), outcome[0],
                                                                       outcome[0].__traceback__))[-2000:]
        rep = env.result()
        summary.update(success=bool(rep.get('success')), sim_time_s=round(world.obs.time_s - t_sim0, 1), evaluator_report=rep,
                       events=[e for e in events if e.get('what') not in ('replan', 'path', 'map_goal')][-40:],
                       world_error=world.error, replans=sum(1 for e in world.events if e['what'] == 'replan'),
                       map=next((e for e in events if e.get('what') == 'map_done'), None),
                       map_goals=sum(1 for e in events if e.get('what') == 'map_goal'),
                       fix_sources=dict(team.tracker.sources),
                       marker_height_m=None if team.tracker.marker_z is None else round(team.tracker.marker_z, 2))
        if world.recorder is not None:
            world.recorder.close()
            Path(summary['record_dir'], 'result.json').write_text(json.dumps(
                {**{k: summary.get(k) for k in ('success', 'sim_time_s', 'parsed', 'task')}, 'sim_start_s': t_sim0},
                ensure_ascii=False, default=str))
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('nav-test', 'mission', 'encircle'):
        c = sub.add_parser(name)
        c.add_argument('--case', default='indoor_toolbox_search')
        c.add_argument('--port', type=int, required=True)
        c.add_argument('--gpu', type=int, default=0)
        c.add_argument('--output', type=Path, required=True)
        c.add_argument('--ground', type=float, help='ground-robot mode: fixed body height in metres (detours only)')
        c.add_argument('--rounds', type=int, default=1)
    t = sub.choices['nav-test']
    t.add_argument('--obstacle', action='store_true', help='drop an unseen obstacle onto the route mid-flight')
    t.add_argument('--distance', type=float, default=6.0)
    t.add_argument('--legs', action='store_true', help='time a sequence of short legs and turns instead')
    t.add_argument('--lateral', type=float, default=0.0, help='goal offset to the right (m), e.g. into open floor')
    e = sub.choices['encircle']
    e.add_argument('--instruction', help='override the case task text')
    e.add_argument('--cloud-vision-url', default='http://127.0.0.1:18000/v1')
    e.add_argument('--cloud-model', default='qwen3.8-27b')
    e.add_argument('--record', action='store_true', help='record frames, poses, paths, map and team state for a video')
    e.add_argument('--map-budget', type=float, help='cap on the whole-room mapping, simulation seconds (default min(600, 0.6 deadline))')
    e.add_argument('--clock-step', type=float, help='gate the simulator clock: advance this many seconds per tick')
    m = sub.choices['mission']
    m.add_argument('--instruction', help='override the case task text')
    from .cli import _perception_options
    for command in (m, e):
        _perception_options(command)
        command.add_argument('--edge-model', help='optional local model for free-form language and scene descriptions')
        command.add_argument('--device', default='cuda:0')
    m.add_argument('--cloud-vision-url')
    m.add_argument('--cloud-model', default='qwen3.8-27b')
    m.add_argument('--no-overview', action='store_true')
    m.add_argument('--compact', action='store_true', help=argparse.SUPPRESS)
    m.add_argument('--no-normalize', action='store_true', help='pass the case text to the parser unchanged')
    m.add_argument('--overview-share', type=float, default=0.4)
    m.add_argument('--height', type=float, default=1.3)
    m.add_argument('--partial-outline', dest='full_outline', action='store_false',
                   help="accept photos with the subject cut by the frame (the harness default)")
    m.add_argument('--photo-max-distance', type=float, default=2.3)
    m.add_argument('--record', action='store_true', help='record frames, pose, path and LiDAR map for a review video')
    m.add_argument('--range-source', choices=('lidar_map', 'aligned_depth'), default='lidar_map',
                   help='subject range: camera ray against the LiDAR map (default) or a depth camera (ablation)')
    a = p.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    model = None
    for k in range(1, a.rounds + 1):
        try:
            runner = {'nav-test': lambda: nav_test(a), 'mission': lambda: mission(a, model), 'encircle': lambda: encircle(a)}[a.cmd]
            result = asyncio.run(runner())
        except Exception as exc:                            # noqa: BLE001
            result = {'error': repr(exc), 'tb': traceback.format_exc()}
        (a.output / f'round_{k:02d}.json').write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
        if result.get('legs'):
            print(json.dumps([{k: v for k, v in leg.items() if k != 'trace'} for leg in result['legs']]), flush=True)
            print(json.dumps(result['legs'][0]['trace']), flush=True)
        brief = {key: result.get(key) for key in ('success', 'sim_time_s', 'nav_state', 'time_s', 'replans', 'error',
                                                  'obstacle_contact', 'collision_object', 'compile_error', 'cleanup_error', 'tick_s')}
        print(json.dumps({'round': k, **brief}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
