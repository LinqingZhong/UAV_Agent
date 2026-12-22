from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import time
import uuid
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from .cloud import FleetCoordinator, run_fleet
from .cloud_vision import CloudVision, CloudVisionDetector
from .connections import fleet_specs as _fleet_specs
from .connections import require_env
from .connections import sdk_endpoint as _sdk_endpoint
from .edge import EdgeAgent
from .instruction_agent import InstructionAgent
from .instructions import MAP_SKILLS, VISUAL_TARGET_SKILLS
from .memory import MissionMemory
from .mission import Assignment, InstructionMission, PlanInbox, SearchMission, label, number
from .models import CloudChat, InternVL
from .open_vocabulary import OpenVocabularyDetector
from .qwen import QwenAgentModel, ReviewedOwlDetector
from .robot import (
    DEFAULT_BATTERY_FRACTION,
    DEFAULT_RETURN_BATTERY_RESERVE,
    RobotProfile,
    RobotSkills,
    SdkRobot,
    SkillError,
)


def read_json(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(raw, dict):
        raise ValueError('configuration must be a JSON object')
    return raw


def _profile(raw: dict) -> RobotProfile:
    device = label(raw['id'], 'robot id', 48)
    capabilities = frozenset(raw['capabilities'])
    if capabilities - {'waypoint', 'camera', 'gimbal', 'map3d', 'flight', 'velocity', 'teleop'}:
        raise ValueError(f'{device} has an unknown capability')
    if not {'waypoint', 'camera'} <= capabilities:
        raise ValueError(f'{device} needs waypoint and camera for search')
    backends = frozenset(raw.get('allowed_backends', ['ego_planner']))
    if not backends or any(not isinstance(value, str) for value in backends):
        raise ValueError(f'{device} has invalid allowed_backends')
    battery = number(raw.get('min_battery', DEFAULT_BATTERY_FRACTION), 'min_battery')
    threshold = min(1.0, round(battery + DEFAULT_RETURN_BATTERY_RESERVE, 12))
    if 'return_battery_threshold' in raw:
        threshold = number(raw['return_battery_threshold'], 'return_battery_threshold')
    elif 'return_battery_reserve' in raw:
        reserve = number(raw['return_battery_reserve'], 'return_battery_reserve')
        threshold = battery + reserve
    timeout = number(raw.get('waypoint_timeout_s', 25), 'waypoint_timeout_s')
    field_of_view = number(raw.get('camera_horizontal_fov_deg', 72), 'camera_horizontal_fov_deg')
    if not 0 < battery < threshold <= 1:
        raise ValueError('expected 0 < min_battery < return_battery_threshold <= 1')
    if not 1 <= timeout <= 120:
        raise ValueError('waypoint_timeout_s must be between 1 and 120')
    if not 1 <= field_of_view < 180:
        raise ValueError('camera_horizontal_fov_deg must be at least 1 and less than 180')
    return RobotProfile(
        device,
        capabilities,
        backends,
        raw.get('require_planner', True),
        battery,
        timeout,
        return_battery_threshold=threshold,
        camera_horizontal_fov_deg=field_of_view,
    )


def _directory(path: Path) -> Path:
    return path / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])


def _cloud(config: dict) -> CloudChat:
    token = require_env(config['token_env']) if config.get('token_env') else ''
    return CloudChat(config['base_url'], config['model'], token)


def _visual_skills(cfg: dict, backends: dict | None = None) -> tuple:
    """SDK profiles combine both services. Standalone simulations can use either one."""
    if 'cloud_vision' in cfg:
        raw = cfg['cloud_vision']
        if not isinstance(raw, dict):
            raise ValueError('cloud_vision must be an object')
        base_url = label(raw.get('base_url'), 'cloud_vision.base_url', 2048)
        url = urlsplit(base_url)
        if url.scheme not in ('http', 'https') or not url.hostname or url.username is not None:
            raise ValueError('cloud_vision.base_url must be an HTTP(S) endpoint without credentials')
        compact = raw.get('compact', False)
        if type(compact) is not bool:
            raise ValueError('cloud_vision.compact must be a boolean')
        overview = raw.get('overview', True)
        if overview is False:
            overview = None
        else:
            if overview is True:
                overview = {}
            if not isinstance(overview, dict):
                raise ValueError('cloud_vision.overview must be a boolean or an object')
            overview = {'share': 0.5, **overview}
            if not 0.1 <= number(overview['share'], 'overview share') <= 0.8:
                raise ValueError('cloud_vision.overview.share must be 0.1-0.8')
            if type(overview.get('object_pass', True)) is not bool:
                raise ValueError('cloud_vision.overview.object_pass must be a boolean')
            if not 0 <= number(overview.get('scan_battery_estimate', 0), 'scan_battery_estimate') <= 1:
                raise ValueError('cloud_vision.overview.scan_battery_estimate must be 0-1')
            for key in ('object_pass_s', 'frontier_max_s', 'return_time_reserve_s'):
                if key in overview and number(overview[key], key) < 0:
                    raise ValueError(f'cloud_vision.overview.{key} must be nonnegative')
        token = require_env(label(raw['token_env'], 'cloud_vision.token_env')) if 'token_env' in raw else ''
        model = label(raw.get('model', 'qwen3.8-27b'), 'cloud_vision.model')
        cloud = CloudVision(base_url, model, token)
        if 'open_vocabulary' in cfg:
            local = OpenVocabularyDetector(cfg['open_vocabulary'], backends)
            return ReviewedOwlDetector(cloud, local), overview
        return CloudVisionDetector(cloud, compact=compact), overview
    if 'open_vocabulary' in cfg:
        return OpenVocabularyDetector(cfg['open_vocabulary']), None
    return None, None


def _sdk_model(cfg: dict, backends: dict) -> tuple[QwenAgentModel, dict | None]:
    if 'cloud_vision' not in cfg or 'open_vocabulary' not in cfg:
        raise ValueError('SDK Agent profiles require cloud_vision (Qwen) and open_vocabulary (OWLv2)')
    detector, overview = _visual_skills(cfg, backends)
    return QwenAgentModel(detector), overview


async def _prepare_detection(detector, skills, targets):
    if not detector or not targets:
        return
    if isinstance(detector, ReviewedOwlDetector):
        await detector.prepare_queries(targets)
    else:
        detector.prepare_targets(targets)
    observation = await skills.observe()
    try:
        await detector.detect(targets[0], observation)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if isinstance(detector, ReviewedOwlDetector):
            raise SkillError(f'OWLv2 检测预检失败，请检查本机模型目录和运行设备。{exc}') from exc
        raise


def _initial(agents: dict[str, EdgeAgent]) -> None:
    assignments = {key: [] for key in agents}
    points = dict.fromkeys(point.id for agent in agents.values() for point in agent.mission.waypoints)
    for id_ in points:
        available = [
            key for key, agent in agents.items() if id_ in {point.id for point in agent.mission.waypoints}
        ]
        choice = min(available, key=lambda key: len(assignments[key]))
        assignments[choice].append(id_)
    for key, ids in assignments.items():
        agents[key].inbox.publish(Assignment(1, 'search' if ids else 'hold', tuple(ids)))


async def _watch_assignments(path: Path, agents: dict[str, EdgeAgent], memory: MissionMemory) -> None:
    last_seen = -1
    last_error = None
    while True:
        if path.is_file():
            try:
                raw = read_json(path)
                stamp = raw['revision']
                if type(stamp) is not int or stamp <= 0:
                    raise ValueError('assignment file needs a positive integer revision')
                if stamp > last_seen:
                    batch = raw['assignments']
                    proposals = {}
                    for key, requested in batch.items():
                        agent = agents[key]
                        mode = requested['mode']
                        ids = requested.get('viewpoints', [])
                        supported_modes = (
                            ('execute', 'hold', 'cancel')
                            if isinstance(agent, InstructionAgent)
                            else ('search', 'hold', 'cancel')
                        )
                        valid = {point.id for point in getattr(agent.mission, 'waypoints', ())}
                        if (
                            mode not in supported_modes
                            or not isinstance(ids, list)
                            or (bool(ids) != (mode == 'search'))
                            or set(ids) - valid
                            or len(set(ids)) != len(ids)
                        ):
                            raise ValueError('invalid operator assignment')
                        proposals[key] = mode, tuple(ids)
                    for key, (mode, ids) in proposals.items():
                        inbox = agents[key].inbox
                        revision = inbox.current.revision + 1
                        inbox.publish(Assignment(revision, mode, ids))
                        memory.record(
                            key,
                            revision,
                            'operator_assignment',
                            source_revision=stamp,
                            mode=mode,
                            viewpoints=ids,
                        )
                    last_seen = stamp
                    last_error = None
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                message = f'Assignment file ignored: {exc}'
                if message != last_error:
                    print(message, file=sys.stderr, flush=True)
                    last_error = message
        await asyncio.sleep(0.3)


async def _run_with_watch(
    agents: dict[str, EdgeAgent],
    coordinator: FleetCoordinator | None,
    assignments: Path | None,
    memory: MissionMemory,
) -> list[dict]:
    watch = asyncio.create_task(_watch_assignments(assignments, agents, memory)) if assignments else None
    try:
        return await run_fleet(agents, coordinator)
    finally:
        if watch:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)


async def _run_owned_flights(agents, coordinator, assignments, memory):
    from robot_sdk.client import RobotClientError
    from robot_sdk.flight_ownership import recover_flight, verify_operator_api

    attempts = {}
    reports = []
    try:
        for device, agent in agents.items():
            if 'flight' not in agent.skills.profile.capabilities:
                continue
            client = agent.skills.robot.client
            health = await asyncio.to_thread(verify_operator_api, client)
            if agent.mission.lower is not None and health.get('trajectory_bounds_api') != 1:
                raise ValueError('更新机上 SDK 后才能执行带轨迹边界的航点')
            client.agent_run = uuid.uuid4().hex
            attempts[device] = client
            memory.record(device, 0, 'flight_ownership_requested', run_id=client.agent_run)
            try:
                await asyncio.to_thread(client.operator, 'acquire')
            except RobotClientError as exc:
                if exc.status == 400:
                    attempts.pop(device)
                raise
        reports = await _run_with_watch(agents, coordinator, assignments, memory)
    finally:
        for device, client in attempts.items():
            try:
                await asyncio.to_thread(recover_flight, client)
            except (OSError, ValueError, RobotClientError) as exc:
                error = (
                    f'飞行控制权释放未确认 ({device}, {client.agent_run}): {exc}。'
                    f'恢复连接后可用 --recover-ownership {client.agent_run}。'
                )
                memory.record(device, 0, 'flight_ownership_unverified', run_id=client.agent_run, error=error)
                print(error, file=sys.stderr)
                for report in reports:
                    if report['device'] == device:
                        report.update(cleanup='unverified', error=error)
            else:
                memory.record(device, 0, 'flight_ownership_released', run_id=client.agent_run)
                client.agent_run = None
    return reports


async def _search(args: argparse.Namespace, memory: MissionMemory) -> list[dict]:
    with ExitStack() as connections:
        map_sessions = []
        try:
            return await _run_mission(args, memory, connections, map_sessions=map_sessions)
        finally:
            for session in map_sessions:
                await session.close()


async def _run_mission(
    args: argparse.Namespace,
    memory: MissionMemory,
    connections: ExitStack,
    *,
    map_sessions: list | None = None,
) -> list[dict]:
    cfg = read_json(args.config)
    if any(raw.get('kind') == 'go2' for raw in cfg['robots']):
        from .go2 import Go2Profile, compile_ground, run_go2

        if (
            len(cfg['robots']) != 1
            or args.coordinated
            or args.target
            or args.assignments
            or getattr(args, 'recover_ownership', None)
        ):
            raise ValueError('Go2 requires a single instruction run without flight options')
        raw = cfg['robots'][0]
        profile = Go2Profile(args.config, cfg)
        instruction = args.instruction or cfg['mission']['instruction']
        inventory = args.fleet_config
        if inventory is None and cfg.get('fleet_config'):
            inventory = (args.config.parent / cfg['fleet_config']).resolve()
        specs = {} if 'host' in raw else _fleet_specs(inventory)
        if 'host' not in raw and specs.get(profile.device, {}).get('provider') != 'go2':
            raise ValueError('Go2 instructions require a matching Go2 inventory entry')
        if inventory is not None and any(
            step.skill == 'search' for step in compile_ground(instruction, profile.device)
        ):
            from robot_sdk.vision_tunnel import configured_tunnel

            tunnel = configured_tunnel(read_json(inventory), {profile.device: profile})
            if tunnel is not None:
                tunnel.start()
                connections.callback(tunnel.close)
                deadline = time.monotonic() + 15
                while tunnel.status(profile.device) != 'ready':
                    if time.monotonic() >= deadline:
                        raise ValueError('Go2 视觉模型隧道未就绪')
                    await asyncio.sleep(0.2)
        endpoint = _sdk_endpoint(raw, specs, connections, execute=args.execute)
        return await run_go2(profile, endpoint, instruction, memory, args.execute)
    if run_id := getattr(args, 'recover_ownership', None):
        from robot_sdk.flight_ownership import recover_flight, verify_operator_api

        if not re.fullmatch('[0-9a-f]{32}', run_id) or len(cfg['robots']) != 1:
            raise ValueError('恢复控制权需要任务 ID 和仅包含目标设备的档案')
        raw = cfg['robots'][0]
        specs = {} if 'host' in raw else _fleet_specs(args.fleet_config)
        robot = SdkRobot(*_sdk_endpoint(raw, specs, connections, execute=True))
        robot.client.agent_run = run_id
        await asyncio.to_thread(verify_operator_api, robot.client)
        await asyncio.to_thread(recover_flight, robot.client)
        memory.record(raw['id'], 0, 'flight_ownership_released', run_id=run_id)
        return [{'device': raw['id'], 'status': 'completed', 'ownership': 'released'}]
    mission_config = cfg['mission'].copy()
    if args.instruction:
        mission_config['instruction'] = args.instruction
    instruction_mode = 'instruction' in mission_config
    if 'saved_maps' in cfg and not instruction_mode:
        raise ValueError('saved_maps currently requires a single-robot instruction mission')
    if instruction_mode and (args.coordinated or len(cfg['robots']) != 1):
        raise ValueError('instruction missions use one robot')
    parser = InstructionMission if instruction_mode else SearchMission
    mission = parser.parse(mission_config)
    if args.target:
        if instruction_mode:
            raise ValueError('use --instruction for this configuration')
        mission = replace(mission, target=label(args.target, 'target'))
    agents = {}
    backends = {}
    fleet_specs = _fleet_specs(args.fleet_config) if any('host' not in raw for raw in cfg['robots']) else {}
    for raw in cfg['robots']:
        profile = _profile(raw)
        if profile.id in agents:
            raise ValueError(f'duplicate robot id {profile.id}')
        model, overview = _sdk_model({**cfg, **raw}, backends)
        device_mission = mission
        if 'mission' in raw:
            objective = (
                {'instruction': mission.instruction} if instruction_mode else {'target': mission.target}
            )
            device_mission = parser.parse({**mission_config, **raw['mission'], **objective})
        robot = SdkRobot(
            *_sdk_endpoint(raw, fleet_specs, connections, execute=args.execute),
            include_free=instruction_mode and device_mission.require_observed_free,
            include_range=instruction_mode and device_mission.photo_range_source != 'visual_estimate',
            optional_range=instruction_mode and device_mission.photo_range_source == 'auto',
        )
        initial = Assignment(1, 'execute') if instruction_mode else Assignment(0, 'hold')
        maps = None
        if 'saved_maps' in cfg:
            from .map_skills import MapSkills

            settings = cfg['saved_maps']
            if not isinstance(settings, dict) or not isinstance(settings.get('directory'), str):
                raise ValueError('saved_maps.directory must be a local directory path')
            directory = (args.config.resolve().parent / settings['directory']).resolve()
            timeout = settings.get('localization_timeout_s', 30)
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 5 <= timeout <= 120:
                raise ValueError('saved_maps.localization_timeout_s must be 5–120 seconds')
            maps = MapSkills(
                robot, profile.id, directory, initial=settings.get('initial'), localization_timeout_s=timeout
            )
            if maps.initial is not None:
                maps.validate_name(maps.initial, exists=True)
            if map_sessions is not None:
                map_sessions.append(maps)
        args_for_agent = (
            RobotSkills(robot, profile, device_mission, maps=maps),
            model,
            PlanInbox(initial),
            memory,
        )
        if instruction_mode:
            agent = InstructionAgent(*args_for_agent, open_detector=model.detector, overview=overview)
        else:
            agent = EdgeAgent(*args_for_agent)
        agents[profile.id] = agent
    if not agents:
        raise ValueError('configure at least one robot')
    if args.execute and len(agents) > 1 and not args.coordinated:
        raise ValueError('multi-robot execution requires --coordinated')
    reports = []
    for key, agent in agents.items():
        if instruction_mode:
            steps = await agent.compile()
            targets = [step.text for step in steps if step.skill in VISUAL_TARGET_SKILLS]
        else:
            targets = [mission.target]
        await agent.model.warm_up()
        if targets or not args.execute:
            await agent.skills.initialize()
            await _prepare_detection(agent.model.detector, agent.skills, targets)
        if args.execute:
            continue
        state = await agent.skills.get_state()
        if instruction_mode:
            if any(step.skill in MAP_SKILLS for step in steps):
                await agent.skills.verify_map()
            clearance = await agent.skills.verify_takeoff_clearance(state)
            report = {**agent.report(), 'status': 'ready', 'state': state}
            if clearance is not None:
                report['takeoff_clearance'] = clearance
            reports.append(report)
        else:
            reports.append(
                {
                    'device': key,
                    'status': 'ready',
                    'state': state,
                    'waypoints': [point.id for point in agent.mission.waypoints],
                }
            )
    if not args.execute:
        return reports
    if instruction_mode:
        return await _run_owned_flights(agents, None, args.assignments, memory)
    coordinator = FleetCoordinator(agents, _cloud(cfg['cloud']), memory) if args.coordinated else None
    _initial(agents)
    return await _run_owned_flights(agents, coordinator, args.assignments, memory)


async def _simulate(args: argparse.Namespace, memory: MissionMemory) -> list[dict]:
    from .simulation import SCENES, FixtureModel, RoomRobot, sample_mission, simulation_skills

    mission = sample_mission()
    scene = SCENES[args.scene]
    go2 = getattr(args, 'robot', 'owl') == 'go2'
    if go2 and (
        not args.instruction
        or args.cloud_url
        or args.cloud_vision_url
        or args.edge_model
        or args.assignments
        or args.exploration_strategy != 'heuristic'
    ):
        raise ValueError('Go2 simulation uses a single explicit ground instruction')
    if (
        args.scene != 'room' or args.map_limited or args.exploration_strategy != 'heuristic'
    ) and not args.instruction:
        raise ValueError('select an instruction for the requested scene')
    if args.instruction:
        if args.cloud_url:
            raise ValueError('instruction simulation requires one local robot')
        spec = {
            'instruction': args.instruction,
            'exploration': {'max_actions': args.max_actions, 'strategy': args.exploration_strategy},
            'timeout_s': mission.timeout_s if args.timeout is None else args.timeout,
            'takeoff_height_m': mission.takeoff_height,
        }
        if not args.map_limited:
            spec['bounds'] = {'min_m': scene.lower, 'max_m': scene.upper}
        mission = InstructionMission.parse(spec)
    model = InternVL(args.edge_model, args.device) if args.edge_model else FixtureModel()
    robots, agents = {}, {}
    for index in range(2 if args.cloud_url else 1):
        id_ = f'SIM-0{index + 1}'
        if go2:
            from .simulation import Go2RoomRobot

            room = robots[id_] = Go2RoomRobot(mission, scene=scene)
            agents[id_] = room.agent(memory, id_)
            continue
        robots[id_] = RoomRobot(mission, scene=scene)
        agent_class = InstructionAgent if args.instruction else EdgeAgent
        initial = Assignment(1, 'execute') if args.instruction else Assignment(0, 'hold')
        options = {}
        if args.instruction and args.cloud_vision_url:
            cfg = {
                'cloud_vision': {
                    'base_url': args.cloud_vision_url,
                    'model': args.cloud_model,
                    'overview': False if args.no_overview else {'share': args.overview_share},
                }
            }
            options['open_detector'], options['overview'] = _visual_skills(cfg)
        agents[id_] = agent_class(
            simulation_skills(robots[id_], id_, memory.directory),
            model,
            PlanInbox(initial),
            memory,
            **options,
        )
    coordinator = (
        FleetCoordinator(agents, CloudChat(args.cloud_url, args.cloud_model), memory, interval_s=1)
        if args.cloud_url
        else None
    )
    if not coordinator and not args.instruction:
        _initial(agents)
    result = await _run_with_watch(agents, coordinator, args.assignments, memory)
    for report in result:
        id_ = report['device']
        robot = robots[id_]
        history = memory.context(id_, 2000)['recent']
        checked = [event['data']['waypoint'] for event in history if event['event'] == 'view_checked']
        selected = [event['data'] for event in history if event['event'] == 'view_selected']
        translates = [view['id'] for view in selected if view['distance_m'] > 0.0]
        radii = [math.hypot(*view['offset_m'][:2]) for view in selected if view['distance_m'] > 0.0]
        report['simulation'] = {
            **robot.metrics(),
            'scene': args.scene,
            'map_limited': args.map_limited,
            'obstacles': len(scene.obstacles),
            'exploration_strategy': args.exploration_strategy,
            'model_viewpoint_choices': sum(
                view['source'] in ('cloud_model', 'edge_model', 'nearest_available') for view in selected
            ),
            'frontier_viewpoints': sum('frontier_unknown_cells' in view for view in selected),
            'views_checked': len(checked),
            'duplicate_views': len(checked) - len(set(checked)),
            'backtrack_legs': sum(view['transit'] for view in selected),
            'max_view_radius_m': round(max(radii, default=0.0), 2),
            'first_view_beyond_4m': next((i for i, radius in enumerate(radii, 1) if radius >= 4), None),
            'repeated_translation_choices': len(translates) - len(set(translates)),
            'immediate_back_and_forth': sum(a == c for a, c in zip(translates, translates[2:])),
        }
        if scene.objects and not go2:
            report['simulation'].update(_score_object_scene(report, robot, scene))
        memory.record(
            id_,
            agents[id_].inbox.current.revision,
            'sim_path',
            positions=robot.history,
            routes=robot.routes,
            metrics=report['simulation'],
        )
    return result


def _score_object_scene(report: dict, robot, scene) -> dict:
    """Ground truth for the object scenes: which objects the saved photo / confirmed evidence actually shows."""

    def shown(image_id: str) -> list[dict]:
        return robot.object_views.get(image_id, [])

    photos = [result['photo'] for result in report.get('results', []) if result.get('photo')]
    evidence = [item for result in report.get('results', []) for item in result.get('evidence', [])]
    final = photos[-1]['image'] if photos else (evidence[-1]['image'] if evidence else None)
    in_final = shown(final) if final else []
    target = next((item for item in in_final if item['name'] == scene.target_name), None)
    photo_ok = bool(target and target['complete'] and target['distance_m'] <= 2.5)
    return {
        'final_image_objects': in_final,
        'target_photographed': photo_ok,
        'claimed': bool(final),
        'wrong_object_claimed': bool(final) and not target,
        'target_seen_frames': sum(
            any(item['name'] == scene.target_name for item in views) for views in robot.object_views.values()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Run the robot agent harness')
    commands = parser.add_subparsers(dest='command', required=True)
    simulate = commands.add_parser('simulate', help='run the indoor room simulation')
    simulate.add_argument('--robot', choices=('owl', 'go2'), default='owl')
    simulate.add_argument(
        '--edge-model', help='local InternVL model path; omit for the deterministic fixture'
    )
    simulate.add_argument('--device', default='cuda:0')
    simulate.add_argument('--cloud-url', help='use System 2 to coordinate two independent simulated rooms')
    simulate.add_argument('--cloud-model', default='qwen3.8-27b')
    simulate.add_argument('--instruction', help='run a local model instruction or a fixture map_area request')
    simulate.add_argument(
        '--scene',
        choices=(
            'room',
            'dense',
            'dense-empty',
            'doorway',
            'toolbox-a',
            'toolbox-b',
            'toolbox-c',
            'toolbox-d',
        ),
        default='room',
    )
    simulate.add_argument(
        '--map-limited', action='store_true', help='omit mission bounds and use observed free space'
    )
    simulate.add_argument(
        '--max-actions', type=int, default=24, help='exploration action budget for an instruction'
    )
    simulate.add_argument(
        '--exploration-strategy',
        choices=('heuristic', 'frontier'),
        default='heuristic',
        help='filter viewpoints by observed occupancy frontiers before model selection',
    )
    simulate.add_argument(
        '--cloud-vision-url', help='WRP model for cloud detection and the mapping prerequisite'
    )
    simulate.add_argument(
        '--no-overview', action='store_true', help='cloud detection without the mapping prerequisite'
    )
    simulate.add_argument(
        '--overview-share', type=float, default=0.5, help='share of time/actions for map_area'
    )
    simulate.add_argument(
        '--timeout', type=float, help='mission time limit in seconds (default: the sample mission)'
    )
    search = commands.add_parser(
        'run', aliases=['search'], help='check or execute a mission through the robot SDK'
    )
    search.add_argument('--config', type=Path, required=True)
    search.add_argument(
        '--fleet-config', type=Path, help='device inventory for robots without an explicit SDK host'
    )
    search.add_argument('--target', help='override the visual target phrase')
    search.add_argument('--instruction', help='override the mission instruction')
    search.add_argument('--execute', action='store_true', help='send motion commands after preflight checks')
    search.add_argument(
        '--recover-ownership', metavar='RUN_ID', help='land if needed and release a previous run'
    )
    search.add_argument('--coordinated', action='store_true', help='enable asynchronous System 2 planning')
    for command in (search, simulate):
        command.add_argument('--output', type=Path, default=Path('outputs/harness'))
        command.add_argument(
            '--assignments', type=Path, help='watch a revisioned operator assignment JSON file'
        )
    args = parser.parse_args(argv)
    memory = MissionMemory(_directory(args.output))
    try:
        runner = _simulate if args.command == 'simulate' else _search
        reports = asyncio.run(runner(args, memory))
        print(json.dumps({'memory': str(memory.directory), 'reports': reports}, ensure_ascii=False, indent=2))
        found = any(report['status'] in ('found', 'completed') for report in reports)
        ready = all(report['status'] == 'ready' for report in reports)
        unsafe = any(report.get('cleanup') == 'unverified' for report in reports)
        return 0 if (ready or found) and not unsafe else 2
    except KeyboardInterrupt:
        print(f'Interrupted. Mission events are in {memory.directory}', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    finally:
        memory.close()
