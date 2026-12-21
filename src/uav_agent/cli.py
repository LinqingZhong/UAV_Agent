from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path

from .cloud import FleetCoordinator, run_fleet
from .edge import EdgeAgent
from .instruction_agent import InstructionAgent
from .instructions import MAP_SKILLS
from .memory import MissionMemory
from .mission import Assignment, InstructionMission, PlanInbox, SearchMission, label, number
from .models import CloudChat, InternVL, SearchPolicy
from .cloud_vision import CloudVision, CloudVisionDetector
from .open_vocabulary import SearchPerception
from .robot import DEFAULT_BATTERY_FRACTION, RobotProfile, RobotSkills, SdkRobot


def read_json(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(raw, dict):
        raise ValueError('configuration must be a JSON object')
    return raw


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f'missing environment variable {name}')
    return value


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
    threshold = max(battery, DEFAULT_BATTERY_FRACTION)
    if 'return_battery_threshold' in raw:
        threshold = number(raw['return_battery_threshold'], 'return_battery_threshold')
    elif 'return_battery_reserve' in raw:
        reserve = number(raw['return_battery_reserve'], 'return_battery_reserve')
        threshold = battery + reserve
    timeout = number(raw.get('waypoint_timeout_s', 25), 'waypoint_timeout_s')
    field_of_view = number(raw.get('camera_horizontal_fov_deg', 72), 'camera_horizontal_fov_deg')
    if not 0 < battery <= threshold <= 1 or not 1 <= timeout <= 120:
        raise ValueError('battery limits or waypoint_timeout_s are out of range')
    if not 1 <= field_of_view < 180:
        raise ValueError('camera_horizontal_fov_deg must be at least 1 and less than 180')
    return RobotProfile(device, capabilities, backends, raw.get('require_planner', True), battery, timeout,
                        return_battery_threshold=threshold, camera_horizontal_fov_deg=field_of_view)


def _directory(path: Path) -> Path:
    return path / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])


def _cloud(config: dict) -> CloudChat:
    token = require_env(config['token_env']) if config.get('token_env') else ''
    return CloudChat(config['base_url'], config['model'], token)


def _visual_skills(cfg: dict) -> tuple:
    """Build local search perception and an optional crop reviewer."""
    local = dict(cfg.get('open_vocabulary', {}))
    edge = cfg.get('edge', {})
    shared = Path('/shared2/wrp_uav/models') / SearchPerception.checkpoint
    sibling = Path(edge['model_path']).parent / SearchPerception.checkpoint if edge.get('model_path') else shared
    fallback = shared if shared.is_dir() and not sibling.is_dir() else sibling
    local.setdefault('model_path', os.environ.get('UAV_OV_MODEL_PATH') or fallback)
    if os.environ.get('UAV_OCR_MODEL_PATH'):
        local.setdefault('ocr_model_path', os.environ['UAV_OCR_MODEL_PATH'])
    if edge.get('model_path'):
        local.setdefault('ocr_model_path', edge['model_path'])
    local.setdefault('device', edge.get('device', 'cuda:0'))
    enabled = cfg.get('cloud_review', False)
    if type(enabled) is not bool:
        raise ValueError('cloud_review must be a boolean')
    reviewer = None
    if enabled:
        raw = cfg.get('cloud_vision') or cfg.get('cloud') or {}
        if not raw.get('base_url'):
            raise ValueError('cloud review requires a cloud vision base URL')
        token = require_env(raw['token_env']) if raw.get('token_env') else ''
        reviewer = CloudVisionDetector(CloudVision(raw['base_url'], raw.get('model', 'qwen3.8-27b'), token))
    cloud = cfg.get('cloud_vision', {})
    overview = cfg.get('overview', cloud.get('overview', bool(cloud)))
    if overview is True:
        overview = {'share': 0.5}
    if overview and not 0.1 <= number(overview.get('share', 0.5), 'overview share') <= 0.8:
        raise ValueError('overview.share must be 0.1-0.8')
    return SearchPerception(local, reviewer), overview or None


def _perception_options(parser):
    parser.add_argument('--detector-model', help='local OV checkpoint directory')
    parser.add_argument('--ocr-model', help='candidate text reader (defaults to the edge InternVL or InternVL3_5-1B-HF)')
    parser.add_argument('--detector-threshold', type=float, help='override the calibrated detector threshold')
    parser.add_argument('--cloud-review', action=argparse.BooleanOptionalAction, default=None,
                        help='review local candidates with the configured cloud model (default off)')


def _configured_vision(cfg, args):
    local = dict(cfg.get('open_vocabulary', {}))
    if args.detector_model:
        local['model_path'] = args.detector_model
    if getattr(args, 'ocr_model', None):
        local['ocr_model_path'] = args.ocr_model
    if args.detector_threshold is not None:
        local['threshold'] = args.detector_threshold
    enabled = cfg.get('cloud_review', False) if args.cloud_review is None else args.cloud_review
    return _visual_skills({**cfg, 'open_vocabulary': local, 'cloud_review': enabled})


def _search_policy(detector, cfg):
    service = cfg.get('cloud_vision') or cfg.get('cloud') or {}
    text = _cloud({'model': 'qwen3.8-27b', **service}) if service.get('base_url') else None
    edge = cfg.get('edge', {})
    auxiliary = InternVL(edge['model_path'], edge.get('device', 'cuda:0')) if edge.get('model_path') else None
    if (auxiliary and Path(auxiliary.path) == Path(detector.reader.path)
            and auxiliary.device == detector.reader.device):
        detector.reader.vlm = auxiliary
    return SearchPolicy(detector, text, auxiliary)


def _initial(agents: dict[str, EdgeAgent]) -> None:
    assignments = {key: [] for key in agents}
    points = dict.fromkeys(point.id for agent in agents.values() for point in agent.mission.waypoints)
    for id_ in points:
        available = [key for key, agent in agents.items() if id_ in {point.id for point in agent.mission.waypoints}]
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
                        supported_modes = ('execute', 'hold', 'cancel') if isinstance(agent, InstructionAgent) else (
                            'search', 'hold', 'cancel')
                        valid = {point.id for point in getattr(agent.mission, 'waypoints', ())}
                        if mode not in supported_modes or not isinstance(ids, list) or (
                                bool(ids) != (mode == 'search')) or set(ids) - valid or len(set(ids)) != len(ids):
                            raise ValueError('invalid operator assignment')
                        proposals[key] = mode, tuple(ids)
                    for key, (mode, ids) in proposals.items():
                        inbox = agents[key].inbox
                        revision = inbox.current.revision + 1
                        inbox.publish(Assignment(revision, mode, ids))
                        memory.record(key, revision, 'operator_assignment', source_revision=stamp, mode=mode,
                                      viewpoints=ids)
                    last_seen = stamp
                    last_error = None
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                message = f'Assignment file ignored: {exc}'
                if message != last_error:
                    print(message, file=sys.stderr, flush=True)
                    last_error = message
        await asyncio.sleep(0.3)


async def _run_with_watch(agents: dict[str, EdgeAgent], coordinator: FleetCoordinator | None,
                          assignments: Path | None, memory: MissionMemory) -> list[dict]:
    watch = asyncio.create_task(_watch_assignments(assignments, agents, memory)) if assignments else None
    try:
        return await run_fleet(agents, coordinator)
    finally:
        if watch:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)


async def _search(args: argparse.Namespace, memory: MissionMemory) -> list[dict]:
    cfg = read_json(args.config)
    mission_config = cfg['mission'].copy()
    if args.instruction:
        mission_config['instruction'] = args.instruction
    instruction_mode = 'instruction' in mission_config
    if instruction_mode and (args.coordinated or len(cfg['robots']) != 1):
        raise ValueError('instruction missions use one robot with the local edge model')
    parser = InstructionMission if instruction_mode else SearchMission
    mission = parser.parse(mission_config)
    if args.target:
        if instruction_mode:
            raise ValueError('use --instruction for this configuration')
        mission = replace(mission, target=label(args.target, 'target'))
    agents = {}
    models = {}
    perceptions = {}
    for raw in cfg['robots']:
        profile = _profile(raw)
        if profile.id in agents:
            raise ValueError(f'duplicate robot id {profile.id}')
        edge = {**cfg.get('edge', {}), **raw.get('edge', {})}
        key = (edge.get('model_path'), edge.get('device', 'cuda:0'))
        if key not in models:
            perceptions[key] = _configured_vision({**cfg, 'edge': edge}, args)
            models[key] = _search_policy(perceptions[key][0], {**cfg, 'edge': edge})
        device_mission = mission
        if 'mission' in raw:
            objective = {'instruction': mission.instruction} if instruction_mode else {'target': mission.target}
            device_mission = parser.parse({**mission_config, **raw['mission'], **objective})
        robot = SdkRobot(raw['host'], int(raw.get('port', 8801)), require_env(raw['token_env']),
                         include_free=instruction_mode and device_mission.require_observed_free,
                         include_range=instruction_mode and device_mission.photo_range_source == 'aligned_depth')
        initial = Assignment(1, 'execute') if instruction_mode else Assignment(0, 'hold')
        args_for_agent = RobotSkills(robot, profile, device_mission), models[key], PlanInbox(initial), memory
        detector, overview = perceptions[key]
        if instruction_mode:
            agent = InstructionAgent(*args_for_agent, open_detector=detector, overview=overview)
        else:
            agent = EdgeAgent(*args_for_agent, open_detector=detector)
        agents[profile.id] = agent
    if not agents:
        raise ValueError('configure at least one robot')
    if not args.execute:
        reports = []
        for key, agent in agents.items():
            await agent.skills.initialize()
            state = await agent.skills.get_state()
            if instruction_mode:
                await agent.compile()
                if any(step.skill in MAP_SKILLS for step in agent.steps):
                    await agent.skills.verify_map()
                clearance = await agent.skills.verify_takeoff_clearance(state)
                report = {**agent.report(), 'status': 'ready', 'state': state}
                if clearance is not None:
                    report['takeoff_clearance'] = clearance
                reports.append(report)
            else:
                reports.append({'device': key, 'status': 'ready', 'state': state,
                                'waypoints': [point.id for point in agent.mission.waypoints]})
        return reports
    if instruction_mode:
        agent = next(iter(agents.values()))
        steps = await agent.compile()
        await next(iter(models.values())).warm_up()
        visual_targets = [step.text for step in steps if step.skill in ('find', 'photograph_object')]
        if agent.open_detector and visual_targets:
            agent.open_detector.prepare_targets(visual_targets)
            await agent.skills.initialize()
            await agent.open_detector.detect(visual_targets[0], await agent.skills.observe())
        return await _run_with_watch(agents, None, args.assignments, memory)
    if len(agents) > 1 and not args.coordinated:
        raise ValueError('multi-robot execution requires --coordinated')
    coordinator = FleetCoordinator(agents, _cloud(cfg['cloud']), memory) if args.coordinated else None
    # Load and exercise the configured local model while the robots are still stationary.
    for model in models.values():
        try:
            await model.select(mission.target, [{'id': 'model_ready', 'distance_m': 0.0}], {})
        except ValueError:
            pass  # an invalid choice is recoverable; failures loading the model are not
    for agent in agents.values():
        await agent.open_detector.prepare_queries([agent.mission.target], agent.model)
        await asyncio.to_thread(agent.open_detector._load)
    _initial(agents)
    return await _run_with_watch(agents, coordinator, args.assignments, memory)


async def _simulate(args: argparse.Namespace, memory: MissionMemory) -> list[dict]:
    from .simulation import FixtureModel, RoomRobot, SCENES, sample_mission

    mission = sample_mission()
    scene = SCENES[args.scene]
    if (args.scene != 'room' or args.map_limited or args.exploration_strategy != 'heuristic') and not args.instruction:
        raise ValueError('select an instruction for the requested scene')
    if args.instruction:
        if not args.edge_model or args.cloud_url:
            raise ValueError('instruction simulation requires --edge-model and one local robot')
        spec = {'instruction': args.instruction, 'exploration': {'max_actions': args.max_actions,
                                                                  'strategy': args.exploration_strategy},
                'timeout_s': args.timeout or mission.timeout_s, 'takeoff_height_m': mission.takeoff_height}
        if not args.map_limited:
            spec['bounds'] = {'min_m': scene.lower, 'max_m': scene.upper}
        mission = InstructionMission.parse(spec)
    model = InternVL(args.edge_model, args.device) if args.edge_model else FixtureModel()
    robots, agents = {}, {}
    for index in range(2 if args.cloud_url else 1):
        id_ = f'SIM-0{index+1}'
        robots[id_] = RoomRobot(mission, scene=scene)
        profile = RobotProfile(id_, frozenset({'waypoint', 'camera', 'flight', 'map3d'}), frozenset({'room_sim'}))
        agent_class = InstructionAgent if args.instruction else EdgeAgent
        initial = Assignment(1, 'execute') if args.instruction else Assignment(0, 'hold')
        options = {}
        if args.edge_model or args.detector_model or args.cloud_review:
            cfg = {'edge': {'model_path': args.edge_model, 'device': args.device},
                   'cloud_vision': {'base_url': args.cloud_vision_url, 'model': args.cloud_model},
                   'overview': False if args.no_overview or not args.cloud_vision_url else {'share': args.overview_share}}
            detector, overview = _configured_vision(cfg, args)
            options['open_detector'] = detector
            if args.instruction:
                options['overview'] = overview
        agents[id_] = agent_class(RobotSkills(robots[id_], profile, mission), model, PlanInbox(initial), memory, **options)
    coordinator = (FleetCoordinator(agents, CloudChat(args.cloud_url, args.cloud_model), memory, interval_s=1)
                   if args.cloud_url else None)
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
        report['simulation'] = {**robot.metrics(), 'scene': args.scene, 'map_limited': args.map_limited,
                                'obstacles': len(scene.obstacles),
                                'exploration_strategy': args.exploration_strategy,
                                'model_viewpoint_choices': sum(view['source'] in ('edge_model', 'nearest_available')
                                                               for view in selected),
                                'frontier_viewpoints': sum('frontier_unknown_cells' in view for view in selected),
                                'views_checked': len(checked), 'duplicate_views': len(checked) - len(set(checked)),
                                'backtrack_legs': sum(view['transit'] for view in selected),
                                'max_view_radius_m': round(max(radii, default=0.0), 2),
                                'first_view_beyond_4m': next((i for i, radius in enumerate(radii, 1) if radius >= 4), None),
                                'repeated_translation_choices': len(translates)-len(set(translates)),
                                'immediate_back_and_forth': sum(a == c for a, c in zip(translates, translates[2:]))}
        if scene.objects:
            report['simulation'].update(_score_object_scene(report, robot, scene))
        memory.record(id_, agents[id_].inbox.current.revision, 'sim_path', positions=robot.history,
                      routes=robot.routes, metrics=report['simulation'])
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
    return {'final_image_objects': in_final, 'target_photographed': photo_ok,
            'claimed': bool(final), 'wrong_object_claimed': bool(final) and not target,
            'target_seen_frames': sum(any(item['name'] == scene.target_name for item in views)
                                      for views in robot.object_views.values())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Run the robot agent harness')
    commands = parser.add_subparsers(dest='command', required=True)
    simulate = commands.add_parser('simulate', help='run the indoor room simulation')
    simulate.add_argument('--edge-model', help='local InternVL model path; omit for the deterministic fixture')
    simulate.add_argument('--device', default='cuda:0')
    simulate.add_argument('--cloud-url', help='use System 2 to coordinate two independent simulated rooms')
    simulate.add_argument('--cloud-model', default='qwen3.8-27b')
    simulate.add_argument('--instruction', help='run a free-form instruction using the local edge model')
    simulate.add_argument('--scene', choices=('room', 'dense', 'dense-empty', 'doorway', 'toolbox-a', 'toolbox-b',
                                              'toolbox-c', 'toolbox-d'), default='room')
    simulate.add_argument('--map-limited', action='store_true', help='omit mission bounds and use observed free space')
    simulate.add_argument('--max-actions', type=int, default=24, help='exploration action budget for an instruction')
    simulate.add_argument('--cloud-vision-url', help='vision endpoint for optional candidate review')
    simulate.add_argument('--no-overview', action='store_true', help='cloud detection without the mapping prerequisite')
    simulate.add_argument('--overview-share', type=float, default=0.5, help='share of time/actions for map_area')
    simulate.add_argument('--timeout', type=float, help='mission time limit in seconds (default: the sample mission)')
    simulate.add_argument('--exploration-strategy', choices=('heuristic', 'frontier'), default='heuristic',
                          help='filter viewpoints by observed occupancy frontiers before model selection')
    search = commands.add_parser('run', aliases=['search'], help='check or execute a mission through the robot SDK')
    search.add_argument('--config', type=Path, required=True)
    search.add_argument('--target', help='override the visual target phrase')
    search.add_argument('--instruction', help='override the mission instruction')
    search.add_argument('--execute', action='store_true', help='send motion commands after preflight checks')
    search.add_argument('--coordinated', action='store_true', help='enable asynchronous System 2 planning')
    for command in (search, simulate):
        _perception_options(command)
        command.add_argument('--output', type=Path, default=Path('outputs/harness'))
        command.add_argument('--assignments', type=Path, help='watch a revisioned operator assignment JSON file')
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
