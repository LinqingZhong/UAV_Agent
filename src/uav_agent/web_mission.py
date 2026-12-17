"""Prepare the same instruction agent used by the CLI for the fleet web console."""

import math
from dataclasses import replace
from pathlib import Path

from .cli import _profile, _visual_skills, read_json
from .instruction_agent import InstructionAgent
from .instructions import EXPLORATION_SKILLS, MAP_SKILLS
from .map_skills import MapSkills
from .mission import Assignment, InstructionMission, PlanInbox
from .models import InternVL
from .robot import RobotSkills, SdkRobot, SkillError


class WebProfile:
    def __init__(self, path: Path, models: dict):
        self.path = path.resolve()
        config = read_json(path)
        robots = config['robots']
        if not isinstance(robots, list) or len(robots) != 1:
            raise ValueError(f'{path.name} needs one OWL profile')
        raw = robots[0]
        if 'host' in raw:
            raise ValueError(f'{path.name} must use a fleet device ID')
        profile = _profile(raw)
        if 'flight' not in profile.capabilities or 'ego_planner' not in profile.allowed_backends:
            raise ValueError(f'{path.name} needs flight capability and the EGO Planner backend')
        self.profile = replace(profile, allowed_backends=frozenset({'ego_planner'}), require_planner=True)
        self.device = profile.id
        self.mission = {**config['mission'], **raw.get('mission', {})}
        InstructionMission.parse({**self.mission, 'instruction': '查看当前状态'})
        edge = {**config.get('edge', {}), **raw.get('edge', {})}
        key = (edge['model_path'], edge.get('device', 'cuda:0'))
        if key not in models:
            models[key] = InternVL(*key)
        self.model = models[key]
        self.saved_maps = config.get('saved_maps')
        if 'cloud_vision' in config and 'open_vocabulary' in config:
            raise ValueError('configure either open_vocabulary or cloud_vision')
        if 'cloud_vision' in config and 'web_cloud_vision' in config:
            raise ValueError('configure either cloud_vision or web_cloud_vision')
        # CLI defaults stay unchanged. The web-only option requires an explicit choice for each run.
        self.vision_mode = 'cloud_vision' if 'cloud_vision' in config else 'edge'
        self.vision_configs = {'edge': {}}
        if 'open_vocabulary' in config:
            self.vision_mode = 'open_vocabulary'
            self.vision_configs['edge'] = {'open_vocabulary': config['open_vocabulary']}
        cloud_key = 'cloud_vision' if 'cloud_vision' in config else 'web_cloud_vision'
        if cloud_key in config:
            self.vision_configs['cloud_vision'] = {'cloud_vision': config[cloud_key]}

    def resolve_vision_mode(self, mode: str | None) -> str:
        if mode is None:
            return 'cloud_vision' if self.vision_mode == 'cloud_vision' else 'edge'
        if mode == 'cloud_vision' and mode not in self.vision_configs:
            raise ValueError(f'{self.device} 未配置云端视觉，请选择本地模式')
        if not isinstance(mode, str) or mode not in self.vision_configs:
            raise ValueError('无效的视觉模式')
        return mode

    def agent(self, endpoint, run_id, instruction, memory, *, vision_mode=None):
        mode = self.resolve_vision_mode(vision_mode)
        mission = InstructionMission.parse({**self.mission, 'instruction': instruction})
        robot = SdkRobot(
            *endpoint,
            include_free=mission.require_observed_free,
            include_range=mission.photo_range_source != 'visual_estimate',
            optional_range=mission.photo_range_source == 'auto',
        )
        robot.client.agent_run = run_id
        maps = None
        if self.saved_maps is not None:
            settings = self.saved_maps
            directory = (self.path.parent / settings['directory']).resolve()
            timeout = settings.get('localization_timeout_s', 30)
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 5 <= timeout <= 120:
                raise ValueError('saved_maps.localization_timeout_s must be 5–120 seconds')
            maps = MapSkills(
                robot, self.device, directory, initial=settings.get('initial'), localization_timeout_s=timeout
            )
        # A new detector for each run isolates image caches between devices and sessions.
        detector, overview = _visual_skills(self.vision_configs[mode])
        return InstructionAgent(
            RobotSkills(robot, self.profile, mission, maps=maps),
            self.model,
            PlanInbox(Assignment(1, 'execute')),
            memory,
            open_detector=detector,
            overview=overview,
        )


def verify_explicit_bounds(agent):
    """Check relative moves whose starting pose is predictable before the aircraft moves."""
    mission = agent.mission
    x = y = heading = 0.0
    z = mission.takeoff_height
    for step in agent.steps:
        if step.skill in EXPLORATION_SKILLS:
            x = y = None
        elif step.skill == 'return_home':
            x = y = heading = 0.0
            z = mission.takeoff_height
        elif step.skill == 'move' and x is not None:
            dx, dy, dz = step.offset
            c, s = math.cos(heading), math.sin(heading)
            x, y, z = x + c * dx - s * dy, y + s * dx + c * dy, z + dz
            heading += math.radians(step.yaw_deg)
            if not mission.contains((x, y, z)):
                raise SkillError('相对移动超出任务边界')


async def prepare(agent):
    steps = await agent.compile()
    verify_explicit_bounds(agent)
    await agent.model.warm_up()
    await agent.skills.initialize()
    if any(step.skill in MAP_SKILLS for step in steps) and isinstance(agent.skills.robot, SdkRobot):
        await agent.skills.robot.verify_trajectory_bounds()
    if any(step.skill in EXPLORATION_SKILLS | {'move'} for step in steps):
        local_map = await agent.skills.read_exploration_map()
        if local_map.get('status') != 'ready':
            raise SkillError('预检时实时占据地图不可用')
    if any(step.skill in MAP_SKILLS for step in steps):
        await agent.skills.verify_map()
    if any(step.skill in EXPLORATION_SKILLS | {'move', 'takeoff'} for step in steps):
        await agent.skills.verify_takeoff_clearance(await agent.skills.robot.state())
    visual_targets = [step.text for step in steps if step.skill in ('find', 'photograph_object')]
    if agent.open_detector and visual_targets:
        agent.open_detector.prepare_targets(visual_targets)
        observation = await agent.skills.observe()
        try:
            await agent.open_detector.detect(visual_targets[0], observation)
        except (OSError, RuntimeError, ValueError) as exc:
            if not getattr(agent.open_detector, 'authoritative', False):
                raise
            raise SkillError(
                f'云端视觉预检失败，请检查模型服务和连接，或切换到本地模式后重试。{exc}'
            ) from exc
