"""Prepare the same instruction agent used by the CLI for the fleet web console."""

import math
from dataclasses import replace
from pathlib import Path

from .cli import _prepare_detection, _profile, _sdk_model, read_json
from .instruction_agent import InstructionAgent
from .instructions import EXPLORATION_SKILLS, MAP_SKILLS, VISUAL_TARGET_SKILLS
from .map_skills import MapSkills
from .mission import Assignment, InstructionMission, PlanInbox
from .robot import RobotSkills, SdkRobot, SkillError


def load_web_profile(path: Path, models: dict):
    config = read_json(path)
    robots = config.get('robots')
    if isinstance(robots, list) and len(robots) == 1 and robots[0].get('kind') == 'go2':
        from .go2 import Go2Profile

        if 'host' in robots[0]:
            raise ValueError('Go2 web profiles must reference a fleet device')
        return Go2Profile(path, config)
    return WebProfile(path, models, config=config)


class WebProfile:
    def __init__(self, path: Path, models: dict, *, config=None):
        self.path = path.resolve()
        if config is None:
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
        self.saved_maps = config.get('saved_maps')
        self.config = {**config, **raw}
        self.cloud_config = self.config.get('cloud_vision')
        if not isinstance(self.cloud_config, dict) or not isinstance(
            self.config.get('open_vocabulary'), dict
        ):
            raise ValueError(f'{path.name} requires cloud_vision (Qwen) and open_vocabulary (OWLv2)')
        self.backends = models

    def new_model(self):
        # Reuse GPU weights, keeping queries, observations and reviews scoped to this run.
        return _sdk_model(self.config, self.backends)

    def agent(self, endpoint, run_id, instruction, memory):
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
        model, overview = self.new_model()
        return InstructionAgent(
            RobotSkills(robot, self.profile, mission, maps=maps),
            model,
            PlanInbox(Assignment(1, 'execute')),
            memory,
            open_detector=model.detector,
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
    visual_targets = [step.text for step in steps if step.skill in VISUAL_TARGET_SKILLS]
    await _prepare_detection(agent.open_detector, agent.skills, visual_targets)
