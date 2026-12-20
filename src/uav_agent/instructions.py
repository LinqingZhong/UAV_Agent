from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Protocol

from .mission import label, number, point3
from .models import Detection, EdgeModel
from .robot import Observation

ACTION_CLAUSE = re.compile(
    r'[。！？；;]+\s*|(?<=[.!?])\s+|[,，]?\s*\b(?:and then|then|afterwards|finally)\b\s+|'
    r'[,，]?\s*(?:然后|接着|最后|随后|并且|再(?=飞|去|找|拍|返回))\s*|'
    r'(?:[,，]\s*|\band\s+|并(?=返回|降落|起飞|移动|悬停|拍照))(?='
    r'find\b|search\b|survey\b|inspect\b|turn\b|move\b|go\b|return\b|land\b|take\s*off\b|wait\b|'
    r'look\b|hold\b|describe\b|report\b|check\b|飞|移动|前进|后退|向|左转|右转|转向|返回|降落|起飞|(?:原地)?悬停|等待|拍照|观察|报告|找|'
    r'寻找|搜索|搜寻|(?:加载|使用|基于|导入)(?:已保存的|全局)?地图)',
    re.IGNORECASE,
)
TAKEOFF_WITH_HOLD = re.compile(
    r'^((?:请\s*)?(?:先\s*)?起飞'
    r'(?:\s*(?:到|至)?\s*(?:离地|高度(?:为)?)?\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+)\s*(?:厘米|米|cm|m))?)'
    r'\s*(?:后\s*)?(?:再\s*)?((?:悬停|等待).*)$',
    re.IGNORECASE,
)
VIEW_COUNT = re.compile(
    r'\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:different\s+)?view(?:point)?s?\b|([一二三四五六七八九十两\d]+)\s*个?\s*(?:视点|视角|角度)',
    re.I,
)
COUNTS = dict(
    zip(
        ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'),
        range(1, 13),
    )
)
COUNTS.update(zip('一二三四五六七八九十', range(1, 11)))
COUNTS['两'] = 2
WHOLE_SUBJECT = re.compile(r'完整(?:的)?|整个|整棵|整颗|全景|\b(?:whole|entire|full outline)\b', re.I)
CURRENT_SCENE = re.compile(
    r'(?:(?:the|this|that)\s+)?(?:(?:current|surrounding)\s+)?(?:scene|view|area|room)|'
    r'当前(?:画面|场景)|眼前(?:的)?(?:画面|场景)',
    re.I,
)
VISUAL_TARGET_SKILLS = frozenset({'find', 'photograph_object'})
EXPLORATION_SKILLS = VISUAL_TARGET_SKILLS | {'survey', 'continuous_survey', 'map_area'}
MAP_SKILLS = EXPLORATION_SKILLS | {'move', 'return_home'}
SAVED_MAP_SKILLS = frozenset({'load_map', 'start_mapping', 'save_map'})
WAIT_SECONDS = re.compile(r'(\d+(?:\.\d+)?)\s*(?:seconds?\b|sec\b|s\b|秒)', re.I)
MAP_AREA_INSTRUCTION = re.compile(
    r'(?:请\s*)?(?P<area>全局|当前档案范围|局部|在(?P<directions>.+?)范围(?:内)?)?建图\s*[,，]?\s*'
    r'(?:然后|接着|并)?\s*保存(?:地图)?为\s*(?P<name>.+)'
)
MAP_AREA_WITHOUT_NAME = re.compile(r'(?:请\s*)?(?:全局|当前档案范围|局部|在.+?范围(?:内)?)?建图')
MAP_AREA_DIRECTION = re.compile(r'(前方|后方|左侧|右侧)\s*(\d+(?:\.\d+)?)\s*米')


def map_area_action(clause: str) -> dict | None:
    match = MAP_AREA_INSTRUCTION.fullmatch(clause)
    if match is None:
        if MAP_AREA_WITHOUT_NAME.fullmatch(clause):
            raise ValueError('自主建图需要地图名称，例如「全局建图，保存为 corridor」')
        return None
    action = {'skill': 'map_area', 'map_name': match['name'].strip(' \'"“”「」')}
    if match['area'] == '全局':
        action['bounds'] = 0
    elif match['directions'] is not None:
        parts = re.split(r'\s*[、，,]\s*', match['directions'].strip())
        directions = {}
        for part in parts:
            direction = MAP_AREA_DIRECTION.fullmatch(part)
            if direction is None or direction[1] in directions:
                raise ValueError('指定建图范围时，请分别填写前方、后方、左侧、右侧的米数')
            directions[direction[1]] = float(direction[2])
        if len(directions) != 4:
            raise ValueError('指定建图范围时，请分别填写前方、后方、左侧、右侧的米数')
        action['bounds'] = {
            'min_m': [-directions['后方'], -directions['右侧']],
            'max_m': [directions['前方'], directions['左侧']],
        }
    return action


def map_action(clause: str) -> dict | None:
    """Parse map tools separately from visual surveying; filenames never come from model generation."""
    if re.match(r"(?:do not|don't|never)\b|不要|别", clause, re.I):
        return None
    if re.fullmatch(r'(?:start|begin)\s+mapping|开始建图|开始采集地图', clause, re.I):
        return {'skill': 'start_mapping'}
    for skill, pattern in (
        (
            'load_map',
            r'(?:load|import|use)\s+(?:the\s+)?(?:saved\s+)?map\s+(.+)|(?:加载|导入|使用|基于)(?:全局|已保存的)?地图\s*(.+)',
        ),
        (
            'save_map',
            r'(?:save|export)\s+(?:the\s+)?map\s+(?:(?:as|to)\s+)?(.+)|(?:保存|导出)(?:全局)?地图(?:为|到)?\s*(.+)',
        ),
    ):
        match = re.fullmatch(pattern, clause, re.I)
        if match:
            name = next(group for group in match.groups() if group is not None).strip(' \'"“”「」')
            return {'skill': skill, 'map_name': name}
    return None


def instruction_clauses(instruction: str) -> list[str]:
    clauses = []
    for part in ACTION_CLAUSE.split(instruction):
        part = part.strip(' ,，.。')
        if not part:
            continue
        # Keep the map name explicit even when the search follows without a comma.
        if match := re.fullmatch(
            r'((?:加载|导入|使用|基于)(?:全局|已保存的)?地图\s*.+?)\s+((?:寻找|搜寻|搜索|找|拍摄).+)', part
        ):
            clauses.extend(match.groups())
            continue
        if match := TAKEOFF_WITH_HOLD.fullmatch(part):
            clauses.extend(match.groups())
            continue
        if clauses and re.match(r'拍(?:照|到|摄|下)', part) and photography_subject(clauses[-1]) is None:
            combined = f'{clauses[-1]}，{part}'
            if photography_subject(combined) is not None:
                clauses[-1] = combined
                continue
        clauses.append(part)
    if len(clauses) > 8:
        raise ValueError('an instruction can contain at most eight action clauses')
    return clauses


def action_choices(clause: str, *, previous_skill: str | None = None) -> str:
    """Narrow unambiguous commands before the model classifies open-ended clauses."""
    if re.match(r"(?:do not|don't|never)\b|不要|别", clause, re.I):
        return '0'
    if (
        previous_skill in ('takeoff', 'move', 'wait', 'return_home')
        and WAIT_SECONDS.search(clause)
        and re.match(r'(?:keep|hold|maintain)\s+(?:it|that|this|there)\s+for\b', clause, re.I)
    ):
        return '5'
    recognized = (
        ('1', r'\b(?:find|search for|look for|locate|try to find)\b|寻找|搜索|搜寻|找'),
        ('2', r'\b(?:survey|explore|patrol)\b|巡检|巡视|探索'),
        (
            '4',
            r'\b(?:move|turn|rotate|translate|fly forward|fly left|fly right|ascend|descend)\b|移动|左转|右转|上升|下降|前进|后退|向[前后左右上下]',
        ),
        (
            '5',
            r'\b(?:wait|hover|hold still|stay there)\b|\b(?:keep|hold|maintain)\s+'
            r'(?:(?:the|this|that|same|current)\s+)*(?:altitude|height|position)\b|等待|悬停',
        ),
        ('6', r'\b(?:take off|takeoff|lift off)\b|起飞'),
        ('7', r'\b(?:return|come back|go back)\b|返回|飞回|回到'),
        ('8', r'\b(?:land|touch down)\b|降落|落地'),
        ('9', r'\b(?:battery|robot status|telemetry)\b|电量|状态'),
    )
    if VIEW_COUNT.search(clause):
        return '2'
    for choice, pattern in recognized:
        if re.search(pattern, clause, re.I):
            return choice
    if re.search(
        r'\b(?:describe|inspect|photograph|take a photo|look at|in view)\b|拍照|拍摄|观察|描述', clause, re.I
    ):
        return '3'
    return '0123456789'


def survey_views(clause: str) -> int:
    match = VIEW_COUNT.search(clause)
    if not match:
        return 3
    value = (match[1] or match[2]).lower()
    if value.isdecimal():
        return int(value)
    return COUNTS.get(value, 3)


def explicit_search_object(clause: str) -> str | None:
    match = re.fullmatch(r'(?:please\s+)?(?:find|look for|search for|locate)\s+(.+)', clause, re.I)
    if match:
        subject = match[1].strip(' .')
        return label(
            subject[1:-1] if subject.startswith('"') and subject.endswith('"') else subject, 'search object'
        )
    return None


def approach_subject(clause: str) -> str | None:
    """Read the subject of a close-approach action, preserving contextual references."""
    match = re.fullmatch(
        r'(?:please\s+)?(?:(?:find|locate|look for|search for)\s+and\s+)?'
        r'(?:approach|(?:fly|go|move|get)\s+clos(?:e|er)\s+to)\s+(.+)',
        clause,
        re.I,
    )
    return label(match[1].strip(' .'), 'approach subject') if match else None


def object_text_requirement(phrase: str) -> tuple[str, str] | None:
    """Extract a requested inscription separately from the kind of object bearing it."""
    match = re.search(r'(?:写着|印有|标着)\s*(?:[「“"](.+?)[」”"]|(.+?))\s*的\s*(.+)$', phrase)
    if match:
        quoted, plain, object_name = match.groups()
        name = 'a sign' if object_name in ('牌子', '标牌', '招牌', '指示牌') else object_name
        return label(name, 'target object'), label(quoted or plain, 'required text')
    match = re.fullmatch(
        r'(.+?)\s+(?:with(?:\s+(?:the\s+)?(?:text|label|words))?|labeled|labelled|marked)'
        r'\s+["“](.+?)["”]',
        phrase,
        re.I,
    )
    if match:
        return label(match[1], 'target object'), label(match[2], 'required text')
    return None


def photography_subject(clause: str) -> str | None:
    """Keep a named subject and its requested photo in one skill."""
    patterns = (
        r'^(?:飞到|前往|靠近|去到|找到|寻找|搜索)\s*(.+?)(?:旁边|附近)?(?:[,，\s]+|并)?(?:拍照|拍到|拍摄|拍下|拍张)',
        r'^(?:(?:fly|go|move)\s+(?:near|to|beside)|find|look for|search for)\s+(.+?)\s*(?:,\s*(?:and\s+)?|\band\s+)(?:photograph|take a photo)\b',
        r'^(?:拍到|拍摄|拍下)\s*(?:完整的?|整个|整棵|整颗)?\s*(.+)$',
        r'^(?:photograph|take a photo of)\s+(?:(?:the )?(?:whole|entire)\s+)?(.+)$',
    )
    for pattern in patterns:
        match = re.search(pattern, clause, re.I)
        if match:
            subject = match[1].strip(' .')
            if CURRENT_SCENE.fullmatch(subject):
                return None
            return label(
                subject[1:-1] if subject.startswith('"') and subject.endswith('"') else subject,
                'photography subject',
            )
    return None


def requests_photo_approach(clause: str) -> bool:
    return bool(re.match(r'\s*(?:飞到|前往|靠近|去到|fly\b|go\b|move\b)', clause, re.I))


def motion_arguments(clause: str) -> dict:
    """Use explicit motion magnitudes and directions from the instruction."""
    if re.search(r'\b(turn|rotate|yaw)\b|转', clause, re.I):
        angle = re.findall(r'(\d+(?:\.\d+)?)\s*(?:degrees?\b|deg\b|°|度)', clause, re.I)
        left = bool(re.search(r'\bleft\b|左', clause, re.I))
        right = bool(re.search(r'\bright\b|右', clause, re.I))
        if len(angle) != 1 or left == right:
            raise ValueError('a turn needs one explicit angle and a left or right direction')
        return {'offset_m': [0, 0, 0], 'yaw_deg': float(angle[0]) * (1 if left else -1)}

    distance = re.findall(
        r'(\d+(?:\.\d+)?)\s*(centimeters?\b|centimetres?\b|cm\b|厘米|meters?\b|metres?\b|m\b|米)',
        clause,
        re.I,
    )
    directions = (
        r'\b(?:forward|forwards|ahead)\b|向前|往前|前进',
        r'\b(?:backward|backwards|back)\b|向后|往后|后退',
        r'\bleft\b|向左|往左|左移',
        r'\bright\b|向右|往右|右移',
        r'\b(?:up|ascend|rise)\b|向上|上升|升高',
        r'\b(?:down|descend|lower)\b|向下|下降|降低',
    )
    matched = [index for index, pattern in enumerate(directions) if re.search(pattern, clause, re.I)]
    if len(distance) != 1 or len(matched) != 1:
        raise ValueError('a move needs one explicit distance and one body-relative direction')
    size, unit = distance[0]
    meters = float(size) / (100 if unit.lower().startswith(('c', '厘')) else 1)
    index = matched[0]
    offset = [0.0, 0.0, 0.0]
    offset[index // 2] = meters * (-1 if index % 2 else 1)
    result = {'offset_m': offset, 'yaw_deg': 0.0}
    if re.search(r'不停留|不中途停|\bwithout stopping\b', clause, re.I):
        result['transit'] = True
    return result


def requested_takeoff_height(clause: str) -> float | None:
    heights = re.findall(
        r'(?<![\d.])([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*'
        r'(centimeters?\b|centimetres?\b|cm\b|厘米|meters?\b|metres?\b|m\b|米)',
        clause,
        re.I,
    )
    if not heights:
        return None
    if len(heights) != 1:
        raise ValueError('takeoff requires one explicit height when a distance is given')
    value, unit = heights[0]
    return float(value) / (100 if unit.lower().startswith(('c', '厘')) else 1)


@dataclass(frozen=True)
class Step:
    skill: str
    text: str = ''
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0
    count: int = 0
    seconds: float = 0.0
    required_text: str = ''
    approach: bool = False
    require_full_outline: bool = True
    height_m: float | None = None
    map_name: str = ''
    bounds: int | dict | None = None
    transit: bool = False

    def as_record(self) -> dict:
        """Use the same move fields in the plan, console and report. Keep legacy offset."""
        data = asdict(self)
        if self.skill == 'move':
            data.update(frame='body', offset_m=self.offset)
        return data

    @classmethod
    def parse(cls, raw: dict) -> Step:
        skill = raw.get('skill')
        if skill == 'map_area':
            bounds = raw.get('bounds')
            if 'bounds' in raw and not (
                isinstance(bounds, dict) or (type(bounds) in (int, float) and bounds == 0)
            ):
                raise ValueError('map_area bounds must be 0 or a min_m/max_m object')
            return cls(
                skill,
                map_name=label(raw.get('map_name'), 'map name', 67),
                bounds=0 if bounds == 0 else bounds,
            )
        if skill in SAVED_MAP_SKILLS:
            if skill == 'start_mapping':
                return cls(skill)
            return cls(skill, map_name=label(raw.get('map_name'), 'map name', 67))
        if skill in VISUAL_TARGET_SKILLS:
            required_text = raw.get('required_text')
            approach = raw.get('approach', False)
            require_full_outline = raw.get('require_full_outline', True)
            if type(approach) is not bool or type(require_full_outline) is not bool:
                raise ValueError('photo approach and require_full_outline must be booleans')
            return cls(
                skill,
                text=label(raw.get('object'), 'target object'),
                required_text=label(required_text, 'required text') if required_text is not None else '',
                approach=approach,
                require_full_outline=require_full_outline,
            )
        if skill in ('inspect', 'survey'):
            question = label(raw.get('question', 'What do you see?'), 'inspection question', 240)
            count = raw.get('views', 3) if skill == 'survey' else 1
            if type(count) is not int or not 1 <= count <= 12:
                raise ValueError('survey views must be between 1 and 12')
            return cls(skill, text=question, count=count)
        if skill == 'continuous_survey':
            return cls(skill)
        if skill == 'move':
            if raw.get('frame', 'body') != 'body':
                raise ValueError('move requires a body-relative offset_m and yaw_deg')
            offset = point3(raw.get('offset_m', [0, 0, 0]), 'offset_m')
            yaw = number(raw.get('yaw_deg', 0), 'yaw_deg')
            if abs(yaw) > 180 or (not any(offset) and not yaw):
                raise ValueError('move requires a displacement or a turn of at most 180 degrees')
            transit = raw.get('transit', False)
            if type(transit) is not bool or (transit and (offset[2] or yaw or not any(offset[:2]))):
                raise ValueError('transit is only available for horizontal translation')
            return cls(skill, offset=offset, yaw_deg=yaw, transit=transit)
        if skill == 'wait':
            seconds = number(raw.get('seconds'), 'seconds')
            if not 0.1 <= seconds <= 30:
                raise ValueError('wait must be between 0.1 and 30 seconds')
            return cls(skill, seconds=seconds)
        if skill == 'takeoff':
            height = raw.get('height_m')
            if height is not None:
                height = number(height, 'takeoff height')
                if not 0.4 <= height <= 2.5:
                    raise ValueError('takeoff height must be between 0.4 and 2.5 m')
            return cls(skill, height_m=height)
        if skill in ('return_home', 'land', 'status'):
            return cls(skill)
        raise ValueError(f'unsupported instruction skill {skill!r}')


def parse_steps(value: dict) -> tuple[Step, ...]:
    entries = value.get('steps')
    if (
        not isinstance(entries, list)
        or not 1 <= len(entries) <= 8
        or any(not isinstance(item, dict) for item in entries)
    ):
        raise ValueError('the instruction must produce one to eight recognized skill steps')
    steps = tuple(Step.parse(raw) for raw in entries)
    if any(step.skill == 'land' for step in steps[:-1]):
        raise ValueError('landing must be the final requested skill')
    if any(step.skill == 'continuous_survey' for step in steps):
        if steps[-1].skill == 'land':
            steps = steps[:-1]
        if steps[-1].skill != 'return_home':
            steps += (Step('return_home'),)
        steps += (Step('land'),)
    return steps


class InstructionModel(EdgeModel, Protocol):
    async def compile_instruction(self, instruction: str) -> dict: ...
    async def describe(self, question: str, observation: Observation) -> str: ...
    async def frame_object(
        self,
        target: str,
        observation: Observation,
        required_text: str = '',
        approach: bool = False,
        *,
        suggested_box: tuple[int, int, int, int] | None = None,
        require_full_outline: bool = True,
    ) -> Detection: ...
