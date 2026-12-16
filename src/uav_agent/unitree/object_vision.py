"""Go2-only visual vocabulary and independent-frame checks for static objects."""

import math
import re

from ..models import Detection, InternVL

# Translate only complete noun phrases. An unknown modifier may distinguish two targets.
NOUNS = {
    '柱子': 'vertical pillar',
    '立柱': 'vertical pillar',
    '圆柱': 'upright cylinder',
    '柱': 'vertical pillar',
    '柱体': 'upright column',
    '杆子': 'upright pole',
    '立杆': 'upright pole',
    '路锥': 'traffic cone',
    '锥桶': 'traffic cone',
    '水瓶': 'water bottle',
    '矿泉水瓶': 'water bottle',
    '瓶子': 'bottle',
    '水杯': 'drinking cup',
    '杯子': 'cup',
    '纸箱': 'cardboard box',
    '箱子': 'box',
    '柜子': 'cabinet',
    '椅子': 'chair',
    '椅': 'chair',
    '凳子': 'stool',
    '桌子': 'table',
    '办公桌': 'desk',
    '沙发': 'sofa',
    '垃圾桶': 'trash can',
    '背包': 'backpack',
    '书包': 'school bag',
    '假树': 'artificial tree',
    '仿真树': 'artificial tree',
    '人造树': 'artificial tree',
    '树': 'tree',
    '盆栽': 'potted plant',
    '花盆': 'flower pot',
    '落地灯': 'floor lamp',
    '白板': 'whiteboard',
    '泡沫板': 'foam board',
    '展板': 'display board',
    '指示牌': 'sign',
    '饮水机': 'water dispenser',
    '门': 'door',
    '雨伞': 'umbrella',
    '地垫': 'floor mat',
    '地毯': 'carpet',
    '球': 'ball',
    '行李箱': 'suitcase',
}
MODIFIERS = {
    '红': 'red',
    '蓝': 'blue',
    '绿': 'green',
    '黄': 'yellow',
    '白': 'white',
    '黑': 'black',
    '橙': 'orange',
    '紫': 'purple',
    '灰': 'gray',
    '粉': 'pink',
    '棕': 'brown',
    '透明': 'transparent',
    '深蓝': 'dark blue',
    '浅蓝': 'light blue',
    '高': 'tall',
    '矮': 'short',
    '大': 'large',
    '小': 'small',
    '细长': 'slender',
    '圆形': 'round',
    '方形': 'square',
    '竖直': 'upright',
    '长方形': 'rectangular',
    '金属': 'metal',
    '塑料': 'plastic',
    '木质': 'wooden',
}


def visual_description(target):
    raw = target.strip()
    phrase = re.sub(r'^一[个根把只棵张块座]', '', raw)
    modifiers = []
    while phrase not in NOUNS:
        key = next((k for k in MODIFIERS if phrase.startswith(k)), None)
        if not key:
            return raw
        modifiers.append(MODIFIERS[key])
        phrase = phrase[len(key) :].removeprefix('色').removeprefix('的')
    return ' '.join([*modifiers, NOUNS[phrase]])


def is_surface_target(label):
    floor = r'\b(?:floor|ground|mat|carpet|rug|tiles?|pavement)\b|地面|地板|地垫|地毯'
    return bool(re.search(floor, label, re.I)) and 'floor lamp' not in label.lower()


def consistent_answer(label, result):
    """Reject explicit contradictions, not short or incomplete affirmative answers."""
    if not result.confirmed:
        return result
    detail = result.detail.casefold()
    wrong_surface = not is_surface_target(label) and re.search(
        r'(?:shows?|depicts?|is|see)\s+(?:(?:an?|the|blue|red|green|yellow|gray|white|black|grey|colored|tiled)\s+){0,4}(?:floor|ground|mat|carpet|rug|tiles?)\b(?! lamp)|(?:是|显示)(?:一块)?(?:地面|地板|地垫|地毯)',
        detail,
    )
    if wrong_surface or re.search(
        r'\b(?:no|not|cannot|unclear|unsure|absent|missing)\b|没有|看不到|不是|无法确认', detail
    ):
        return Detection(False, result.box, 'conflicting visual answer: ' + result.detail, uncertain=True)
    return result


class Go2Vision(InternVL):
    # Go2 verifies crops and uses its own cross-frame and foliage checks.
    _check_detection_color = False

    def _detect(self, target, observation, suggested_box=None, *, on_direction=None):
        label = visual_description(target)
        result = super()._detect(label, observation, suggested_box, on_direction=on_direction)
        return consistent_answer(label, result)


def comparable(prior, current):
    return (
        prior.epoch == current.epoch
        and prior.jpeg != current.jpeg
        and 0 < current.time_s - prior.time_s <= 8
        and math.dist(prior.pose, current.pose) <= 0.05
        and abs(math.remainder(prior.heading - current.heading, math.tau)) <= 0.06
    )


def same_region(a, b):
    """Compare a fresh localization to the tracked region, independent of object size."""
    if not a or not b or len(a) != 4 or len(b) != 4:
        return False
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = sum((right - left) * (bottom - top) for left, top, right, bottom in (a, b)) - w * h
    return union > 0 and w * h / union >= 0.25
