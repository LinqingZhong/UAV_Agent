"""Read-only whole-instruction comparison. Never dispatch these proposals."""

import json
import math
import re

PROMPT = """你是室内机器狗任务规划器。只按用户指令输出一行JSON数组，禁止解释或重复示例。
元素是动作字符串：找物体="找:物体名称"，到达或靠近它="靠近"，回到起点="返回"，看当前场景="观察"，查看状态="状态"，移动="移动:前:米数"（方向前后左右）。无法执行、目标不明、飞行、单次超过2米时输出[]。
保留目标原来的中文颜色和名称。直接去某物体需要先找再靠近。只找不接近。没有要求返回就不返回。禁止加入被否定的动作。
例子：
寻找紫色花瓶 => ["找:紫色花瓶"]
去橙色凳子旁边 => ["找:橙色凳子","靠近"]
找到灰色书包，走到它旁边，回到起点 => ["找:灰色书包","靠近","返回"]
找雨伞后回来 => ["找:雨伞","返回"]
右移20厘米，再看一下 => ["移动:右:0.2","观察"]
起飞 => []
用户指令："""


def propose(model, instruction):
    with model._lock:
        raw = model._generate(PROMPT + json.dumps(instruction, ensure_ascii=False) + '\n输出：', 80)
    try:
        actions = json.loads(raw)
        if not isinstance(actions, list) or len(actions) > 8:
            raise ValueError
        codes, target, delta = [], '', []
        for a in actions:
            if not isinstance(a, str):
                raise ValueError
            # Normalize a named arrival without inserting an unrequested return.
            arrival = re.fullmatch(r'(?:到达|接近|靠近|前往)[:：](.+)', a)
            if arrival:
                obj = arrival[1].strip()
                if not target:
                    codes.append('F')
                    target = obj
                if obj not in (target, '它', '目标') or codes[-1] != 'F':
                    raise ValueError
                codes.append('A')
            elif a.startswith('找:') and a[2:].strip() and not target:
                codes.append('F')
                target = a[2:].strip()
            elif re.fullmatch(r'移动:[前后左右]:\d+(?:\.\d+)?', a):
                _, direction, meters = a.split(':')
                d = float(meters)
                if not math.isfinite(d) or not 0.1 <= d <= 2:
                    raise ValueError
                delta.extend({'前': [d, 0], '后': [-d, 0], '左': [0, d], '右': [0, -d]}[direction])
                codes.append('M')
            else:
                codes.append({'靠近': 'A', '返回': 'R', '观察': 'I', '状态': 'S'}[a])
        return [''.join(codes) or 'X', target, *delta], raw
    except (ValueError, KeyError, TypeError):
        return ['invalid', ''], raw
