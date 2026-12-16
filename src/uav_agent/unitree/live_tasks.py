"""Local Go2 planning. Only the exact previewed plan may be started."""

import asyncio
import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import asdict, replace

from ..instructions import Step, instruction_clauses, parse_steps
from ..models import InternVL
from .open_search import MAX_LEG_M

GREEN_TREE = 'a green artificial tree with green foliage'
MODEL_PATH = 'D:/models/InternVL3_5-1B-HF'


class LiveModel(InternVL):
    """Constrained semantic selection for the Go2-specific approach action."""

    def _select_action(self, clause):
        with self._lock:
            code = self._generate(
                '请将这条机器狗指令归类为一个动作，只回答对应的字母。F表示寻找或找到某物，A表示到达或靠近该物，R表示返回起点。指令：'
                + clause,
                1,
                choices='FAR',
            )
        return {'F': 'find', 'A': 'approach_target', 'R': 'return_home'}.get(code)

    async def select_action(self, clause):
        return await asyncio.to_thread(self._select_action, clause)


def object_name(value):
    name = re.sub(r'(?:的?(?:旁边|附近|前面|跟前|面前|旁))$', '', value.strip()).strip()
    if (
        not name
        or len(name) > 60
        or name in ('它', '目标', '该目标', '那里', '这里', '目的地', '起点', '原点', '出发点')
        or re.search(
            r'返回|回到|起飞|降落|前进|后退|移动|拍照|接近|靠近|到达|寻找|走到|然后|[，,；;。！？]|[.0-9]+\s*(?:米|cm|m\b)|坐标',
            name,
        )
    ):
        raise ValueError('请指定一个明确的静止物体，用逗号分开其他动作')
    return name


def find_step(subject):
    target = GREEN_TREE if re.fullmatch(r'绿(?:色)?的?(?:假树|仿真树|人造树)', subject) else subject
    step = Step.parse({'skill': 'find', 'object': target})
    return step, '自主移动搜索「' + subject + '」' + (' · ' + target if subject != target else '')


async def compile_task(model, text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 400:
        raise ValueError('请输入 1 至 400 字的任务')
    # The shared model does not know Go2's explicit approach_target action.
    text = re.sub(
        r'[,，]\s*|并(?=靠近|接近|抵近|到达|走到|回到)|再(?=靠近|接近|抵近|到达|走到|回到)', '；', text
    )
    text = re.sub(r'(?<=\S)后(?=返回起点|回到起点|返回原点)', '；', text.replace('然后', '；'))
    text = re.sub(r'(?:请帮我|请|帮我)(?=到达|靠近|接近|走到|前往|寻找|找)', '', text)
    text = re.sub(r'(?:后|再)?原路返回', '；返回起点', text)
    text = re.sub(r'找一下(?=.)', '寻找', text)
    clauses = instruction_clauses(text)
    if not clauses:
        raise ValueError('请输入任务')
    steps, labels, subject = [], [], ''
    for i, clause in enumerate(clauses):
        if re.search(
            r'不要|禁止|取消|别动|停止|不能|不许|不需要|不要动|不想|不必|勿|不再|do not|never', clause, re.I
        ):
            raise ValueError('请只输入要执行的动作。中止任务请点击取消实机任务')
        approach = re.fullmatch(r'(?:抵近|到达|接近|靠近|走到|前往)\s*(.*)', clause)
        named = re.fullmatch(r'(?:请(?:帮我)?)?(?:寻找|找到|搜索|搜寻|找)(?:一下)?\s*(.+)', clause)
        home = re.fullmatch(r'(?:返回|回到|回去)(?:本次)?(?:起点|原点|出发点|起始位置)?', clause)
        if re.fullmatch(r'到达(?:起点|原点|出发点)', clause):
            home, approach = True, None
        if named or approach or home:
            action = await model.select_action(re.sub(r'^(?:前往|抵近|走到)', '到达', clause))
            # An explicit verb is a constraint, never a fallback for a model disagreement.
            expected = 'find' if named else 'approach_target' if approach else 'return_home'
            if action != expected:
                raise ValueError('模型动作与指令不一致，请改写「' + clause + '」后重新预览')
        if approach:
            requested = approach[1].strip()
            if steps and steps[-1].skill == 'find':
                if requested not in ('', '它', '目标', '该目标', subject + '前'):
                    other = object_name(requested)
                    if other.replace('的', '') != subject.replace('的', ''):
                        raise ValueError('接近目标与刚才搜索的物体不同，请分别提交')
            else:
                subject = object_name(requested)
                search, label = find_step(subject)
                steps.append(search)
                labels.append(label)
            if re.search(
                r'行人|路人|人群|小孩|儿童|活人|移动中|正在走|奔跑|宠物|^(?:人|他|她|我|猫|狗|小狗|小猫|男人|女人|男生|女生|person|people|dog|cat)$',
                subject,
                re.I,
            ):
                raise ValueError('接近策略需要静止物体，请选择固定目标')
            steps.append(Step('approach_target'))
            labels.append('接近「' + subject + '」至约 1.25 米，弱回波时分段前进')
            continue
        if re.search(r'靠近|接近|抵近|到达|走到', clause):
            raise ValueError('请用逗号分隔搜索和接近动作')
        normalized = re.sub(r'^(前进|后退|左移|右移)(?=\s*\d)', lambda m: '向' + m[1][0] + '移动', clause)
        try:
            if named:
                candidate = {'steps': [dict(skill=action, object=named[1].strip())]}
            elif home:
                candidate = {'steps': [dict(skill=action)]}
            else:
                candidate = await model.compile_instruction(normalized)
            parsed = parse_steps(candidate)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError('无法解析「' + clause + '」，请明确动作、方向和距离') from exc
        if len(parsed) != 1:
            raise ValueError('每个分句只能包含一个动作')
        step = parsed[0]
        if step.skill == 'find':
            if not named and step.text.casefold() not in clause.casefold():
                raise ValueError('模型给出的目标无法在原文中核对，请明确写“寻找物体”或“到达物体”')
            subject = object_name(named[1] if named else step.text)
            search, label = find_step(subject)
            step = replace(step, text=search.text)
            labels.append(label)
        elif step.skill == 'move':
            x, y, z = step.offset
            if z or step.yaw_deg or not 0.1 <= math.hypot(x, y) <= MAX_LEG_M or (x and y):
                raise ValueError(f'仅支持单段 0.1 至 {MAX_LEG_M:g} 米的前后左右平移')
            direction = ('前' if x > 0 else '后') if x else ('左' if y > 0 else '右')
            labels.append(f'相对机身向{direction}移动 {math.hypot(x, y):g} 米')
        elif step.skill == 'return_home':
            if not steps or i != len(clauses) - 1:
                raise ValueError('起点是本次任务的启动位置。请把返回起点放在其他动作之后、任务末尾')
            labels.append('返回本次起点')
        elif step.skill == 'inspect':
            labels.append('原地观察当前画面')
        elif step.skill == 'status':
            labels.append('读取机器狗状态')
        elif step.skill == 'wait':
            labels.append(f'原地等待 {step.seconds:g} 秒')
        else:
            raise ValueError('实机不支持这个动作：' + clause)
        steps.append(step)
    if len(steps) > 8:
        raise ValueError('任务展开后超过 8 个动作，请分开提交')
    return tuple(steps), labels


class LiveTasks:
    inference = '笔记本推理'

    def __init__(self, watch, root, ssh_target, model):
        self.model = model
        self.planning = threading.Lock()
        self.watch, self.root, self.ssh_target = watch, root, ssh_target
        self.lock = threading.RLock()
        self.pending = None
        self.process = None
        self.current = None

    def snapshot(self):
        with self.lock:
            state = self.watch.snapshot()
            if self.current and self.process is None:
                return dict(self.current, live_input=True, inference=self.inference)
            if self.current:
                same = state.get('id') == self.current['id']
                code = self.process.poll()
                if code is None:
                    if not same:
                        state = self.current
                    state = dict(state, running=True)
                    if self._stop().exists():
                        state['status'] = 'cancelling'
                else:
                    if code or not same or state.get('running'):
                        error = self.root / self.current['id'] / 'error.txt'
                        detail = (
                            error.read_text(encoding='utf8')
                            if error.exists()
                            else '任务进程异常退出，请确认底盘已停车'
                        )
                        cancelled = self._stop().exists() and not same
                        state = dict(
                            state if same else self.current,
                            running=False,
                            status='cancelled' if cancelled else 'failed',
                            error=None if cancelled else detail,
                        )
                        self.current = state
                        self.process = None
                    else:
                        self.current = None
            return dict(state, live_input=True, inference=self.inference)

    def _stop(self):
        return self.root / (self.current['id'] + '.stop')

    def submit(self, data):
        action = data.get('action')
        text = data.get('instruction')
        if action in ('preview', 'compare'):
            if self.snapshot()['running'] or not self.planning.acquire(False):
                raise ValueError('已有实机任务或预览正在进行')
            try:
                if action == 'compare':
                    from .plan_comparison import propose

                    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 400:
                        raise ValueError('请输入 1 至 400 字的任务')
                    _, raw = propose(self.model, text)
                    try:
                        _, labels = asyncio.run(compile_task(self.model, text))
                    except ValueError as exc:
                        labels = ['不执行 · ' + str(exc)]
                    return dict(model_output=raw, hybrid=labels)
                steps, labels = asyncio.run(compile_task(self.model, text))
            except RuntimeError as exc:
                raise ValueError('本地模型解析失败，请检查模型服务') from exc
            finally:
                self.planning.release()
        with self.lock:
            state = self.snapshot()
            if action == 'cancel':
                if not state['running'] or data.get('id') != state.get('id'):
                    raise ValueError('任务已结束或编号已变化')
                if not self.current:
                    return self.watch.submit(data)
                self._stop().touch()
                return self.snapshot()
            if state['running']:
                raise ValueError('已有实机任务正在运行')
            text = data.get('instruction')
            if action == 'preview':
                ticket = secrets.token_urlsafe(24)
                self.pending = (ticket, text, time.monotonic() + 45, steps)
                return dict(
                    ticket=ticket,
                    labels=labels,
                    skills=[s.skill for s in steps],
                    moving=any(s.skill in ('find', 'move', 'approach_target') for s in steps),
                    returning=steps[-1].skill == 'return_home',
                )
            if action != 'run' or not self.pending:
                raise ValueError('请先预览并确认实机任务')
            ticket, original, expiry, steps = self.pending
            if data.get('ticket') != ticket or text != original or time.monotonic() > expiry:
                raise ValueError('预览已过期或指令已变更，请重新预览')
            self.pending = None
            uid = secrets.token_hex(6)
            folder = self.root / uid
            folder.mkdir()
            (folder / 'instruction.json').write_text(
                json.dumps(dict(instruction=text, steps=[asdict(s) for s in steps]), ensure_ascii=False),
                encoding='utf8',
            )
            self.process = self._start_worker(uid, folder)
            self.current = dict(
                id=uid,
                live_watch=True,
                device='go2_01',
                model='InternVL3.5-1B',
                instruction=text,
                running=True,
                status='pending',
                events=[],
                history=[],
                metrics=dict(distance_traveled_m=0, routes_arrived=0),
                path=[[0.0, 0.0]],
            )
            return self.snapshot()

    def _start_worker(self, uid, folder):
        env = dict(os.environ, GO2_AGENT_SSH=self.ssh_target)
        with (folder / 'worker.log').open('ab') as out:
            return subprocess.Popen(
                [sys.executable, '-B', '-u', '-m', 'uav_agent.unitree.live_worker', '--execute', uid],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
            )
