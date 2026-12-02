"""Rule-based baseline: no large model in the loop.

* Planning: keyword / regex rules turn the task text and ground notifications into the same skills the agent uses
  (goto / search / return_home), plus a handful of if-else rules for runtime decisions
  (idle -> resume search, enough photos -> return home, redirect notification -> goto, new description -> re-search).
* Recognition: the edge 1B only. A candidate is accepted when the 1B answers "yes" to a descriptive English phrase built
  from the Chinese description with a small colour / clothing dictionary.

RuleCloud has the same interface as agent4.Cloud4 (submit / submit_review / poll / idle / close), so run4.py runs it
unchanged. The rules were written knowing the three task phrasings, i.e. this is a favourable baseline.
"""
import io
import json
import re
import threading
import time

from PIL import Image

CN_NUM = {'一': 1, '两': 2, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10}
CATEGORY = [('男子', 'a man'), ('男人', 'a man'), ('女子', 'a woman'), ('女人', 'a woman'), ('行人', 'a person'), ('人', 'a person'),
            ('老虎', 'a tiger'), ('虎', 'a tiger'), ('汽车', 'a car'), ('车', 'a car'), ('狗', 'a dog')]
COLOR = [('浅灰', 'light gray'), ('深灰', 'dark gray'), ('灰', 'gray'), ('白', 'white'), ('黑', 'black'), ('红', 'red'),
         ('棕褐', 'brown'), ('棕', 'brown'), ('褐', 'brown'), ('蓝', 'blue'), ('绿', 'green'), ('黄', 'yellow')]
CLOTH = [('短袖上衣', 't-shirt'), ('上衣', 'shirt'), ('外套', 'jacket'), ('夹克', 'jacket'), ('牛仔裤', 'jeans'),
         ('长裤', 'trousers'), ('裤', 'trousers'), ('运动鞋', 'sneakers'), ('鞋', 'shoes'), ('裙', 'skirt')]
COORD = re.compile(r'(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)')
DRONE = re.compile(r'(Drone_\d|[一二12]号机)')


def drone_name(tok):
    return {'一号机': 'Drone_1', '1号机': 'Drone_1', '二号机': 'Drone_2', '2号机': 'Drone_2'}.get(tok, tok)


def parse_desc(text):
    """Chinese description -> (category_en, descriptive English phrase, Chinese description clause)."""
    text = text.replace('无人机', '##')                       # "drone" contains 人 (person)
    cat = next(((zh, en) for zh, en in CATEGORY if zh in text), None)
    if cat is None:
        return None
    zh, en = cat
    m = re.search(r'([^，。；]*' + zh + ')', text)
    clause = (m.group(1) if m else zh).strip()
    clause = re.sub(r'^.*?(?:一名|一位|一个|一只|是)', '', clause) or clause
    attrs = []
    for czh, cen in CLOTH:                                   # pair each clothing word with the colour right before it
        i = clause.find(czh)
        if i < 0 or any(czh in a[0] for a in attrs):
            continue
        before = clause[max(0, i - 6):i]
        col = next((c for k, c in COLOR if k in before), '')
        attrs.append((czh, (col + ' ' + cen).strip()))
        clause_mask = clause.replace(czh, '#' * len(czh)); clause = clause_mask
    phrase = en + (' wearing ' + ', '.join(a[1] for a in attrs[:3]) if attrs else '')
    return en, phrase, m.group(1).strip() if m else zh


def parse_count(text):
    m = re.search(r'(?:任意|其中)?\s*(\d+|[一二两三四五六七八九十])\s*只', text.split('只老虎')[-1] if '只老虎' in text else text)
    ms = re.findall(r'(\d+|[一二两三四五六七八九十])\s*只', text)
    nums = [int(x) if x.isdigit() else CN_NUM.get(x, 0) for x in ms]
    if '任意' in text or '其中' in text:
        return nums[-1] if nums else None
    return min(nums) if nums else None


class RuleCloud:
    def __init__(self, vlm, vehicles, area, reviewer=None):
        """reviewer: optional agent4.Cloud4 whose 8B review (full description, lenient far / strict near) replaces the
        1B yes/no -- isolates rule *planning* from the recognition model."""
        self.vlm, self.vehicles, self.area, self.reviewer = vlm, vehicles, area, reviewer
        self.center_first = False
        self.cv = threading.Condition()
        self.job, self.reviews, self.inflight, self.results, self.stop = None, [], False, [], False
        self.n, self.map_points = 0, None
        self.task = None                                     # parsed task
        self.phrase = {}                                     # Chinese description -> descriptive English phrase
        threading.Thread(target=self._loop, daemon=True).start()

    # same interface as agent3.Cloud
    def idle(self):
        with self.cv:
            return self.job is None and not self.inflight

    def submit(self, job):
        with self.cv:
            self.job = job; self.cv.notify()

    def submit_review(self, job):
        with self.cv:
            self.reviews.append(job); self.cv.notify()

    def poll(self):
        with self.cv:
            out, self.results = self.results, []
        return out

    def close(self):
        with self.cv:
            self.stop = True; self.cv.notify()

    def _loop(self):
        while True:
            with self.cv:
                while not self.stop and self.job is None and not self.reviews:
                    self.cv.wait()
                if self.stop:
                    return
                if self.reviews:
                    s, kind = self.reviews.pop(0), 'review'
                else:
                    s, self.job, kind = self.job, None, 'plan'
                self.inflight = True
            rec = self._review(s) if kind == 'review' else self._plan(s)
            with self.cv:
                self.results.append(rec); self.inflight = False

    # recognition: 1B yes/no on the crop with the descriptive phrase
    def _review(self, s):
        if self.reviewer is not None:
            return self.reviewer._review(s)
        phrase = self.phrase.get(s['desc']) or (parse_desc(s['desc']) or (None, s['desc'], None))[1]
        img = Image.open(io.BytesIO(s['jpg'])).convert('RGB')
        ok, raw, lat = self.vlm.yesno(img, phrase)
        return {'type': 'review', 'robot': s['robot'], 'desc': s['desc'], 'request_task_time_s': round(s['time_s'], 2),
                'candidate': s['candidate'], 'keyframe_bytes': len(s['jpg']), 'prompt': f'1B yes/no: {phrase}', 'raw': raw,
                'latency_s': lat, 'input_tokens': 0, 'output_tokens': 0, 'lenient': False, 'accept': ok}

    # planning: rules
    def _search_all(self, desc_zh, cat, on_found, robots=None):
        out = {v: {'skill': 'search', 'look_for': desc_zh, 'look_for_en': cat, 'on_found': on_found} for v in (robots or self.vehicles)}
        if self.center_first and self.area:              # rule: no other prior -> look at the centre of the area first
            (x0, x1), (y0, y1) = self.area
            for k in out.values():
                k['priority'] = [[(x0 + x1) / 2, (y0 + y1) / 2]]
        return out

    def _parse_task(self, text):
        t = {'text': text}
        c = COORD.findall(text)
        if c and re.search(r'前往|飞往|去', text):
            t['kind'] = 'goto'
            t['target'] = [float(x) for x in c[0]]
            return t
        d = parse_desc(text)
        if d:
            t['kind'] = 'search'
            t['cat'], phrase, t['desc'] = d
            self.phrase[t['desc']] = phrase
            t['on_found'] = 'photograph' if re.search(r'拍|照片', text) else ('approach' if re.search(r'靠|抵近|确认|跟', text) else 'report')
            t['count'] = parse_count(text) if t['on_found'] == 'photograph' else None
            t['return_home'] = bool(re.search(r'返回|返航', text))
            return t
        t['kind'] = 'unknown'
        return t

    def _plan(self, s):
        k, self.n = self.n, self.n + 1
        trig = s['trigger']
        skills, why = {}, []
        if self.task is None:
            self.task = self._parse_task(' '.join(s['initial']))
        t = self.task
        reports = {r['drone']: r for r in s['reports']}
        if '任务开始' in trig:
            if t['kind'] == 'goto':
                skills = {v: {'skill': 'goto', 'target': list(t['target'])} for v in self.vehicles}
                why.append('rule: task text has coordinates -> goto')
            elif t['kind'] == 'search':
                skills = self._search_all(t['desc'], t['cat'], t['on_found'])
                why.append(f"rule: task names '{t['desc']}' -> search {t['cat']}, then {t['on_found']}")
            else:
                why.append('rule: task not understood -> hover')
        for msg in [e['message'] for e in s['events']] if '收到新通知' in trig else []:
            if msg in getattr(self, 'handled', set()):
                continue
            self.__dict__.setdefault('handled', set()).add(msg)
            c = COORD.findall(msg); dr = DRONE.findall(msg)
            if c and dr:                                     # "Drone_2 改往 B 点（5, 22, -15）"
                skills[drone_name(dr[0])] = {'skill': 'goto', 'target': [float(x) for x in c[0]]}
                why.append(f'rule: notification moves {drone_name(dr[0])} -> goto')
            elif re.search(r'换装|现在要找|改找|新的目标', msg):
                d = parse_desc(msg.split('现在要找的是')[-1] if '现在要找的是' in msg else msg)
                if d:
                    t['cat'], phrase, t['desc'] = d
                    self.phrase[t['desc']] = phrase
                    skills.update(self._search_all(t['desc'], t['cat'], t.get('on_found', 'approach')))
                    why.append(f"rule: new description '{t['desc']}' -> search again")
        if t.get('kind') == 'search':
            done = sum(v['photographed'] for v in (s.get('tally') or {}).values()) if s.get('tally') else 0
            if t.get('count') and done >= t['count'] and t.get('return_home'):
                skills = {v: {'skill': 'return_home'} for v in self.vehicles}
                why.append(f'rule: {done} >= {t["count"]} photographed -> return home')
            else:
                for v in self.vehicles:                     # idle / finished drones resume the search
                    r = reports.get(v, {})
                    sk = r.get('skill', '')
                    if v not in skills and (('悬停' in sk and '返航' not in sk) or '已飞完' in sk or '已到达' in sk) and '电量' not in trig:
                        skills[v] = self._search_all(t['desc'], t['cat'], t['on_found'], [v])[v]
                        why.append(f'rule: {v} idle -> resume search')
        rec = {'decision': k, 'trigger': trig, 'request_task_time_s': round(s['time_s'], 2), 'variant': 'rule',
               'uplink_bytes': s['uplink_bytes'], 'map_bytes': 0,
               'attempts': [{'prompt_text': [], 'raw_output': json.dumps(skills, ensure_ascii=False), 'latency_s': 0.0,
                             'input_tokens': 0, 'output_tokens': 0, 'ok': True, 'calls': skills, 'reason': '; '.join(why)}],
               'skills': skills, 'ok': True, 'reason': '; '.join(why) or 'rule: no change'}
        return rec
