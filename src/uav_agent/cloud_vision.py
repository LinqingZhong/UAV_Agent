from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import re
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass

from .mission import label
from .open_vocabulary import ObjectCandidate
from .photo_range import horizontal_angle
from .robot import Observation

# Prompts carried over from the WRP indoor search. The survey never asks the model whether an object "is the target":
# naming the attributes of each look-alike and matching them here is far less biased than a yes/no question.
PARSE = (
    'Split the object description into the object category and the attributes that tell it apart from similar '
    'objects. Reply with one JSON object: {"category": <English noun phrase, e.g. "toolbox">, "attributes": '
    '{<part, e.g. "body" or "handle">: <one English word, e.g. a colour>}}. Use an empty attributes object when '
    'the description names none. Description: '
)
SURVEY = (
    'Find every {category} in this photo, including ones that only resemble the description. Things of other '
    'kinds do not count. For each one report, for each of these parts: {parts}, whether the part itself is '
    'clearly visible and its value exactly as seen. A part that is hidden, cut off or too small is not visible; '
    'do not guess it. Reply with one JSON object: {{"objects": [{{"bbox_2d": [x1, y1, x2, y2], "parts": '
    '{{<part>: {{"visible": <true|false>, "value": <observed value or "unknown">}}}}}}]}}. bbox_2d uses coordinates '
    'normalised to 0-1000 on both axes. Reply {{"objects": []}} if there is none.'
)
NORMALIZE = (
    'Rewrite this robot task as a short sequence of steps that a simple command parser understands. Use only '
    'these step forms, in English, joined by ", then ": "Take off", "Find <object>", "Fly to <object> and take a '
    'photo", "Hover for <N> seconds", "Return to the starting point", "Land". Describe each object with every '
    'attribute the task uses to tell it apart (colours of its parts and so on). Leave out advice, explanations and '
    'anything the task says is not needed. Do not add a separate "Find" step for an object that a later "Fly to ... '
    'and take a photo" step already covers. Reply with one JSON object: {"instruction": <the steps>, '
    '"photo_max_distance_m": <the closest-approach limit in metres if the task gives one, else null>}. Task: '
)
CLOSEUP = (
    'This is a close-up crop around a possible {category} seen by a drone camera. Is the main object in the middle a '
    '{category}? If yes, for each of these parts: {parts}, say whether the part itself is clearly visible in this '
    'crop and its value exactly as seen. A part that is hidden (for example under a table or behind something), cut '
    'off, in shadow or too small is not visible; edges, trim or shadows are not the part. Do not guess. Reply with one '
    'JSON object: {{"is_item": <true|false>, "parts": {{<part>: {{"visible": <true|false>, "value": <one word or '
    '"unknown">}}}}}}.'
)
SURVEY_COMPACT = (
    'Find every {category} in this photo, including ones that only resemble the description; things of other '
    'kinds do not count. For each one give its box and, for each of these parts in order: {parts}, the colour '
    'exactly as seen, or "-" if that part itself is hidden, cut off or too small (do not guess). Reply with one '
    'JSON object: {{"o": [[x1, y1, x2, y2, <colour or "-">, ...], ...]}} with box coordinates normalised to '
    '0-1000. Reply {{"o": []}} if there is none.'
)
SYNONYMS = {'gray': 'grey', 'golden': 'yellow', 'amber': 'orange', 'navy': 'blue', 'dark': '', 'light': ''}


@dataclass(frozen=True)
class TargetSpec:
    category: str
    attributes: tuple[tuple[str, str], ...]

    def match(self, parts: dict) -> bool | None:
        """True when every required attribute is visible and equal; False on a visible contradiction; else None."""
        unknown = False
        for part, wanted in self.attributes:
            seen = parts.get(part) if isinstance(parts.get(part), dict) else {}
            words = {
                SYNONYMS.get(word, word) for word in re.findall(r'[a-z]+', str(seen.get('value', '')).lower())
            }
            if not seen.get('visible') or not words - {'', 'unknown'}:
                unknown = True
            elif wanted not in words:
                return False
        return None if unknown else True


class CloudVision:
    """Image requests to the WRP model through the OpenAI-compatible endpoint (vLLM)."""

    def __init__(self, base_url: str, model: str, token: str = '', timeout_s: float = 30):
        self.url = base_url.rstrip('/') + '/chat/completions'
        self.model, self.token, self.timeout_s = model, token, timeout_s
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def complete_sync(self, text: str, jpeg: bytes | None, tokens: int) -> dict:
        content = [{'type': 'text', 'text': text}]
        if jpeg is not None:
            url = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()
            content.insert(0, {'type': 'image_url', 'image_url': {'url': url}})
        payload = {
            'model': self.model,
            'messages': [{'role': 'user', 'content': content}],
            'temperature': 0,
            'max_tokens': tokens,
            'chat_template_kwargs': {'enable_thinking': False},
            'response_format': {'type': 'json_object'},
        }
        headers = {'Content-Type': 'application/json'}
        if self.token:
            headers['Authorization'] = f'Bearer {self.token}'
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers=headers)
        try:
            with self.opener.open(request, timeout=self.timeout_s) as response:
                output = json.load(response)['choices'][0]['message']['content']
            parsed = json.loads(output)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'cloud model returned HTTP {exc.code}') from exc
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise ValueError('cloud model returned an invalid completion') from exc
        if not isinstance(parsed, dict):
            raise ValueError('cloud response must be an object')
        return parsed

    async def complete(self, text: str, jpeg: bytes | None = None, tokens: int = 400) -> dict:
        return await asyncio.to_thread(self.complete_sync, text, jpeg, tokens)


async def normalize_instruction(cloud: CloudVision, task: str) -> dict:
    """Free-form task text -> the harness instruction grammar (System 2 role: language understanding in the cloud)."""
    raw = await cloud.complete(NORMALIZE + json.dumps(task, ensure_ascii=False), tokens=200)
    instruction = label(str(raw.get('instruction') or ''), 'normalized instruction', 1600)
    limit = raw.get('photo_max_distance_m')
    return {
        'instruction': instruction,
        'photo_max_distance_m': float(limit) if type(limit) in (int, float) and limit > 0 else None,
    }


class CloudVisionDetector:
    """Open-vocabulary detection skill backed by the cloud model; a drop-in for OpenVocabularyDetector.

    Only objects of the target's category are returned. Full attribute matches score 0.9; objects whose distinguishing
    parts are hidden score 0.3 (offered to the edge check, never used for in-flight steering); visible contradictions
    are dropped. `authoritative` tells the harness not to fall back to an unprompted full-image edge check, which
    accepts look-alikes."""

    authoritative = True
    check_outline = False

    def __init__(self, cloud: CloudVision, compact: bool = False):
        self.cloud = cloud
        # compact answers (box + colours as a flat list) decode ~2.7x faster but miss more parts; the close-up check
        # always uses the full format
        self.compact = compact
        self.specs: dict[str, TargetSpec] = {}
        self._lock = threading.Lock()
        self._cache: OrderedDict = OrderedDict()
        self._closeups: OrderedDict = OrderedDict()
        self.calls = 0

    def prepare_targets(self, targets: list[str]) -> None:
        for target in targets:
            self.specs.setdefault(target, None)

    async def spec(self, target: str) -> TargetSpec:
        if self.specs.get(target) is None:
            raw = await self.cloud.complete(PARSE + json.dumps(target, ensure_ascii=False), tokens=120)
            attributes = raw.get('attributes') if isinstance(raw.get('attributes'), dict) else {}
            parts = tuple(
                (
                    label(str(part).lower(), 'attribute part', 40),
                    SYNONYMS.get(str(value).lower().split()[-1], str(value).lower().split()[-1]),
                )
                for part, value in attributes.items()
                if str(value).strip()
            )
            self.specs[target] = TargetSpec(label(str(raw.get('category') or target), 'category'), parts[:4])
        return self.specs[target]

    async def survey(self, target: str, jpeg: bytes, *, read_text: bool = False) -> list[dict]:
        """Every object of the target's category: box (0-1000), reported parts and the attribute match."""
        spec = await self.spec(target)
        key = hashlib.sha256(jpeg).digest(), spec, read_text
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        names = [part for part, _ in spec.attributes]
        if read_text and 'text' not in names:
            names.append('text')
        parts = ', '.join(names) or 'none (report an empty parts object)'
        self.calls += 1
        if self.compact and not read_text:
            raw = await self.cloud.complete(
                SURVEY_COMPACT.format(category=spec.category, parts=parts), _shrink(jpeg), tokens=200
            )
            items = []
            for row in raw.get('o') or []:
                if isinstance(row, list) and len(row) >= 4:
                    values = [str(v) for v in row[4 : 4 + len(names)]] + ['-'] * len(names)
                    items.append(
                        {
                            'bbox_2d': row[:4],
                            'parts': {
                                n: {'visible': v.strip() not in ('-', ''), 'value': v}
                                for n, v in zip(names, values)
                            },
                        }
                    )
            raw = {'objects': items}
        else:
            prompt = SURVEY.format(category=spec.category, parts=parts)
            if read_text:
                prompt += (
                    ' In parts.text transcribe the complete inscription on that object in its original'
                    ' language, without translating. Ignore writing outside its box. If unreadable or'
                    ' incomplete use visible=false and value="unknown".'
                )
            raw = await self.cloud.complete(prompt, jpeg if read_text else _shrink(jpeg), tokens=500)
        objects = []
        for item in raw.get('objects') or []:
            box = item.get('bbox_2d') if isinstance(item, dict) else None
            if not (isinstance(box, list) and len(box) == 4 and all(type(v) in (int, float) for v in box)):
                continue
            box = tuple(max(0, min(1000, round(v))) for v in box)
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                continue
            reported = item.get('parts') if isinstance(item.get('parts'), dict) else {}
            objects.append({'box_1000': box, 'parts': reported, 'match': spec.match(reported)})
        with self._lock:
            self._cache[key] = objects
            if len(self._cache) > 64:
                self._cache.popitem(last=False)
        return objects

    async def verify_closeup(self, target: str, jpeg: bytes, box, *, read_text: bool = False) -> dict:
        """Close-up check of one detection on a zoomed crop: every distinguishing part must itself be visible and match.
        A part hidden under furniture or cut off is 'not visible', never assumed."""
        import io

        from PIL import Image

        spec = await self.spec(target)
        # Rechecking the exact same pixels is not an independent observation.
        key = hashlib.sha256(jpeg).digest(), spec, tuple(box), read_text
        with self._lock:
            if key in self._closeups:
                self._closeups.move_to_end(key)
                return self._closeups[key]
        with Image.open(io.BytesIO(jpeg)) as source:
            image = source.convert('RGB')
        w, h = image.size
        x1, y1, x2, y2 = box
        pad = 0.35 * max(x2 - x1, y2 - y1)
        crop = image.crop(
            (
                max(0, int((x1 - pad) * w / 1000)),
                max(0, int((y1 - pad) * h / 1000)),
                min(w, int((x2 + pad) * w / 1000)),
                min(h, int((y2 + pad) * h / 1000)),
            )
        )
        if crop.width < 336:
            crop = crop.resize((336, max(1, round(crop.height * 336 / crop.width))))
        buffer = io.BytesIO()
        crop.save(buffer, 'JPEG', quality=92)
        names = [part for part, _ in spec.attributes]
        if read_text and 'text' not in names:
            names.append('text')
        prompt = CLOSEUP.format(category=spec.category, parts=', '.join(names) or 'none')
        if self.check_outline:
            prompt += (
                ' Also include a top-level boolean "whole": true only if the complete outline of the'
                ' object is visible from top to base, with nothing cut off.'
            )
        if read_text:
            prompt += (
                ' For parts.text transcribe the full inscription on the central object verbatim in its'
                ' original language. Use visible=false and value="unknown" for unreadable or partial text.'
            )
        self.calls += 1
        raw = await self.cloud.complete(prompt, buffer.getvalue(), tokens=250)
        reported = raw.get('parts') if isinstance(raw.get('parts'), dict) else {}
        is_item = raw.get('is_item')
        match = spec.match(reported) if is_item is True else (False if is_item is False else None)
        result = {'is_item': is_item is True, 'parts': reported, 'match': match}
        if self.check_outline:
            result['whole'] = raw.get('whole') is True
        with self._lock:
            self._closeups[key] = result
            if len(self._closeups) > 32:
                self._closeups.popitem(last=False)
        return result

    async def detect(self, target: str, observation: Observation) -> tuple[ObjectCandidate, ...]:
        return self.candidates(target, await self.survey(target, observation.jpeg))

    @staticmethod
    def candidates(target: str, objects: list[dict]) -> tuple[ObjectCandidate, ...]:
        found = [
            ObjectCandidate(target, 0.9 if item['match'] else 0.3, item['box_1000'])
            for item in objects
            if item['match'] is not False
        ]
        return tuple(sorted(found, key=lambda item: item.score, reverse=True))


def _shrink(jpeg: bytes, width: int = 768) -> bytes:
    """Fewer image tokens for the survey; boxes are normalised, so they do not change."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as image:
        if image.width <= width:
            return jpeg
        small = image.convert('RGB').resize((width, round(image.height * width / image.width)))
    buffer = io.BytesIO()
    small.save(buffer, 'JPEG', quality=88)
    return buffer.getvalue()


def bearing_ray(sighting: dict, field_of_view_deg: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Horizontal ray (origin, unit direction) from the observer through the box centre."""
    angle = sighting['heading_rad'] + horizontal_angle(sighting['box_1000'], field_of_view_deg)
    return tuple(sighting['observer_pose_m'][:2]), (math.cos(angle), math.sin(angle))


def triangulate(rays: list[tuple]) -> tuple[float, float] | None:
    """Least-squares intersection of horizontal bearing rays that are at least 10 degrees apart."""
    if len(rays) < 2:
        return None
    headings = [math.atan2(d[1], d[0]) for _, d in rays]
    if max(abs(math.remainder(a - b, math.tau)) for a in headings for b in headings) < math.radians(10):
        return None
    a11 = a12 = a22 = b1 = b2 = 0.0
    for (x, y), (dx, dy) in rays:
        m11, m12, m22 = 1 - dx * dx, -dx * dy, 1 - dy * dy
        a11, a12, a22 = a11 + m11, a12 + m12, a22 + m22
        b1, b2 = b1 + m11 * x + m12 * y, b2 + m12 * x + m22 * y
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-6:
        return None
    point = (a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det
    if any((point[0] - x) * dx + (point[1] - y) * dy <= 0.2 for (x, y), (dx, dy) in rays):
        return None  # behind an observer: inconsistent rays
    return point
