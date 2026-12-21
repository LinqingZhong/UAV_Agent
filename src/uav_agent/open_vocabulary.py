from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .mission import label, number
from .models import Detection, SceneTextReader, ocr_text
from .robot import Observation


@dataclass(frozen=True)
class ObjectCandidate:
    label: str
    score: float
    box: tuple[int, int, int, int]

    @property
    def near_image_edge(self) -> bool:
        left, top, right, bottom = self.box
        return min(left, top, 1000-right, 1000-bottom) < 25

    def overlaps(self, other: ObjectCandidate) -> bool:
        x1, y1, x2, y2 = self.box
        a1, b1, a2, b2 = other.box
        overlap = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
        union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - overlap
        return union > 0 and overlap / union >= 0.50


class OpenVocabularyDetector:
    """Local text-conditioned detection skill. Boxes use the original image's 0–1000 coordinates."""

    def __init__(self, config: dict):
        self.path = Path(config['model_path'])
        self.device = config.get('device', 'cuda:0')
        self.threshold = number(config.get('threshold', 0.18), 'detector threshold')
        if not 0 < self.threshold < 1:
            raise ValueError('detector threshold must be between zero and one')
        self.thresholds = {label(query, 'threshold query'): number(value, 'query threshold')
                           for query, value in config.get('thresholds', {}).items()}
        if any(not 0 < value < 1 for value in self.thresholds.values()):
            raise ValueError('query thresholds must be between zero and one')
        raw = config.get('queries', {})
        if not isinstance(raw, dict) or any(not isinstance(values, list) or not values for values in raw.values()):
            raise ValueError('detector queries must map each target to a nonempty list of text prompts')
        self.queries = {label(target, 'detector target'): tuple(label(q, 'detector query') for q in queries)
                        for target, queries in raw.items()}
        self._lock = threading.Lock()
        self._model = None
        self._cache = OrderedDict()
        self.forward_calls = 0
        self.cache_hits = 0

    def prepare_targets(self, targets: list[str]) -> None:
        for target in targets:
            self.queries.setdefault(target, (target,))

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        if not self.path.is_dir():
            raise ValueError(f'open-vocabulary model directory does not exist: {self.path}')
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(self.path, local_files_only=True, use_fast=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(self.path, local_files_only=True,
                                                                   use_safetensors=True)
        if model.config.model_type not in ('owlv2', 'grounding-dino'):
            raise ValueError(f'unsupported detector type: {model.config.model_type}')
        self._model = model.to(self.device).eval()

    def _detect(self, jpeg: bytes, queries: tuple[str, ...], minimum=None) -> tuple[ObjectCandidate, ...]:
        key = hashlib.sha256(jpeg).digest(), queries, minimum
        with self._lock:
            if key in self._cache:
                self.cache_hits += 1
                self._cache.move_to_end(key)
                return self._cache[key]
            if self._model is None:
                self._load()
            with Image.open(io.BytesIO(jpeg)) as source:
                image = source.convert('RGB')
            candidates = []
            for query in queries:
                threshold = self.thresholds.get(query, self.threshold) if minimum is None else minimum
                dino = self._model.config.model_type == 'grounding-dino'
                prompt = query.lower().rstrip('.') + '.' if dino else [[query]]
                request = self._processor(text=prompt, images=image, return_tensors='pt').to(self.device)
                with self._torch.inference_mode():
                    self.forward_calls += 1
                    output = self._model(**request)
                options = {'input_ids': request['input_ids']} if dino else {}
                boxes = self._processor.post_process_grounded_object_detection(
                    output, threshold=min(0.01, threshold / 2), target_sizes=[(image.height, image.width)],
                    **options)[0]
                for xyxy, score in zip(boxes['boxes'].tolist(), boxes['scores'].tolist()):
                    if not threshold <= score <= 1 or not all(map(math.isfinite, xyxy)):
                        continue
                    box = tuple(max(0, min(1000, round(1000*position/size)))
                                for position, size in zip(xyxy, image.size*2))
                    if box[2] > box[0] and box[3] > box[1]:
                        candidates.append(ObjectCandidate(query, score, box))
            result = tuple(sorted(candidates, key=lambda box: box.score, reverse=True))
            self._cache[key] = result
            if len(self._cache) > 16:
                self._cache.popitem(last=False)
            return result

    async def detect(self, target: str, observation: Observation) -> tuple[ObjectCandidate, ...]:
        return await self.detect_image(target, observation.jpeg)

    async def detect_image(self, target: str, jpeg: bytes, *, queries=None, minimum=None) -> tuple[ObjectCandidate, ...]:
        wanted = queries or self.queries.get(target, (target,))
        settings = {} if minimum is None else {'minimum': minimum}
        candidates = await asyncio.to_thread(self._detect, jpeg, wanted, **settings)
        distinct = []
        for candidate in candidates:
            if candidate.label in wanted and not any(candidate.overlaps(previous) for previous in distinct):
                distinct.append(candidate)
                if len(distinct) == 5:
                    break
        return tuple(distinct)


class SearchPerception(OpenVocabularyDetector):
    """Local object recognition shared by waypoint search and instruction missions."""

    checkpoint = 'owlv2-base-patch16-ensemble'
    default_threshold = 0.35687267780303955
    red_query = 'a red cube or red cuboid block'
    red_threshold = 0.2314026802778244
    sign_query = 'a road sign'
    written_sign_query = 'a blue sign with white Chinese lettering'
    sign_threshold = 0.15608446300029755
    sign_names = ('road_sign', 'road sign', 'street sign', 'a street sign', '路牌', '固定路牌')
    red_names = ('red_block', 'red_box', 'red block', 'a red block', 'red cube', 'a red cube',
                 'red box', 'a red box', '红方块', '红色方块', '红色立方体', '红箱', '红色箱子')

    def __init__(self, config, reviewer=None):
        general, red, sign = self.default_threshold, self.red_threshold, self.sign_threshold
        metadata = Path(config['model_path']) / 'config.json'
        self.family = json.loads(metadata.read_text()).get('model_type') if metadata.is_file() else 'owlv2'
        if self.family == 'grounding-dino':
            general, red, sign = 0.622081458568573, 0.603769838809967, 0.4696351885795593
        thresholds = {} if 'threshold' in config else {self.red_query: red, self.sign_query: sign,
                                                        self.written_sign_query: sign}
        thresholds.update(config.get('thresholds', {}))
        super().__init__({'threshold': general, **config, 'thresholds': thresholds})
        for name in self.red_names:
            self.queries.setdefault(name, (self.red_query,))
        for name in self.sign_names:
            self.queries.setdefault(name, (self.sign_query,))
        self.custom_targets = set(config.get('queries', {}))
        self.toolbox_floor = self.thresholds.get('a toolbox', self.threshold if 'threshold' in config else .10)
        self.reviewer = reviewer
        reader_path = config.get('ocr_model_path') or self.path.parent / SceneTextReader.checkpoint
        if (not config.get('ocr_model_path') and self.path.parent == Path('/shared2/wrp_uav/models')
                and not reader_path.is_dir()):
            reader_path = Path('/data/wrp/models') / SceneTextReader.checkpoint
        self.reader = SceneTextReader(reader_path, self.device)

    async def prepare_queries(self, targets, language_model):
        for target in dict.fromkeys(targets):
            if target not in self.queries:
                query = target
                if any('\u3400' <= char <= '\u9fff' for char in target):
                    query = await language_model.visual_query(target)
                if query.casefold() in self.red_names:
                    query = self.red_query
                elif query.casefold() in self.sign_names:
                    query = self.sign_query
                self.queries[target] = (label(query, 'visual query'),)

    def _requested_colors(self, target):
        colors = _toolbox_colors(target)
        for query in self.queries.get(target, ()):
            colors = colors or _toolbox_colors(query)
        return colors

    async def detect_image(self, target, jpeg):
        colors = self._requested_colors(target)
        if self.family == 'owlv2' and target not in self.custom_targets and colors and all(colors):
            return await super().detect_image(target, jpeg, queries=('a toolbox',), minimum=self.toolbox_floor)
        return await super().detect_image(target, jpeg)

    async def recognize(self, target, observation, **options):
        return await self.recognize_image(target, observation.jpeg, **options)

    async def recognize_image(self, target, jpeg, *, photo=False, approach=False, full_outline=False,
                              required_text='', read_text=None, margin=25, candidates=None):
        read_text = read_text or self.reader.read_text
        if candidates is None:
            candidates = await self.detect_image(target, jpeg)
        if not candidates:
            return Detection(False, detail='no local OV candidate above threshold')
        first = None
        for candidate in candidates[:2]:
            result = await self._assess(target, jpeg, candidate, photo, approach, full_outline, required_text,
                                        read_text, margin)
            if result.confirmed:
                return result
            if first is None:
                first = result
        return first

    async def _assess(self, target, jpeg, candidate, photo, approach, full_outline, required_text, read_text, margin):
        box = candidate.box
        left, top, right, bottom = box
        detail = f'{candidate.label}: {candidate.score:.3f}'
        if photo:
            minimum = 0 if approach or required_text else 260
            clipped = min(left, top, 1000 - right, 1000 - bottom) < margin
            if ((full_outline and clipped) or max(right-left, bottom-top) < minimum
                    or min(right-left, bottom-top) < 24):
                return Detection(False, box, 'subject too small or clipped: ' + detail, reframe=True)
        colors = self._requested_colors(target)
        if colors:
            match, parts = await asyncio.to_thread(self._toolbox_parts, jpeg, box, colors)
            if match is not True:
                return Detection(False, box, f'toolbox parts {parts}: ' + detail,
                                 uncertain=match is None, reframe=match is None)
        if required_text:
            expected = ocr_text(required_text)
            text = await read_text(jpeg, box)
            if (expected and expected not in ocr_text(text) and read_text == self.reader.read_text and
                    self.written_sign_query in self.queries.get(target, ())):
                alternate = await self.reader.read_blue_panel(jpeg, box)
                if expected in ocr_text(alternate):
                    detail += ' rectified panel'
                    text = alternate
            if not expected or expected not in ocr_text(text):
                return Detection(False, box, 'required text unverified: ' + text[:80], uncertain=True)
            detail += ' ' + text[:80]
        if self.reviewer is not None:
            try:
                check = await self.reviewer.verify_closeup(target, jpeg, box)
            except (OSError, RuntimeError, ValueError) as exc:
                return Detection(False, box, 'cloud review unavailable: ' + str(exc)[:80], uncertain=True)
            if check.get('match') is not True:
                return Detection(False, box, 'cloud did not confirm the local candidate', uncertain=True)
        return Detection(True, box, detail)

    def _toolbox_parts(self, jpeg, box, colors):
        with Image.open(io.BytesIO(jpeg)) as source:
            image = source.convert('RGB')
        w, h = image.size
        x1, y1, x2, y2 = (round(value * size / 1000) for value, size in zip(box, (w, h, w, h)))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None, {}
        body = image.crop((x1 + (x2-x1)//4, (y1+y2)//2, x2 - (x2-x1)//4, y2 - (y2-y1)//10))
        shell = _visible_color(body, handle=False)
        parts = {'shell': {'visible': shell is not None, 'value': shell}}
        if colors[0] and shell != colors[0]:
            # A dark or poorly framed crop can be dominated by a table or shadow.
            return (False if shell in ('red', 'orange', 'yellow', 'green', 'blue', 'purple') else None), parts
        if not colors[1]:
            return True, parts
        dx, dy = round(.05*(x2-x1)), round(.05*(y2-y1))
        crop = image.crop((max(0, x1-dx), max(0, y1-dy), min(w, x2+dx), min(h, y2+dy)))
        data = io.BytesIO()
        crop.save(data, 'PNG')
        # A part inside an already located object has a separate proposal floor. Color evidence is still required.
        handles = self._detect(data.getvalue(), ('a carrying handle',), minimum=.10)
        # A toolbox latch or the full-width lid seam sometimes outranks the carrying handle.
        for handle in handles:
            left, top, right, bottom = handle.box
            if top > 400 or (top+bottom)/2 > 510 or right-left > 820 or bottom-top > 650:
                continue
            region = tuple(round(value * size / 1000) for value, size in zip(handle.box, crop.size * 2))
            observed = _visible_color(crop.crop(region), handle=True)
            if observed is None:
                continue
            parts['handle'] = {'visible': True, 'value': observed}
            if observed == colors[1]:
                return True, parts
            # Neutral background in the hollow center is not evidence for a different handle.
            return (False if observed not in ('gray', 'white') else None), parts
        return None, parts

    @property
    def calls(self):
        return self.reviewer.calls if self.reviewer else 0

    def settings(self):
        return {'weights': str(self.path), 'threshold': self.threshold, 'query_thresholds': dict(self.thresholds),
                'toolbox_proposal_threshold': self.toolbox_floor if self.family == 'owlv2' else None,
                'ocr_weights': str(self.reader.path), 'ocr_family': self.reader.family, 'ocr_calls': self.reader.calls,
                'rectified_ocr_calls': self.reader.panel_calls,
                'ov_forward_calls': self.forward_calls, 'ov_image_inputs': self.forward_calls,
                'ov_cache_hits': self.cache_hits,
                'internvl_read_calls': self.reader.calls if self.reader.family == 'internvl' else 0,
                'cloud_review': self.reviewer is not None, 'cloud_image_reviews': self.calls}

    async def survey(self, target, jpeg):
        candidates = await self.detect_image(target, jpeg)
        colors = self._requested_colors(target)
        objects = []
        for item in candidates[:5]:
            match, parts = None, {}
            if colors and all(colors) and self.reviewer is None and len(objects) < 2:
                match, parts = await asyncio.to_thread(self._toolbox_parts, jpeg, item.box, colors)
            score = item.score
            if colors:
                agreed = sum(bool(color) and parts.get(name, {}).get('value') == color
                             for name, color in zip(('shell', 'handle'), colors))
                score = (agreed + item.score) / 3
            objects.append({'box_1000': item.box, 'parts': parts, 'match': match, 'score': score})
        return objects


_COLORS = r'(black|white|red|orange|yellow|green|blue|purple)'


def _toolbox_colors(query):
    """Extract only explicit part colors. The detector query used by the model is English."""
    query = query.lower().replace('-', ' ')
    if not re.search(r'\btool\s*box\b', query):
        return None
    shell = re.search(r'\b' + _COLORS + r'\s+(?:outer\s+)?(?:shell|body|casing|tool\s*box)\b', query)
    handle = re.search(r'\b' + _COLORS + r'\s+(?:carrying\s+)?handle\b', query)
    return (shell[1] if shell else '', handle[1] if handle else '') if shell or handle else None


def _visible_color(region, *, handle):
    """Count HSV color votes in the shell or the material around a carrying handle's hollow center."""
    if min(region.size) < 4:
        return None
    region.thumbnail((96, 96))
    width, height = region.size
    votes = Counter()
    pixels = region.convert('HSV').load()
    for i in range(width * height):
        x, y = (i % width + .5) / width, (i // width + .5) / height
        if handle and .25 < x < .75 and y > .34:
            continue
        hue, saturation, value = pixels[i % width, i // width]
        if value < 36 or (value < 85 and saturation < 115):
            color = 'black'
        elif saturation < 75:
            color = 'white' if value > 180 else 'gray'
        else:
            degrees = hue * 360 / 255
            color = next(name for limit, name in ((15, 'red'), (45, 'orange'), (72, 'yellow'), (165, 'green'),
                                                   (255, 'blue'), (330, 'purple'), (361, 'red')) if degrees < limit)
        votes[color] += 1
    color, count = votes.most_common(1)[0]
    return color if count / sum(votes.values()) >= .35 else None
