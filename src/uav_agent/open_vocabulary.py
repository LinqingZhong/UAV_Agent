from __future__ import annotations

import asyncio
import hashlib
import io
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .mission import label, number
from .robot import Observation


def side_clipped(box: tuple[int, int, int, int]) -> bool:
    """A horizontal turn can reveal more of a box touching exactly one side."""
    left, _, right, _ = box
    return (left < 25) != (right > 975) and abs(left + right - 1000) >= 200


def usable_hint(box: tuple[int, int, int, int]) -> bool:
    width, height = box[2] - box[0], box[3] - box[1]
    return min(width, height) >= 20 and max(width, height) >= 50


def visual_queries(category: str, attributes: tuple[tuple[str, str], ...] = ()) -> tuple[str, ...]:
    """Generate proposals only. Attributes and inscriptions still need independent verification."""
    queries = [category, f'a photo of a {category}']
    for part, value in attributes:
        if value and part and part != 'text':
            queries.append(f'a {category} with a {value} {part}')
    # Short English compounds often have a more recognizable visual head noun.
    # Keep the full class, and avoid splitting names like "box of tools".
    words = category.split()
    names = [category]
    if (
        2 <= len(words) <= 4
        and re.fullmatch('[a-zA-Z-]{3,}', words[-1])
        and not {'of', 'with', 'on', 'in', 'and', 'for'} & {word.lower() for word in words}
    ):
        names.append(words[-1])
    for name in names:
        queries.extend((name, f'a partially occluded {name}', f'a {name} at the edge of the image'))
    return tuple(dict.fromkeys(queries))


@dataclass(frozen=True)
class ObjectCandidate:
    label: str
    score: float
    box: tuple[int, int, int, int]

    @property
    def near_image_edge(self) -> bool:
        left, top, right, bottom = self.box
        return min(left, top, 1000 - right, 1000 - bottom) < 25

    def overlaps(self, other: ObjectCandidate) -> bool:
        return self.overlaps_box(other.box)

    def overlaps_box(self, box: tuple[int, int, int, int]) -> bool:
        x1, y1, x2, y2 = self.box
        a1, b1, a2, b2 = box
        overlap = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
        union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - overlap
        return union > 0 and overlap / union >= 0.50


def review_proposals(candidates: tuple[ObjectCandidate, ...]) -> list[ObjectCandidate]:
    """Review one real enclosing proposal instead of several almost-contained fragments.

    Never fabricate a larger box from neighbouring objects. Keep the original
    priority of the highest scoring fragment and leave unrelated proposals alone.
    """

    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    def covers(large, small):
        if large.score < 0.65 * small.score or area(large.box) > 8 * area(small.box):
            return False
        a, b = large.box, small.box
        w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return w * h >= 0.85 * area(b)

    remaining = list(candidates)
    result = []
    while remaining:
        first = remaining.pop(0)
        group = [first, *(c for c in remaining if covers(c, first))]
        best = max(group, key=lambda c: area(c.box))
        result.append(best)
        remaining = [c for c in remaining if c != best and not covers(best, c)]
    return result


class OwlBackend:
    """One lazy checkpoint per path/device. The lock covers loading and GPU inference."""

    def __init__(self, path: Path, device: str):
        self.path, self.device = path, device
        self.lock = threading.RLock()
        self._model = None

    def _load(self) -> None:
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        if not self.path.is_dir():
            raise ValueError(f'open-vocabulary model directory does not exist: {self.path}')
        self._torch = torch
        self._processor = Owlv2Processor.from_pretrained(self.path, local_files_only=True, use_fast=True)
        self._model = (
            Owlv2ForObjectDetection.from_pretrained(self.path, local_files_only=True, use_safetensors=True)
            .to(self.device)
            .eval()
        )

    def infer(self, image, queries, threshold):
        if self._model is None:
            self._load()
        request = self._processor(
            text=[list(queries)], images=image, truncation=True, return_tensors='pt'
        ).to(self.device)
        with self._torch.inference_mode():
            output = self._model(**request)
        return self._processor.post_process_grounded_object_detection(
            output, threshold=threshold, target_sizes=[(image.height, image.width)]
        )[0]


class OpenVocabularyDetector:
    """Local text-conditioned detection skill. Boxes use the original image's 0–1000 coordinates."""

    def __init__(self, config: dict, backends: dict | None = None):
        if not isinstance(config, dict):
            raise ValueError('open_vocabulary must be an object')
        self.path = Path(label(config.get('model_path'), 'open_vocabulary.model_path', 2048))
        self.device = label(config.get('device', 'cuda:0'), 'open_vocabulary.device')
        self.threshold = number(config.get('threshold', 0.18), 'detector threshold')
        if not 0 < self.threshold < 1:
            raise ValueError('detector threshold must be between zero and one')
        raw = config.get('queries', {})
        if not isinstance(raw, dict) or any(
            not isinstance(values, list) or not values for values in raw.values()
        ):
            raise ValueError('detector queries must map each target to a nonempty list of text prompts')
        self.queries = {
            label(target, 'detector target'): tuple(label(q, 'detector query') for q in queries)
            for target, queries in raw.items()
        }
        if backends is None:
            backends = {}
        key = (self.path, self.device)
        self.backend = backends.setdefault(key, OwlBackend(*key))
        self._cache = OrderedDict()

    def prepare_targets(self, targets: list[str]) -> None:
        for target in targets:
            self.queries.setdefault(target, visual_queries(target))

    def _detect(self, jpeg: bytes, queries: tuple[str, ...]) -> tuple[ObjectCandidate, ...]:
        key = hashlib.sha256(jpeg).digest(), queries
        with self.backend.lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            with Image.open(io.BytesIO(jpeg)) as source:
                image = source.convert('RGB')
            boxes = self.backend.infer(image, queries, self.threshold)
            candidates = []
            for xyxy, score, query in zip(
                boxes['boxes'].tolist(), boxes['scores'].tolist(), boxes['labels'].tolist()
            ):
                box = tuple(
                    max(0, min(1000, round(1000 * position / size)))
                    for position, size in zip(xyxy, image.size * 2)
                )
                if box[2] > box[0] and box[3] > box[1]:
                    candidates.append(ObjectCandidate(queries[query], score, box))
            result = tuple(sorted(candidates, key=lambda box: box.score, reverse=True))
            self._cache[key] = result
            if len(self._cache) > 16:
                self._cache.popitem(last=False)
            return result

    async def detect(self, target: str, observation: Observation) -> tuple[ObjectCandidate, ...]:
        return await self.detect_jpeg(target, observation.jpeg)

    async def detect_jpeg(self, target: str, jpeg: bytes) -> tuple[ObjectCandidate, ...]:
        return await asyncio.to_thread(self.candidates, target, jpeg)

    def preview_candidates(self, targets, jpeg: bytes):
        # Two cameras may poll together and share a GPU. Give the other camera
        # time for one pass, but drop overlays after one browser refresh period.
        if not self.backend.lock.acquire(timeout=0.35):
            return {}
        try:
            return {target: self.candidates(target, jpeg) for target in dict.fromkeys(targets)}
        finally:
            self.backend.lock.release()

    def candidates(self, target: str, jpeg: bytes) -> tuple[ObjectCandidate, ...]:
        """Synchronous entry for camera HTTP workers. All targets share the cached pass."""
        wanted = self.queries.get(target, (target,))
        vocabulary = tuple(dict.fromkeys(query for queries in self.queries.values() for query in queries))
        candidates = self._detect(jpeg, vocabulary if target in self.queries else wanted)
        distinct = []
        for candidate in candidates:
            if candidate.label in wanted and not any(candidate.overlaps(previous) for previous in distinct):
                distinct.append(candidate)
                if len(distinct) == 5:
                    break
        return tuple(distinct)
