from __future__ import annotations

import asyncio
import hashlib
import io
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .mission import label, number
from .robot import Observation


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
        raw = config.get('queries', {})
        if not isinstance(raw, dict) or any(
            not isinstance(values, list) or not values for values in raw.values()
        ):
            raise ValueError('detector queries must map each target to a nonempty list of text prompts')
        self.queries = {
            label(target, 'detector target'): tuple(label(q, 'detector query') for q in queries)
            for target, queries in raw.items()
        }
        self._lock = threading.Lock()
        self._model = None
        self._cache = OrderedDict()

    def prepare_targets(self, targets: list[str]) -> None:
        for target in targets:
            self.queries.setdefault(target, (target,))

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

    def _detect(self, jpeg: bytes, queries: tuple[str, ...]) -> tuple[ObjectCandidate, ...]:
        key = hashlib.sha256(jpeg).digest(), queries
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            if self._model is None:
                self._load()
            with Image.open(io.BytesIO(jpeg)) as source:
                image = source.convert('RGB')
            request = self._processor(text=[list(queries)], images=image, return_tensors='pt').to(self.device)
            with self._torch.inference_mode():
                output = self._model(**request)
            boxes = self._processor.post_process_grounded_object_detection(
                output, threshold=self.threshold, target_sizes=[(image.height, image.width)]
            )[0]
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
        wanted = self.queries.get(target, (target,))
        vocabulary = tuple(dict.fromkeys(query for queries in self.queries.values() for query in queries))
        candidates = await asyncio.to_thread(
            self._detect, observation.jpeg, vocabulary if target in self.queries else wanted
        )
        distinct = []
        for candidate in candidates:
            if candidate.label in wanted and not any(candidate.overlaps(previous) for previous in distinct):
                distinct.append(candidate)
                if len(distinct) == 5:
                    break
        return tuple(distinct)
