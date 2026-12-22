"""Display-only detections for one running web mission."""

from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .instructions import VISUAL_TARGET_SKILLS


@dataclass(frozen=True)
class Review:
    started: float
    expires: float
    jpeg: bytes
    boxes: tuple


def _patch(image, box):
    # Compare the central region, avoiding most background at a shifting box boundary.
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * 0.1, (y2 - y1) * 0.1
    bounds = tuple(
        value * size / 1000 for value, size in zip((x1 + dx, y1 + dy, x2 - dx, y2 - dy), image.size * 2)
    )
    return np.asarray(image.resize((16, 16), Image.Resampling.BILINEAR, box=bounds), dtype=np.int16)


def _verified_boxes(jpeg, candidates, review):
    if not review or not review.boxes or not candidates or time.monotonic() >= review.expires:
        return set()
    if jpeg == review.jpeg:
        return set(review.boxes)

    # A late review can belong to an older view. Match by both position and
    # appearance, using each reviewed box at most once on the new frame.
    matches = set()
    with Image.open(io.BytesIO(jpeg)) as current, Image.open(io.BytesIO(review.jpeg)) as reference:
        for box in review.boxes:
            aligned = [c.box for c in candidates if c.box not in matches and c.overlaps_box(box)]
            if not aligned:
                continue
            patch = _patch(reference, box)
            error, best = min((float(np.abs(_patch(current, item) - patch).mean()), item) for item in aligned)
            if error <= 25:
                matches.add(best)
    return matches


class VisionPreview:
    def __init__(self, agent):
        self.local = agent.open_detector.local
        self.steps = agent.steps
        self.results = agent.results
        self._reviews = {}
        self._lock = threading.Lock()

    def _targets(self, index):
        steps = self.steps[index:]
        if not steps or steps[0].skill != 'map_area':
            steps = steps[:1]
        return tuple(
            dict.fromkeys(
                (step.text, step.required_text) for step in steps if step.skill in VISUAL_TARGET_SKILLS
            )
        )

    def reviewed(self, key, started, jpeg, objects):
        """Called on the mission loop. Never wait for preview decoding or GPU work."""
        now = time.monotonic()
        boxes = tuple(tuple(item['box_1000']) for item in objects if item['match'] is True)
        with self._lock:
            previous = self._reviews.get(key)
            if previous is None or started >= previous.started:
                self._reviews[key] = Review(
                    started, min(started + 12, now + 4), jpeg if boxes else b'', boxes
                )

    def detections(self, jpeg):
        index = len(self.results)
        targets = self._targets(index)
        only_verified = not targets
        if only_verified:
            # A successful find can transition straight to return/landing between
            # browser refreshes. Keep its green box while it is still in view.
            if not index or self.steps[index - 1].skill not in VISUAL_TARGET_SKILLS:
                return []
            targets = self._targets(index - 1)
            with self._lock:
                review = self._reviews.get(targets[0])
            if not review or not review.boxes or time.monotonic() >= review.expires:
                return []
        proposals = self.local.preview_candidates((key[0] for key in targets), jpeg)
        if not proposals or index != len(self.results):
            return []
        with self._lock:
            reviews = self._reviews.copy()
        rows = []
        for key in targets:
            candidates = proposals[key[0]]
            matches = _verified_boxes(jpeg, candidates, reviews.get(key))
            for candidate in candidates:
                verified = candidate.box in matches
                if verified or not only_verified:
                    rows.append((verified, candidate, key[0]))

        # The same category can serve several search descriptions. Prefer its
        # verified identity and display the actual OWLv2 probability only once.
        labels = []
        seen = []
        for verified, candidate, target in sorted(rows, key=lambda row: (row[0], row[1].score), reverse=True):
            if any(candidate.overlaps(previous) for previous in seen):
                continue
            seen.append(candidate)
            labels.append(
                dict(
                    target=target[:64], score=round(candidate.score, 4), box=candidate.box, verified=verified
                )
            )
            if len(labels) == 8:
                break
        return labels
