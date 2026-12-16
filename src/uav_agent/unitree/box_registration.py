"""Class-independent local registration of a detection between stationary frames."""

import math

import cv2
import numpy as np


def register_box(previous, current, box):
    """Return an optional 0..1000 box hint. The detector must still verify the crop."""
    if (
        not box
        or len(box) != 4
        or previous.epoch != current.epoch
        or not 0 < current.time_s - previous.time_s <= 8
        or not math.dist(current.pose, previous.pose) <= 0.05
        or not abs(math.remainder(current.heading - previous.heading, math.tau)) <= 0.06
        or previous.jpeg == current.jpeg
    ):
        return None
    box_left, box_top, box_right, box_bottom = box
    if not (0 <= box_left < box_right <= 1000 and 0 <= box_top < box_bottom <= 1000):
        return None
    before, after = [
        cv2.imdecode(np.frombuffer(o.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE) for o in (previous, current)
    ]
    if before is None or after is None or before.shape != after.shape:
        return None
    h, w = before.shape
    x1, y1, x2, y2 = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
    if min(x2 - x1, y2 - y1) < 8:
        return None
    # Include a small border for textureless objects. Compare luminance, not hue.
    pad = min(20, max(3, min(x2 - x1, y2 - y1) // 4))
    left, top = max(0, x1 - pad), max(0, y1 - pad)
    right, bottom = min(w, x2 + pad), min(h, y2 + pad)
    patch = before[top:bottom, left:right]
    if patch.std() < 5:
        return None
    dx, dy = min(round(w * 0.08), x2 - x1), min(round(h * 0.08), y2 - y1)
    u, v = max(0, left - dx), max(0, top - dy)
    search = after[v : bottom + dy, u : right + dx]
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, quality, _, (i, j) = cv2.minMaxLoc(scores)
    if quality < 0.74:
        return None
    # Ignore the immediate peak and reject near-ties on repeated textures.
    margin = max(4, int(min(patch.shape) * 0.15))
    scores[max(0, j - margin) : j + margin + 1, max(0, i - margin) : i + margin + 1] = -1
    if scores.max() > quality - 0.035:
        return None
    sx, sy = round((i + u - left) * 1000 / w), round((j + v - top) * 1000 / h)
    candidate = (box_left + sx, box_top + sy, box_right + sx, box_bottom + sy)
    if not (0 <= box_left + sx < box_right + sx <= 1000 and 0 <= box_top + sy < box_bottom + sy <= 1000):
        return None
    return candidate
