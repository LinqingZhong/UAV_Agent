"""Optional green-foliage verification for the original Go2 tree experiment."""

import cv2
import numpy as np

from ..models import Detection
from ..robot import SkillError
from .box_registration import register_box
from .object_vision import comparable, same_region
from .projection_fusion import SparseDepth, WeakDepth, projected_fix
from .static_object import StaticObjectAgent

MIN_GREEN_FRACTION = 0.04


def foliage_mask(image):
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (32, 42, 24), (92, 255, 255))


def _tree_mask(rgb, box):
    box_left, box_top, box_right, box_bottom = box
    mask = foliage_mask(rgb)
    if np.count_nonzero(mask[box_top:box_bottom, box_left:box_right]) < max(
        100, MIN_GREEN_FRACTION * (box_bottom - box_top) * (box_right - box_left)
    ):
        raise SkillError('no green foliage inside confirmed box')
    return cv2.dilate(mask, np.ones((17, 17), np.uint8))


def stationary_fix(packet, box, *, stats=None):
    """Tree-specific visual support, with the same geometry as other objects."""
    try:
        return projected_fix(packet, box, mask_provider=_tree_mask, stats=stats)
    except SparseDepth as exc:
        raise WeakDepth(f'sparse green returns: {exc.count}') from exc


class TreeVerifier:
    """Verify a fixed camera view. A crop hint is never a vote by itself."""

    mode = 'foliage_depth'
    locate = staticmethod(stationary_fix)

    def __init__(self, model):
        self.model = model
        self.reference = None

    @staticmethod
    def foliage(obs, box, *, refine=False):
        """Return a supported 0..1000 box and an auditable crop diagnostic."""
        if not box or len(box) != 4:
            return None, 'missing tree box'
        box_left, box_top, box_right, box_bottom = box
        if not (0 <= box_left < box_right <= 1000 and 0 <= box_top < box_bottom <= 1000):
            return None, 'invalid tree box'
        rgb = cv2.imdecode(np.frombuffer(obs.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if rgb is None:
            return None, 'invalid tree frame'
        h, w = rgb.shape[:2]
        top, bottom = box_top * h // 1000, box_bottom * h // 1000
        # Limit association to the immediate neighborhood. Never search the
        # rest of the scene. Subsequent frames use class-independent registration.
        reach = min(80, (box_right - box_left) * 5 // 4) if refine else 0
        lo, hi = max(-box_left, -reach), min(1000 - box_right, reach)
        left = (box_left + lo) * w // 1000
        roi = rgb[top:bottom, left : (box_right + hi) * w // 1000]
        if not roi.size or box_right * w // 1000 <= box_left * w // 1000:
            return None, 'empty tree box'
        green = foliage_mask(roi) > 0
        offsets = np.arange(lo, hi + 1)
        starts = (box_left + offsets) * w // 1000 - left
        ends = (box_right + offsets) * w // 1000 - left
        sums = np.r_[0, np.cumsum(green.sum(axis=0))]
        counts = sums[ends] - sums[starts]
        fractions = counts / ((ends - starts) * (bottom - top))
        original = -lo
        # A shifted association needs a strong improvement over the raw box
        # and foliage across multiple rows, not a small patch of green floor.
        i = int(np.argmax(fractions - 0.0005 * np.abs(offsets)))
        if fractions[i] < max(0.16, fractions[original] + 0.08):
            i = original
        if i != original:
            patch = green[:, starts[i] : ends[i]]
            if sum(band.size > 0 and band.mean() >= 0.08 for band in np.array_split(patch, 8)) < 4:
                i = original
        shift = int(offsets[i])
        detail = f'green {fractions[original]:.1%}->{fractions[i]:.1%} dx={shift}/1000'
        if counts[i] < 100 or fractions[i] < MIN_GREEN_FRACTION:
            return None, 'missing green support: ' + detail
        return (box_left + shift, box_top, box_right + shift, box_bottom), detail

    def first(self, obs, result):
        if not result.confirmed:
            return result
        box, detail = self.foliage(obs, result.box, refine=True)
        if not box:
            return Detection(False, result.box, detail, uncertain=True)
        self.reference = (obs, box)
        return Detection(True, box, detail + ' ' + result.detail)

    async def check(self, target, obs, detector):
        if self.reference is None:
            return self.first(obs, await detector(target, obs))
        prior, box = self.reference
        if not comparable(prior, obs):
            return Detection(False, detail='duplicate or changed view', uncertain=True)
        moved = register_box(prior, obs, box)
        original = box
        box = moved or box
        supported, detail = self.foliage(obs, box)
        if moved and moved != original:
            detail += f' registered dx={box[0] - original[0]} dy={box[1] - original[1]}/1000'
        if not supported:
            return Detection(False, box, detail, uncertain=True)
        result = await (detector or self.model.detect)(target, obs)
        if not result.confirmed:
            return result
        fresh, _ = self.foliage(obs, result.box, refine=True)
        if not same_region(box, fresh):
            return Detection(False, result.box, 'independent boxes disagree', uncertain=True)
        self.reference = (obs, box)
        return Detection(True, box, detail + ' independent frame: ' + result.detail)


class StaticTreeAgent(StaticObjectAgent):
    """Compatibility entry point for the dedicated tree experiment."""

    waypoint_prefix = 'tree'

    def verifier_for(self, target):
        return TreeVerifier(self.model)
