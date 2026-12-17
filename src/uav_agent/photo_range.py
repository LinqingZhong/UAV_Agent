from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhotoRange:
    estimate_m: float
    lower_m: float
    upper_m: float
    source: str

    def within(self, limits: tuple[float, float]) -> bool:
        return limits[0] <= self.lower_m and self.upper_m <= limits[1]


def photo_approach_distance(
    measured: PhotoRange,
    limits: tuple[float, float],
    box: tuple[int, int, int, int],
    *,
    retreat: bool,
    cap_m: float = 1.5,
) -> float:
    """Use the range estimate and leave room in the frame for the next photo."""
    midpoint = sum(limits) / 2
    if retreat:
        return min(1.5, max(0.30, midpoint - measured.upper_m))
    extent = max(box[2] - box[0], box[3] - box[1])
    if measured.source == 'visual_features':
        # A more precise fit must not turn a short visual probe into a long flight leg.
        cap_m = min(cap_m, 0.30 if measured.lower_m <= limits[1] else 0.65)
    # Project the box conservatively with the closest plausible distance and keep an 18% margin.
    framing_limit = measured.lower_m * (1 - extent / 820)
    return min(cap_m, max(0.30, min(measured.lower_m - midpoint, framing_limit)))


def horizontal_angle(box: tuple[int, int, int, int], field_of_view_deg: float) -> float:
    """Horizontal angle of the box center from the camera axis, positive to the left."""
    return -math.atan(((box[0] + box[2]) / 1000 - 1) * math.tan(math.radians(field_of_view_deg / 2)))


def matching_camera_pitch(reference: dict, current: dict) -> bool:
    first, second = reference.get('gimbal_pitch_rad'), current.get('gimbal_pitch_rad')
    if first is None or second is None:
        return first is None and second is None
    return abs(first - second) <= math.radians(3)


def _tracked_scale(
    reference: dict, current: dict, load_image: Callable[[str], bytes]
) -> tuple[float, float] | None:
    """Measure expansion inside a verified target, independent of detector edge jitter."""
    try:
        import cv2
    except ImportError:
        return None
    try:
        images = [
            cv2.imdecode(np.frombuffer(load_image(view['image']), np.uint8), cv2.IMREAD_GRAYSCALE)
            for view in (reference, current)
        ]
        if any(image is None for image in images) or images[0].shape != images[1].shape:
            return None
        return _match_scale(cv2, *images, reference['box_1000'], current['box_1000'])
    except (OSError, cv2.error):
        return None


def _match_scale(cv2, before, after, old_box, box) -> tuple[float, float] | None:
    size = np.array(before.shape[::-1]) / 1000
    old, new = (np.asarray(b).reshape(2, 2) * size for b in (old_box, box))
    old_size, new_size = old[1] - old[0], new[1] - new[0]
    if min(*old_size, *new_size) < 24:
        return None
    mask = np.zeros_like(before)
    (left, top), (right, bottom) = old.round().astype(int)
    mask[top:bottom, left:right] = 255
    points = cv2.goodFeaturesToTrack(before, 100, 0.02, 6, mask=mask)
    if points is None or len(points) < 12:
        return None
    # Use the detection only to initialise optical flow. Track back to the first image
    # to discard ambiguous characters, occlusions and features leaving the subject.
    axis = int(old_size.argmax())
    seed_scale = new_size[axis] / old_size[axis]
    guess = ((points - old.mean(0)) * seed_scale + new.mean(0)).astype(np.float32)
    options = dict(winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    found, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, guess, **options)
    back, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, found, points.copy(), **options)
    keep = (
        (ok & reverse_ok).ravel().astype(bool)
        & (np.linalg.norm(points - back, axis=2).ravel() < 1)
        & np.all((found >= new[0]) & (found <= new[1]), axis=(1, 2))
    )
    p, q = points[keep, 0], found[keep, 0]
    if len(p) < 12:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=2)
    if transform is None or inliers.sum() < max(12, 0.6 * len(p)):
        return None
    p, q = p[inliers.ravel() > 0], q[inliers.ravel() > 0]
    # One corner, a background stripe or a single row of matches cannot establish scale.
    if np.any(np.ptp(p, axis=0) < 0.45 * old_size) or np.any(np.ptp(q, axis=0) < 0.45 * new_size):
        return None
    scale = math.hypot(*transform[0, :2])
    residual = np.linalg.norm(p @ transform[:, :2].T + transform[:, 2] - q, axis=1)
    # Allow at least one pixel of error at each end, plus model/pose uncertainty.
    error = max(0.02 * scale, 2 * max(1.0, float(np.percentile(residual, 90))) / np.ptp(p[:, axis]))
    return scale, float(error)


def estimate_photo_range(
    reference: dict,
    current: dict,
    field_of_view_deg: float,
    *,
    load_image: Callable[[str], bytes] | None = None,
) -> PhotoRange | None:
    """Estimate range from a measured approach and the change in apparent subject size."""
    if reference.get('odom_epoch') != current.get('odom_epoch') or not matching_camera_pitch(
        reference, current
    ):
        return None

    old_box, box = reference['box_1000'], current['box_1000']
    old_angle = horizontal_angle(old_box, field_of_view_deg)
    angle = horizontal_angle(box, field_of_view_deg)
    bearing = reference['heading_rad'] + old_angle
    delta_bearing = current['heading_rad'] + angle - bearing
    if abs(math.remainder(delta_bearing, math.tau)) > math.radians(12):
        return None
    dx, dy, dz = (
        second - first for first, second in zip(reference['observer_pose_m'], current['observer_pose_m'])
    )
    forward = dx * math.cos(bearing) + dy * math.sin(bearing)
    sideways = -dx * math.sin(bearing) + dy * math.cos(bearing)
    if forward < 0.22 or abs(sideways) > max(0.10, 0.30 * forward) or abs(dz) > 0.18:
        return None

    axis = 1 if old_box[3] - old_box[1] >= old_box[2] - old_box[0] else 0
    old_extent = old_box[axis + 2] - old_box[axis]
    extent = box[axis + 2] - box[axis]
    if min(old_extent, extent) < 60:
        return None
    correction = math.cos(angle) / math.cos(old_angle)
    # Include uncertainty from bounding-box edges and the measured flight baseline.
    scale = correction * extent / old_extent
    scale_low = correction * (extent - 8) / (old_extent + 8)
    scale_high = correction * (extent + 8) / (old_extent - 8)
    source = 'visual_estimate'
    if load_image is not None:
        tracked = _tracked_scale(reference, current, load_image)
        if tracked is not None:
            scale, error = (value * correction for value in tracked)
            if scale + error < scale_low or scale - error > scale_high:
                return None  # contradictory scale evidence
            scale_low, scale_high = scale - error, scale + error
            source = 'visual_features'
    if scale_low <= 1.04:
        return None
    return PhotoRange(
        forward / (scale - 1),
        (forward - 0.03) / (scale_high - 1),
        (forward + 0.03) / (scale_low - 1),
        source,
    )
