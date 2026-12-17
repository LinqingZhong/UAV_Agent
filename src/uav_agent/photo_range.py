from __future__ import annotations

import math
from dataclasses import dataclass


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


def estimate_photo_range(reference: dict, current: dict, field_of_view_deg: float) -> PhotoRange | None:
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
    scale_low = correction * (extent - 8) / (old_extent + 8)
    scale_high = correction * (extent + 8) / (old_extent - 8)
    if scale_low <= 1.04:
        return None
    return PhotoRange(
        forward / (correction * extent / old_extent - 1),
        (forward - 0.03) / (scale_high - 1),
        (forward + 0.03) / (scale_low - 1),
        'visual_estimate',
    )
