"""Go2 approach perception. Rectified camera, raw lidar, monotonic timestamps in one clock."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .depth_layers import LayerError, select_surface


@dataclass(frozen=True)
class Calibration:
    # Intrinsics in normalized image coordinates (0..1). Optical axes right/down/forward.
    fx: float
    fy: float
    cx: float
    cy: float
    optical_from_lidar: tuple
    base_from_lidar: tuple

    def __post_init__(self):
        if min(self.fx, self.fy) <= 0 or not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all():
            raise ValueError('invalid rectified intrinsics')
        for transform in (self.optical_from_lidar, self.base_from_lidar):
            m = np.asarray(transform, dtype=float)
            if (
                m.shape != (3, 4)
                or not np.isfinite(m).all()
                or not np.allclose(m[:, :3].T @ m[:, :3], np.eye(3), atol=1e-5)
                or not math.isclose(np.linalg.det(m[:, :3]), 1.0, abs_tol=1e-5)
            ):
                raise ValueError('expected a rigid 3x4 transform')


@dataclass(frozen=True)
class Frame:
    now: float
    camera_s: float
    lidar_s: float
    epoch: str
    pose: tuple[float, float, float]  # odom x, y, yaw at capture
    box: tuple | None  # 0..1000
    points: np.ndarray  # lidar frame, metres
    corridor_m: float  # independently verified free travel, footprint already subtracted


@dataclass(frozen=True)
class Fix:
    bearing: float
    xy: tuple[float, float] | None
    returns: int
    reason: str


class TargetFusion:
    """Associate projected returns with the central visual region before estimating range."""

    def __init__(self, calibration: Calibration):
        self.cal = calibration

    def measure(self, frame: Frame) -> Fix:
        c = self.cal
        if (
            not frame.epoch
            or not np.isfinite([*frame.pose, frame.now, frame.camera_s, frame.lidar_s]).all()
            or not 0 <= frame.now - min(frame.camera_s, frame.lidar_s) <= 0.15
            or max(frame.camera_s, frame.lidar_s) > frame.now
            or abs(frame.camera_s - frame.lidar_s) > 0.065
        ):
            return Fix(0.0, None, 0, 'unsynchronized')
        if frame.box is None:
            return Fix(0.0, None, 0, 'lost')
        box_left, box_top, box_right, box_bottom = np.asarray(frame.box, dtype=float) / 1000
        if not (0 <= box_left < box_right <= 1 and 0 <= box_top < box_bottom <= 1):
            return Fix(0.0, None, 0, 'invalid box')
        ray = np.array(
            [((box_left + box_right) / 2 - c.cx) / c.fx, ((box_top + box_bottom) / 2 - c.cy) / c.fy, 1.0]
        )
        optical = np.asarray(c.optical_from_lidar)
        base = np.asarray(c.base_from_lidar)
        direction = base[:, :3] @ optical[:, :3].T @ ray
        angle = math.atan2(direction[1], direction[0])
        cloud = np.asarray(frame.points, dtype=float)
        if cloud.ndim != 2 or cloud.shape[1] != 3 or not len(cloud):
            return Fix(angle, None, 0, 'no scan')
        cloud = cloud[np.isfinite(cloud).all(axis=1)]
        if not len(cloud):
            return Fix(angle, None, 0, 'no scan')
        xyz = cloud @ base[:, :3].T + base[:, 3]
        cam = cloud @ optical[:, :3].T + optical[:, 3]
        depth = cam[:, 2]
        u = c.fx * cam[:, 0] / np.maximum(depth, 0.01) + c.cx
        v = c.fy * cam[:, 1] / np.maximum(depth, 0.01) + c.cy
        # Reject floor, box edges and the foot of the bounding box (common foreground occluders).
        take = (
            (depth > 0.1)
            & (xyz[:, 2] > -0.18)
            & (abs(u - (box_left + box_right) / 2) <= 0.38 * (box_right - box_left))
            & (v > box_top + 0.06 * (box_bottom - box_top))
            & (v < box_bottom - 0.12 * (box_bottom - box_top))
        )
        valid = (depth > 0.1) & (xyz[:, 2] > -0.18)
        try:
            g = select_surface(
                depth,
                xyz[:, 2],
                u,
                v,
                (box_left, box_top, box_right, box_bottom),
                (c.fx, c.fy),
                valid,
                take,
                minimum=5,
            )
        except LayerError as exc:
            reason = 'sparse' if str(exc) == 'sparse' else 'ambiguous'
            return Fix(angle, None, int(take.sum()), reason)
        x, y = np.median(xyz[g, :2], axis=0)
        a, h, yaw = frame.pose
        return Fix(
            angle,
            (
                float(a + x * math.cos(yaw) - y * math.sin(yaw)),
                float(h + x * math.sin(yaw) + y * math.cos(yaw)),
            ),
            len(g),
            'fused',
        )
