"""OWL rectified stereo Z -> sparse, capture-time gimbal range grid."""

from __future__ import annotations

import math

import numpy as np

ROWS, COLS = 36, 64


def _grid(u, v, z, width, height):
    """Median of supported pixels in each cell. Leave holes and mixed surfaces empty."""
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (z > 0) & (z < 60)
    row = np.minimum((v[inside] * ROWS / height).astype(int), ROWS - 1)
    col = np.minimum((u[inside] * COLS / width).astype(int), COLS - 1)
    cells = row * COLS + col
    mm = np.rint(z[inside] * 1000).astype(np.int32)
    grid = np.zeros(ROWS * COLS, dtype=np.int32)
    if len(mm):
        order = np.lexsort((mm, cells))
        values = mm[order]
        counts = np.bincount(cells, minlength=grid.size)
        ends = counts.cumsum()
        cells = np.flatnonzero(counts >= min(4, max(1, width * height // grid.size)))
        n = counts[cells]
        start = ends[cells] - n
        med = values[start + n // 2]
        spread = values[start + 3 * n // 4] - values[start + n // 4]
        grid[cells] = np.where(spread <= np.maximum(120, med * 0.1), med, 0)
    return grid.reshape(ROWS, COLS).tolist()


def pool_aligned(depth):
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0) & (depth < 60))
    return _grid(x, y, depth[y, x], depth.shape[1], depth.shape[0])


def _pitch(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


class StereoProjection:
    """Optical transform at the fixed mount or at zero gimbal pitch. Axes: right, down, forward."""

    def __init__(self, config):
        self.rgb = np.asarray(config['rgb_intrinsics'], dtype=float)
        self.rot = np.asarray(config['rotation'], dtype=np.float32)
        self.offset = np.asarray(config['translation_m'], dtype=np.float32)
        self.size = tuple(config['rgb_size'])
        self.fixed_mount = config.get('fixed_mount', False)
        if type(self.fixed_mount) is not bool:
            raise ValueError('fixed_mount must be boolean')
        self.pitch_limit = None if self.fixed_mount else math.radians(config['max_abs_pitch_deg'])
        if (
            self.rgb.shape != (4,)
            or not np.isfinite(self.rgb).all()
            or min(self.rgb[:2]) <= 0
            or self.rot.shape != (3, 3)
            or not np.allclose(self.rot @ self.rot.T, np.eye(3), atol=0.001)
            or np.linalg.det(self.rot) < 0
            or self.offset.shape != (3,)
            or not np.isfinite(self.offset).all()
            or (not self.fixed_mount and not 0 < self.pitch_limit <= math.pi / 2)
        ):
            raise ValueError('invalid stereo projection calibration')

    def project(self, samples, info, pitch):
        if samples.shape != (info.height, info.width):
            raise ValueError('stereo_resolution_mismatch')
        fx, fy, cx, cy = (info.K[i] for i in (0, 4, 2, 5))
        if not all(map(math.isfinite, (fx, fy, cx, cy))) or min(fx, fy) <= 0:
            raise ValueError('invalid_depth_intrinsics')
        # Both cameras move with the aircraft on a fixed mount. Absolute attitude
        # does not change the stereo-to-RGB transform.
        r, t = self.rot, self.offset
        if not self.fixed_mount:
            if pitch is None or not math.isfinite(pitch) or abs(pitch) > self.pitch_limit:
                raise ValueError('outside_calibrated_pitch')
            turn = _pitch(pitch)
            r, t = turn @ r, turn @ t
        y, x = np.nonzero(np.isfinite(samples) & (samples > 0) & (samples < 60))
        z = samples[y, x]
        x = (x.astype(np.float32) - cx) * z / fx
        y = (y.astype(np.float32) - cy) * z / fy
        a, b, c = (r[i, 0] * x + r[i, 1] * y + r[i, 2] * z + t[i] for i in range(3))
        f, g, u0, v0 = self.rgb
        with np.errstate(divide='ignore', invalid='ignore'):
            u, v = f * a / c + u0, g * b / c + v0
        return _grid(u, v, c, *self.size)
