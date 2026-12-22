"""Independent, read-only Go2 home check using above-floor LiDAR returns."""

from __future__ import annotations

import math

import numpy as np


def rotation(degrees):
    a = math.radians(degrees)
    return np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


def local_points(points, position, heading):
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    if not np.isfinite(p).all():
        raise ValueError('invalid home cloud')
    xy = (p[:, :2] - position[:2]) @ rotation(-math.degrees(heading))
    return np.column_stack((xy, p[:, 2] - position[2]))


def _spectrum(xy):
    cells = np.rint(xy * 16).astype(int)
    cells = cells[np.max(abs(cells), axis=1) < 90]
    image = np.zeros((192, 192))
    image[cells[:, 0], cells[:, 1]] = 1
    return np.fft.rfft2(image)


def _estimate(reference, current):
    # Search +/-1 m in the starting body frame. Compare non-neighbouring
    # yaw peaks so a repeated wall is not reported as a unique match.
    x, y = np.ogrid[-96:96, -96:96]
    smooth = np.fft.rfft2(np.fft.ifftshift(np.exp(-0.5 * (x * x + y * y) / 1.5**2)))
    template = _spectrum(reference) * smooth
    xy = np.unique(np.rint(current * 35), axis=0) / 35

    def score(yaw):
        corr = np.fft.fftshift(np.fft.irfft2(template * _spectrum(xy @ rotation(yaw)).conj()))[80:113, 80:113]
        i, j = np.unravel_index(corr.argmax(), corr.shape)
        return float(corr[i, j]), yaw, int(i) - 16, int(j) - 16

    coarse = sorted((score(d) for d in range(-180, 180, 2)), reverse=True)
    d = coarse[0][1]
    peak, angle, u, v = max(score(d + k / 5) for k in range(-10, 11))
    alt = next(item[0] for item in coarse if abs(math.remainder(d - item[1], 360)) > 10)
    return angle, u / 16, v / 16, peak / max(alt, 1e-6)


def compare_home(reference, current):
    """No motion output. A coarse place check cannot replace absolute positioning."""
    bands = []
    for low, high in ((-0.17, 1.2), (-0.19, 0.25), (0.26, 1.4)):
        clouds = [p[(p[:, 2] > low) & (p[:, 2] < high), :2] for p in (reference, current)]
        if any(len(p) < 30 or np.linalg.norm(np.ptp(p, axis=0)) < 1 for p in clouds):
            return dict(status='insufficient_structure')
        bands.append(_estimate(*clouds))
    yaw, x, y, ratio = bands[0]
    if (
        ratio < 1.3
        or max(abs(x), abs(y)) >= 1
        or any(
            abs(math.remainder(yaw - a, 360)) > 5 or math.hypot(x - u, y - v) > 0.20 or r < 1.15
            for a, u, v, r in bands[1:]
        )
    ):
        return dict(status='ambiguous')
    return dict(
        status='estimated',
        position_error_m=math.hypot(x, y),
        offset_xy_m=[x, y],
        heading_error_deg=math.remainder(yaw, 360),
        cell_m=1 / 16,
        peak_ratio=ratio,
    )
