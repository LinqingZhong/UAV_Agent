"""Associate a confirmed visual region with a supported lidar surface, in camera depth order."""

import numpy as np


class LayerError(ValueError):
    """No unique range can be assigned to this observation."""


def select_surface(depth, height, u, v, box, focal, valid, matched, *, minimum=3, stats=None):
    """Return indices into the original cloud. Box, projections and focal lengths share units.

    valid includes points outside the box for the wall test. matched is the
    visual support inside it, optionally restricted by a segmentation mask.
    """
    box_left, box_top, box_right, box_bottom = box
    fx, fy = focal
    w, h = box_right - box_left, box_bottom - box_top
    ids = np.flatnonzero(valid & matched)
    ids = ids[np.argsort(depth[ids])]
    layers = []
    if stats is not None:
        stats['depth_layers'] = layers
    if len(ids) < minimum:
        raise LayerError('sparse')
    # Use the nearer apparent width for each gap. Cap it so a wide box
    # cannot bridge a room-scale discontinuity.
    gaps = np.clip(0.32 * depth[ids[:-1]] * w / fx, 0.12, 0.28)
    groups = np.split(ids, np.flatnonzero(np.diff(depth[ids]) > gaps) + 1)
    candidates = []
    for group in groups:
        center = float(np.median(depth[group]))
        width, tall = center * w / fx, center * h / fy
        info = dict(points=len(group), depth_m=round(center, 3))
        layers.append(info)
        if len(group) < minimum:
            info['reject'] = 'sparse'
            continue
        # A furthest stray return must not veto an otherwise coherent surface.
        delta = abs(depth[group] - center)
        band = max(0.065, 0.12 * width, 3.5 * float(np.median(delta)))
        g = group[delta <= band]
        if len(g) < minimum:
            info['reject'] = 'sparse'
            continue
        lo, hi = (0.10, 0.90) if len(g) >= 10 else (0.0, 1.0)
        span, rise = np.diff(np.quantile([depth[g], height[g]], [lo, hi], axis=1), axis=0)[0]
        info.update(inliers=len(g), span_m=round(float(span), 3), height_m=round(float(rise), 3))
        if rise < min(0.20, 0.23 * tall):
            info['reject'] = 'short obstacle'
            continue
        if span > np.clip(0.85 * width, 0.16, 1.20):
            info['reject'] = 'spread'
            continue
        # Look for a continuous surface across both boundaries, even where
        # the visual mask does not match the object.
        sides = valid & (abs(depth - center) < 0.18) & (v >= box_top) & (v < box_bottom)
        margin = np.clip(0.7 * w, 0.06 * fx, 0.15 * fx)
        left = np.count_nonzero(sides & (u < box_left) & (u > box_left - margin))
        right = np.count_nonzero(sides & (u >= box_right) & (u < box_right + margin))
        if min(left, right) >= 4:
            info['reject'] = 'background plane'
            continue
        # Favour returns well inside the confirmed box and spanning its height.
        du = abs((u[g] - box_left) / w - 0.5)
        dv = abs((v[g] - box_top) / h - 0.5)
        support = np.mean(np.clip(1.0 - du - 0.5 * dv, 0.1, 1.0))
        score = float(len(g) * support * (0.5 + min(0.5, np.ptp(v[g]) / h)))
        info['score'] = round(score, 3)
        candidates.append((score, g, info))
    if not candidates:
        reasons = {layer.get('reject') for layer in layers}
        for reason in ('background plane', 'short obstacle', 'spread'):
            if reason in reasons:
                raise LayerError(reason)
        raise LayerError('sparse')
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, best, info = candidates[0]
    if len(candidates) > 1 and candidates[1][0] >= 0.75 * score:
        raise LayerError('ambiguous layers')
    # Do not look through a nearer coherent occluder to a denser layer.
    if any(len(group) >= 2 and depth[group[-1]] < depth[best[0]] - 0.12 for group in groups):
        raise LayerError('foreground occlusion')
    # A mask can hide an occluder of another colour. Check central raw
    # returns as well, excluding isolated noise and the box edges.
    near = valid & (depth < depth[best[0]] - 0.18) & (abs(u - (box_left + box_right) / 2) < 0.30 * w)
    near &= (v > box_top + 0.10 * h) & (v < box_bottom - 0.10 * h)
    depths = np.sort(depth[near])
    if len(depths) >= 3 and np.any(depths[2:] - depths[:-2] < 0.18):
        raise LayerError('foreground occlusion')
    info['selected'] = True
    if stats is not None:
        stats.update(
            selected_depth_m=round(float(np.median(depth[best])), 3),
            selected_points=len(best),
            rejected_points=len(ids) - len(best),
        )
    return best
