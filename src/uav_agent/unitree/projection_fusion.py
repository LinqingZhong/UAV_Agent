"""Go2 original RGB camera and deskewed lidar. Optional mask in image pixels."""

import base64
import math

import cv2
import numpy as np

from ..robot import SkillError
from .depth_layers import LayerError, select_surface

MIN_MATCHED_POINTS = 3
MAX_RGB_CLOUD_SKEW_MS = 100
MAX_POSE_CLOUD_SKEW_S = 0.350


def forward_cloud(packet, stats):
    # The sender selects x > 80 mm before rounding to signed millimetres.
    # Filter the quantized boundary per point, before any division by depth.
    raw = base64.b64decode(packet['xyz_mm'], validate=True)
    if len(raw) != packet['count'] * 8 or not raw:
        raise SkillError('invalid projection point count')
    points = np.frombuffer(raw, dtype='<i2').reshape(-1, 4)
    if np.any(points[:, 0] < 80):
        raise SkillError('forward points outside projection contract')
    valid = points[:, 0] > 80
    stats.update(input_points=len(points), filtered_points=int((~valid).sum()))
    if not valid.any():
        raise SkillError('no usable forward points')
    return points[valid].astype(np.float64) * 0.001


class WeakDepth(SkillError):
    """Visual support exists but depth cannot identify one target surface."""


class SparseDepth(WeakDepth):
    def __init__(self, count):
        self.count = count
        super().__init__(f'sparse returns: {count}')


class GroundContradiction(SkillError):
    """Dense floor evidence must not become a weak-depth navigation hint."""


def check_ground(u, v, height, inside, box, stats=None):
    box_left, box_top, box_right, box_bottom = box
    floor = inside & (np.abs(height) <= 0.10)
    count = int(floor.sum())
    total = int(inside.sum())
    if stats is not None:
        stats.update(ground_points=count, ground_conflict=False)
    # A few rays, an object base, or any elevated support are not a contradiction.
    if count < 12 or count < 0.9 * total or np.any(inside & (height > 0.12)):
        return
    x, y = (u[floor] - box_left) / (box_right - box_left), (v[floor] - box_top) / (box_bottom - box_top)
    cells = set(zip((3 * x).astype(int), (3 * y).astype(int)))
    if stats is not None:
        stats['ground_cells'] = len(cells)
    if len(cells) >= 5 and (1, 1) in cells and np.ptp(x) >= 0.4 and np.ptp(y) >= 0.4:
        if stats is not None:
            stats['ground_conflict'] = True
        raise GroundContradiction('distributed ground returns without elevated support')


def project_region(packet, box, *, stats=None):
    if (
        packet['source'] != 'go2_front'
        or packet['time_basis'] != 'receipt'
        or not 0 <= packet['skew_ms'] <= MAX_RGB_CLOUD_SKEW_MS
        or not packet['epoch']
    ):
        raise SkillError('RGB and lidar reception skew')
    pose = packet['pose']
    pose_delta = abs(pose['stamp_s'] - packet['cloud_stamp'])
    if stats is not None and math.isfinite(pose_delta):
        stats['pose_skew_ms'] = round(1000 * pose_delta, 2)
    if (
        pose['frame'].strip('/') != 'odom'
        or pose['child_frame'].strip('/') != 'base_link'
        or not pose_delta <= MAX_POSE_CLOUD_SKEW_S + 1e-6
    ):
        raise SkillError('invalid scan pose')
    cloud = forward_cloud(packet, {} if stats is None else stats)
    rgb = cv2.imdecode(np.frombuffer(base64.b64decode(packet['jpeg']), np.uint8), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape[:2] != (1080, 1920):
        raise SkillError('invalid projection frame')
    box_left, box_top, box_right, box_bottom = np.rint(np.array(box) * [1.92, 1.08, 1.92, 1.08]).astype(int)
    if not (0 <= box_left < box_right <= 1920 and 0 <= box_top < box_bottom <= 1080):
        raise SkillError('bad detection box')
    x, y, z, height = cloud.T
    a, c = -y / x, -z / x
    r2 = a * a + c * c
    f = 1100 * (1 - 0.12 * r2 + 0.025 * r2 * r2)
    u, v = np.rint(965 + a * f).astype(int), np.rint(525 + c * f).astype(int)
    inside = (u >= box_left) & (u < box_right) & (v >= box_top) & (v < box_bottom)
    valid = (height > 0.12) & (r2 < 1.4)
    keep = inside & valid
    if stats is not None:
        stats.update(
            in_box=int(inside.sum()),
            above_floor=int((inside & (height > 0.12)).sum()),
            projection_valid=int(keep.sum()),
        )
    check_ground(u, v, height, inside & (r2 < 1.4), (box_left, box_top, box_right, box_bottom), stats)
    return cloud, rgb, (box_left, box_top, box_right, box_bottom), u, v, valid, keep


def projected_fix(packet, box, *, mask_provider=None, anchor_provider=None, stats=None):
    """Locate a confirmed 0..1000 box in odom. Optional mask uses original RGB image pixels."""
    cloud, rgb, (box_left, box_top, box_right, box_bottom), u, v, valid, keep = project_region(
        packet, box, stats=stats
    )
    pose = packet['pose']
    x, _, _, height = cloud.T
    ids = np.flatnonzero(keep)
    if mask_provider is not None:
        mask = mask_provider(rgb, (box_left, box_top, box_right, box_bottom))
        if mask.shape != rgb.shape[:2]:
            raise SkillError('invalid visual mask')
        ids = ids[mask[v[ids], u[ids]] > 0]
    if stats is not None:
        stats.update(matched_points=len(ids))
        if len(ids):
            stats.update(
                depth_span_m=round(float(np.ptp(x[ids])), 3),
                height_span_m=round(float(np.ptp(height[ids])), 3),
            )
    matched = np.zeros(len(x), dtype=bool)
    matched[ids] = True
    try:
        ids = select_surface(
            x,
            height,
            u,
            v,
            (box_left, box_top, box_right, box_bottom),
            (1100.0, 1100.0),
            valid,
            matched,
            minimum=MIN_MATCHED_POINTS,
            stats=stats,
        )
    except LayerError as exc:
        if str(exc) == 'background plane':
            raise SkillError(str(exc)) from exc
        if str(exc) == 'sparse':
            raise SparseDepth(len(ids)) from exc
        raise WeakDepth(str(exc)) from exc
    from robot_sdk.unitree.fusion_feed import rotation

    xyz = cloud[ids, :3] + np.asarray(packet['camera_xyz'])
    world = xyz @ rotation(pose['orientation_xyzw']).T + pose['position']
    if anchor_provider is not None:
        world = anchor_provider(world, height[ids], stats)
    xy = np.median(world[:, :2], axis=0)
    return tuple(map(float, xy)), int(len(ids))
