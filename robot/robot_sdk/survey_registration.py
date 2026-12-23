"""Console-side coarse-to-fine registration in the saved map's gravity-aligned frame."""

from __future__ import annotations

import math
import os
import time

import numpy as np

from .survey_map import cell_keys

FEATURE_M = 0.20
MATCH_M = 0.20
MIN_FITNESS = 0.55
MAX_RMSE_M = 0.12
MIN_XY_SUPPORT = 0.045


class GroundViews:
    """Recent Go2 viewpoints for proposing, never approving, an alignment."""

    def __init__(self):
        self.views = []

    def proposal(self, scan, points):
        other = []
        for view, cloud in self.views:
            if view.context != scan.context or not 0 < scan.stamp - view.stamp <= 12:
                continue
            distance = math.dist(scan.position, view.position)
            turn = abs(math.remainder(scan.heading - view.heading, math.tau))
            if distance <= 2.5 and (distance >= 0.35 or turn >= math.radians(25)):
                other.append((view, cloud))
        self.views = [*other[-3:], (scan, points)]
        if len(self.views) == 1:
            return points
        # Keep the newest return from each voxel. Repeated floor samples
        # from stationary viewpoints should not dominate the proposal.
        joined = np.concatenate([cloud for _, cloud in reversed(self.views)])
        _, ids = np.unique(cell_keys(joined, 0.05), axis=0, return_index=True)
        return joined[ids]


def xy_support(normals):
    horizontal = normals[:, :2]
    return float(np.linalg.eigvalsh(horizontal.T @ horizontal / len(normals))[0])


def apply(transform, points):
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


def inverse(transform, point):
    return transform[:3, :3].T @ (np.asarray(point) - transform[:3, 3])


def heading(transform):
    return math.atan2(transform[1, 0], transform[0, 0])


class Registrar:
    def __init__(self, points, *, free=None, ground=False):
        self.points = np.asarray(points)
        self.ground = ground
        self.free = free - frozenset(map(tuple, cell_keys(self.points))) if free else frozenset()
        self._tiles = None
        self.o3d = None

    def _load(self):
        if self.o3d is not None:
            return
        # The console runs several I/O threads and localizer jobs at the same time.
        os.environ.setdefault('OMP_NUM_THREADS', '2')
        try:
            import open3d as o3d
        except ImportError as exc:
            raise ValueError('控制台缺少 Open3D，请安装 survey 依赖') from exc
        self.o3d = o3d
        self.registration = o3d.pipelines.registration

    def cloud(self, points, spacing, normals=False):
        cloud = self.o3d.geometry.PointCloud(self.o3d.utility.Vector3dVector(np.asarray(points, dtype=float)))
        cloud = cloud.voxel_down_sample(spacing)
        if normals and len(cloud.points):
            cloud.estimate_normals(self.o3d.geometry.KDTreeSearchParamHybrid(radius=2.5 * spacing, max_nn=30))
            cloud.orient_normals_to_align_with_direction()
        return cloud

    def features(self, points):
        cloud = self.cloud(points, FEATURE_M, normals=True)
        if len(cloud.points) < 75:
            return None
        feature = self.registration.compute_fpfh_feature(
            cloud, self.o3d.geometry.KDTreeSearchParamHybrid(radius=5 * FEATURE_M, max_nn=100)
        )
        return cloud, feature

    def tiles(self, deadline=None):
        if self._tiles is None:
            xy = self.points[:, :2]
            stride, radius = 3.0, 3.8
            keys = np.floor(xy / stride).astype(int)
            order = np.lexsort((keys[:, 1], keys[:, 0]))
            cells, starts = np.unique(keys[order], axis=0, return_index=True)
            if len(cells) > 500:
                raise ValueError('地图覆盖范围超过自动重定位的分块容量')
            buckets = {
                tuple(cell): self.points[indices] for cell, indices in zip(cells, np.split(order, starts[1:]))
            }
            tiles = []
            for x, y in buckets:
                self.check_deadline(deadline)
                center = (np.asarray((x, y)) + 0.5) * stride
                neighborhood = np.concatenate(
                    [
                        buckets[x + dx, y + dy]
                        for dx in range(-1, 2)
                        for dy in range(-1, 2)
                        if (x + dx, y + dy) in buckets
                    ]
                )
                mask = np.max(np.abs(neighborhood[:, :2] - center), axis=1) <= radius
                features = self.features(neighborhood[mask])
                if features is not None:
                    tiles.append(features)
            self._tiles = tiles
        return self._tiles

    def local_target(self, center, radius):
        keep = np.max(np.abs(self.points - center), axis=1) <= radius
        return self.cloud(self.points[keep], 0.12, normals=True)

    @staticmethod
    def gravity_aligned(transform, center):
        yaw = heading(transform)
        c, s = math.cos(yaw), math.sin(yaw)
        aligned = np.eye(4)
        aligned[:3, :3] = ((c, -s, 0), (s, c, 0), (0, 0, 1))
        aligned[:3, 3] = apply(transform, center) - aligned[:3, :3] @ center
        return aligned

    @staticmethod
    def acceptable(result):
        return result.fitness >= MIN_FITNESS and result.inlier_rmse <= MAX_RMSE_M

    @staticmethod
    def structure_matches(source, target, matches):
        """Flat indoor ground scans need spatially distributed matches above the floor."""
        raised = source[:, 2] > np.quantile(source[:, 2], 0.10) + 0.16
        mapped = target[:, 2] > np.quantile(target[:, 2], 0.10) + 0.16
        pairs = matches[raised[matches[:, 0]] & mapped[matches[:, 1]]]
        if len(pairs) < max(24, 0.40 * np.count_nonzero(raised)):
            return False
        spread = np.ptp(target[np.unique(pairs[:, 1]), :2], axis=0)
        return np.linalg.norm(spread) >= 0.8

    def refine(self, points, initial, *, max_shift=None):
        center = np.median(points, axis=0)
        nearby = np.linalg.norm(points - center, axis=1) <= 7.0
        source = self.cloud(points[nearby], 0.12)
        target = self.local_target(apply(initial, center), 8.0)
        if min(len(source.points), len(target.points)) < 100:
            return None
        solve = self.registration.registration_icp(
            source,
            target,
            0.30,
            initial,
            self.registration.TransformationEstimationPointToPlane(),
            self.registration.ICPConvergenceCriteria(max_iteration=35),
        )
        if not np.isfinite(solve.transformation).all() or solve.transformation[2, 2] < 0.97:
            return None
        transform = self.gravity_aligned(solve.transformation, center)
        if max_shift is not None:
            shift = np.linalg.norm(apply(transform, center) - apply(initial, center))
            turn = abs(math.remainder(heading(transform) - heading(initial), math.tau))
            if shift > max_shift or turn > math.radians(7):
                return None
            # Navigation retains the original alignment. Measure the quality of that exact transform.
            transform = initial
        score = self.registration.evaluate_registration(source, target, MATCH_M, transform)
        if not self.acceptable(score):
            return None
        matches = np.asarray(score.correspondence_set)
        if self.ground and not self.structure_matches(
            np.asarray(source.points), np.asarray(target.points), matches
        ):
            return None
        normals = np.asarray(target.normals)[matches[:, 1]]
        # Reject a single wall or a straight corridor with no constraint along its axis.
        if xy_support(normals) < MIN_XY_SUPPORT or np.mean(normals[:, 2] ** 2) < 0.035:
            return None
        return transform, score.fitness - score.inlier_rmse

    def verify(self, points, transform):
        return self.refine(points, transform, max_shift=0.18) is not None

    def diagnostics(self, points, transform):
        """Report scan-to-map residuals; these are not absolute positioning accuracy."""
        self._load()
        center = np.median(points, axis=0)
        source = self.cloud(points, 0.12)
        target = self.local_target(apply(transform, center), 8.0)
        result = self.registration.evaluate_registration(source, target, MATCH_M, transform)
        result_info = dict(
            fitness=float(result.fitness),
            inlier_rmse_m=float(result.inlier_rmse),
            matched_points=len(result.correspondence_set),
            scan_points=len(source.points),
        )
        if self.ground and result_info['matched_points']:
            normals = np.asarray(target.normals)[np.asarray(result.correspondence_set)[:, 1]]
            result_info.update(xy_support=xy_support(normals), min_xy_support=MIN_XY_SUPPORT)
        return result_info

    @staticmethod
    def check_deadline(deadline):
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError('map registration exceeded its time budget')

    def _empty_cell_conflicts(self, points, transform):
        if not self.free:
            return 0, 0.0
        keys = np.unique(cell_keys(apply(transform, points)), axis=0)
        if len(keys) < 100:
            return 0, 0.0
        # Only count returns deep inside confidently empty space, away from voxel boundaries.
        conflicts = sum(
            (x, y, z) in self.free
            and all(
                neighbor in self.free
                for neighbor in (
                    (x + 1, y, z),
                    (x - 1, y, z),
                    (x, y + 1, z),
                    (x, y - 1, z),
                    (x, y, z + 1),
                    (x, y, z - 1),
                )
            )
            for x, y, z in keys
        )
        return conflicts, conflicts / len(keys)

    def _select_candidate(self, scored, points, center):
        if not scored:
            return None, '当前扫描与地图重叠不足'
        scored.sort(key=lambda item: item[1], reverse=True)
        best, score = scored[0]
        best_conflict_rate = None
        for other, other_score in scored[1:]:
            distance = np.linalg.norm(apply(best, center) - apply(other, center))
            angle = abs(math.remainder(heading(best) - heading(other), math.tau))
            if (distance > 0.35 or angle > math.radians(12)) and score - other_score < 0.08:
                if best_conflict_rate is None:
                    _, best_conflict_rate = self._empty_cell_conflicts(points, best)
                count, other_rate = self._empty_cell_conflicts(points, other)
                if best_conflict_rate > 0.02 or count < 20 or other_rate < 0.06:
                    return None, '地图中有多个相似位置，等待更多观测'
        return best, ''

    def locate(self, points, *, deadline=None):
        deadline = time.monotonic() + 30 if deadline is None else deadline
        self.check_deadline(deadline)
        self._load()
        center = np.median(points, axis=0)
        local = points[np.linalg.norm(points - center, axis=1) <= 5.0]
        query = self.features(local)
        if query is None:
            return None, '雷达扫描特征不足'
        source, feature = query
        reg = self.registration
        scored = []
        for tile, descriptor in self.tiles(deadline):
            for _ in range(2):
                self.check_deadline(deadline)
                proposal = reg.registration_ransac_based_on_feature_matching(
                    source,
                    tile,
                    feature,
                    descriptor,
                    True,
                    0.30,
                    reg.TransformationEstimationPointToPoint(False),
                    3,
                    [
                        reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                        reg.CorrespondenceCheckerBasedOnDistance(0.30),
                    ],
                    reg.RANSACConvergenceCriteria(12000, 0.999),
                )
                if proposal.fitness < 0.22 or proposal.transformation[2, 2] < 0.97:
                    continue
                candidate = self.refine(points, self.gravity_aligned(proposal.transformation, center))
                if candidate is not None:
                    scored.append(candidate)
        if not scored and self.ground:
            # Explain why waiting at the same wall for more frames cannot
            # resolve the along-wall displacement. Never lower admission limits.
            normals = np.asarray(self.cloud(local, 0.12, normals=True).normals)
            if len(normals) and xy_support(normals) < MIN_XY_SUPPORT:
                return None, '沿墙方向定位约束不足，需要观察墙角、立柱或其他不同朝向的表面'
        return self._select_candidate(scored, local, center)
