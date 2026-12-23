"""Remove measured returns inside Go2 collision solids at acquisition time.

Dimensions: Unitree's go2_description.urdf in unitreerobotics/unitree_ros.
These are physical solids, never the navigation clearance or a reachable-leg box.
No historical voxel or free-space ray is manufactured by this filter.
"""

import math
import threading
from bisect import bisect_left

import numpy as np


def rotation(axis, angle):
    if np.ndim(angle):
        angles = np.asarray(angle)
        c, s = np.cos(angles), np.sin(angles)
        result = np.zeros(angles.shape + (3, 3))
        i, j = (axis + 1) % 3, (axis + 2) % 3
        result[..., axis, axis] = 1
        result[..., i, i] = result[..., j, j] = c
        result[..., i, j], result[..., j, i] = -s, s
        return result
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quaternion_matrix(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or not 0.95 <= q @ q <= 1.05:
        raise ValueError('invalid body orientation')
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def joint_pose(stamp, poses, samples, *, offsets=None):
    """Align the two source clocks using their minimum observed receive delay.

    LowState.tick is milliseconds since boot; LiDAR odometry uses sensor seconds.
    Receive-time nearest neighbours are wrong when cloud/odom callbacks queue.
    Keep the model disabled until both clocks have a recent baseline and a tight
    bracketing pair. A reset or missing joint sample cannot grant a removal.
    """
    if len(poses) < 10 or len(samples) < 6:
        return None
    if poses[-1][0] - poses[0][0] < 0.25 or samples[-1][0] - samples[0][0] < 0.25:
        return None
    odom_offset, joint_offset = offsets or _offsets(poses, samples)
    wanted = stamp - odom_offset + joint_offset
    for a, b in _pairs(samples, wanted):
        if a[0] <= wanted <= b[0] and 0 < b[0] - a[0] <= 0.075:
            t = (wanted - a[0]) / (b[0] - a[0])
            qa, qb = np.asarray(a[2]), np.asarray(b[2])
            if qa.shape != (12,) or qb.shape != (12,) or np.max(abs(qb - qa)) > 0.35:
                return None
            q = (1 - t) * qa + t * qb
            if not np.isfinite(q).all():
                return None
            return q, dict(pair_span_s=b[0] - a[0], tick_s=wanted, basis='source-clock interpolation')
    return None


def _offsets(poses, samples):
    return tuple(max(a[0] - a[1] for a in rows) for rows in (poses, samples))


def _pairs(rows, stamp):
    # Both histories are monotone within one epoch. At an exact sample
    # either neighbouring pair may be valid (e.g. after a missed packet).
    right = bisect_left(rows, (stamp,))
    if 0 < right < len(rows):
        yield rows[right - 1], rows[right]
    if right + 1 < len(rows) and rows[right][0] == stamp:
        yield rows[right], rows[right + 1]


def collision_mask(body_points, joints):
    """Exact box/cylinder/sphere containment, with at most 5 mm surface tolerance."""
    p = np.asarray(body_points, dtype=float)
    if p.ndim != 3:
        p = p.reshape(-1, 3)
    # One rotation/solid call across all sampled times. The time dimension
    # stays separate until the final union of endpoint classifications.
    batch = p.shape[:-2]
    mask = np.zeros(p.shape[:-1], dtype=bool)
    q = np.asarray(joints, dtype=float)
    if q.shape != batch + (12,):
        return mask
    valid = np.isfinite(q).all(axis=-1)
    q = q.reshape(batch + (4, 3))
    valid &= (
        (abs(q[..., 0]) <= 1.06)
        & (q[..., 1] >= -1.58)
        & (q[..., 1] <= 3.50)
        & (q[..., 2] >= -2.73)
        & (q[..., 2] <= -0.83)
    ).all(axis=-1)
    if not valid.any():
        return mask
    if not valid.all():
        q = np.where(valid[..., None, None], q, 0.0)
    tolerance = 0.005

    def solid(origin, attitude, shape, size):
        v = (p - origin[..., None, :]) @ attitude
        if shape == 'box':
            inside = (abs(v) <= np.asarray(size) / 2 + tolerance).all(axis=-1)
        elif shape == 'sphere':
            inside = np.einsum('...j,...j->...', v, v) <= (size[0] + tolerance) ** 2
        else:
            inside = (v[..., 0] ** 2 + v[..., 1] ** 2 <= (size[0] + tolerance) ** 2) & (
                abs(v[..., 2]) <= size[1] / 2 + tolerance
            )
        mask[:] |= inside

    identity = np.eye(3)
    solid(np.zeros(3), identity, 'box', (0.3762, 0.0935, 0.114))
    solid(np.array([0.285, 0, 0.01]), identity, 'cylinder', (0.05, 0.09))
    solid(np.array([0.293, 0, -0.06]), identity, 'sphere', (0.047,))
    # The SDK motor order is FR, FL, RR, RL.
    for leg, front, side, left_front in zip(
        range(4), (1, 1, -1, -1), (-1, 1, -1, 1), (False, True, False, False)
    ):
        angles = q[..., leg, :]
        hip = np.array([front * 0.1934, side * 0.0465, 0])
        rh = rotation(0, angles[..., 0])
        solid(hip + rh @ [0, side * 0.08, 0], rh @ rotation(0, math.pi / 2), 'cylinder', (0.046, 0.04))
        thigh = hip + rh @ [0, side * 0.0955, 0]
        rt = rh @ rotation(1, angles[..., 1])
        solid(thigh + rt @ [0, 0, -0.1065], rt @ rotation(1, math.pi / 2), 'box', (0.213, 0.0245, 0.034))
        calf = thigh + rt @ [0, 0, -0.213]
        rc = rt @ rotation(1, angles[..., 2])
        solid(
            calf + rc @ [0.008 if left_front else 0.010, 0, -0.06],
            rc @ rotation(1, -0.21 if left_front else -0.20),
            'cylinder',
            (0.012 if left_front else 0.013, 0.12),
        )
        lower = calf + rc @ [0.02, 0, -0.148]
        rl = rc @ rotation(1, 0.05)
        solid(lower, rl, 'cylinder', (0.011, 0.065))
        solid(lower + rl @ [-0.01, 0, -0.04], rl @ rotation(1, 0.48), 'cylinder', (0.0155, 0.030))
        solid(calf + rc @ [-0.002, 0, -0.213], rc, 'sphere', (0.022,))
    return mask & valid[..., None]


def body_pose(stamp, poses, attitudes, *, orientations=None):
    """Interpolate the full registered body pose without crossing a frame reset."""
    if orientations is None:
        orientations = {a[0]: a for a in attitudes}
    for a, b in _pairs(poses, stamp):
        if not a[0] <= stamp <= b[0] or not 0 < b[0] - a[0] <= 0.030 or a[2] != b[2]:
            continue
        qa, qb = orientations.get(a[0]), orientations.get(b[0])
        if not qa or not qb or qa[2:] != ('base_link', a[2]) or qb[2:] != ('base_link', b[2]):
            return None
        t = (stamp - a[0]) / (b[0] - a[0])
        q0, q1 = np.asarray(qa[1]), np.asarray(qb[1])
        if q0 @ q1 < 0:
            q1 = -q1
        quaternion = (1 - t) * q0 + t * q1
        norm = np.linalg.norm(quaternion)
        if not 0.95 <= norm <= 1.05:
            return None
        return (1 - t) * np.asarray(a[3]) + t * np.asarray(b[3]), quaternion / norm
    return None


def swept_model(stamp, period, poses, attitudes, samples):
    """Bound unknown per-point acquisition times by one measured frame period.

    Go2 cloud_deskewed exposes XYZ/intensity but no per-point times. A leg can
    move substantially during one frame, even when the body is deskewed. Test
    actual collision solids at known poses throughout that short interval;
    never replace them with the body's full footprint or a leg reach box.
    """
    if period is None or not 0.020 <= period <= 0.080 or not poses or not samples:
        return None
    begin, end = stamp - period, stamp + period
    if begin < poses[0][0] or end > poses[-1][0]:
        return None
    offsets = _offsets(poses, samples)
    if begin - offsets[0] + offsets[1] < samples[0][0] or end - offsets[0] + offsets[1] > samples[-1][0]:
        return None
    orientations = {a[0]: a for a in attitudes}
    result = []
    for when in np.linspace(begin, end, 17):
        body = body_pose(float(when), poses, attitudes, orientations=orientations)
        joint = joint_pose(float(when), poses, samples, offsets=offsets)
        if body is None or joint is None:
            return None
        result.append((float(when), body[0], body[1], joint[0]))
    return result


def window_failure(stamp, period, poses, attitudes, samples):
    """Explain a failed reconstruction while its bracketing samples still exist."""
    if period is None or not 0.020 <= period <= 0.080:
        return dict(reason='invalid scan period')
    if not poses or not samples:
        return dict(reason='missing history')
    offsets = _offsets(poses, samples)
    for when in np.linspace(stamp - period, stamp + period, 17):
        when = float(when)
        if body_pose(when, poses, attitudes) is None:
            pair = next(_pairs(poses, when), None)
            return dict(
                reason='body pose unavailable', stamp_s=when, span_s=pair[1][0] - pair[0][0] if pair else None
            )
        if joint_pose(when, poses, samples, offsets=offsets) is None:
            pair = next(_pairs(samples, when - offsets[0] + offsets[1]), None)
            result = dict(reason='joint pose unavailable', stamp_s=when)
            if pair:
                a, b = pair
                result['span_s'] = b[0] - a[0]
                if len(a[2]) == len(b[2]) == 12:
                    delta = float(np.max(abs(np.asarray(a[2]) - b[2])))
                    result['max_delta_rad'] = delta if math.isfinite(delta) else None
            return result
    return dict(reason='invalid model')


def filter_swept_returns(points, model):
    """An endpoint inside a measured self solid at any allowed instant is excluded."""
    points = np.asarray(points)
    keep = np.ones(len(points), dtype=bool)
    if len(points) and model:
        positions = np.asarray([sample[1] for sample in model])
        # Cheap enclosing sphere first, then apply the exact per-pose cutoff.
        center = positions[len(model) // 2]
        radius = 0.65 + np.linalg.norm(positions - center, axis=1).max() + 1e-9
        indices = np.flatnonzero(np.linalg.norm(points - center, axis=1) <= radius)
        if len(indices):
            relative = points[indices] - positions[:, None, :]
            nearby = np.linalg.norm(relative, axis=-1) <= 0.65
            matrices = np.asarray([quaternion_matrix(sample[2]) for sample in model])
            joints = np.asarray([sample[3] for sample in model])
            inside = collision_mask(relative @ matrices, joints)
            keep[indices] = ~(inside & nearby).any(axis=0)
    return points[keep], points[~keep]


class PendingSelfReturns:
    """Quarantine unknown endpoints until the original window can be classified.

    A later empty/far frame is not evidence that an earlier near-body object
    disappeared. Only a complete model for that original observation can
    release the pause. Preserve external returns as hit-only evidence; those
    under the chassis and localization changes still require inspection.
    """

    def __init__(self):
        self.frames = []
        self.error = None
        self.resolved = 0
        self.external = []
        self.inspection_points = []
        self.failure = None
        self.lock = threading.Lock()

    def add(self, epoch, stamp, period, points):
        with self.lock:
            if self.error or any(a[1] == stamp and a[0] == epoch for a in self.frames):
                return
            if len(self.frames) >= 64:
                self.error = 'unclassified near-body observations exceeded the buffer; inspection required'
                return
            self.frames.append((epoch, stamp, period, np.asarray(points).copy()))

    def resolve(self, epoch, poses, attitudes, joints):
        with self.lock:
            if self.error:
                return
            self.external = [hit for hit in self.external if hit['epoch'] == epoch]
            pending = []
            for index, (frame_epoch, stamp, period, points) in enumerate(self.frames):
                if index >= 4:
                    pending.extend(self.frames[index:])
                    break
                if frame_epoch != epoch:
                    self.error = (
                        'localization changed with unclassified near-body returns; inspection required'
                    )
                    return
                model = swept_model(stamp, period, poses, attitudes, joints)
                if model is None:
                    if not self.failure or self.failure['source_stamp_s'] != stamp:
                        self.failure = dict(
                            source_stamp_s=stamp, **window_failure(stamp, period, poses, attitudes, joints)
                        )
                    if period is None or (poses and poses[0][0] > stamp - period):
                        self.inspection_points = points.tolist()
                        self.error = 'original near-body pose window unavailable; inspection required'
                        return
                    pending.append((frame_epoch, stamp, period, points))
                    continue
                external, _ = filter_swept_returns(points, model)
                if len(external):
                    inside = np.zeros(len(external), dtype=bool)
                    for _, position, quaternion, _ in model:
                        matrix = quaternion_matrix(quaternion)
                        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
                        inside |= self._underbody(external, position, yaw)
                    if poses:
                        inside |= self._underbody(external, poses[-1][3], poses[-1][4])
                    if inside.any():
                        self.inspection_points = external[inside].tolist()
                        self.error = 'late external returns under the chassis; inspection required'
                        return
                    # Carry each original world hit across consumer polling.
                    # It must never generate a ray from the new sensor pose.
                    _, position, quaternion, _ = model[len(model) // 2]
                    matrix = quaternion_matrix(quaternion)
                    self.external.append(
                        dict(
                            epoch=epoch,
                            stamp_s=stamp,
                            position=list(map(float, position)),
                            heading=math.atan2(matrix[1, 0], matrix[0, 0]),
                            points=external.tolist(),
                        )
                    )
                else:
                    self.resolved += 1
            self.frames = pending
            if not pending:
                self.failure = None

    @staticmethod
    def _underbody(points, position, yaw):
        dx, dy = (points[:, :2] - position[:2]).T
        c, s = math.cos(yaw), math.sin(yaw)
        return (abs(dx * c + dy * s) <= 0.35) & (abs(-dx * s + dy * c) <= 0.155)

    def published_hits(self, epoch, stamp):
        with self.lock:
            for hit in self.external:
                hit.setdefault('published_s', stamp)
            self.external = [
                hit for hit in self.external if hit['epoch'] == epoch and stamp - hit['published_s'] <= 6.0
            ]
            return list(self.external)

    def snapshot(self):
        with self.lock:
            return dict(
                pending_frames=len(self.frames),
                resolved_self_frames=self.resolved,
                error=self.error,
                pending_samples=self.frames[0][3][:10].tolist() if self.frames else [],
                pending_stamp_s=self.frames[0][1] if self.frames else None,
                window_failure=self.failure,
                inspection_points=self.inspection_points[:10],
            )
