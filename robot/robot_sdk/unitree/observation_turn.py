"""One stationary observation turn, serialized by Routes with translation jobs."""

import math
import time

import numpy as np


def pose(sample):
    if (
        not sample
        or not 0 <= sample['received_age_s'] < 0.3
        or sample['frame'].strip('/') != 'odom'
        or sample['child_frame'].strip('/') != 'base_link'
    ):
        raise RuntimeError('turn requires fresh odometry')
    x, y, z, w = sample['orientation_xyzw']
    p = sample['position']
    if (
        sample['stamp_s'] <= 0
        or not all(math.isfinite(v) for v in (*p, x, y, z, w, sample['stamp_s']))
        or abs(math.hypot(x, y, z, w) - 1) > 0.01
    ):
        raise RuntimeError('invalid turn pose')
    return p, math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def floor_only(scan, position, radius):
    """Verify the low layer against raw returns from this exact map snapshot."""
    points = scan.get('turn_points')
    if points is None or not len(points):
        return False
    x, y, z = position
    delta = points[:, :2] - (x, y)
    local = points[np.linalg.norm(delta, axis=1) < radius]
    if len(local) < 60:
        return False
    floor = float(np.median(local[:, 2]))
    if not math.isfinite(floor) or abs(floor) > 0.04 or not 0.22 <= z - floor <= 0.38:
        return False
    # Broad, consistent support is required. Sparse or sloping data keep the voxel veto.
    support = local[np.abs(local[:, 2] - floor) <= 0.025]
    if len(support) < 0.75 * len(local):
        return False
    for axis, origin in enumerate((x, y)):
        if not (np.any(support[:, axis] < origin - 0.10) and np.any(support[:, axis] > origin + 0.10)):
            return False
    # Include returns rounded into a swept cell even when their coordinates
    # lie just beyond its centre. One elevated return still blocks the turn.
    voxel = scan['voxel_m']
    centers = (np.floor(points[:, :2] / voxel) + 0.5) * voxel
    near = (np.linalg.norm(centers - (x, y), axis=1) < radius) | (np.linalg.norm(delta, axis=1) < radius)
    return not np.any(near & (points[:, 2] > floor + 0.035) & (points[:, 2] <= z + 0.35 + voxel / 2))


def check_sweep(scan, position):
    if (
        scan.get('status') != 'ready'
        or scan.get('frame_id') != 'odom'
        or not scan.get('occupied')
        or not scan.get('epoch')
        or not 0 < scan.get('voxel_m', 0) <= 0.3
    ):
        raise RuntimeError('turn requires a fresh obstacle map')
    x, y, z = position
    # Include the half-diagonal of a voxel in the swept radius.
    radius = 0.48 + scan['voxel_m'] / math.sqrt(2)
    hits = [
        h for a, b, h in scan['occupied'] if z - 0.20 <= h <= z + 0.35 and math.hypot(a - x, b - y) < radius
    ]
    if hits and (max(hits) > scan['voxel_m'] / 2 + 0.0001 or not floor_only(scan, position, radius)):
        raise RuntimeError('insufficient clearance for observation turn')


class TurnRate:
    """Aim inside the acceptance band so noise cannot toggle stop/turn."""

    ACCEPT = math.radians(5)
    AIM = math.radians(3.5)

    def __init__(self, *, search=False):
        # Search verifies the actual view within 8 degrees. Keep a small
        # reserve for settling. Precision turns retain their original bands.
        self.search = search
        self.accept = math.radians(7.5) if search else self.ACCEPT
        self.aim = math.radians(7) if search else self.AIM
        self.anchor = None
        self.best = None
        self.boost_until = 0.0

    def command(self, error, stamp):
        # Already aligned? Don't move. Once correcting, brake further inside
        # the band. A sign change in tolerance also brakes without reversing.
        magnitude = abs(error)
        if magnitude <= self.accept and (
            self.anchor is None or magnitude <= self.aim or error * self.anchor[0] <= 0
        ):
            self.anchor = None
            return 0.0
        # Keep progress separate from the rate boost. Brief dips below 5 deg
        # must not restart the watchdog every time the chassis rocks back.
        if magnitude > math.radians(12):
            self.best = None
        elif self.best is None or magnitude <= self.best[0] - math.radians(0.5):
            self.best = (magnitude, stamp)
        elif stamp - self.best[1] >= 3.0:
            if magnitude <= self.accept:
                self.anchor = None
                return 0.0
            raise RuntimeError('observation turn stalled near target')
        if self.anchor is None or self.anchor[0] * error <= 0 or magnitude > math.radians(12):
            self.anchor = (error, stamp)
            self.boost_until = stamp
        elif stamp >= self.boost_until:
            if abs(self.anchor[0] - error) >= math.radians(1):
                self.anchor = (error, stamp)
            elif stamp - self.anchor[1] >= 0.6:
                # A single 50 ms kick can fall straight back into the chassis
                # deadband. Keep the existing breakaway rate briefly, checking
                # the stop condition, direction and safety inputs every tick.
                self.boost_until = stamp + 0.35
                self.anchor = (error, stamp)
        # Stay above the low-rate dead zone until the search brake point.
        rate = min(0.45, max(0.22 if self.search else 0.12, magnitude * 1.3))
        if stamp < self.boost_until:
            rate = max(rate, 0.24)
        return math.copysign(rate, error)


def align(routes, job):
    target = job.params['observe_yaw_rad']
    anchor = job.params['points'][0]
    deadline = time.monotonic() + 13.0
    settled = epoch = last_stamp = None
    checked = 0.0
    original = job.params.get('search_anchor')
    sweep_rate = job.params.get('sweep_rate_rad_s')
    initial_yaw = None
    controller = TurnRate(search=original is not None)
    with routes.changed:
        job.phase, job.current_waypoint = 'aligning', 0
    while not job.cancel.is_set():
        now = time.monotonic()
        if now > deadline:
            raise RuntimeError('observation turn timed out')
        if now - checked >= 0.2:
            scan = getattr(routes.lidar, 'read_turn', routes.lidar.read)()
            check_sweep(scan, anchor)
            if epoch is not None and epoch != scan['epoch']:
                raise RuntimeError('turn map epoch changed')
            epoch, checked = scan['epoch'], now
        with routes.changed:
            if job.cancel.is_set():
                break
            drive = routes.drive
            reason = drive.reason()
            if reason or drive.lease_epoch != job.drive_epoch or time.monotonic() - checked > 0.4:
                raise RuntimeError(reason or 'turn lease or map expired')
            odom = routes.backend.odometry()
            p, yaw = pose(odom)
            if math.dist(p, anchor) > 0.12 or (last_stamp is not None and odom['stamp_s'] < last_stamp):
                raise RuntimeError('turn position drift or odometry reset')
            if original is not None and math.dist(p, original) > 0.12:
                raise RuntimeError('cumulative observation turn drift exceeds 12 cm')
            if abs(odom['stamp_s'] - scan['stamp_s']) > 0.5:
                raise RuntimeError('turn map and odometry out of sync')
            error = math.remainder(target - yaw, 2 * math.pi)
            if sweep_rate is not None:
                if initial_yaw is None:
                    initial_yaw = yaw
                    if abs(error) > math.radians(125):
                        raise RuntimeError('search sweep exceeds angle limit')
                # A rolling checkpoint replaces the stationary split. Keep 2 cm
                # in reserve and never resume a sweep once braking is requested.
                swept = abs(math.remainder(yaw - initial_yaw, math.tau))
                drift = math.dist(p, original)
                if drift >= 0.10 or (swept >= math.radians(55) and drift * (1 + abs(error) / swept) >= 0.10):
                    job.sweep_stop = job.sweep_stop or 'drift_margin'
                if job.sweep_stop:
                    if job.sweep_yaw is None or abs(
                        math.remainder(yaw - job.sweep_yaw, math.tau)
                    ) > math.radians(2):
                        job.sweep_yaw, settled = yaw, None
                    rate = 0.0
                else:
                    rate = max(-sweep_rate, min(sweep_rate, controller.command(error, odom['stamp_s'])))
            else:
                rate = controller.command(error, odom['stamp_s'])
            if not rate:
                drive.stop()
                if settled is None:
                    settled = odom['stamp_s']
                elif odom['stamp_s'] - settled >= 0.35:
                    if sweep_rate is not None:
                        # Close the brake-request window before releasing the job lock.
                        job.phase = 'settled'
                    return 4, []
            else:
                settled = None
                drive.turn(rate)
            last_stamp = odom['stamp_s']
        job.cancel.wait(0.05)
    return 5, [0]
