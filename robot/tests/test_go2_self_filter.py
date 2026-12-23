"""Self endpoints must not become world obstacles or free-space rays."""

import math
import threading
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from robot_sdk.go2.hardware import Telemetry, local_returns, registered_ray_origin, requires_body_window
from robot_sdk.go2.navigation import GroundGrid
from robot_sdk.go2.self_filter import (
    PendingSelfReturns,
    collision_mask,
    filter_swept_returns,
    joint_pose,
    quaternion_matrix,
    rotation,
    swept_model,
)

JOINTS = np.tile([0.0, 0.7, -1.5], 4)


def filter_returns(points, position, quaternion, joints):
    """Single-pose reference for testing the batched swept model."""
    points = np.asarray(points)
    relative = points - position
    removed = (np.linalg.norm(relative, axis=1) <= 0.65) & collision_mask(
        relative @ quaternion_matrix(quaternion), joints
    )
    return points[~removed], points[removed]


class SelfReturns(unittest.TestCase):
    def test_registered_sensor_origin_is_per_device_and_rotated_once(self):
        hw = Telemetry(registered_lidar_origin_m=[0.28216, 0.0, -0.02467])
        pose = (2.0, -1.0, 0.32)
        attitude = (25.0, [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)], 'base_link', 'odom')
        origin = registered_ray_origin(pose, attitude, 'odom', hw.registered_lidar_origin_m)
        np.testing.assert_allclose(origin, [2.0, -0.71784, 0.29533])
        self.assertNotEqual(Telemetry().registered_lidar_origin_m, hw.registered_lidar_origin_m)
        for invalid in ([0.0, 0.0, 0.0], [0.28, 0.0], [0.28, 0.0, math.nan], '0.28'):
            with self.assertRaises(ValueError):
                Telemetry(registered_lidar_origin_m=invalid)

    def test_close_flank_uses_paired_heading_and_falls_back_on_timing_uncertainty(self):
        hits = np.array([[0.08, -0.42, -0.12], [0.1, -0.41, -0.19]])
        self.assertFalse(requires_body_window(hits, 0.04, 0.003, 0.072))
        self.assertTrue(requires_body_window(hits, math.pi / 2, 0.003, 0.072))
        self.assertTrue(requires_body_window(hits, 0.04, 0.02, 0.072))
        self.assertTrue(requires_body_window(hits, 0.04, 0.003, None))

    def test_radar_origin_rotates_with_body_while_crop_stays_centered_on_base(self):
        pose = (2.0, -1.0, 0.32)
        q = [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]
        attitude = (25.0, q, 'base_link', 'odom')
        origin = registered_ray_origin(pose, attitude, 'odom')
        np.testing.assert_allclose(origin, [2.0, -0.71055, 0.273175])
        self.assertEqual(registered_ray_origin(pose, attitude, 'other'), pose)
        self.assertEqual(registered_ray_origin(pose, None, 'odom'), pose)
        pitch = (25.0, [0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)], 'base_link', 'odom')
        np.testing.assert_allclose(registered_ray_origin(pose, pitch, 'odom'), [1.953175, -1.0, 0.03055])
        pts = np.array([[2.0, 2.01, 0.32], [2.0, -4.0, 0.32]])
        np.testing.assert_array_equal(local_returns(pts, pose), pts[1:])

    def test_floor_rays_do_not_clear_voxels_behind_the_mounted_lidar(self):
        base = (0.0, 0.0, 0.32)
        origin = registered_ray_origin(base, (25.0, [0, 0, 0, 1], 'base_link', 'odom'), 'odom')
        grid = GroundGrid(cell_m=0.05, obstacle_height_min_m=-0.20)
        old = (0.126, 0.001, 0.274)
        hit = grid.cell(old)
        scan = dict(
            status='ready',
            context=dict(session='s', frame='odom', epoch=1),
            origin=origin,
            position=base,
            points=[old] * 40,
        )
        grid.update(dict(scan, stamp_s=1.0))
        for t in (2.0, 3.0, 4.0):
            grid.update(dict(scan, stamp_s=t, points=[[0.98, 0.005, 0.0]] * 40))
        self.assertIn(hit, grid.occupied)
        self.assertEqual(grid.height_filter['ray_origin_m'], list(origin))
        for t in (5.0, 6.0):
            grid.update(dict(scan, stamp_s=t, points=[[-0.6, 0.006, 0.275]] * 40))
        self.assertNotIn(hit, grid.occupied)

    def test_late_window_keeps_observed_flank_in_navigation_without_latching_inspection(self):
        # Stationary Go2, 2026-12-22. The side object fell inside the
        # broad-phase search radius, well outside the swept support area.
        flank = [
            [0.0805, -0.4288, 0.1899],
            [0.1032, -0.4136, 0.1186],
            [0.4145, -0.5539, 0.2472],
            [0.4183, -0.5422, 0.2168],
            [0.4238, -0.5388, 0.1866],
            [0.4312, -0.5433, 0.155],
            [0.1804, -0.5739, 0.1974],
            [0.1839, -0.5894, 0.1634],
            [0.1912, -0.5856, 0.131],
        ]
        for extra in ([], [[0.35, 0.155, 0.13]], [[0.0, 0.0, 0.13]]):
            with self.subTest(extra=extra):
                hw = Telemetry()
                hw.cloud_periods.extend([0.066] * 4)
                for i in range(41):
                    hw.odometry(
                        NS(
                            header=NS(stamp=NS(sec=25, nanosec=i * 10_000_000), frame_id='odom'),
                            child_frame_id='base_link',
                            pose=NS(
                                pose=NS(position=NS(x=0, y=0, z=0.311), orientation=NS(w=1, x=0, y=0, z=0))
                            ),
                        )
                    )
                hw.joint_samples.extend((1 + i * 0.05, time.monotonic(), JOINTS.tolist()) for i in range(11))
                xy = np.linspace(-1, 1, 20)
                pts = np.array([[x, y, 0] for x in xy for y in xy] + flank + extra, dtype='<f4')
                cloud = NS(
                    header=NS(stamp=NS(sec=25, nanosec=200_000_000), frame_id='odom'),
                    height=1,
                    width=len(pts),
                    point_step=12,
                    row_step=pts.nbytes,
                    data=pts.tobytes(),
                    is_bigendian=False,
                    fields=[NS(offset=i * 4, name=name, datatype=7, count=1) for i, name in enumerate('xyz')],
                )
                with patch('robot_sdk.go2.hardware.swept_model', return_value=None) as model:
                    hw.cloud(cloud)
                frame = hw.frame()
                if extra:
                    self.assertEqual(frame['status'], 'stale')
                    self.assertEqual(hw.pending_self.snapshot()['pending_frames'], 1)
                    continue
                self.assertEqual(model.call_count, 1)
                self.assertEqual(frame['status'], 'ready')
                self.assertEqual(hw.pending_self.snapshot()['pending_frames'], 0)
                self.assertEqual(frame['self_filter']['removed_points'], 0)
                self.assertEqual(frame['self_filter']['retained_near_points'], len(flank))
                grid = GroundGrid(cell_m=0.05, obstacle_height_min_m=-0.20, ground_clearance_m=0.04)
                grid.update(frame)
                self.assertEqual(grid.occupied, {grid.cell(p) for p in flank})

    def test_waiting_for_the_acquisition_window_never_locks_out_odom_or_crosses_a_reset(self):
        for reset in (False, True):
            with self.subTest(reset=reset):
                hw = Telemetry()
                hw.cloud_periods.extend([0.066] * 4)

                def odom(ns, x):
                    return NS(
                        header=NS(stamp=NS(sec=25, nanosec=ns), frame_id='odom'),
                        child_frame_id='base_link',
                        pose=NS(pose=NS(position=NS(x=x, y=0, z=0.32), orientation=NS(w=1, x=0, y=0, z=0))),
                    )

                hw.odometry(odom(0, 0))
                xy = np.linspace(-1, 1, 20)
                points = np.array([[x, y, 0] for x in xy for y in xy] + [[0.1, 0, 0.32]], dtype='<f4')
                cloud = NS(
                    header=NS(stamp=NS(sec=25, nanosec=0), frame_id='odom'),
                    height=1,
                    width=len(points),
                    point_step=12,
                    row_step=points.nbytes,
                    data=points.tobytes(),
                    is_bigendian=False,
                    fields=[NS(offset=i * 4, name=name, datatype=7, count=1) for i, name in enumerate('xyz')],
                )
                entered, ready, updated = threading.Event(), threading.Event(), threading.Event()

                def model(*unused):
                    entered.set()
                    if ready.is_set():
                        return [(25.0, np.array([0, 0, 0.32]), np.array([0, 0, 0, 1]), JOINTS)]

                with patch('robot_sdk.go2.hardware.swept_model', side_effect=model):
                    worker = threading.Thread(target=hw.cloud, args=(cloud,))
                    worker.start()
                    self.assertTrue(entered.wait(1))

                    def update():
                        hw.odometry(odom(10_000_000, 1 if reset else 0))
                        updated.set()

                    updater = threading.Thread(target=update)
                    updater.start()
                    try:
                        self.assertTrue(updated.wait(0.1), 'classification wait blocked odometry')
                    finally:
                        ready.set()
                        hw.model_updated.set()
                        updater.join(1)
                        worker.join(1)
                self.assertFalse(worker.is_alive())
                if reset:
                    self.assertIsNone(hw.scan)
                else:
                    self.assertEqual(hw.scan['stamp_s'], 25)
                    self.assertEqual(hw.scan['self_filter']['removed_points'], 1)

    def test_hardware_filters_before_mapping_and_requires_verified_body_frame_and_joint_pair(self):
        for child, paired, offset_ns in (
            ('base_link', True, 0),
            ('lidar', True, 0),
            ('base_link', False, 0),
            ('base_link', True, 20_000_000),
        ):
            with self.subTest(child=child, paired=paired, offset_ns=offset_ns):
                hw = Telemetry()
                hw.cloud_periods.extend([0.066] * 4)
                header = NS(stamp=NS(sec=25, nanosec=0), frame_id='odom')
                hw.odometry(
                    NS(
                        header=header,
                        child_frame_id=child,
                        pose=NS(pose=NS(position=NS(x=0, y=0, z=0.32), orientation=NS(w=1, x=0, y=0, z=0))),
                    )
                )
                x, y = np.meshgrid(np.linspace(-1, 1, 30), np.linspace(-1, 1, 30))
                points = np.vstack(
                    [
                        np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))),
                        [0.1, 0, 0.32],
                        [0, 0, 0.13],
                    ]
                ).astype('<f4')
                cloud = NS(
                    header=NS(stamp=NS(sec=25, nanosec=offset_ns), frame_id='odom'),
                    height=1,
                    width=len(points),
                    point_step=12,
                    row_step=points.nbytes,
                    data=points.tobytes(),
                    is_bigendian=False,
                    fields=[NS(offset=i * 4, name=name, datatype=7, count=1) for i, name in enumerate('xyz')],
                )
                model = [(25.0, np.array([0, 0, 0.32]), np.array([0, 0, 0, 1]), JOINTS)]
                with patch(
                    'robot_sdk.go2.hardware.swept_model',
                    return_value=model if paired and not offset_ns else None,
                ):
                    hw.cloud(cloud)
                frame = hw.frame()
                if child == 'base_link' and (not paired or offset_ns):
                    self.assertEqual(frame['status'], 'stale')
                    self.assertIsNone(hw.scan, 'unclassified points must not enter the map')
                    self.assertEqual(hw.pending_self.snapshot()['pending_frames'], 0)
                    continue
                self.assertEqual(frame['status'], 'ready')
                removed = 1 if child == 'base_link' and paired and not offset_ns else 0
                self.assertEqual(frame['self_filter']['removed_points'], removed)
                self.assertEqual(len(frame['points']), len(points) - removed)
                # A genuine low object in the support polygon stays visible.
                self.assertIn([0.0, 0.0, 0.13], frame['points'])
                self.assertEqual([0.1, 0.0, 0.32] in frame['points'], removed == 0)

    def history(self):
        poses, attitudes, samples = [], [], []
        for i in range(51):
            stamp = 100 + i * 0.01
            poses.append((stamp, stamp - 90, 'odom', [0.5 * (stamp - 100), 0, 0.32], 0))
            attitudes.append((stamp, (0, 0, 0, -1 if i % 2 else 1), 'base_link', 'odom'))
        for i in range(11):
            q = JOINTS.copy()
            q[2] = -1.6 + 4 * (i * 0.05 - 0.25)
            samples.append((1000 + i * 0.05, 10 + i * 0.05, q.tolist()))
        return poses, attitudes, samples

    def test_high_rate_joint_stream_closes_fast_stride_gap_without_refreshing_health(self):
        hw = Telemetry()
        poses, attitudes, _ = self.history()
        hw.poses.extend(poses)
        hw.body_poses.extend(attitudes)
        with patch('robot_sdk.go2.hardware.time.monotonic') as clock:
            for i in range(0, 501, 2):
                q = JOINTS.copy()
                q[1] += 0.4 * min(1.0, max(0.0, (i - 200) / 50))
                now = 10 + i / 1000
                clock.return_value = now
                if i % 50 == 0:
                    hw.joint_samples.append((1000 + i / 1000, now, q.tolist()))
                msg = NS(tick=1_000_000 + i, motor_state=[NS(q=x) for x in q])
                hw.fast_joint_state(msg)
                hw.fast_joint_state(msg)
            history, topic = hw._model_history()
            self.assertEqual(topic, 'rt/lowstate')
            self.assertLess(len(history[2]), 100)
            self.assertEqual(len(swept_model(100.25, 0.066, *history)), 17)
            self.assertIsNone(hw.state()['battery_fraction'])
            self.assertEqual(hw.state()['motor_temperatures_c'], [])
            clock.return_value = now + 0.2
            slow, topic = hw._model_history()
            self.assertEqual(topic, 'rt/lf/lowstate')
            self.assertIsNone(swept_model(100.25, 0.066, *slow))
            hw.fast_joint_state(NS(tick=20, motor_state=msg.motor_state))
            self.assertEqual(len(hw.fast_joints), 1)
            self.assertEqual(hw._model_history()[1], 'rt/lf/lowstate')

    def test_lost_original_window_reports_cause_and_keeps_evidence(self):
        poses, attitudes, samples = self.history()
        del samples[5]
        pending = PendingSelfReturns()
        points = [[0.12, -0.14, 0.132]]
        pending.add(0, 100.25, 0.066, points)
        pending.resolve(0, poses, attitudes, samples)
        first = pending.snapshot()['window_failure']
        self.assertEqual(first['reason'], 'joint pose unavailable')
        self.assertAlmostEqual(first['span_s'], 0.10)
        self.assertIsNone(pending.error)
        pending.resolve(0, poses[23:], attitudes[23:], samples)
        self.assertIn('inspection required', pending.error)
        self.assertEqual(pending.snapshot()['window_failure'], first)
        self.assertEqual(pending.snapshot()['inspection_points'], points)
        self.assertEqual(pending.snapshot()['pending_frames'], 1)
        self.assertFalse(pending.published_hits(0, 101.0))

    def test_acquisition_window_removes_a_moving_leg_that_the_single_pose_misses(self):
        poses, attitudes, samples = self.history()
        model = swept_model(100.25, 0.066, poses, attitudes, samples)
        self.assertIsNotNone(model)
        _, p, q, angles = model[0]
        thigh, calf = angles[1:3]
        foot = (
            np.array(
                [
                    0.1934 - 0.213 * math.sin(thigh) - 0.213 * math.sin(thigh + calf) - 0.002,
                    -0.142,
                    -0.213 * math.cos(thigh) - 0.213 * math.cos(thigh + calf) + 0.020,
                ]
            )
            + p
        )
        center = model[len(model) // 2]
        old_kept, _ = filter_returns(np.array([foot]), center[1], center[2], center[3])
        self.assertEqual(len(old_kept), 1, 'the regression must exercise an intra-frame leg mismatch')
        outside = np.array([[0.125, 0, 0.13], [1.5, 0.5, 0.15], [0.58, 0, 0.33]])
        points = np.vstack((foot, outside))
        kept, removed = filter_swept_returns(points, model)
        np.testing.assert_allclose(kept, outside)
        np.testing.assert_allclose(removed, [foot])

    def test_model_never_extrapolates_future_joints_poses_or_localization_context(self):
        poses, attitudes, samples = self.history()
        self.assertIsNone(swept_model(100.25, 0.066, poses[:27], attitudes, samples))
        self.assertIsNone(swept_model(100.25, 0.066, poses, attitudes, samples[:6]))
        self.assertIsNone(swept_model(100.25, 0.10, poses, attitudes, samples))
        wrong = [(t, q, 'lidar', frame) for t, q, child, frame in attitudes]
        self.assertIsNone(swept_model(100.25, 0.066, poses, wrong, samples))

    def test_batched_solids_equal_independent_pose_tests_including_invalid_pose(self):
        rng = np.random.default_rng(457)
        poses, attitudes, samples = self.history()
        model = swept_model(100.25, 0.066, poses, attitudes, samples)
        points = rng.uniform([-0.48, -0.35, -0.09], [0.68, 0.35, 0.55], size=(4096, 3))
        points = np.vstack([points, [2.5, 0.5, 0.6]])
        expected = points
        varied = []
        for i, (t, p, _, joints) in enumerate(model):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            joints = joints + rng.normal(0, 0.07, 12)
            if i == 8:
                joints[0] = np.nan
            varied.append((t, p, q, joints))
            expected, _ = filter_returns(expected, p, q, joints)
        kept, removed = filter_swept_returns(points, varied)
        self.assertGreater(len(removed), 100)
        np.testing.assert_array_equal(kept, expected)
        self.assertEqual(len(kept) + len(removed), len(points))

    def test_late_self_classification_releases_only_the_original_observation(self):
        pending = PendingSelfReturns()
        pending.add(0, 25.0, 0.066, [[0.1, 0, 0.32]])
        with patch('robot_sdk.go2.self_filter.swept_model', return_value=None):
            pending.resolve(0, [], [], [])
            pending.resolve(0, [], [], [])  # Later empty frames cannot drop it.
        self.assertEqual(pending.snapshot()['pending_frames'], 1)
        model = [(25.0, np.array([0, 0, 0.32]), np.array([0, 0, 0, 1]), JOINTS)]
        with patch('robot_sdk.go2.self_filter.swept_model', return_value=model):
            pending.resolve(0, [], [], [])
        self.assertEqual(pending.snapshot()['pending_frames'], 0)
        self.assertEqual(pending.snapshot()['resolved_self_frames'], 1)

    def test_late_external_return_or_changed_context_never_disappears_after_empty_frames(self):
        model = [(25.0, np.array([0, 0, 0.32]), np.array([0, 0, 0, 1]), JOINTS)]
        for epoch in (0, 1):
            with self.subTest(epoch=epoch):
                pending = PendingSelfReturns()
                pending.add(0, 25.0, 0.066, [[0, 0, 0.13]])
                with patch('robot_sdk.go2.self_filter.swept_model', return_value=model):
                    pending.resolve(epoch, [], [], [])
                    pending.resolve(epoch, [], [], [])
                self.assertIn('inspection required', pending.error)
                self.assertEqual(pending.snapshot()['pending_frames'], 1)
                self.assertEqual(pending.snapshot()['resolved_self_frames'], 0)

    def test_mixed_late_wall_and_self_returns_restore_only_obstacles_no_new_rays(self):
        position = np.array([9.7971, 6.0242, 0.3022])
        wall = [10.4653, 5.9503, 0.1483]
        body = position + [0.10, 0, 0]
        model = [(25.0, position, np.array([0, 0, 0, 1]), JOINTS)]
        pending = PendingSelfReturns()
        pending.add(0, 25.0, 0.066, [wall, body])
        with patch('robot_sdk.go2.self_filter.swept_model', return_value=model):
            pending.resolve(0, [], [], [])
        self.assertIsNone(pending.error)
        self.assertFalse(pending.snapshot()['pending_frames'])
        hits = pending.published_hits(0, 25.3)
        self.assertEqual(hits[0]['points'], [wall])
        self.assertEqual(hits[0]['stamp_s'], 25.0)
        for cell_m in (0.05, 0.1):
            grid = GroundGrid(cell_m=cell_m)
            context = ('session', 'odom', 0)
            grid.restore_late_hits(hits, ('session', 'odom', 1), 25.3)
            self.assertFalse(grid.occupied)
            grid.restore_late_hits(hits, context, 25.3)
            self.assertEqual(grid.occupied, {grid.cell(wall)})
            self.assertFalse(grid.free)
            self.assertEqual(grid.stamp, 0)
            grid.stamp = 25.3
            grid.restore_late_hits(hits, context, 25.5)
            self.assertEqual(list(grid._evidence.values()), [2])
        self.assertFalse(pending.published_hits(0, 32.0))

    def test_mixed_late_wall_and_underbody_return_report_only_underbody_for_inspection(self):
        wall = [10.4653, 5.9503, 0.1483]
        point = [9.6654, 5.7199, 0.1219]
        pose = np.array([9.7971, 6.0242, 0.3022])
        model = [(25.0, pose, np.array([0, 0, -0.70710678, 0.70710678]), JOINTS)]
        pending = PendingSelfReturns()
        pending.add(0, 25.0, 0.066, [wall, point])
        with patch('robot_sdk.go2.self_filter.swept_model', return_value=model):
            pending.resolve(0, [], [], [])
        self.assertIn('inspection required', pending.error)
        self.assertEqual(pending.snapshot()['inspection_points'], [point])

    def test_pending_buffer_is_bounded_and_does_not_discard_evidence_on_overflow(self):
        pending = PendingSelfReturns()
        for i in range(65):
            pending.add(0, i * 0.066, 0.066, [[0, 0, 0.13]])
        self.assertEqual(pending.snapshot()['pending_frames'], 64)
        self.assertIn('inspection required', pending.error)

    def test_empty_hardware_frames_cannot_clear_an_unclassified_near_body_observation(self):
        for external in (False, True):
            with self.subTest(external=external):
                hw = Telemetry()
                hw.cloud_periods.extend([0.066] * 4)
                for i in range(41):
                    hw.odometry(
                        NS(
                            header=NS(stamp=NS(sec=25, nanosec=i * 10_000_000), frame_id='odom'),
                            child_frame_id='base_link',
                            pose=NS(
                                pose=NS(position=NS(x=0, y=0, z=0.32), orientation=NS(w=1, x=0, y=0, z=0))
                            ),
                        )
                    )
                hw.joint_samples.extend((1 + i * 0.05, time.monotonic(), JOINTS.tolist()) for i in range(11))
                xy = np.linspace(-1, 1, 20)
                floor = np.array([[x, y, 0] for x in xy for y in xy], dtype='<f4')

                def cloud(nanosec, point=None):
                    pts = np.vstack((floor, point)).astype('<f4') if point is not None else floor
                    return NS(
                        header=NS(stamp=NS(sec=25, nanosec=nanosec), frame_id='odom'),
                        height=1,
                        width=len(pts),
                        point_step=12,
                        row_step=pts.nbytes,
                        data=pts.tobytes(),
                        is_bigendian=False,
                        fields=[
                            NS(offset=i * 4, name=name, datatype=7, count=1) for i, name in enumerate('xyz')
                        ],
                    )

                point = [0, 0, 0.13] if external else [0.1, 0, 0.32]
                with patch('robot_sdk.go2.hardware.swept_model', return_value=None):
                    with patch('robot_sdk.go2.self_filter.swept_model', return_value=None):
                        hw.cloud(cloud(200_000_000, point))
                        self.assertEqual(hw.pending_self.snapshot()['pending_frames'], 1)
                        hw.cloud(cloud(250_000_000))
                        self.assertEqual(hw.frame()['status'], 'stale')
                        self.assertEqual(hw.pending_self.snapshot()['pending_frames'], 1)
                model = [(25.2, np.array([0, 0, 0.32]), np.array([0, 0, 0, 1]), JOINTS)]
                with patch('robot_sdk.go2.hardware.swept_model', return_value=model):
                    with patch('robot_sdk.go2.self_filter.swept_model', return_value=model):
                        hw.cloud(cloud(300_000_000))
                        hw.cloud(cloud(350_000_000))
                if external:
                    self.assertEqual(hw.frame()['status'], 'stale')
                    self.assertIn('inspection required', hw.sensor_error)
                    self.assertEqual(hw.pending_self.snapshot()['pending_frames'], 1)
                else:
                    self.assertEqual(hw.frame()['status'], 'ready')
                    self.assertEqual(hw.pending_self.snapshot()['pending_frames'], 0)
                    self.assertEqual(hw.pending_self.snapshot()['resolved_self_frames'], 1)

    def test_collision_solids_do_not_crop_the_footprint_or_navigation_margin(self):
        # Known body/head surfaces, a low object between legs, both flanks,
        # and the two historical points relative to the last stopped pose.
        points = np.array(
            [
                [0.10, 0.00, 0.00],
                [0.293, 0.00, -0.06],
                [0.00, 0.00, -0.19],
                [0.1, 0.20, 0],
                [0.1, -0.20, 0],
                [-0.0487, -0.0708, -0.1922],
                [-0.0400, -0.1109, -0.1909],
            ]
        )
        self.assertEqual(
            collision_mask(points, JOINTS).tolist(), [True, True, False, False, False, False, False]
        )

    def test_leg_model_follows_joints_and_retains_a_nearby_external_object(self):
        # Front-right foot position from the independent two-link formula.
        hip, thigh, calf = JOINTS[:3]
        foot = np.array(
            [
                0.1934 - 0.213 * math.sin(thigh) - 0.213 * math.sin(thigh + calf),
                -0.142,
                -0.213 * math.cos(thigh) - 0.213 * math.cos(thigh + calf),
            ]
        )
        p = np.array([foot, foot + [0.08, 0, 0]])
        self.assertEqual(collision_mask(p, JOINTS).tolist(), [True, False])
        changed = JOINTS.copy()
        changed[1:3] = [0.2, -2.3]
        self.assertFalse(collision_mask(p[:1], changed)[0])

    def test_registered_world_points_use_full_body_orientation_and_no_free_endpoints(self):
        body = np.array([[0.10, 0, 0], [0, 0, -0.19], [1.0, 0.5, -0.10]])
        # Roll by 90 degrees: a yaw-only transform would miss the body point.
        quaternion = [math.sin(math.pi / 4), 0, 0, math.cos(math.pi / 4)]
        origin = np.array([4.0, -3.0, 0.32])
        world = body @ rotation(0, math.pi / 2).T + origin
        kept, removed = filter_returns(world, origin, quaternion, JOINTS)
        np.testing.assert_allclose(kept, world[1:])
        np.testing.assert_allclose(removed, world[:1])
        np.testing.assert_allclose(world, body @ rotation(0, math.pi / 2).T + origin)

    def test_invalid_or_missing_joints_never_remove_an_endpoint(self):
        for joints in ([], [0] * 12, [math.nan] * 12, [0, 0.7, -1.5] * 3):
            with self.subTest(joints=joints):
                self.assertFalse(collision_mask([[0, 0, 0]], joints).any())

    def test_source_clocks_pair_old_queued_odom_with_old_joints_not_receive_time(self):
        # Odom sensor seconds and LowState boot milliseconds have unrelated
        # origins. One odom callback queues for 0.3 s; capture time stays valid.
        poses = [(100 + i * 0.05, 10 + i * 0.05, 'odom', (0, 0, 0), 0) for i in range(12)]
        poses[-1] = (poses[-1][0], poses[-1][1] + 0.3, *poses[-1][2:])
        samples = [(1000 + i * 0.05, 10 + i * 0.05, (JOINTS + i * 0.01).tolist()) for i in range(12)]
        q, diagnostic = joint_pose(100.225, poses, samples)
        np.testing.assert_allclose(q, JOINTS + 0.045)
        self.assertLessEqual(diagnostic['pair_span_s'], 0.075)
        self.assertEqual(diagnostic['basis'], 'source-clock interpolation')
        self.assertIsNone(joint_pose(99, poses, samples))
        self.assertIsNone(joint_pose(101, poses, samples))
        self.assertIsNone(joint_pose(100.225, poses[:2], samples))
        self.assertIsNone(joint_pose(100.225, poses, samples[:2]))
        self.assertIsNone(joint_pose(100.225, poses, samples[::2]))


if __name__ == '__main__':
    unittest.main()
