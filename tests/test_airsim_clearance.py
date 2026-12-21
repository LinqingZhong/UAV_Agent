import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from uav_agent.airsim_robot import AirSimWorld, GridPlanner, Navigation, RoverNav, VELOCITY_COMMAND_S, VoxelMap


class AirSimPeerClearanceTests(unittest.TestCase):
    def guarded(self, first, second, commands):
        world = AirSimWorld(None, None, ['A', 'B'], body_radius_m=0.25)
        world.obs = SimpleNamespace(vehicles={
            name: {'state': {'position': position, 'velocity': velocity}}
            for name, (position, velocity) in zip(world.vehicles, (first, second))
        })
        actions = {name: {'type': 'MoveByVelocity', 'params': {
            'velocity': list(command), 'duration_s': 0.6, 'yaw_rate_deg_s': 10}}
            for name, command in zip(world.vehicles, commands)}
        world._guard_peer_clearance(actions)
        self.assertTrue(all(a['params']['yaw_rate_deg_s'] == 10 for a in actions.values()))
        return [actions[name]['params']['velocity'] for name in world.vehicles]

    def test_stop_before_recorded_close_approach(self):
        # World NED from the indoor recording at 47.98 s, with measured speeds replayed as commands.
        first = ((13.438, -2.035, -1.47), (0, 0, 0))
        second = ((12.636, -1.228, -1.485), (0.57, -0.51, -0.03))
        self.assertEqual(self.guarded(first, second, [first[1], second[1]]), [[0, 0, 0], [0, 0, 0]])

    def test_simultaneous_departures_cannot_close_head_on(self):
        actions = self.guarded(((0, 0, 0), (0, 0, 0)), ((1.4, 0, 0), (0, 0, 0)),
                               [(0.4, 0, 0), (-0.4, 0, 0)])
        self.assertEqual(actions, [[0, 0, 0], [0, 0, 0]])

    def test_separating_and_vertically_spaced_aircraft_keep_their_commands(self):
        first = ((0, 0, 0), (0, 0, 0))
        commands = [(-0.4, 0, 0), (0.4, 0, 0)]
        expected = [list(command) for command in commands]
        self.assertEqual(self.guarded(first, ((0.35, 0, 0), (0, 0, 0)), commands), expected)
        self.assertEqual(self.guarded(first, ((-0.35, 0, 1.2), (0, 0, 0)), commands), expected)


class AirSimClearanceTests(unittest.TestCase):
    def setUp(self):
        self.world = AirSimWorld(None, None, ['test'], body_radius_m=0.65)
        self.world.map = VoxelMap((0, 0), size_m=(6, 6, 3))
        self.world.map.seen[:] = True
        self.planner = GridPlanner(self.world.map, cell=0.2, radius=0.9)
        self.world.planner = self.planner
        start = self.planner.xy((10, 15))
        self.world.floor_ned = 0.0
        self.world.phase['test'] = 'airborne'
        self.world.obs = SimpleNamespace(vehicles={'test': {'state': {
            'position': (start[0], -start[1], -1.3), 'orientation_xyzw': (0, 0, 0, 1),
        }}})
        self.nav = Navigation('short-leg', (*self.planner.xy((15, 15)), 1.3), 0.0)
        self.world.nav['test'] = self.nav

    def add_obstacle(self, cell):
        point = (*self.planner.xy(cell), 1.3)
        indices, valid = self.world.map.index(np.array([point]))
        self.assertTrue(valid[0])
        self.world.map.occ[tuple(indices[0])] = True
        self.world.map.version += 1

    def assert_stopped(self):
        action = self.world._control('test')
        self.assertEqual(action['params']['velocity'][:2], [0.0, 0.0])
        self.assertEqual(self.nav.state, 'failed')

    def test_clear_route_can_start(self):
        self.assertGreater(self.world._control('test')['params']['velocity'][0], 0.0)

    def test_ground_camera_rejects_a_full_circle_without_progress(self):
        orbit = RoverNav((0.0, 0.0))
        closing = RoverNav((0.0, 0.0))
        for degrees in range(0, 361, 5):
            heading = math.remainder(math.radians(degrees), math.tau)
            self.assertFalse(closing.circling_goal(2.0 - degrees / 360, heading))
            if degrees < 360:
                self.assertFalse(orbit.circling_goal(0.8, heading))
        self.assertTrue(orbit.circling_goal(0.8, math.radians(1)))

    def test_planning_buffer_alone_does_not_block_departure(self):
        self.add_obstacle((5, 15))
        self.assertTrue(self.world._slice(1.3)[10, 15])
        self.assertGreater(self.world._control('test')['params']['velocity'][0], 0.0)

    def test_inspection_plans_around_obstacle_near_start(self):
        self.add_obstacle((14, 17))
        self.nav.goal = (*self.planner.xy((22, 15)), 1.3)
        start = self.world.to_harness(self.world.state_of('test')['position'])
        self.world._control('test')
        self.assertEqual(self.nav.state, 'executing')
        self.assertTrue(self.world._path_clear(start, self.nav.path))
        self.assertEqual(self.nav.path[-1], self.nav.goal[:2])

    def test_overlap_at_start_stops_departure(self):
        self.add_obstacle((10, 16))
        self.assert_stopped()

    def test_inspection_route_on_recorded_lidar_slice_preserves_body_clearance(self):
        with np.load(Path(__file__).parent / 'fixtures' / 'inspection_lidar_grid.npz') as frame:
            occupied, observed = frame['fine'], frame['observed']
            start, goal = frame['p'], frame['goal']
            world = AirSimWorld(None, None, ['camera'], body_radius_m=float(frame['body']), inspection_grid=True)
            world._initialize_map((0, 0))
            world.map.origin = frame['origin']
            self.assertEqual(world.planner.cell, float(frame['voxel']))
        world.map.blocked_2d = lambda *_: (occupied, observed)
        def plan():
            return world._checked_plan(start, goal, world._slice(goal[2]), goal_ok=~world._thin(start))

        route = plan()
        self.assertIsNotNone(route)
        self.assertEqual(route[-1], tuple(goal[:2]))
        # Independently check every segment against the measured occupied voxel corners.
        centers = world.map.origin[:2] + (np.argwhere(occupied) + 0.5) * world.map.cell
        previous = start[:2]
        for waypoint in route:
            delta = np.asarray(waypoint)-previous
            offset = centers-previous
            if delta @ delta:
                offset -= np.clip(offset @ delta / (delta @ delta), 0, 1)[:, None] * delta
            lower_bound = np.linalg.norm(offset, axis=1).min() - world.map.cell / np.sqrt(2)
            self.assertGreaterEqual(lower_bound, world.body_radius + 0.05)
            previous = np.asarray(waypoint)
        occupied[world.planner.ij(start)] = True
        world.map.version += 1
        self.assertIsNone(plan())

    def test_fixed_sign_camera_can_depart_a_clear_pose_in_a_blocked_grid_cell(self):
        with np.load(Path(__file__).parent / 'fixtures' / 'fixed_sign_lidar_grid.npz') as frame:
            occupied, observed = frame['fine'], frame['observed']
            start, goal = frame['p'], frame['goal']
            world = AirSimWorld(None, None, ['camera'], body_radius_m=float(frame['body']), inspection_grid=True)
            world.camera_source = 'direct'
            world._initialize_map((0, 0))
            world.map.origin = frame['origin']
        world.map.blocked_2d = lambda *_: (occupied, observed)
        cell = world.planner.ij(start)
        self.assertTrue(world._thin(start)[cell])
        route = world._checked_plan(start, goal, world._slice(start[2]))
        self.assertIsNotNone(route)
        self.assertEqual(route[-1], tuple(goal[:2]))
        self.assertTrue(world._thin(start)[cell])  # the shared map still includes this cell
        centers = world.map.origin[:2] + (np.argwhere(world.planner.raw) + 0.5) * world.planner.cell
        for a, b in zip([start[:2], *route], route):
            delta = np.asarray(b) - a
            relative = centers - a
            if delta @ delta:
                relative -= np.clip(relative @ delta / (delta @ delta), 0, 1)[:, None] * delta
            clearance = np.linalg.norm(relative, axis=1).min() - world.planner.cell / math.sqrt(2)
            self.assertGreaterEqual(clearance, world.body_radius + 0.05)
        occupied[cell] = True
        world.map.version += 1
        self.assertIsNone(world._checked_plan(start, goal, world._slice(start[2])))
        self.assertFalse(world._segment_clear(start, route[0]))

    def test_new_route_cannot_start_with_obstacle_beside_goal(self):
        self.add_obstacle((15, 16))
        self.assert_stopped()

    def test_sign_camera_uses_measured_clearance_from_square_voxels(self):
        with np.load(Path(__file__).parent / 'fixtures' / 'fixed_sign_voxel_clearance.npz') as frame:
            occupied, seen = frame['fine'], frame['observed']
            p, goal = frame['p'], frame['goal']
            world = AirSimWorld(None, None, ['camera'], inspection_grid=True, body_radius_m=float(frame['body']))
            world._initialize_map((0, 0))
            world.map.origin = frame['origin']
        world.map.blocked_2d = lambda *_: (occupied, seen)
        world._thin(p)
        centers = world.map.origin[:2] + (np.argwhere(world.planner.raw) + 0.5) * world.planner.cell
        half = world.planner.cell / 2
        closest = centers + np.clip(p[:2] - centers, -half, half)
        gaps = np.linalg.norm(closest - p[:2], axis=1)
        self.assertAlmostEqual(float(gaps.min()), 0.30149, places=4)
        self.assertLess(np.linalg.norm(centers - p[:2], axis=1).min() - math.sqrt(2) * half, 0.30)
        route = world._checked_plan(p, goal, world._slice(goal[2]), goal_ok=~world._thin(p))
        self.assertIsNotNone(route)
        self.assertEqual(route[-1], tuple(goal[:2]))

        # Five millimetres closer to the same square violates the original 0.30 m clearance.
        inside = p.copy()
        inside[:2] += 0.005 * (closest[gaps.argmin()] - p[:2]) / gaps.min()
        self.assertFalse(world._segment_clear(inside, inside[:2]))

    def test_swept_segment_checks_voxel_faces_corners_and_crossings(self):
        planner = GridPlanner(SimpleNamespace(origin=np.zeros(3)), cell=1.0)
        planner.raw = np.zeros((7, 7), dtype=bool)
        planner.raw[3, 3] = True
        self.assertTrue(planner.body_clear((1.5, 2.5), (5.5, 2.5), 0.5))
        self.assertFalse(planner.body_clear((1.5, 2.51), (5.5, 2.51), 0.5))
        self.assertTrue(planner.body_clear((1, 4.29), (4.29, 1), 0.5))
        self.assertFalse(planner.body_clear((1, 4.30), (4.30, 1), 0.5))
        self.assertFalse(planner.body_clear((1, 3.5), (6, 3.5), 0.01))

    def recorded_camera(self, filename):
        with np.load(Path(__file__).parent / 'fixtures' / filename) as frame:
            shape = tuple(frame['shape'])
            occupied, seen = (np.unpackbits(frame[k], count=math.prod(shape)).reshape(shape).astype(bool)
                              for k in ('occupied', 'seen'))
            p, velocity = frame['pose'], frame['velocity_ned']
            heading = float(frame['heading']) if 'heading' in frame else 0.0
            world = AirSimWorld(None, None, ['camera'], inspection_grid=True, body_radius_m=0.25, max_speed=0.78)
            world._initialize_map((0, 0))
            world.map.origin = frame['origin']
            world.nav['camera'] = Navigation('camera-view', tuple(frame['goal']), heading)
        world.map.blocked_2d = lambda *_: (occupied, seen)
        world.floor_ned = 0.0
        world.phase['camera'] = 'airborne'
        world.obs = SimpleNamespace(vehicles={'camera': {'state': {
            'position': [p[0], -p[1], -p[2]], 'velocity': velocity.tolist(),
            'orientation_xyzw': [0, 0, math.sin(-heading/2), math.cos(heading/2)]}}})
        return world, p, velocity

    def test_slow_drift_toward_fixed_sign_obstacle_brakes_before_crossing_clearance(self):
        world, p, velocity = self.recorded_camera('fixed_sign_slow_approach.npz')
        world.step_s = 0.2
        self.assertTrue(world._segment_clear(p, p[:2]))
        self.assertFalse(world._segment_clear(p, p[:2] + velocity[:2] * [1, -1]))
        command = world._control('camera')['params']['velocity']
        self.assertLess(np.dot(command[:2], velocity[:2]), 0)
        self.assertEqual(world.events[-1]['what'], 'brake')

    def test_continuous_clock_camera_brakes_before_its_full_stopping_distance(self):
        world, p, velocity = self.recorded_camera('indoor_mapping_brake.npz')
        self.assertTrue(world._segment_clear(p, p[:2] + velocity[:2] * [1, -1]))
        command = world._control('camera')['params']['velocity']
        self.assertLess(np.dot(command[:2], velocity[:2]), 0)
        self.assertEqual(world.events[-1]['what'], 'brake')

    def test_turn_checks_command_from_the_end_of_residual_drift(self):
        stationary, p, _ = self.recorded_camera('indoor_camera_turn.npz')
        stationary.obs.vehicles['camera']['state']['velocity'] = [0.0, 0.0, 0.0]
        nominal = np.array(stationary._control('camera')['params']['velocity'][:2]) * [1, -1]
        self.assertGreater(np.linalg.norm(nominal), 0.7)

        world, p, velocity = self.recorded_camera('indoor_camera_turn.npz')
        motion = velocity[:2] * [1, -1]
        coast = p.copy()
        coast[:2] += world.lag_s * motion
        stop_time = VELOCITY_COMMAND_S + np.linalg.norm(motion) / (2 * world.decel)
        command_time = VELOCITY_COMMAND_S + np.linalg.norm(nominal) / (2 * world.decel)
        self.assertTrue(world._segment_clear(p, p[:2] + motion * (world.lag_s + stop_time)))
        self.assertTrue(world._segment_clear(p, p[:2] + nominal * command_time))
        self.assertFalse(world._segment_clear(coast, coast[:2] + nominal * command_time))
        command = world._control('camera')['params']['velocity']
        self.assertLess(np.dot(command[:2], velocity[:2]), 0)
        self.assertEqual(world.events[-1]['what'], 'brake')

    def test_camera_footprint_and_stopping_point_must_fit_inside_the_map(self):
        world = AirSimWorld(None, None, ['camera'], inspection_grid=True, body_radius_m=0.25)
        world._initialize_map((0, 0))
        start = (14.541, 0.257, 1.5)
        edge_goal = (14.99, 1.34, 1.5)
        inner_goal = (14.49, 1.34, 1.5)
        blocked = world._slice(start[2])
        self.assertTrue(blocked[world.planner.ij(edge_goal)])
        self.assertIsNone(world._checked_plan(start, edge_goal, blocked, goal_ok=~world._thin(start)))
        self.assertIsNotNone(world._checked_plan(start, inner_goal, blocked, goal_ok=~world._thin(start)))
        self.assertFalse(world._segment_clear(start, (14.76, 0.787)))
        self.assertTrue(world._segment_clear(start, (14.43, 0.1)))

    def test_paused_clock_turn_preserves_the_same_body_clearance(self):
        for step in (None, 0.2):
            with self.subTest(step=step):
                world, _, velocity = self.recorded_camera('indoor_camera_turn.npz')
                world.step_s = step
                command = world._control('camera')['params']['velocity']
                self.assertLess(np.dot(command[:2], velocity[:2]), 0)
                self.assertEqual(world.events[-1]['what'], 'brake')

    def test_short_corner_is_not_skipped_when_replanning_near_an_obstacle(self):
        for refresh in (False, True):
            with self.subTest(refresh=refresh):
                world, pose, _ = self.recorded_camera('indoor_short_corner.npz')
                nav = world.nav['camera']
                path = world._checked_plan(pose, nav.goal, world._slice(nav.goal[2]), goal_ok=~world._thin(pose))
                self.assertLess(math.dist(pose[:2], path[1]), 0.1)
                self.assertFalse(world.planner.body_clear(pose, path[2], 0.30))
                # Replay consecutive velocity holds on this frozen map, both
                # with the route retained and with a fresh goal every tick.
                start = pose.copy()
                for _ in range(12):
                    if refresh:
                        nav.path = None
                    velocity = world._control('camera')['params']['velocity']
                    motion = np.array(velocity[:2]) * [1, -1]
                    speed = np.linalg.norm(motion)
                    self.assertGreater(speed, 0)
                    predicted = pose[:2] + motion * (VELOCITY_COMMAND_S + speed / (2 * world.decel))
                    self.assertTrue(world.planner.body_clear(pose, predicted, 0.30))
                    pose[:2] += motion * VELOCITY_COMMAND_S
                    world.state_of('camera')['position'] = [pose[0], -pose[1], -pose[2]]
                self.assertGreater(math.dist(start[:2], pose[:2]), 0.5)
                self.assertLess(math.dist(pose[:2], nav.goal[:2]), math.dist(start[:2], nav.goal[:2]))

    def test_sign_camera_keeps_the_first_clear_leg_on_a_stepped_clock(self):
        world, pose, _ = self.recorded_camera('indoor_sign_corner.npz')
        world.step_s = 0.2
        nav = world.nav['camera']
        path = world._checked_plan(pose, nav.goal, world._slice(nav.goal[2]), goal_ok=~world._thin(pose))
        self.assertFalse(world.planner.body_clear(pose, path[2], 0.30))
        velocity = world._control('camera')['params']['velocity']
        motion = np.array(velocity[:2]) * [1, -1]
        self.assertEqual(nav.path[0], path[1])
        self.assertGreater(np.dot(motion, path[1] - pose[:2]), 0)
        self.assertTrue(world._segment_clear(pose, pose[:2] + motion * VELOCITY_COMMAND_S))

    def test_moving_target_bend_leaves_room_to_stop_before_the_next_slot_update(self):
        world, pose, vel = self.recorded_camera('indoor_moving_bend.npz')
        world.tracking_moving_target = True
        nav = world.nav['camera']
        nav.path = [(4.75, -1.35), (4.45, -1.45), (4.35, -1.55), (4.25, -1.65), (3.99, -2.58)]
        leg = nav.path[0] - pose[:2]
        direction = leg / np.linalg.norm(leg)
        drift = vel[:2] * [1, -1] * world.lag_s
        velocity = world._control('camera')['params']['velocity']
        motion = np.array(velocity[:2]) * [1, -1]
        self.assertGreater(np.dot(motion, direction), 0)
        stop = drift + motion * (VELOCITY_COMMAND_S + np.linalg.norm(motion) / (2 * world.decel))
        self.assertLessEqual(np.dot(stop, direction), np.linalg.norm(leg))
        self.assertTrue(world._segment_clear(pose + [*drift, 0], pose[:2] + stop))

    def test_moving_slot_reversal_brakes_then_resumes(self):
        world, _, vel = self.recorded_camera('indoor_moving_bend.npz')
        world.tracking_moving_target = True
        world.nav['camera'].goal = (5.21, -1.26, 1.65)
        command = world._control('camera')['params']['velocity']
        self.assertEqual(world.events[-1]['what'], 'brake')
        np.testing.assert_allclose(command[:2], -0.4 * vel[:2])
        world.state_of('camera')['velocity'] = [0, 0, 0]
        command = world._control('camera')['params']['velocity']
        self.assertGreater(command[0], 0)
        self.assertGreater(command[1], 0)

    def test_cached_route_is_rechecked_after_map_update(self):
        self.world._control('test')
        self.assertIsNotNone(self.nav.path)
        self.add_obstacle((15, 16))
        self.assert_stopped()

    def test_obstacle_on_goal_blocks_motion(self):
        self.add_obstacle((15, 15))
        self.assert_stopped()
