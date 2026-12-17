import unittest
from types import SimpleNamespace

import numpy as np

from uav_agent.airsim_robot import AirSimWorld, GridPlanner, Navigation, VoxelMap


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

    def test_planning_buffer_alone_does_not_block_departure(self):
        self.add_obstacle((5, 15))
        self.assertTrue(self.world._slice(1.3)[10, 15])
        self.assertGreater(self.world._control('test')['params']['velocity'][0], 0.0)

    def test_overlap_at_start_stops_departure(self):
        self.add_obstacle((10, 16))
        self.assert_stopped()

    def test_new_route_cannot_start_with_obstacle_beside_goal(self):
        self.add_obstacle((15, 16))
        self.assert_stopped()

    def test_cached_route_is_rechecked_after_map_update(self):
        self.world._control('test')
        self.assertIsNotNone(self.nav.path)
        self.add_obstacle((15, 16))
        self.assert_stopped()

    def test_obstacle_on_goal_blocks_motion(self):
        self.add_obstacle((15, 15))
        self.assert_stopped()
