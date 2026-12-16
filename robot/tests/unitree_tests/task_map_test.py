import math
import unittest

from uav_agent.unitree.task_map import TaskMap


class TaskMapTest(unittest.TestCase):
    def test_mission_origin_and_floor(self):
        data = TaskMap.replay(
            [
                dict(kind='home', position=[3, 4, 0.3], heading=math.pi / 2),
                dict(
                    kind='map',
                    frame=dict(
                        frame_id='odom',
                        status='ready',
                        epoch='a',
                        voxel_m=0.15,
                        position=[3, 4, 0.3],
                        occupied=[[3, 5, 0.075], [3, 5, 0.225], [3, 5, 0.375]],
                    ),
                ),
                dict(
                    kind='receipt',
                    job=dict(
                        id='a',
                        params=dict(frame='map', points=[[2, 4, 0.3]]),
                        planner_map={'frame': 'odom', 'global': [[3, 4], [2, 4]]},
                    ),
                ),
                dict(
                    kind='accepted',
                    job=dict(
                        id='b', params=dict(frame='map', points=[[3, 4, 0.3]], observe_yaw_rad=math.pi / 2)
                    ),
                ),
            ]
        )
        self.assertEqual(data['cells'], [[1, 0]])
        self.assertEqual(data['jobs'][0]['point'], [0, 1])
        self.assertEqual(data['jobs'][0]['global'], [[0, 0], [0, 1]])
        self.assertEqual(data['jobs'][1]['turn'], 0.0)

    def test_reset_never_overlays_another_epoch(self):
        m = TaskMap()
        m.consume('home', position=[0, 0, 0.3], heading=0.0)
        for epoch in ('first', 'second'):
            m.consume(
                'map',
                frame=dict(
                    frame_id='odom',
                    status='ready',
                    epoch=epoch,
                    position=[0, 0, 0.3],
                    voxel_m=0.15,
                    occupied=[[1, 2, 0.3]],
                ),
            )
        self.assertTrue(m.snapshot()['invalid'])
        self.assertFalse(m.snapshot()['cells'])
