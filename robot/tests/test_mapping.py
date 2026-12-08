import math
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Struct
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_sdk.mapping import FusionMap
from robot_sdk.owl.map_feed import MapFeed, cloud_xyz, observed_free_voxels


def frame(stamp, occupied, *, epoch='boot-0', free=None, position=(0.2, 0.2, 0.2)):
    return dict(
        format='occupancy3d-v1',
        frame_id='world',
        epoch=epoch,
        stamp_s=stamp,
        voxel_m=0.1,
        occupied=occupied,
        free=free or [],
        position=position,
        heading=0.0,
        timestamp_source='receipt',
    )


class FusionTest(unittest.TestCase):
    def test_ordered_local_snapshots_fuse_into_shared_frame(self):
        shared = (0.25, 0.25, 0.25)
        fusion = FusionMap({'OWL': (0.0, 0.0, 0.0, 0.0), 'DOG': (1.0, 0.0, 0.0, 90.0)}, {'voxel_m': 0.1})
        fusion.ingest('OWL', frame(50, [shared]))
        fusion.ingest('OWL', frame(51, [(1.25, 0.25, 0.25)]))
        fusion.ingest('OWL', frame(49, [(2.25, 0.25, 0.25)]))
        fusion.ingest('DOG', frame(4, [(0.25, 0.75, 0.25)], position=(0.25, 0.75, 0.25)))
        state = fusion.view()
        self.assertEqual(state['global_map']['count'], 2)
        colors = {tuple(p[:3]): p[3] for p in state['global_map']['occupied']}
        self.assertEqual(colors[shared], ['DOG', 'OWL'])
        self.assertEqual(state['local_maps']['OWL']['occupied'], [(1.25, 0.25, 0.25)])
        self.assertAlmostEqual(state['global_map']['positions']['DOG']['heading'], math.pi / 2)

    def test_explicit_free_and_epoch_fencing(self):
        shared = (0.25, 0.25, 0.25)
        fusion = FusionMap({'A': None, 'B': None}, {'voxel_m': 0.1})
        fusion.ingest('A', frame(3, [shared]))
        fusion.ingest('B', frame(100, [(1.25, 0.25, 0.25)]))
        fusion.ingest('A', frame(4, [], free=[shared]))
        self.assertEqual(fusion.view()['global_map']['count'], 0)
        fusion.ingest('A', frame(5, [shared]))
        fusion.ingest('A', frame(1, [(5.25, 0.25, 0.25)], epoch='boot-1'))
        fusion.ingest('A', frame(6, [(6.25, 0.25, 0.25)]))
        state = fusion.view()
        self.assertEqual(state['global_map']['count'], 1)
        self.assertEqual(state['global_map']['anchor'], 'A')
        self.assertEqual(state['local_maps']['A']['alignment'], 'reset')
        self.assertEqual(state['local_maps']['B']['alignment'], 'uncalibrated')
        self.assertEqual(state['global_map']['positions'], {})

    def test_cloud_decoder_handles_row_padding_and_non_finite_values(self):
        fields = [Struct(name=name, offset=i * 4, datatype=7, count=1) for i, name in enumerate('xyz')]
        data = struct.pack('<fff', 0.25, -0.5, 3) + b'pad!' + struct.pack('<fff', math.nan, 0, 1) + b'pad!'
        message = Struct(
            width=1, height=2, fields=fields, is_bigendian=False, point_step=12, row_step=16, data=data
        )
        self.assertEqual(cloud_xyz(message).tolist(), [[0.25, -0.5, 3.0]])

    def test_observed_free_voxels_stop_before_return_and_drop_invalid_rays(self):
        origin = (0.05, 0.05, 0.95)
        free = observed_free_voxels(origin, [(1.05, 0.05, 0.95), (math.nan, 0.05, 0.95)])
        self.assertIn([0.5, 0.1, 0.9], free)
        self.assertTrue(all(0 < x < 1.0 for x, _, _ in free))
        self.assertEqual(observed_free_voxels(origin, [(math.nan, 0.05, 0.95)]), [])

    def test_free_map_requires_fresh_scan_in_the_localization_frame(self):
        stamp = 20.0
        telemetry = Struct(
            latest_stamped_pose=lambda: (stamp, (0, 0, 0.95), (0, 0, 0), (0, 0, 0, 1), 'world', 1),
            snapshot=lambda: {'localisation_ok': True},
            localization_frame=lambda: ('world', 1),
            observation_pose=lambda at, epoch: dict(
                position=(0, 0, 0.95),
                velocity=(0, 0, 0),
                quaternion=(0, 0, 0, 1),
                frame='world',
                heading=0,
                stamp_s=at,
            ),
        )
        feed = MapFeed(telemetry, {'lidar_offset_m': [0, 0, 0]})
        feed.read = lambda namespace: {
            'status': 'ready',
            'frame_id': 'world',
            'stamp_s': stamp,
            'epoch': f'{feed._session}:1',
        }
        fields = [Struct(name=name, offset=i * 4, datatype=7, count=1) for i, name in enumerate('xyz')]
        header = Struct(stamp=Struct(to_sec=lambda: stamp), frame_id='world')
        cloud = Struct(
            width=1,
            height=1,
            fields=fields,
            is_bigendian=False,
            point_step=12,
            row_step=12,
            data=struct.pack('<fff', 1.5, 0, 0.95),
            header=header,
        )
        rospy = Struct(
            wait_for_message=lambda *args, **kwargs: cloud,
            ROSException=RuntimeError,
            Time=Struct(now=lambda: Struct(to_sec=lambda: stamp)),
        )
        with patch.dict(sys.modules, {'rospy': rospy, 'sensor_msgs.msg': Struct(PointCloud2=Struct)}):
            self.assertTrue(feed.read_free()['free'])
            scan = feed.read_scan()
            self.assertEqual(scan['context'], dict(session=feed.session, frame='world', epoch=1))
            self.assertEqual(scan['points'], [[1.5, 0.0, 0.95]])
            self.assertEqual(scan['position'], [0.0, 0.0, 0.95])
            header.stamp = Struct(to_sec=lambda: stamp - 1.0)
            self.assertEqual(feed.read_free()['free_status'], 'stale')
            self.assertEqual(feed.read_scan()['status'], 'stale')
            header.stamp = Struct(to_sec=lambda: stamp)
            header.frame_id = 'other'
            self.assertEqual(feed.read_free()['free_status'], 'stale')
            self.assertEqual(feed.read_scan()['status'], 'stale')


if __name__ == '__main__':
    unittest.main()
