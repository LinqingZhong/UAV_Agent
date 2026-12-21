import unittest
from unittest.mock import Mock

from uav_agent.map_range import MapRanger
from uav_agent.robot import Observation


class ToolboxPhotoRangeTests(unittest.TestCase):
    def setUp(self):
        self.box = (100, 100, 900, 900)
        self.pose = (0.05, 0.05, 1.35)
        self.background = [(4.05, column / 10 + 0.05, level / 10 + 0.05)
                           for column in range(-18, 19) for level in range(1, 29)]
        self.center_hit = (1.55, 0.05, 1.35)
        self.left_hit = (1.55, 0.45, 1.35)

    def photo_range(self, occupied):
        ranger = MapRanger(occupied, max_range_m=5.0)
        photo = Observation(b'frame', {'gimbal_pitch_rad': 0.0}, self.pose, 0.0, 0, 0.0,
                            ranger=ranger, fov_deg=85.0)
        return photo.subject_depth_m(self.box)

    def test_one_near_hit_in_front_of_distant_surface_is_ambiguous(self):
        self.assertIsNone(self.photo_range(self.background + [self.center_hit]))

    def test_one_hit_without_other_returns_is_not_a_measurement(self):
        self.assertIsNone(self.photo_range([self.center_hit]))

    def test_corroborated_near_hits_are_not_replaced_by_background(self):
        distance = self.photo_range(self.background + [self.center_hit, self.left_hit])
        self.assertIsNotNone(distance)
        self.assertTrue(1.2 < distance < 1.7)

    def test_consistent_distant_surface_stays_outside_photo_range(self):
        distance = self.photo_range(self.background)
        self.assertIsNotNone(distance)
        self.assertTrue(3.7 < distance < 4.3)

    def test_inspection_map_ray_starts_at_camera_and_reports_distance_from_robot(self):
        camera = (.55, .05, 1.35)
        ranger = Mock()
        ranger.subject_range.return_value = (2.1, 'map')
        observation = Observation(b'frame', {'gimbal_pitch_rad': 0, 'camera_origin_m': camera},
                                  self.pose, 0, 0, 0, ranger=ranger, fov_deg=85)
        self.assertAlmostEqual(observation.subject_depth_m(self.box), 2.6)
        ranger.subject_range.assert_called_once_with(camera, 0, 0, self.box, 85)
