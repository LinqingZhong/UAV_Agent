import io
import unittest
from unittest.mock import Mock

from PIL import Image

from uav_agent.models import InternVL, color_names
from uav_agent.robot import Observation


class VisualColorTest(unittest.TestCase):
    def setUp(self):
        buffer = io.BytesIO()
        Image.new('RGB', (320, 240), 'red').save(buffer, format='JPEG')
        self.observation = Observation(buffer.getvalue(), {}, (0, 0, 1), 0, 0, 0)
        self.box = (100, 100, 900, 900)
        self.model = InternVL('unused')

    def photo(self, target, observed):
        self.model._generate = Mock(side_effect=['Yes', observed])
        return self.model._frame_object(
            target, self.observation, '', False, self.box, require_full_outline=False
        )

    def test_photo_rejects_wrong_or_unverified_color_despite_positive_subject_answer(self):
        for observed in ('Red, pink', 'Unknown', 'Not green; red'):
            with self.subTest(observed=observed):
                result = self.photo('绿色树', observed)
                self.assertFalse(result.confirmed)
                self.assertTrue(result.uncertain)
                self.assertIn('required color unverified', result.detail)
                self.assertEqual(result.box, self.box)

    def test_explicit_color_requires_independent_matching_evidence(self):
        for target, observed in (
            ('绿色树', 'Green and brown'),
            ('red tree', 'Red, pink'),
            ('grey box', 'Gray'),
        ):
            with self.subTest(target=target):
                self.assertTrue(self.photo(target, observed).confirmed)
                prompt = self.model._generate.call_args.args[0]
                self.assertNotIn(target, prompt)

    def test_unqualified_target_does_not_require_a_color(self):
        self.model._generate = Mock(return_value='Yes')
        result = self.model._frame_object(
            'tree', self.observation, '', False, self.box, require_full_outline=False
        )
        self.assertTrue(result.confirmed)
        self.model._generate.assert_called_once()
        self.assertEqual(color_names('redwood tree in a greenhouse'), set())

    def test_sign_rereads_a_wider_panel_without_prompting_with_the_answer(self):
        self.model._generate = Mock(side_effect=['Yes', '我在中国新院很想你', '北 我在国新院很想你 南'])
        result = self.model._frame_object(
            '路牌', self.observation, '我在国新院很想你', True, (425, 66, 587, 190)
        )
        self.assertTrue(result.confirmed)
        outline, first, second = self.model._generate.call_args_list
        self.assertEqual(outline.args[2].height, 240)
        self.assertGreater(second.args[2].width, first.args[2].width)
        for call in (first, second):
            self.assertNotIn('我在国新院很想你', call.args[0])

    def test_local_grounding_uses_the_object_and_recovers_text_outside_a_partial_box(self):
        # A dark marker stands for a character just left of the detected label.
        label = Image.new('L', (320, 240), 'white')
        label.paste(0, (100, 100, 115, 130))
        buffer = io.BytesIO()
        label.save(buffer, format='PNG')
        observation = Observation(buffer.getvalue(), {}, (0, 0, 1), 0, 0, 0)
        self.model._generate = Mock(side_effect=['Yes', '[[420,400,580,600]]', '204', 'B204'])
        result = self.model._frame_object('parcel', observation, 'B204', True)
        self.assertTrue(result.confirmed)
        self.assertEqual(result.box, (420, 400, 580, 600))
        _, locate, first, second = self.model._generate.call_args_list
        self.assertIn('<ref>parcel</ref>', locate.args[0])
        self.assertEqual(first.args[2].getextrema()[0], (255, 255))
        self.assertEqual(second.args[2].getextrema()[0], (0, 255))
        for call in self.model._generate.call_args_list:
            self.assertNotIn('B204', call.args[0])

    def test_partial_text_alone_does_not_confirm_a_target(self):
        self.model._generate = Mock(side_effect=['Yes', '[[420,400,580,600]]', '204', '204'])
        result = self.model._frame_object('parcel', self.observation, 'B204', True)
        self.assertFalse(result.confirmed)
        self.assertTrue(result.uncertain)

    def test_sign_requires_both_an_intact_outline_and_the_exact_text(self):
        for box, answers in (
            (self.box, ['Yes', '我在中国新院很想你', '我在国新院很想他']),
            (self.box, ['No']),
            ((425, 0, 587, 190), ['Yes', '我在国新院很想你']),
        ):
            with self.subTest(box=box, answers=answers):
                self.model._generate = Mock(side_effect=answers)
                result = self.model._frame_object('路牌', self.observation, '我在国新院很想你', True, box)
                self.assertFalse(result.confirmed)

    def test_detection_uses_the_same_color_requirement(self):
        self.model._generate = Mock(side_effect=['Yes', 'red'])
        result = self.model._detect('green tree', self.observation, self.box)
        self.assertFalse(result.confirmed)
        self.assertTrue(result.uncertain)

    def test_tree_color_checks_foliage_with_context_without_suggesting_the_color(self):
        self.model._generate = Mock(return_value='Green.')
        self.assertIsNone(
            self.model._color_issue('绿色树', Image.new('RGB', (1000, 1000)), (570, 316, 660, 912))
        )
        prompt, _, crop = self.model._generate.call_args.args
        self.assertIn('leaves', prompt)
        self.assertNotIn('green', prompt.lower())
        self.assertNotIn('绿色', prompt)
        self.assertEqual(crop.size, (200, 706))


if __name__ == '__main__':
    unittest.main()
