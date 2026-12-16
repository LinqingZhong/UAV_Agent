import asyncio
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from uav_agent.robot import Observation
from uav_agent.unitree.live_tasks import LiveModel
from uav_agent.unitree.onboard import OnboardModel, OnboardTasks


class OnboardWorkerTest(unittest.TestCase):
    def test_direction_uses_one_constrained_token(self):
        model = OnboardModel('unused')
        for code, expected in zip('LCRN', ('left', 'center', 'right', 'none')):
            with self.subTest(code=code):
                ask = Mock(return_value=code)
                callback = Mock()
                self.assertEqual(model._screen_frame(ask, 'tree', callback), (code != 'N', expected))
                callback.assert_called_once_with(expected)
                self.assertEqual(ask.call_args.args[1], 1)
                self.assertEqual(ask.call_args.kwargs['choices'], 'LCRN')

    def test_direction_delivered_before_grounding_and_crop_can_reject(self):
        from PIL import Image

        buffer = io.BytesIO()
        Image.new('RGB', (320, 240)).save(buffer, format='JPEG')
        obs = Observation(buffer.getvalue(), {}, (0.0, 0.0, 0.0), 0.0, 0, 0.0)
        model = OnboardModel('unused')
        delivered = threading.Event()
        events = []

        def ask(prompt, *args, **kwargs):
            if 'choices' in kwargs:
                return 'R'
            self.assertTrue(delivered.wait(3))
            return '[700,200,800,600]'

        def report(label):
            events.append(label)
            delivered.set()

        model._frame_questions = Mock(return_value=ask)
        model._generate = Mock(return_value='No.')
        result = asyncio.run(model.detect_with_direction('tree', obs, report))
        self.assertEqual(events, ['right'])
        self.assertFalse(result.confirmed)
        self.assertEqual(result.box, (700, 200, 800, 600))
        model._generate.assert_called_once()

    def test_cache_shares_only_identical_positions_in_one_frame(self):
        import torch
        from transformers import Qwen3Config

        model = OnboardModel('unused')
        model.model = Mock()
        model.model.config.text_config = Qwen3Config(num_hidden_layers=1)
        model.model.config.image_token_id = 9
        captured = []

        def generate(prompt, tokens, *, image, prepare_inputs):
            ids = torch.tensor([prompt])
            inputs = prepare_inputs(
                {'input_ids': ids, 'pixel_values': image, 'attention_mask': torch.ones_like(ids)}
            )
            cache = inputs['past_key_values']
            reused = cache.get_seq_length()
            captured.append((cache, reused, 'inputs_embeds' in inputs))
            # Simulate the uncached input and three positions from the first answer.
            kv = torch.zeros(1, 1, len(prompt) - reused + 3, 2)
            cache.update(kv, kv, 0)
            self.assertNotIn('pixel_values', inputs)
            self.assertTrue(torch.equal(inputs['input_ids'], ids))

        model._generate = generate
        ask = model._frame_questions('frame-1')
        ask([1, 9, 9, 5, 6], 8)
        ask([1, 9, 9, 7, 8], 32)
        self.assertIs(captured[0][0], captured[1][0])
        # An image token after the divergence requires a fresh prefill.
        ask([1, 8, 9, 5, 6], 32)
        model._frame_questions('frame-2')([1, 8, 9, 5, 6], 8)
        self.assertEqual(
            [(n, embedded) for _, n, embedded in captured], [(0, True), (3, False), (0, True), (0, True)]
        )
        self.assertIsNot(captured[1][0], captured[2][0])
        self.assertIsNot(captured[2][0], captured[3][0])
        self.assertEqual(
            [call.args for call in model.model.get_image_features.call_args_list],
            [('frame-1',), ('frame-2',)],
        )
        self.assertIsNone(LiveModel._crop_image_options)

    def test_task_receives_preview_model_and_local_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = OnboardTasks(Mock(), root, root / 'model', root / 'sdk.token')
            with patch('uav_agent.unitree.live_worker.launch') as launch:
                worker = tasks._start_worker('abcdef123456', root)
                worker.join(5)
                self.assertEqual(worker.poll(), 0)
                launch.assert_called_once_with(
                    ['--execute', 'abcdef123456'], onboard_model=tasks.model, token_file=root / 'sdk.token'
                )
