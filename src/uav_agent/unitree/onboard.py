"""Single resident GPU model for the onboard Go2 preview and task worker."""

import asyncio
import threading
from functools import partial
from pathlib import Path
from typing import ClassVar

from .live_tasks import LiveModel, LiveTasks
from .object_vision import Go2Vision


class OnboardModel(Go2Vision, LiveModel):
    """Use one checkpoint and generation lock for action selection and vision."""

    # Limit local tiles only for the second look at a cropped object.
    # The processor can append an overview tile for a multi-tile crop.
    _crop_image_options: ClassVar = {'max_patches': 4}

    def _screen_frame(self, ask, target, on_direction=None):
        code = ask(
            f'Where is "{target}" in this image? If absent or unclear, answer N. '
            'Otherwise use the center of the object: L for left third, C for center third, '
            'R for right third. Answer one letter.',
            1,
            choices='LCRN',
        )
        direction = {'L': 'left', 'C': 'center', 'R': 'right', 'N': 'none'}[code]
        if on_direction is not None:
            on_direction(direction)
        return code != 'N', direction

    async def detect_with_direction(self, target, observation, on_direction):
        """Notify the caller's event loop of the provisional direction, then return the final vote."""
        loop = asyncio.get_running_loop()
        notify = partial(loop.call_soon_threadsafe, on_direction)
        return await asyncio.to_thread(self._detect, target, observation, on_direction=notify)

    def _frame_questions(self, image):
        # Own the mutable cache for exactly one frame, under the generation lock.
        features = None
        cache = None
        previous_ids = previous_mask = None

        def prepare(inputs):
            from transformers import DynamicCache

            nonlocal features, cache, previous_ids, previous_mask
            pixels = inputs.pop('pixel_values')
            ids = inputs['input_ids']
            attention = inputs['attention_mask']
            shared = 0
            if cache is not None:
                # Leave at least one new position for generate(). Never include a
                # generated answer, even if it happens to match the new question.
                limit = min(previous_ids.shape[1], ids.shape[1] - 1, cache.get_seq_length())
                different = (
                    (previous_ids[0, :limit] != ids[0, :limit])
                    | (previous_mask[0, :limit] != attention[0, :limit])
                ).nonzero()
                shared = int(different[0, 0]) if different.numel() else limit
                if (ids[:, shared:] == self.model.config.image_token_id).any():
                    shared = 0
            previous_ids, previous_mask = ids, attention
            if shared:
                cache.crop(shared)
                inputs['past_key_values'] = cache
                # Full ids/mask preserve absolute positions. generate() consumes
                # only the uncached suffix, which contains no image placeholders.
                return inputs

            cache = DynamicCache(config=self.model.config.text_config)
            inputs['past_key_values'] = cache
            if features is None:
                features = self.model.get_image_features(pixels)
            embeds = self.model.get_input_embeddings()(ids)
            mask = self.model.model.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=features)
            inputs['inputs_embeds'] = embeds.masked_scatter(mask, features.to(embeds))
            return inputs

        return partial(self._generate, image=image, prepare_inputs=prepare)


class TaskThread(threading.Thread):
    def __init__(self, uid, model, token_file, far_snapshot):
        super().__init__(name=f'go2-task-{uid}')
        self.uid, self.model, self.token_file = uid, model, token_file
        self.far_snapshot = far_snapshot
        self.code = None

    def run(self):
        try:
            from .live_worker import launch

            options = {'far_snapshot': self.far_snapshot} if self.far_snapshot is not None else {}
            launch(['--execute', self.uid], onboard_model=self.model, token_file=self.token_file, **options)
        except Exception:
            self.code = 1
            raise
        else:
            self.code = 0

    def poll(self):
        return None if self.is_alive() else self.code


class OnboardTasks(LiveTasks):
    far_snapshot = None

    def __init__(self, watch, root, model_path, token_file, *, model=None):
        self.inference = '端侧推理 · Jetson' if model is not None else '端侧推理 · Transformers'
        if model is None:
            model = OnboardModel(str(model_path))
        super().__init__(watch, root, None, model)
        self.token_file = Path(token_file)

    def _start_worker(self, uid, folder):
        worker = TaskThread(uid, self.model, self.token_file, self.far_snapshot)
        worker.start()
        return worker
