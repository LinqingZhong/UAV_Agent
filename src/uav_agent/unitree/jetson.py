"""Jetson inference for the Go2 monitor. Native libraries are loaded only on request."""

import asyncio
import atexit
import ctypes as ct
import io
import json
import logging
import os
import threading
import time
from pathlib import Path

from ..models import YES
from ..robot import Observation
from .live_tasks import GREEN_TREE, compile_task
from .onboard import OnboardModel


class JetsonModel(OnboardModel):
    """One Q8 decoder and one single-tile FP16 encoder shared by preview and execution."""

    def __init__(self, joint, encoder, log_path):
        super().__init__(str(joint / 'both'))
        self.encoder = encoder
        self.log_path = log_path
        self.trace = threading.local()
        self.lib = ct.CDLL(str(joint / 'both/bridge.so'))
        self.lib.load_model.argtypes = [ct.c_char_p, ct.c_char_p]
        self.lib.load_model.restype = ct.c_int
        self.lib.release_model.argtypes = []
        self.lib.release_model.restype = None
        self.lib.ask.argtypes = [
            ct.c_char_p,
            ct.c_int,
            ct.c_char_p,
            ct.c_char_p,
            ct.c_int,
            ct.c_bool,
            ct.POINTER(ct.c_double),
        ]
        self.lib.ask.restype = ct.c_char_p
        weights = joint / 'both/InternVL3_5-1B-Q8_0.gguf'
        rc = self.lib.load_model(bytes(weights), None)
        if rc:
            self.lib.release_model()
            raise RuntimeError(f'GGUF load failed at stage {rc}')
        # Wait for non-daemon task threads before releasing the shared native context.
        atexit.register(self.lib.release_model)

    def _screen_frame(self, ask, target, on_direction=None):
        reply = ask(f'Is the object "{target}" clearly visible in this image? Answer Yes or No.', 8)
        return bool(YES.match(reply)), reply

    def _frame_questions(self, image):
        # InternVL holds the generation lock across the full frame and crop.
        cached = False

        def question(prompt, limit, choices=''):
            nonlocal cached
            answer = self._generate(prompt, limit, image, choices, cached=cached)
            cached = True
            return answer

        return question

    def _generate(self, text, tokens, image=None, choices='', *, image_options=None, cached=False):
        start = time.perf_counter()
        # The native ABI uses -1 for prefix reuse, 0 for text and 1 for a new tile.
        tiles = -1 if cached else int(image is not None)
        pixels = self.encoder.encode(image) if tiles == 1 else None
        encoder_time = time.perf_counter() - start if tiles == 1 else 0.0
        stats = (ct.c_double * 6)()
        raw = self.lib.ask(text.encode(), tokens, choices.encode(), pixels, tiles, False, stats)
        if raw is None:
            raise RuntimeError('Native decoder returned no result')
        answer = raw.decode(errors='replace').strip()
        if answer.startswith('ERROR:'):
            raise RuntimeError(answer)
        if getattr(self.trace, 'calls', None) is not None:
            self.trace.calls.append(
                {
                    'tiles': max(tiles, 0),
                    'vision_s': stats[0] + encoder_time,
                    'first_s': stats[1] + encoder_time,
                    'decode_s': stats[2],
                    'generated': int(stats[3]),
                    'cached': int(stats[4]),
                    'prompt': int(stats[5]),
                    'answer': answer,
                    'elapsed_s': time.perf_counter() - start,
                }
            )
        return answer

    def _detect(self, *args, **kwargs):
        start = time.monotonic()
        self.trace.calls = []
        try:
            result = super()._detect(*args, **kwargs)
            row = {
                'ts': time.time(),
                'seconds': time.monotonic() - start,
                'confirmed': result.confirmed,
                'uncertain': result.uncertain,
                'box': result.box,
                'calls': self.trace.calls,
            }
            try:
                with self.log_path.open('a', encoding='utf8') as stream:
                    print(json.dumps(row), file=stream)
            except OSError:
                logging.getLogger(__name__).exception('Cannot write Jetson inference timings')
            return result
        finally:
            del self.trace.calls


async def warm(model):
    """Exercise planning, image encoding and crop verification without submitting a task."""
    from PIL import Image

    await model.warm_up()
    buffer = io.BytesIO()
    Image.new('RGB', (960, 540), (128, 128, 128)).save(buffer, format='JPEG')
    blank = Observation(buffer.getvalue(), {}, (0.0, 0.0, 0.0), 0.0, 0, 0.0)
    await model.detect(GREEN_TREE, blank)
    await model.detect(GREEN_TREE, blank, suggested_box=(300, 300, 650, 650))
    plan, _ = await compile_task(model, '寻找绿色假树，到达绿色假树，然后返回起点')
    if [s.skill for s in plan] != ['find', 'approach_target', 'return_home']:
        raise RuntimeError('Unexpected plan during Jetson warm-up')


def load_jetson(joint: Path, root: Path):
    lab = Path(os.environ.get('GO2_LAB', Path.home() / 'go2-onboard-lab'))
    runtime = lab / 'current/trt'
    checkpoint = lab / 'InternVL3_5-1B-HF'
    required = [
        checkpoint / 'config.json',
        runtime / 'libgo2trt.so',
        joint / 'pre.plan',
        joint / 'post.plan',
        joint / 'attn.so',
        joint / 'both/bridge.so',
        joint / 'both/InternVL3_5-1B-Q8_0.gguf',
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'Missing Jetson asset: {path}')
    from .jetson_vision import Encoder

    model = JetsonModel(joint, Encoder(checkpoint, runtime, joint), root / 'visual.jsonl')
    asyncio.run(warm(model))
    print('Go2 Jetson ready (TensorRT FP16 + llama.cpp Q8_0)', flush=True)
    return model
