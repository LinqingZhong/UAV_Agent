"""Edge detector backed by Qwen3-VL (e.g. the 8B) with the same interface as edge.EdgeVLM (ground / yesno).

Used to test whether a stronger edge model removes the perception bottleneck. Qwen3-VL grounds natively:
it answers JSON [{"bbox_2d": [x1, y1, x2, y2], "label": ...}] with coordinates normalised to 0-1000.
ground() returns the first box (same single-box contract as the 1B path); all boxes are kept in the raw text.
"""
import json
import re
import threading
import time

BOX = re.compile(r'"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]')
YES = re.compile(r'^\s*(yes|是)', re.I)
SHARED_LOCK = threading.Lock()                       # serialises all users of a shared model


class QwenEdge:
    def __init__(self, model_path=None, device='cuda:0', share=None):
        """share: an agent3.QwenBackend to reuse (same weights as the cloud, when GPU memory is short)."""
        import torch
        self.torch = torch
        if share is not None:
            self.processor, self.model = share.processor, share.model
        else:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            self.processor = AutoProcessor.from_pretrained(model_path)
            self.model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, device_map=device).eval()
        self.lock = SHARED_LOCK if share is not None else threading.Lock()

    def _chat(self, img, text, max_new):
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': text}]}]
        with self.lock:
            t = time.time()
            inputs = self.processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                                        return_dict=True, return_tensors='pt').to(self.model.device)
            with self.torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            new = out[0, inputs['input_ids'].shape[1]:]
            return self.processor.decode(new, skip_special_tokens=True).strip(), round(time.time() - t, 3)

    def yesno(self, img, phrase):
        text, lat = self._chat(img, f'Is there {phrase} visible in this image? Answer yes or no.', 4)
        return bool(YES.match(text)), text, lat

    def ground(self, img, phrase):
        text, lat = self._chat(img, f'Locate {phrase} in the image. Output the bounding box in JSON format '
                                    f'[{{"bbox_2d": [x1, y1, x2, y2], "label": "..."}}]. If there is none, output [].', 80)
        m = BOX.search(text)
        if not m:
            return None, text, lat
        x1, y1, x2, y2 = (float(g) for g in m.groups())
        W, H = img.size
        box = [x1 * W / 1000, y1 * H / 1000, x2 * W / 1000, y2 * H / 1000]
        return (box if box[2] > box[0] and box[3] > box[1] else None), text, lat
