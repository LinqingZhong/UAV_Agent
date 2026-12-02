"""Edge side: a 1B VLM per drone turns camera frames into a compact semantic object map.

Nothing image-like leaves the drone. Each EdgeNode keeps a list of standing queries (set from the cloud's
skills: patrol stop_at landmark, track target), runs them on the latest frame, projects detections to
world ground coordinates with the known camera mounting + body attitude, fuses them into an object memory,
and produces a small JSON report for the cloud.

InternVL3.5-1B observations (probe_1b.py): native <ref>/<box> grounding is accurate for the car, JSON-format
boxes are not; grounding always returns a box even when the object is absent, and full-image yes/no gave a
false "red car" on a car-free frame. Hence: landmarks = yes/no gate + box + 2-frame confirmation;
target = box + zoomed-crop yes/no verification + distance gate against the running estimate.
"""
import io
import math
import re
import threading
import time

from PIL import Image

from patrol_agent import CAM, pixel_to_ground, r1, yaw_of

BOX = re.compile(r'\[\[?\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]')
YES = re.compile(r'^\s*(yes|是)', re.I)


class EdgeVLM:
    """fast=True: image preprocessing on GPU, grounding answer prefilled with '<ref>..</ref><box>[[' and stopped at ']]'
    (probe: 1.3 s -> ~0.75 s per box, same boxes). slowdown>1 sleeps (slowdown-1) x the call time to emulate a slower chip."""
    def __init__(self, model_path, device='cuda:0', fast=False, slowdown=1.0):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map=device).eval()
        self.fast, self.slowdown = fast, slowdown
        self._stop = None
        if fast:
            # HF stop_strings rebuilds a vocab table on every generate() call (~1 s here); precompute once instead.
            from transformers import StoppingCriteria, StoppingCriteriaList
            vocab = self.processor.tokenizer.convert_ids_to_tokens(list(range(len(self.processor.tokenizer))))
            ids = {i for i, tok in enumerate(vocab) if tok and ']' in tok}
            tok = self.processor.tokenizer

            class CloseBracket(StoppingCriteria):
                def __call__(self, input_ids, scores, **kw):
                    last = int(input_ids[0, -1])
                    return last in ids and ']]' in tok.decode(input_ids[0, -3:])
            self._stop = StoppingCriteriaList([CloseBracket()])

    def _inputs(self, img, text, prefix=''):
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
        prompt = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + prefix
        kw = {'device': str(self.model.device)} if self.fast else {}
        return self.processor(text=[prompt], images=[img], return_tensors='pt', **kw).to(self.model.device, dtype=self.torch.bfloat16)

    def _chat(self, img, text, max_new, prefix='', stop=None):
        t = time.time()
        inp = self._inputs(img, text, prefix)
        kw = {'stopping_criteria': self._stop} if stop and self._stop is not None else {}
        with self.torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False, **kw)
        new = out[0, inp['input_ids'].shape[1]:]
        lat = time.time() - t
        if self.slowdown > 1:
            time.sleep((self.slowdown - 1) * lat)
            lat *= self.slowdown
        return self.processor.decode(new, skip_special_tokens=True).strip(), round(lat, 3)

    def yesno(self, img, phrase):
        text, lat = self._chat(img, f'Is there {phrase} visible in this image? Answer yes or no.', 8)
        return bool(YES.match(text)), text, lat

    def ground(self, img, phrase):
        prompt = f'Please provide the bounding box coordinate of the region this sentence describes: <ref>{phrase}</ref>'
        if self.fast:
            text, lat = self._chat(img, prompt, 24, prefix=f'<ref>{phrase}</ref><box>[[', stop=']]')
            text = '[[' + text
        else:
            text, lat = self._chat(img, prompt, 40)
        m = BOX.search(text)
        if not m:
            return None, text, lat
        x1, y1, x2, y2 = (int(g) for g in m.groups())
        W, H = img.size
        box = [x1 * W / 1000, y1 * H / 1000, x2 * W / 1000, y2 * H / 1000]
        return (box if box[2] > box[0] and box[3] > box[1] else None), text, lat

    def caption(self, img):
        return self._chat(img, 'Describe this drone camera view in one short sentence: road layout, '
                               'water, buildings, vehicles.', 40)


def crop_zoom(img, box, min_side=64, out=224):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(min_side, 2.0 * max(box[2] - box[0], box[3] - box[1]))
    x1, y1 = max(0, cx - side / 2), max(0, cy - side / 2)
    x2, y2 = min(img.width, cx + side / 2), min(img.height, cy + side / 2)
    return img.crop((int(x1), int(y1), int(x2), int(y2))).resize((out, out))


class EdgeNode:
    """Per-drone edge state: standing queries, object memory, report building."""
    def __init__(self, vehicle, caption_every_s=30.0):
        self.vehicle = vehicle
        self.queries = {}   # label -> {'phrase', 'kind': 'landmark'|'target'}
        self.objects = {}   # label -> fused memory
        self.pending = {}   # landmark label -> last unconfirmed sighting
        self.scene, self.scene_t = None, -1e9
        self.caption_every_s = caption_every_s

    def set_queries(self, queries):
        for label in list(self.queries):
            if label not in queries:
                self.queries.pop(label)
        self.queries.update(queries)

    def remember(self, label, phrase, kind, xy, t, rng, bearing, box):
        o = self.objects.get(label)
        if o is None:
            o = self.objects[label] = {'label': label, 'phrase': phrase, 'kind': kind, 'xy': list(xy),
                                       'first_seen_t': t, 'n': 0}
        a = 1.0 if kind == 'target' else 0.5   # moving target: latest wins; landmarks: average
        o['xy'] = [o['xy'][k] * (1 - a) + xy[k] * a for k in range(2)]
        o.update(last_seen_t=t, n=o['n'] + 1, range_m=rng, bearing_deg=bearing, bbox_px=[round(b) for b in box])

    def report(self, t, state, skill):
        p = state['position']
        objects = []
        for o in self.objects.values():
            objects.append({'label': o['label'], 'kind': o['kind'], 'xy': r1(o['xy']),
                            'range_m': round(math.hypot(o['xy'][0] - p[0], o['xy'][1] - p[1]), 1),
                            'seen_ago_s': round(t - o['last_seen_t'], 1), 'n_obs': o['n']})
        return {'drone': self.vehicle, 't': round(t, 1), 'pos': r1(p),
                'heading_deg': round(math.degrees(yaw_of(state['orientation_xyzw']))),
                'speed_mps': round(math.hypot(*state['velocity'][:2]), 1), 'skill': skill,
                'watching': {k: q['phrase'] for k, q in self.queries.items()},
                'scene': self.scene, 'objects': objects}


class EdgeWorker:
    """One 1B instance shared round-robin by all EdgeNodes (simulated per-drone devices)."""
    def __init__(self, vlm, nodes, log, gate, target_weight=1, verify_needed=None):
        self.vlm, self.nodes, self.log, self.gate = vlm, nodes, log, gate  # gate(v, t, xy, range, pos, **ctx) -> reason|None
        self.verify_needed = verify_needed or (lambda v, t, xy: True)
        self.target_weight = target_weight   # 1B slots per cycle for a node with a tracking query
        self.frames = {}          # vehicle -> latest (t, png bytes, state)
        self.results = []         # accepted detections for the main loop
        self.lock = threading.Lock()
        self.stop = False
        self.last_cycle = {v: None for v in nodes}
        self.cycle_gaps = {v: [] for v in nodes}
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def push(self, vehicle, t, png, state):
        with self.lock:
            self.frames[vehicle] = (t, png, state)

    def poll(self):
        with self.lock:
            out, self.results = self.results, []
        return out

    def close(self):
        self.stop = True
        self.thread.join(timeout=60)

    def _emit(self, rec):
        self.log(rec)

    def _loop(self):
        cycle = 0
        while not self.stop:
            busy = False
            cycle += 1
            tracking = {v for v, n in self.nodes.items() if any(q['kind'] == 'target' for q in n.queries.values())}
            # While some drone tracks, the others get one 1B slot every target_weight cycles.
            order = [v for v in self.nodes if v in tracking or not tracking or cycle % self.target_weight == 0]
            for v in order:
                with self.lock:
                    frame = self.frames.pop(v, None)
                if frame is None:
                    continue
                busy = True
                self._process(self.nodes[v], *frame)
                if self.last_cycle[v] is not None:
                    self.cycle_gaps[v].append(round(time.time() - self.last_cycle[v], 2))
                self.last_cycle[v] = time.time()
            if not busy:
                time.sleep(0.02)

    def _project(self, box, state, kind):
        u = (box[0] + box[2]) / 2
        v = box[3] - (0.25 * (box[3] - box[1]) if kind == 'target' else 0.0)
        g = pixel_to_ground(u, v, state['position'], state['orientation_xyzw'])
        if g is None:
            return None, None, None
        p = state['position']
        rng = math.hypot(g[0] - p[0], g[1] - p[1])
        bearing = (math.degrees(math.atan2(g[1] - p[1], g[0] - p[0]) - yaw_of(state['orientation_xyzw'])) + 180) % 360 - 180
        return g, round(rng, 1), round(bearing)

    def _process(self, node, t, png, state):
        img = Image.open(io.BytesIO(png)).convert('RGB')
        v = node.vehicle
        for label, q in list(node.queries.items()):
            rec = {'drone': v, 'capture_t': round(t, 2), 'label': label, 'phrase': q['phrase'], 'kind': q['kind'],
                   'pos': r1(state['position']), 'steps': []}
            if q['kind'] == 'landmark':
                present, raw, lat = self.vlm.yesno(img, q['phrase'])
                rec['steps'].append({'stage': 'yesno', 'raw': raw, 'lat': lat})
                if not present:
                    rec['result'] = 'absent'
                    node.pending.pop(label, None)
                    self._emit(rec)
                    continue
            box, raw, lat = self.vlm.ground(img, q['phrase'])
            rec['steps'].append({'stage': 'ground', 'raw': raw, 'lat': lat, 'bbox_px': [round(b) for b in box] if box else None})
            if box is None:
                rec['result'] = 'no_box'
                self._emit(rec)
                continue
            g, rng, bearing = self._project(box, state, q['kind'])
            if q['kind'] == 'target' and g is not None and not self.verify_needed(v, t, g):
                rec['verify'] = 'skipped (near prediction)'
            elif q['kind'] == 'target':
                ok, raw, lat = self.vlm.yesno(crop_zoom(img, box), q['phrase'])
                rec['steps'].append({'stage': 'verify_crop', 'raw': raw, 'lat': lat})
                if not ok:
                    rec['result'] = 'verify_failed'
                    rec.update(bbox_px=[round(b) for b in box], ground_xy=r1(g) if g else None)
                    self._emit(rec)
                    continue
            rec.update(ground_xy=r1(g) if g else None, range_m=rng, bearing_deg=bearing, bbox_px=[round(b) for b in box])
            if g is None:
                rec['result'] = 'above_horizon'
            elif q['kind'] == 'target':
                reason = self.gate(v, t, g, rng, state['position'], box=box, png=png, state=state)
                if reason:
                    rec['result'] = 'gated: ' + reason
                else:
                    rec['result'] = 'accepted'
                    node.remember(label, q['phrase'], 'target', g, t, rng, bearing, box)
                    with self.lock:
                        self.results.append({'drone': v, 'label': label, 'kind': 'target', 't': t, 'xy': g,
                                             'bbox_px': [round(b) for b in box], 'png': png})
            else:
                # Every sighting goes up for cloud review (the 1B cannot tell "the" landmark from similar ones);
                # the runner rate-limits reviews. Box projection for large structures tracks the image bottom.
                rec['result'] = 'sighted'
                node.remember(label, q['phrase'], 'landmark', g, t, rng, bearing, box)
                with self.lock:
                    self.results.append({'drone': v, 'label': label, 'kind': 'landmark', 't': t, 'xy': g,
                                         'pos': list(state['position']), 'range_m': rng, 'png': png})
            self._emit(rec)
        if t - node.scene_t >= node.caption_every_s:
            text, lat = self.vlm.caption(img)
            node.scene, node.scene_t = text, t
            self._emit({'drone': v, 'capture_t': round(t, 2), 'label': '_scene', 'steps': [{'stage': 'caption', 'raw': text, 'lat': lat}],
                        'result': 'caption'})
