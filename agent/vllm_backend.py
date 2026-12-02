"""Cloud backend that talks to an OpenAI-compatible server (vLLM) with the same chat() interface as QwenBackend."""
import base64
import io
import time

import requests


class OpenAIBackend:
    def __init__(self, url, model, timeout=120, thinking=False):
        self.url, self.model, self.timeout, self.thinking = url.rstrip('/'), model, timeout, thinking
        self.session = requests.Session()

    @staticmethod
    def _part(p):
        if p.get('type') == 'image':
            buf = io.BytesIO()
            p['image'].convert('RGB').save(buf, 'JPEG', quality=90)
            return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()}}
        return {'type': 'text', 'text': p['text']}

    def chat(self, messages, max_new_tokens):
        msgs = [{'role': m['role'], 'content': [self._part(p) for p in m['content']]} for m in messages]
        body = {'model': self.model, 'messages': msgs, 'max_tokens': max_new_tokens, 'temperature': 0.0,
                'chat_template_kwargs': {'enable_thinking': self.thinking}}
        t = time.time()
        r = self.session.post(self.url + '/v1/chat/completions', json=body, timeout=self.timeout)
        r.raise_for_status()
        d = r.json()
        u = d.get('usage') or {}
        return d['choices'][0]['message']['content'] or '', {
            'latency_s': round(time.time() - t, 3), 'input_tokens': u.get('prompt_tokens'), 'output_tokens': u.get('completion_tokens')}
