import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from robot_sdk.fleet import ConsoleServer, Device
from robot_sdk.fleet_transport import FleetError
from robot_sdk.recording import FPS, ConsoleRecording

try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2, 'install the recording extra for MP4 tests')
class RecordingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'recordings'
        self.recorder = ConsoleRecording(self.root)
        self.device = Device({'id': 'OWL-01', 'provider': 'demo'}, '#fff')
        self.device.sdk = self.device.linked = True
        frame = np.full((72, 96, 3), (0, 0, 240), dtype=np.uint8)
        self.jpeg = cv2.imencode('.jpg', frame)[1].tobytes()
        self.device.camera = Mock(return_value=self.jpeg)
        self.screen = Mock(return_value=Image.new('RGB', (160, 90), 'blue'))
        source = patch('robot_sdk.recording.desktop_source', return_value=self.screen)
        source.start()
        self.addCleanup(source.stop)
        self.addCleanup(self.recorder.close)

    def wait_for(self, status):
        end = time.monotonic() + 5
        while time.monotonic() < end:
            state = self.recorder.view()
            if state['status'] == status:
                return state
            time.sleep(0.02)
        self.fail(f'expected {status}, got {state}')

    def check_files(self, state):
        folder = self.root / state['session']
        self.assertEqual(state['path'], f'recordings/{folder.name}')
        counts = []
        for name, shape, channel in [('fpv.mp4', (72, 96), 2), ('screen.mp4', (90, 160), 0)]:
            video = cv2.VideoCapture(str(folder / name))
            try:
                self.assertEqual(video.get(cv2.CAP_PROP_FPS), FPS)
                ok, frame = video.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape[:2], shape)
                self.assertGreater(frame[:, :, channel].mean(), 210)
                counts.append(video.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                video.release()
        self.assertEqual(*counts)
        return counts[0]

    def test_shared_web_switch_and_synchronised_files(self):
        fleet = SimpleNamespace(devices={self.device.id: self.device})
        with ConsoleServer(0, fleet, None, {}) as server:
            server.recording = self.recorder
            thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'

            def request(body=None, origin=base):
                req = Request(
                    base + '/api/recording',
                    data=json.dumps(body).encode() if body else None,
                    headers={'Content-Type': 'application/json', 'Origin': origin, 'X-Console-Page': '1'},
                )
                with urlopen(req, timeout=2) as response:
                    return json.load(response)

            try:
                for page in ['/agent.html', '/multi.html']:
                    with urlopen(base + page, timeout=2) as response:
                        html = response.read()
                    self.assertIn(b'id="record-toggle"', html)
                    self.assertIn(b'src="/recording.js"', html)
                start = {'action': 'start', 'device': self.device.id}
                with self.assertRaises(HTTPError) as denied:
                    request(start, 'https://example.org')
                self.assertEqual(denied.exception.code, 403)
                self.assertEqual(request()['status'], 'idle')
                session = request(start)['session']
                self.wait_for('recording')
                self.assertEqual(request()['device'], 'OWL-01')
                with self.assertRaises(HTTPError):
                    request(start)
                with self.assertRaises(HTTPError):
                    request({'action': 'stop', 'session': 'old'})
                with urlopen(base + '/api/camera/OWL-01', timeout=2) as response:
                    self.assertEqual(response.read(), self.jpeg)
                time.sleep(0.3)
                request({'action': 'stop', 'session': session})
                self.wait_for('idle')
                state = request()
                self.assertEqual(state['error'], '')
                self.assertGreaterEqual(self.check_files(state), 3)
            finally:
                server.shutdown()
                thread.join(2)

    def test_no_screen_capture_without_drone_frames(self):
        self.device.sdk = False
        with self.assertRaises(FleetError):
            self.recorder.start(self.device)
        self.device.sdk = True
        self.device.camera.side_effect = FleetError('相机未就绪')
        self.recorder.start(self.device)
        state = self.wait_for('idle')
        self.assertIn('相机未就绪', state['error'])
        self.screen.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_lost_camera_and_shutdown_finalize_both_files(self):
        with patch('robot_sdk.recording.CAMERA_TIMEOUT', 0.3):
            self.recorder.start(self.device)
            self.wait_for('recording')
            self.device.camera.side_effect = FleetError('offline')
            first = self.wait_for('idle')
        self.assertIn('相机已断开', first['error'])
        self.check_files(first)
        self.device.camera.side_effect = None
        self.recorder.start(self.device)
        self.wait_for('recording')
        self.recorder.close()
        last = self.recorder.view()
        self.assertEqual(last['status'], 'idle')
        self.assertEqual(last['error'], '')
        self.assertNotEqual(first['path'], last['path'])
        self.check_files(last)

    def test_no_browser_presence_ends_capture(self):
        with patch('robot_sdk.recording.PAGE_TIMEOUT', 0.3):
            self.recorder.start(self.device)
            final = self.wait_for('idle')
        self.assertIn('控制页已断开', final['error'])
        self.check_files(final)

    def test_only_leaving_the_last_page_stops_recording_after_navigation_grace(self):
        with patch('robot_sdk.recording.NAVIGATION_GRACE', 0.25):
            self.recorder.start(self.device)
            self.wait_for('recording')
            self.recorder.view(page='agent')
            self.recorder.leave('agent')
            self.recorder.view(page='fleet')
            self.recorder.view(page='second')
            self.recorder.leave('second')
            time.sleep(0.4)
            self.assertEqual(self.recorder.view()['status'], 'recording')
            self.recorder.leave('fleet')
            state = self.wait_for('idle')
        self.check_files(state)
