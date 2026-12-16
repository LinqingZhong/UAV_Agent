"""Exercise the two deployment paths without loading GPU libraries or opening the SDK."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from uav_agent.robot import Observation
from uav_agent.unitree import watch
from uav_agent.unitree.jetson import JetsonModel, load_jetson
from uav_agent.unitree.live_tasks import LiveTasks
from uav_agent.unitree.onboard import OnboardTasks


class DeploymentTest(unittest.TestCase):
    def test_modes_are_exclusive(self):
        desktop = watch.parse_args(['--live-input', '--far-ssh', 'user@go2'])
        self.assertTrue(desktop.live_input)
        self.assertIsNone(desktop.jetson)
        self.assertEqual(watch.parse_args(['--jetson', 'joint']).jetson, Path('joint'))
        self.assertFalse(watch.parse_args([]).live_input)
        for args in (
            ['--live-input'],
            ['--jetson', 'j', '--live-input'],
            ['--jetson', 'j', '--far-ssh', 'user@go2'],
            ['--jetson', 'j', '--onboard-model', 'm'],
        ):
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                watch.parse_args(args)

    def test_missing_assets_fail_before_serving(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(FileNotFoundError, 'Jetson asset'),
        ):
            load_jetson(Path(directory), Path(directory))

    def test_console_identifies_resident_model(self):
        monitor = Mock()
        monitor.snapshot.return_value = {'running': False}
        model = Mock()
        tasks = OnboardTasks(monitor, Path('.'), 'joint', 'sdk.token', model=model)
        self.assertIs(tasks.model, model)
        self.assertEqual(tasks.snapshot()['inference'], '端侧推理 · Jetson')
        self.assertEqual(
            LiveTasks(monitor, Path('.'), 'user@go2', model).snapshot()['inference'], '笔记本推理'
        )


class JetsonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.encoder = Mock()
        self.encoder.encode.return_value = b'embeddings'
        self.lib = Mock()
        self.lib.load_model.return_value = 0
        with patch('uav_agent.unitree.jetson.ct.CDLL', return_value=self.lib), patch('atexit.register'):
            self.model = JetsonModel(root, self.encoder, root / 'visual.jsonl')
        buf = io.BytesIO()
        Image.new('RGB', (320, 240)).save(buf, format='JPEG')
        self.obs = Observation(buf.getvalue(), {}, (0.0, 0.0, 0.0), 0.0, 0, 0.0)

    def test_only_grounding_reuses_image_prefix(self):
        self.lib.ask.side_effect = [b'Yes', b'tree[[100, 100, 600, 750]]', b'No', b'No', b'A']
        result = self.model._detect('tree', self.obs)
        self.assertFalse(result.confirmed)
        self.assertTrue(result.uncertain)
        self.assertEqual(result.box, (100, 100, 600, 750))
        self.assertFalse(self.model._detect('tree', self.obs).confirmed)
        self.assertEqual(self.model._generate('choose', 1, choices='AB'), 'A')
        calls = self.lib.ask.call_args_list
        self.assertEqual([call.args[4] for call in calls], [1, -1, 1, 1, 0])
        self.assertEqual(self.encoder.encode.call_count, 3)
        self.assertIn(b'Answer Yes or No.', calls[0].args[0])
        self.assertEqual(calls[-1].args[2], b'AB')

    def test_native_failure_cannot_be_reported_as_absence(self):
        self.lib.ask.return_value = b'ERROR: decode failed'
        with self.assertRaisesRegex(RuntimeError, 'decode failed'):
            self.model._detect('tree', self.obs)
