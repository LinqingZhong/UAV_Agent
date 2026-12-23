"""Stable deployment identity and onboard authority separation."""

import io
import os
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from robot_sdk.go2.deployment import _worker_config
from robot_sdk.go2.link import bundle


class PersistentDeployment(unittest.TestCase):
    def test_archive_uses_one_sdk_namespace_and_omits_desktop_transport(self):
        with zipfile.ZipFile(io.BytesIO(bundle())) as archive:
            names = archive.namelist()
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(name.startswith('robot_sdk/') for name in names))
        self.assertNotIn('robot_sdk/go2/link.py', names)
        for module in ('deployment', 'service', 'autonomy', 'manual_mapping', 'self_filter'):
            self.assertIn(f'robot_sdk/go2/{module}.py', names)

    def test_archive_identity_ignores_source_modification_times(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = ['go2/service.py', 'owl/map_feed.py'] + [
                name + '.py'
                for name in (
                    '__init__',
                    'client',
                    'mapping',
                    'ground_route',
                    'survey_map',
                    'survey_registration',
                )
            ]
            for name in files:
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b'pass\n')
            with patch('robot_sdk.go2.link.__file__', str(root / 'go2/link.py')):
                first = bundle()
                for name in files:
                    os.utime(root / name, (time.time() + 86400, time.time() + 86400))
                self.assertEqual(first, bundle())

    def test_readonly_upgrade_preserves_worker_permissions_and_motion_settings(self):
        request = dict(
            token='attachment', allow_motion=False, size=123, motion_limits=dict(max_speed_m_s=0.2)
        )
        desired = dict(allow_motion=True, motion_limits=dict(max_speed_m_s=1), release='fixture')
        worker = _worker_config(request, desired, '/private/tasks')
        self.assertTrue(worker['allow_motion'])
        self.assertEqual(worker['motion_limits'], desired['motion_limits'])
        self.assertFalse(request['allow_motion'])
        self.assertNotIn('size', worker)

    def test_archive_identity_does_not_change_when_only_clock_changes(self):
        now = time.time()
        with patch('zipfile.time.time', return_value=now):
            first = bundle()
        with patch('zipfile.time.time', return_value=now + 86400):
            second = bundle()
        self.assertEqual(first, second)
