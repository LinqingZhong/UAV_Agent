"""Exercise the device payload without adding the workstation SDK to sys.path."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class StandaloneGo2Test(unittest.TestCase):
    def test_copy_and_start_components(self):
        source = Path(__file__).resolve().parents[2] / 'robot_sdk' / 'unitree'
        with tempfile.TemporaryDirectory() as directory:
            shutil.copytree(source, Path(directory) / 'unitree', ignore=shutil.ignore_patterns('__pycache__'))
            probe = """
import json, os, runpy, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, os.getcwd())
from unitree import gateway, waypoints, map_feed
config = json.loads(Path('unitree/robot.json').read_text())
with patch.dict(os.environ, UNITREE_SDK_TOKEN='fixture'), patch.object(gateway, 'run') as start:
    sys.argv = ['unitree', 'gateway']
    runpy.run_module('unitree', run_name='__main__')
    start.assert_called_once_with(config, '127.0.0.1', 8810, 'fixture')
for component, expected in [('planner', 'waypoint_preview.launch.py'), ('chassis', 'velocity_bridge')]:
    with patch.object(os, 'execvp', side_effect=SystemExit) as execute:
        sys.argv = ['unitree', component]
        try:
            runpy.run_module('unitree', run_name='__main__')
        except SystemExit:
            pass
        assert expected in execute.call_args.args[1]
assert 'robot_sdk' not in sys.modules
"""
            subprocess.run([sys.executable, '-I', '-B', '-c', probe], cwd=directory, check=True)
