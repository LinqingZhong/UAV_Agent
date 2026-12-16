"""Include the workstation Go2 suite in standard Agent test discovery."""

import unittest
from pathlib import Path


def load_tests(loader, tests, pattern):
    directory = Path(__file__).resolve().parents[1] / 'robot' / 'tests' / 'unitree_tests'
    return unittest.TestLoader().discover(str(directory), pattern='*_test.py', top_level_dir=str(directory))
