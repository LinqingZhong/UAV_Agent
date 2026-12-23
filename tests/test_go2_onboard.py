"""Desktop observers neither own nor cancel the onboard execution on link loss."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from uav_agent.go2_onboard import build_onboard_settings, execute_onboard
from uav_agent.memory import MissionMemory


class OnboardObserver(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.memory = MissionMemory(Path(tmp.name))
        self.addCleanup(self.memory.close)
        self.profile = SimpleNamespace(
            device='GO2-01',
            directory=Path(tmp.name) / 'maps',
            mission=dict(timeout_s=900, exploration=dict(max_leg_m=3, spacing_m=0.4, max_actions=160)),
        )
        self.owner = 'b' * 32

    def test_generated_map_name_is_stable_for_a_request_id(self):
        first = build_onboard_settings(self.profile, '全局建图，返回起点', self.owner)
        second = build_onboard_settings(self.profile, '全局建图，返回起点', self.owner)
        self.assertEqual(first, second)
        self.assertTrue(first['return_home'])
        self.assertEqual(first['max_leg_m'], 3)
        self.assertEqual(build_onboard_settings(self.profile, '前进1米', self.owner), None)

    async def test_connection_loss_does_not_send_stop_or_resubmit(self):
        calls = []

        def request(method, path, body=None):
            calls.append((method, path))
            if method == 'POST' and path == '/autonomy':
                return dict(task=dict(task_id=self.owner, status='running', phase='exploring'))
            raise TimeoutError('observer connection lost')

        client = SimpleNamespace(_json=request)
        result = await execute_onboard(self.profile, client, '全局建图，返回起点', self.memory, self.owner)
        self.assertEqual(result['status'], 'detached')
        self.assertEqual(result['cleanup'], 'onboard_unobserved')
        self.assertEqual(calls, [('POST', '/autonomy'), ('GET', '/autonomy/' + self.owner)])

    async def test_terminal_reconnect_only_reads_existing_results(self):
        def unexpected(*args, **kwargs):
            self.fail('terminal observation tried to submit or control a task')

        client = SimpleNamespace(_json=unexpected)
        result = await execute_onboard(
            self.profile,
            client,
            '全局建图，返回起点',
            self.memory,
            self.owner,
            resume_status=dict(
                task_id=self.owner,
                status='completed',
                stopped=True,
                complete=True,
                returned_home=True,
                images={},
            ),
        )
        self.assertEqual(result['status'], 'completed')
        self.assertTrue(result['returned_home'])
