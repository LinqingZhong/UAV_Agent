"""No physical robot, SSH or GPU is used in these tests."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from uav_agent.unitree.live_tasks import GREEN_TREE, LiveTasks


class LivePreviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = Mock()
        self.model.select_action = AsyncMock(return_value='find')
        self.model.compile_instruction = AsyncMock(return_value={'steps': [{'skill': 'status'}]})
        watch = Mock()
        watch.snapshot.return_value = {'id': 'previous', 'running': False}
        self.tasks = LiveTasks(watch, self.root, 'u@host', self.model)
        start = patch('uav_agent.unitree.live_tasks.subprocess.Popen')
        self.spawn = start.start()
        self.addCleanup(start.stop)
        self.spawn.return_value.poll.return_value = None

    def preview(self, text):
        return self.tasks.submit(dict(action='preview', instruction=text))

    def test_exact_plan_and_cancellation(self):
        self.model.select_action.side_effect = ['find', 'approach_target', 'return_home']
        text = '寻找绿色假树，到达绿色假树，然后返回起点'
        preview = self.preview(text)
        self.assertEqual(len(preview['labels']), 3)
        self.spawn.assert_not_called()
        request = dict(action='run', instruction=text, ticket=preview['ticket'])
        with self.assertRaises(ValueError):
            self.tasks.submit(dict(request, instruction='向前移动1米'))
        result = self.tasks.submit(request)
        self.assertTrue(result['running'])
        uid = result['id']
        spec = json.loads((self.root / uid / 'instruction.json').read_bytes())
        self.assertEqual(spec['steps'][0]['text'], GREEN_TREE)
        self.assertEqual(spec['steps'][1]['skill'], 'approach_target')
        self.assertEqual(self.model.select_action.await_count, 3)
        self.assertEqual(preview['skills'], ['find', 'approach_target', 'return_home'])
        self.assertEqual([s['skill'] for s in spec['steps']], preview['skills'])
        with self.assertRaises(ValueError):
            self.tasks.submit(request)
        with self.assertRaises(ValueError):
            self.tasks.submit(dict(action='cancel', id='previous'))
        self.tasks.submit(dict(action='cancel', id=uid))
        self.assertTrue((self.root / (uid + '.stop')).exists())
        self.spawn.return_value.poll.return_value = 1
        self.assertEqual(self.tasks.snapshot()['status'], 'cancelled')
        with self.assertRaises(ValueError):
            self.tasks.submit(request)
        self.spawn.assert_called_once()

    def test_reject_without_start(self):
        for raw in [
            dict(skill='takeoff'),
            dict(skill='move', offset_m=[3, 0, 0]),
            dict(skill='move', offset_m=[0, 0, 1]),
            dict(skill='land'),
        ]:
            self.model.compile_instruction.return_value = dict(steps=[raw])
            with self.assertRaises(ValueError):
                self.preview('向前移动3米')
        for text in ['不要移动', '到达它', '取消任务', '']:
            with self.assertRaises(ValueError):
                self.preview(text)
        self.spawn.assert_not_called()

    def test_expiry(self):
        result = self.preview('查看电量')
        with patch('uav_agent.unitree.live_tasks.time.monotonic', return_value=1e20):
            with self.assertRaises(ValueError):
                self.tasks.submit(dict(action='run', instruction='查看电量', ticket=result['ticket']))
        self.spawn.assert_not_called()

    def test_generic_target_and_explicit_move(self):
        self.model.compile_instruction.side_effect = [{'steps': [dict(skill='move', offset_m=[1, 0, 0])]}]
        self.assertIn('蓝色水瓶', self.preview('找到蓝色水瓶')['labels'][0])
        self.assertTrue(self.preview('前进1米')['moving'])
        self.spawn.assert_not_called()

    def test_disagreement_never_invents_approach(self):
        self.model.select_action.side_effect = ['find', 'find']
        with self.assertRaisesRegex(ValueError, '不一致'):
            self.preview('寻找绿色假树，到达绿色假树')
        self.spawn.assert_not_called()

    def test_omitted_approach_stays_omitted(self):
        self.model.select_action.side_effect = ['find', 'return_home']
        self.assertEqual(self.preview('寻找绿色假树，然后返回起点')['skills'], ['find', 'return_home'])
        self.spawn.assert_not_called()

    def test_comparison_cannot_start_or_issue_ticket(self):
        self.model.select_action.return_value = 'approach_target'
        with patch('uav_agent.unitree.plan_comparison.propose', return_value=([], '["返回"]')):
            result = self.tasks.submit(dict(action='compare', instruction='到达蓝色水瓶'))
        self.assertEqual(result['model_output'], '["返回"]')
        self.assertEqual(len(result['hybrid']), 2)
        self.assertNotIn('ticket', result)
        self.assertIsNone(self.tasks.pending)
        self.spawn.assert_not_called()
