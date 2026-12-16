import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from robot_sdk.client import UnitreeClient
from robot_sdk.fleet_transport import UnitreeLink

from uav_agent.unitree.communication import PendingReads, TimedClient, agent_channel
from uav_agent.unitree.watch_link import WatchLink


class Communication(unittest.IsolatedAsyncioTestCase):
    async def test_pending_only(self):
        reads, gate = PendingReads(), threading.Event()

        def get():
            gate.wait(1)
            return object()

        a, b, c = [asyncio.create_task(reads.read(k, get)) for k in (1, 1, 2)]
        await asyncio.sleep(0)
        gate.set()
        one, two, three = await asyncio.gather(a, b, c)
        self.assertIs(one, two)
        self.assertIsNot(one, three)
        self.assertIsNot(one, await reads.read(1, get))
        self.assertEqual(reads.shared, 1)

    async def test_cancel_waiter(self):
        reads, gate = PendingReads(), threading.Event()
        a, b = [asyncio.create_task(reads.read(1, lambda: gate.wait(1))) for _ in range(2)]
        await asyncio.sleep(0)
        a.cancel()
        gate.set()
        with self.assertRaises(asyncio.CancelledError):
            await a
        self.assertTrue(await b)

    def test_media_only(self):
        link = WatchLink(dict(robot_id='test'))
        with patch.object(UnitreeLink, 'request', return_value={'epoch': 'abc'}) as fetch:
            for _ in range(2):
                link.request('/state')
                link.request('/projection-preview')
            self.assertEqual(fetch.call_count, 3)
            link.request('/map3d')
            self.assertEqual(link.map_epoch(), 'abc')
            fetch.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                link.request('/state')
            self.assertTrue(link.congested)

    def test_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'requests.jsonl'
            client = TimedClient('localhost', metrics=path)
            with patch.object(UnitreeClient, '_request', side_effect=[(b'abc', {}), TimeoutError()]):
                client._request('GET', '/jobs/private?wait=3')
                with self.assertRaises(TimeoutError):
                    client.state()
            a, b = map(json.loads, path.read_text().splitlines())
            self.assertEqual((a['bytes'], a['endpoint']), (3, '/jobs/:id'))
            self.assertEqual(b['status'], 'timeout')

    def test_channel(self):
        with agent_channel(None) as port:
            self.assertEqual(port, 8810)
        with self.assertRaises(ValueError):
            with agent_channel('-o invalid'):
                self.fail()
