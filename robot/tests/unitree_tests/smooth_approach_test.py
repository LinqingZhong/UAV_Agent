"""Offline checks for the Jetson watch server, route hints and turn frame shedding."""

import asyncio
import gzip
import io
import json
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock
from urllib.request import Request, urlopen

from PIL import Image
from robot_sdk.fleet import ConsoleServer
from robot_sdk.unitree.waypoints import route_params

from uav_agent.unitree.turn_scan import TurnScan
from uav_agent.unitree.watch_link import WatchHandler, preview_jpeg


class PreviewTests(unittest.TestCase):
    def test_rgb_preview(self):
        data = io.BytesIO()
        Image.new('RGB', (1920, 1080), 'green').save(data, format='JPEG')
        self.assertEqual(Image.open(io.BytesIO(preview_jpeg(data.getvalue()))).size, (800, 450))
        self.assertEqual(Image.open(data).size, (1920, 1080))

    def test_preview_compression(self):
        fleet = Mock()
        fleet.state.return_value = []
        with ConsoleServer(0, fleet, None, {}) as server:
            server.RequestHandlerClass = WatchHandler
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                for encoding in ('gzip', 'identity', 'gzip;q=0'):
                    req = Request(
                        f'http://127.0.0.1:{server.server_port}/api/fleet',
                        headers={'Accept-Encoding': encoding},
                    )
                    with urlopen(req, timeout=3) as r:
                        body = r.read()
                        self.assertEqual(
                            r.headers.get('Content-Encoding'), 'gzip' if encoding == 'gzip' else None
                        )
                        if encoding == 'gzip':
                            body = gzip.decompress(body)
                        self.assertEqual(json.loads(body)['devices'], [])
            finally:
                server.shutdown()
                t.join()

    def test_hint_only_for_static_live_approach(self):
        base = dict(
            frame='map',
            points=[[1, 0, 0.3]],
            task_id='a',
            execution='live',
            approach_epoch='static:x',
            approach_target=[2.25, 0],
        )
        self.assertEqual(route_params(base)['approach_target'], [2.25, 0])
        for changes in [
            dict(approach_epoch='other'),
            dict(execution='preview'),
            dict(approach_target=[float('nan'), 0]),
            dict(approach_target=[1, 0]),
            dict(observe_yaw_rad=1),
        ]:
            with self.assertRaises(ValueError):
                route_params(dict(base, **changes))


class TurnQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_latest_waits_and_completed_hint_survives(self):
        calls = []
        release = asyncio.Event()

        async def detect(target, obs):
            calls.append(obs.heading)
            await release.wait()
            return NS(box=None, confirmed=obs.heading == 0.5, uncertain=False, detail='ok')

        async def current(task, plan):
            return await task

        agent = NS(
            record=Mock(),
            _current=current,
            skills=NS(observe=AsyncMock()),
            memory=NS(store_image=lambda obs: str(obs.heading)),
        )
        scan = TurnScan(agent, NS(revision=1), 'view', 'tree', detect, 0, 3.0)
        for h in (0.5, 1.0, 1.5):
            agent.skills.observe.return_value = NS(heading=h)
            await scan.progress(None, dict(heading=h))
            await asyncio.sleep(0)
        self.assertEqual(calls, [0.5])
        self.assertEqual(scan.latest[0].heading, 1.5)
        release.set()
        self.assertEqual(await scan.finish(), 0.5)
        self.assertEqual(calls, [0.5])
        await scan.close()
