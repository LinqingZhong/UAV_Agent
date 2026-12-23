"""Heartbeat survives a busy asyncio loop and stops on cancellation or RPC failure."""

import asyncio
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

from robot_sdk.go2.motion import Controller
from robot_sdk.go2.service import Handler

from uav_agent.go2_heartbeat import Go2Heartbeat, Go2HeartbeatClient


class HeartbeatConnection(unittest.TestCase):
    def test_heartbeats_reuse_one_authenticated_connection_and_reject_revocation(self):
        peers = []

        class CountingHandler(Handler):
            def handle_request(self):
                peers.append(self.client_address)
                super().handle_request()

            do_GET = do_POST = handle_request

        hardware = SimpleNamespace(
            move=lambda *args: None, route=lambda value: None, state=lambda: {}, close=lambda: None
        )
        controller = Controller(hardware, False)
        self.addCleanup(controller.close)
        owner = 'b' * 32
        controller.operator(owner, 'acquire')
        controller.operator(owner, 'link_watch')
        server = ThreadingHTTPServer(('127.0.0.1', 0), CountingHandler)
        server.token, server.control = 'fixture', controller
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = Go2HeartbeatClient('127.0.0.1', server.server_port, 'fixture', owner)
        self.addCleanup(client.close)
        for seq in (1, 2, 3):
            self.assertEqual(client.send(seq)['link_watch']['sequence'], seq)
        self.assertEqual(len(peers), 3)
        self.assertEqual(len(set(peers)), 1)
        controller.operator(owner, 'stop')
        with self.assertRaisesRegex(RuntimeError, 'expired heartbeat'):
            client.send(4)


class GroundHeartbeat(unittest.IsolatedAsyncioTestCase):
    async def test_blocked_planner_loop_does_not_delay_heartbeats(self):
        sent = []
        beat = Go2Heartbeat(lambda seq: sent.append((seq, threading.get_ident())), 0.02)
        task = asyncio.create_task(beat.run())
        await asyncio.sleep(0.03)
        before = len(sent)
        time.sleep(0.22)
        self.assertGreaterEqual(len(sent) - before, 5)
        self.assertTrue(all(tid != threading.get_ident() for _, tid in sent))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        count = len(sent)
        await asyncio.sleep(0.06)
        self.assertEqual(len(sent), count)
        self.assertFalse(beat.thread.is_alive())
        self.assertEqual([s for s, _ in sent], list(range(2, count + 2)))

    async def test_rpc_failure_propagates_and_does_not_restart_heartbeat(self):
        sent = []

        def send(seq):
            sent.append(seq)
            raise RuntimeError('control link failed')

        beat = Go2Heartbeat(send, 0.01)
        with self.assertRaisesRegex(RuntimeError, 'control link failed'):
            await asyncio.wait_for(beat.run(), 1)
        self.assertEqual(sent, [2])
        self.assertFalse(beat.thread.is_alive())
        self.assertEqual(beat.summary()['error'], 'control link failed')
