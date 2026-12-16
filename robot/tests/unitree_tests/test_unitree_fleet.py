"""Drive the fleet adapter through a loopback Go2 gateway without ROS or hardware."""

import tempfile
import threading
import time
import unittest
from pathlib import Path

from robot_sdk.fleet import Fleet
from robot_sdk.unitree.gateway import serve
from robot_sdk.unitree.waypoints import Routes


class Backend:
    name = '/test/follow_waypoints'

    def ready(self):
        return True

    def odometry(self):
        return dict(position=[1.0, 2.0, 0.3], received_age_s=0.01)

    def follow(self, params, cancel, update):
        update(current_waypoint=0)
        return (5, [0]) if cancel.wait(5) else (4, [])


class Drive:
    manual_until = 0.0
    lease_epoch = 'test'
    ready = False

    def state(self):
        return dict(
            ready=self.ready,
            lease_confirmed=self.ready,
            reason=self.reason(),
            manual_ready=self.ready,
            manual_active=bool(self.manual_until),
        )

    def manual(self, body, release=False):
        self.manual_until = 0.0 if release else time.monotonic() + 0.4
        self.last_command = body

    def reason(self):
        return '' if self.ready else '等待租约'

    def stop(self):
        pass


class Monitor:
    def state(self):
        return {'battery': {'age_s': 0.1, 'soc_pct': 50, 'bus_voltage_v': 28.5}}

    def capture(self):
        return time.time(), b'\xff\xd8\xff\xd9'


class UnitreeFleetTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        token = Path(self.temp.name) / 'token'
        token.write_text('test', encoding='utf-8')
        self.routes = Routes(Backend())
        self.routes.drive = Drive()
        self.gateway = serve(self.routes, 'go2_01', '127.0.0.1', 0, 'test', Monitor())
        threading.Thread(target=self.gateway.serve_forever, daemon=True).start()
        self.fleet = Fleet(
            [
                dict(
                    id='go2_01',
                    robot_id='go2_01',
                    kind='dog',
                    provider='unitree',
                    token_file=str(token),
                    sdk_port=self.gateway.server_port,
                )
            ]
        )
        self.device = self.fleet.devices['go2_01']

    def tearDown(self):
        if self.routes.active:
            self.routes.cancel(self.routes.active.id)
        self.fleet.close()
        self.gateway.shutdown()
        self.gateway.server_close()
        self.temp.cleanup()

    def action(self, action, **fields):
        return self.fleet.batch(dict(action=action, ids=['go2_01'], **fields))[0]['ok']

    def test_camera_readiness_route_retry_cancel_and_receipt(self):
        self.assertTrue(self.action('connect', on=True))
        view = self.device.view()
        self.assertEqual(view['position'], [1.0, 2.0, 0.3])
        self.assertEqual(view['battery'], 0.5)
        self.assertFalse(view['motion_ready'])
        self.assertEqual(self.device.camera(), b'\xff\xd8\xff\xd9')
        route = dict(frame='map', points=[[1.0, 2.0, 0.3], [2.0, 3.0, 0.3]], task_id='abc')
        self.assertFalse(self.action('go2_route', route=route))
        self.assertTrue(self.action('control', on=True))
        self.assertFalse(self.action('go2_route', route=dict(route, execution='live')))
        self.assertTrue(self.action('go2_route', route=route))
        job_id = self.device.job['id']
        self.assertTrue(self.action('go2_route', route=route))
        self.assertEqual(self.device.job['id'], job_id)
        self.assertEqual(self.routes.jobs[job_id].params, dict(route, execution='preview'))
        self.assertTrue(self.action('hover'))
        self.assertEqual(self.routes.snapshot(job_id, 2)['phase'], 'canceled')
        self.device._poll(force=True)
        self.assertEqual(self.device.view()['job']['phase'], 'canceled')

    def test_group_offset_and_live_lock(self):
        self.assertTrue(self.action('connect', on=True))
        self.assertTrue(self.action('control', on=True))
        self.assertFalse(self.action('jog', seq=1, axes=[1.0, 0.0, 0.0, 0.0]))
        self.assertFalse(self.action('takeoff'))
        args = dict(offset=[0.4, 0.0, 0.0], task_id='test-live', go2_execution='live')
        self.assertFalse(self.action('waypoint', **args))
        self.routes.drive.ready = True
        self.assertTrue(self.action('waypoint', **args))
        job_id = self.device.job['id']
        self.assertEqual(
            self.routes.jobs[job_id].params,
            dict(points=[args['offset']], frame='base_link', task_id='test-live', execution='live'),
        )
        self.assertTrue(self.action('control', on=False))
        self.assertEqual(self.routes.snapshot(job_id, 2)['phase'], 'canceled')

    def test_keyboard_body_speed_and_release(self):
        drive = self.routes.drive
        drive.ready = True
        self.assertTrue(self.action('connect', on=True))
        self.assertTrue(self.action('control', on=True))
        self.assertTrue(self.action('jog', axes=[1.0, 0.0, 0.0, 1.0], gesture=1, seq=2))
        self.assertEqual(drive.last_command['vx'], 0.30)
        self.assertEqual(drive.last_command['gesture'], 1)
        self.assertGreater(drive.last_command['yaw_rate'], 0)
        self.assertFalse(
            self.action('go2_route', route=dict(frame='base_link', points=[[1, 0, 0]], task_id='busy'))
        )
        self.assertTrue(self.action('release', seq=3))
        self.assertFalse(drive.manual_until)
