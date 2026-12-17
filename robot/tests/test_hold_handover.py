"""No ROS, publishers or hardware. Exercise actual goal checks and PositionTarget construction."""

import math
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_sdk.operator_control import OperatorControl
from robot_sdk.owl import OwlRobot, SafetyError, native


class Message:
    FRAME_LOCAL_NED = 1
    IGNORE_YAW_RATE = 2048

    def __init__(self):
        self.header = SimpleNamespace()
        self.position = SimpleNamespace()
        self.velocity = SimpleNamespace()
        self.acceleration_or_force = SimpleNamespace()


def transition(case='hold', frames=4, drift=(0.064796, 0.020606), ground=-0.0944601583, bias=-0.038):
    robot = OwlRobot(backend='ego_planner', flight_height_reference='vision')
    c = robot.ctrl
    clock = SimpleNamespace(t=1.0, armed=None, mode='POSCTL', epoch=0, x=0.0, y=0.0, bias=0.0)
    flags = dict(localisation_ok=True, odom_fresh=True, jump_recent=False, vision_epoch=1, frame='world')
    sent, modes, refused = [], [], []

    def state():
        armed = clock.armed is not None
        height = min(0.75, 0.30 * (clock.t - clock.armed)) if armed else 0.0
        return dict(
            position=(clock.x, clock.y, max(0.09, height)),
            velocity=(0.0, 0.0, clock.bias),
            mode=clock.mode,
            armed=armed,
            grounded=not armed,
            airborne=height > 0.3,
            heading=0.0,
            yaw=0.0,
            t=clock.t,
            in_air=height > 0.3,
            odom_stamp_s=clock.t,
            odom_epoch=clock.epoch,
            odom_frame=flags['frame'],
            odom_fresh=flags['odom_fresh'],
            localisation_ok=flags['localisation_ok'],
            jump_recent=flags['jump_recent'],
            vision_fresh=True,
            vision_height=dict(
                stamp_s=clock.t,
                frame='world',
                epoch=flags['vision_epoch'],
                stable_z=ground,
                z=ground + height,
                vz_mps=0.0,
            ),
        )

    def publish(msg):
        assert msg.type_mask == 2048 and msg.coordinate_frame == 1
        p, v = msg.position, msg.velocity
        sent.append([p.y, -p.x, p.z, v.y, -v.x, v.z])

    def tick():
        clock.t += 0.05
        c._tick()

    def set_mode(name, **kwargs):
        modes.append(name)
        if name == 'AUTO.LAND':
            assert clock.mode == 'OFFBOARD'
            if case == 'retry' and modes.count('AUTO.LAND') == 1:
                tick()
                raise SafetyError('mode acknowledgement timed out')
            for i in range(frames):
                if i == 0:
                    if case == 'epoch':
                        clock.epoch += 1
                    if case == 'vision':
                        flags['vision_epoch'] += 1
                    if case == 'frame':
                        flags['frame'] = 'other'
                    if case == 'jump':
                        flags['jump_recent'] = True
                    if case == 'loss':
                        flags['localisation_ok'] = False
                    if case == 'stale':
                        flags['odom_fresh'] = False
                    if case == 'yaw':
                        c.yaw_runaway = 'test'
                tick()
            clock.mode = name
            tick()
            clock.armed = None
        clock.mode = name

    def sleep(delay):
        clock.t += delay

    c._ros = SimpleNamespace(Time=SimpleNamespace(now=lambda: SimpleNamespace(to_sec=lambda: clock.t)))
    c._PositionTarget = Message
    c._tx_count = 0
    c._pub = SimpleNamespace(publish=publish)
    c._set_mode = set_mode
    c._arm = lambda value: setattr(clock, 'armed', clock.t if value else None)
    c.tele.snapshot = state
    robot.state = state
    c.planner_status = lambda: dict(ready=True)
    c._goal_pub = SimpleNamespace(get_num_connections=lambda: 1)
    c._warm = lambda: True
    c._guard = lambda *a, **kw: None
    c._scan_conflicts = lambda **kw: None  # No ROS master in this fixture.
    c._foreign_stream_during = lambda *a, **kw: 0
    goto = c.goto

    def checked_goto(*args, **kwargs):
        # land_smooth validates the descent goal before land() sets _landing.
        if case in ('gap_epoch', 'gap_loss', 'gap_stale'):
            assert not c._landing
            if case == 'gap_epoch':
                clock.epoch += 1
                flags['vision_epoch'] += 1
            if case == 'gap_loss':
                flags['localisation_ok'] = False
            if case == 'gap_stale':
                flags['odom_fresh'] = False
            tick()
            flags['localisation_ok'] = flags['odom_fresh'] = True
            tick()
        try:
            return goto(*args, **kwargs)
        except SafetyError as exc:
            refused.append(str(exc))
            raise

    c.goto = checked_goto
    with patch.object(native, 'time', SimpleNamespace(monotonic=lambda: clock.t, sleep=sleep)):
        c.takeoff(0.75, timeout_s=16.0)
        clock.x, clock.y = drift
        clock.bias = bias
        for _ in range(150):
            tick()
        if case == 'explicit':
            robot.hover()
        if case == 'changed':
            clock.epoch += 1
        if case == 'moving':
            c._vel = dict(vx=0.1, vy=0.0, vz=0.0, yaw_rate=0.0, deadline=None)
        op = OperatorControl(SimpleNamespace(robot=robot, motion_lock=threading.Lock()))
        op.intent = 'stop' if case == 'stop' else 'land'
        op._interrupt()
        if case == 'retry':
            assert op.phase == 'unverified' and clock.mode == 'OFFBOARD'
            op._interrupt()
        if op.intent == 'stop':
            assert op.phase == 'holding'
            tick()
        else:
            assert op.phase == 'grounded', op.error
            assert modes == ['OFFBOARD'] + ['AUTO.LAND'] * (2 if case == 'retry' else 1)
            expected = 'height reference' if case == 'gap_epoch' else 'supported goal height'
            assert len(refused) == len(modes) - 1 and expected in refused[0]
    return dict(modes=modes, output=sent[149:], rejected=refused, phase=op.phase)


class HoldHandoverTest(unittest.TestCase):
    def test_invalid_reference_between_preparation_and_mode_request(self):
        for case in ('gap_epoch', 'gap_loss', 'gap_stale'):
            with self.subTest(case=case):
                rows = transition(case)['output']
                expected = [0.064796, 0.020606, 0.75] if case == 'gap_epoch' else rows[0][:3]
                for row in rows[1:]:
                    self.assertEqual(row[:3], expected)
                    self.assertEqual(row[5], 0.0)

    def test_failed_mode_ack_retries_without_recapturing(self):
        pending = transition('retry')['output']
        for row in pending[1:-1]:
            self.assertEqual(row[:3], pending[0][:3])
            self.assertLess(row[5], -0.035)

    def test_timing_and_feed_forward(self):
        for frames in (0, 1, 4, 7, 15):
            with self.subTest(frames=frames):
                rows = transition(frames=frames)['output']
                self.assertEqual(len(rows), frames + 2)
                self.assertLess(rows[0][5], -0.035)
                for row in rows[:-1]:
                    self.assertEqual(row[:2], [0.0, 0.0])
                    self.assertEqual(row[2], rows[0][2])
                    self.assertLess(abs(row[2] - 0.75), 0.001)
                    self.assertLess(abs(row[5] - rows[0][5]), 0.001)
                self.assertEqual(rows[-1][5], 0.0)

    def test_loss_during_pending_never_uses_vision_as_controller_z(self):
        for case in ('epoch', 'vision', 'loss', 'stale', 'yaw', 'frame', 'jump'):
            with self.subTest(case=case):
                rows = transition(case)['output']
                reset = case in ('epoch', 'frame', 'jump')
                for row in rows[1:]:
                    self.assertEqual(row[2], 0.75 if reset else rows[0][2])
                    self.assertEqual(row[5], 0.0)
                    self.assertTrue(all(math.isfinite(v) for v in row))
                if reset:
                    self.assertEqual(rows[1][:2], [0.064796, 0.020606])

    def test_explicit_stop_or_new_reference_does_not_reuse_takeoff_xy(self):
        for case in ('explicit', 'stop', 'moving', 'changed'):
            with self.subTest(case=case):
                out = transition(case)
                self.assertEqual(out['output'][1][:2], [0.064796, 0.020606])
                if case == 'stop':
                    self.assertEqual(out['modes'], ['OFFBOARD'])
                else:
                    for row in out['output'][1:]:
                        self.assertEqual(row[2], 0.75)


if __name__ == '__main__':
    unittest.main()
