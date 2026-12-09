import importlib.util
import math
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from robot_sdk.survey import Survey
from robot_sdk.survey_map import Capture, SavedMap, Scan, cell_keys
from robot_sdk.survey_registration import Registrar, apply, heading


def room():
    rng = np.random.default_rng(11)

    def surface(axis, coordinate, lower, upper, count=2200):
        points = rng.uniform(lower, upper, (count, 3))
        points[:, axis] = coordinate
        return points

    return np.concatenate(
        [
            surface(2, 0, (-2.4, -1.8, 0), (3, 2, 0)),
            surface(0, -2.4, (-2.4, -1.8, 0), (-2.4, 2, 2.6)),
            surface(1, 2, (-2.4, 2, 0), (3, 2, 2.6)),
            surface(1, -1.8, (0.5, -1.8, 0), (3, -1.8, 2.6)),
            surface(0, 0.7, (0.7, -0.9, 0), (0.7, 0.2, 1.4), 900),
            surface(2, 1.4, (0.7, -0.9, 1.4), (1.7, 0.2, 1.4), 700),
            surface(1, -0.9, (0.7, -0.9, 0), (1.7, -0.9, 1.4), 700),
            surface(0, 2, (2, 0.7, 0), (2, 1.3, 0.75), 700),
        ]
    )


def device(id_, session):
    state = dict(
        localization_session=session,
        odom_frame='world',
        odom_epoch=0,
        localisation_ok=True,
        airborne=True,
        armed=True,
        mode='OFFBOARD',
        position=[0, 0, 1],
        heading=0.0,
        backend='ego_planner',
        planner={'ready': True},
        navigation=None,
    )
    link = Mock()
    link.request.side_effect = lambda path, *args, **kwargs: (
        {'goal': {'id': f'goal-{id_}', 'state': 'planning'}} if path == '/goal' else {'stopped': True}
    )
    return SimpleNamespace(
        id=id_,
        provider='owl',
        linked=True,
        sdk=True,
        enabled=True,
        jogging=False,
        state=state,
        job=None,
        lock=threading.RLock(),
        link=link,
        _poll=Mock(),
    )


class SurveyEvidenceTest(unittest.TestCase):
    def test_dense_capture_compacts_without_dropping_occupied_or_free_cells(self):
        capture = Capture('SIM')
        context = ('a' * 32, 'world', 1)
        origin = np.zeros(3)
        before = np.asarray([[0.03, 0.03, 0.03], [0.09, 0.03, 0.03]])
        added = np.asarray([[0.17, 0.03, 0.03], [0.24, 0.03, 0.03]])
        with (
            patch('robot_sdk.survey_map.POINT_LIMIT', 3),
            patch('robot_sdk.survey_map.observed_free_voxels', return_value=[[0.5, 0.5, 0.5]]),
        ):
            capture.ingest(Scan(context, 1, (0, 0, 0), 0.0, origin, before))
            capture.ingest(Scan(context, 2, (0, 0, 0), 0.0, origin, added))
            capture.ingest(Scan(context, 3, (0, 0, 0), 0.0, origin, np.asarray([[0.44, 0.03, 0.03]])))
        self.assertIsNone(capture.stop_reason)
        self.assertEqual(capture.count, 3)
        self.assertEqual(
            set(map(tuple, cell_keys(list(capture.points.values())))), {(0, 0, 0), (1, 0, 0), (2, 0, 0)}
        )
        self.assertEqual(capture.free, {(2, 2, 2)})

    def test_relocalization_rejects_an_alternative_wholly_inside_observed_empty_space(self):
        points = np.asarray([(0.2 * x + 0.1, 0.2 * y + 0.1, 0.1) for x in range(11) for y in range(11)])
        empty = frozenset((x, y, z) for x in range(19, 32) for y in range(-1, 12) for z in (-1, 0, 1))
        correct = np.eye(4)
        ambiguous = np.eye(4)
        ambiguous[0, 3] = 4.0
        candidates = [(correct, 0.80), (ambiguous, 0.79)]
        transform, _ = Registrar(points, free=empty)._select_candidate(
            candidates, points, points.mean(axis=0)
        )
        np.testing.assert_array_equal(transform, correct)
        transform, message = Registrar(points)._select_candidate(candidates, points, points.mean(axis=0))
        self.assertIsNone(transform)
        self.assertIn('多个相似位置', message)


class SurveyTest(unittest.TestCase):
    def setUp(self):
        self.a = device('A', 'a' * 32)
        self.b = device('B', 'b' * 32)
        self.points = room()
        self.solver = Mock()
        self.solver.verify.return_value = True
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.map_directory = Path(directory.name) / 'maps'
        self.survey = Survey(
            {'A': self.a, 'B': self.b},
            registrar_factory=Mock(return_value=self.solver),
            map_directory=self.map_directory,
        )
        self.addCleanup(self.survey.close)

    def scan(self, device, stamp, *, status='ready'):
        context = dict(
            session=device.state['localization_session'], frame='world', epoch=device.state['odom_epoch']
        )
        return dict(
            status=status,
            context=context,
            stamp_s=stamp,
            position=[0, 0, 1],
            origin=[0, 0, 1],
            heading=0,
            points=self.points[::2].tolist(),
        )

    def align(self, device, transform):
        self.solver.locate.return_value = (transform, '')
        for stamp in range(1, 4):
            self.survey.observe(device.id, self.scan(device, stamp))
        self.survey.alignments[device.id].future.result(timeout=3)
        self.survey.observe(device.id, self.scan(device, 4))
        self.assertFalse(self.survey.view()['devices'][device.id]['ready'])
        for stamp in range(5, 7):
            self.survey.observe(device.id, self.scan(device, stamp))
        self.assertTrue(self.survey.view()['devices'][device.id]['ready'])

    def test_capture_ignores_peer_and_stops_on_epoch_change_then_round_trips(self):
        self.survey.start('A')
        self.survey.observe('B', self.scan(self.b, 1))
        self.survey.observe('A', self.scan(self.a, 1))
        self.survey.observe('A', self.scan(self.a, 1))
        self.a.state['odom_epoch'] = 1
        self.survey.observe('A', self.scan(self.a, 2, status='stale'))
        capture = self.survey.view()['capture']
        self.assertEqual(capture['frames'], 1)
        self.assertTrue(capture['stopped'])
        self.survey.finish()
        raw = self.survey.export(self.survey.activation)
        path = Path(self.survey.view()['saved_path'])
        self.assertEqual(path.parent, self.map_directory.resolve())
        self.assertRegex(path.name, r'^[0-9]{8}-[0-9]{6}\.uavmap$')
        self.assertEqual(path.read_bytes(), raw)
        first_activation = self.survey.activation
        # The file carries the reference map rather than any ephemeral alignment.
        other = Survey({})
        self.addCleanup(other.close)
        other.load(raw)
        self.assertNotEqual(other.activation, first_activation)
        np.testing.assert_array_equal(other.reference.points, self.survey.reference.points)
        self.assertEqual(other.reference.free, self.survey.reference.free)
        self.assertFalse(other.alignments)
        self.assertIsNone(other.view()['saved_path'])
        with self.assertRaises(ValueError):
            other.load(b'{"format":"other"}')
        self.assertEqual(other.export(other.activation), raw)

    def test_custom_name_retains_existing_file_and_capture_survives_save_failure(self):
        self.survey.start('A')
        self.survey.observe('A', self.scan(self.a, 1))
        with self.assertRaises(ValueError):
            self.survey.finish('../走廊')
        self.assertIsNotNone(self.survey.view()['capture'])

        self.map_directory.write_bytes(b'blocked')
        with self.assertRaises(OSError):
            self.survey.finish('走廊')
        self.assertIsNotNone(self.survey.view()['capture'])
        self.map_directory.unlink()
        self.map_directory.mkdir()
        existing = self.map_directory / '走廊.uavmap'
        existing.write_bytes(b'older map')
        self.survey.finish('走廊.uavmap')
        path = Path(self.survey.view()['saved_path'])
        self.assertEqual(path.name, '走廊-2.uavmap')
        self.assertEqual(existing.read_bytes(), b'older map')
        self.assertEqual(path.read_bytes(), self.survey.export(self.survey.activation))

    def test_independent_pose_nav_failed_cancel_and_epoch_invalidation(self):
        target = [-0.9, 0.1, 1.1]
        saved = SavedMap('f' * 32, 'A', 'world', self.points, frozenset({(-5, 0, z) for z in (4, 5, 6)}))
        self.survey.load(saved.encode())
        activation = self.survey.activation
        first = np.eye(4)
        second = np.array([[0, -1, 0, 0.5], [1, 0, 0, -0.2], [0, 0, 1, 0.3], [0, 0, 0, 1.0]])
        self.align(self.a, first)
        self.align(self.b, second)
        state = self.survey.view()
        self.assertAlmostEqual(state['devices']['B']['heading'], math.pi / 2)
        token = state['devices']['B']['token']
        with self.assertRaisesRegex(ValueError, '空闲空间'):
            self.survey.navigate('B', activation, token, [9, 9, 1])
        with self.assertRaisesRegex(ValueError, '重选'):
            self.survey.navigate('B', 'old map', token, target)
        goal = self.survey.navigate('B', activation, token, target)
        path, body = self.b.link.request.call_args.args
        self.assertEqual(path, '/goal')
        self.assertEqual(body['map_context']['session'], 'b' * 32)
        np.testing.assert_allclose(apply(second, [body[k] for k in 'xyz']), target)
        self.a.link.request.assert_not_called()

        self.b.survey_scan = Mock(return_value=self.scan(self.b, 7))
        self.b.state['navigation'] = dict(id=goal['id'], state='failed', error='planner timed out')
        self.survey.update(self.b)
        self.assertEqual(self.survey.view()['goals']['B']['error'], 'planner timed out')
        goal = self.survey.navigate('B', activation, token, target)
        self.b.state['navigation'] = dict(id=goal['id'], state='executing')
        self.survey.cancel('B')
        self.b.link.request.assert_called_with('/goal/stop', {'expected_goal_id': goal['id']}, timeout=1.2)

        self.b.state['navigation'] = dict(id=goal['id'], state='cancelled')
        goal = self.survey.navigate('B', activation, token, target)
        self.b.state['navigation'] = dict(id=goal['id'], state='executing')
        self.b.state['odom_epoch'] += 1
        self.b.survey_scan.return_value = self.scan(self.b, 1, status='stale')
        self.survey.update(self.b)
        self.assertEqual(self.survey.view()['goals']['B']['state'], 'cancelled')
        self.assertFalse(self.survey.view()['devices']['B']['ready'])
        with self.assertRaisesRegex(ValueError, '重选'):
            self.survey.navigate('B', activation, token, target)

    def test_rc_takeover_reads_terminal_navigation_state(self):
        self.survey.load(SavedMap('f' * 32, 'A', 'world', self.points, frozenset({(0, 0, 1)})).encode())
        self.survey.goals['A'] = {'id': 'goal-A', 'state': 'executing'}
        self.a.state['mode'] = 'POSCTL'
        self.a.state['navigation'] = dict(id='goal-A', state='cancelled', error='OFFBOARD control ended')
        self.a.survey_scan = Mock(return_value=self.scan(self.a, 1))
        self.survey.update(self.a)
        self.assertEqual(self.survey.view()['goals']['A']['state'], 'cancelled')
        self.a.link.request.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec('open3d'), 'install the optional survey dependencies')
class Open3DTest(unittest.TestCase):
    def test_unseeded_registration_and_repeated_room(self):
        rng = np.random.default_rng(11)
        points = room()
        registrar = Registrar(points)
        for yaw, offset in [(1.2, [1.4, -0.8, -0.2]), (-0.75, [-2, -1, 0.55]), (2.2, [0.4, 1.2, 0.25])]:
            c, s = math.cos(yaw), math.sin(yaw)
            rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            visible = points[rng.choice(len(points), 4000, replace=False)]
            scan = (visible - offset) @ rot + rng.normal(0, 0.012, visible.shape)
            result, message = registrar.locate(scan)
            self.assertIsNotNone(result, message)
            self.assertLess(math.dist(result[:3, 3], offset), 0.25)
            self.assertLess(abs(math.remainder(heading(result) - yaw, math.tau)), math.radians(10))
            self.assertTrue(registrar.verify(scan, result))
        ambiguous, message = Registrar(np.concatenate([points, points + (12, 0, 0)])).locate(scan)
        self.assertIsNone(ambiguous, message)
        insufficient, message = registrar.locate(scan[:30])
        self.assertIsNone(insufficient, message)
