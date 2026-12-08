import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from robot_sdk.fleet import Device, Fleet
from robot_sdk.fleet_transport import OWL_BACKENDS, OWL_CONFIG, OWL_SDK, OWL_SET_BACKEND, FleetError

BASH = shutil.which('bash')
if os.name == 'nt':
    git_bash = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Git/bin/bash.exe'
    BASH = str(git_bash) if git_bash.is_file() else None

TEST_SWITCH = r"""
set -eo pipefail
root="$1"
target="$2"
expected_running="$3"
python3() { "$FLEET_TEST_PYTHON" "$@"; }
systemctl() { return 3; }
lock_sdk() { :; }
sdk_running() { [ -f "$root/running" ]; }
require_grounded() { [ ! -f "$root/armed" ] || { echo 'not grounded' >&2; return 20; }; }
remote_state() { cat "$root/running"; }
stop_sdk() { echo stop >>"$root/events"; rm -f -- "$root/running"; }
start_sdk() {
    echo "start $1" >>"$root/events"
    if [ "$1" = captain ] && [ -f "$root/no-captain" ]; then echo 'Captain unavailable' >&2; return 25; fi
    echo "$1" >"$root/running"
}
verify_sdk() { [ "$(remote_state)" = "$1" ] && [ "$(cat "$root/bad-backend")" != "$1" ]; }
"""


@unittest.skipUnless(BASH, 'requires Bash for the remote transaction fixture')
class RemoteBackendSwitchTest(unittest.TestCase):
    def run_switch(self, original, target, *, running=True, marker=None, failure=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / 'sdk/deploy/owl/robot.json'
            config.parent.mkdir(parents=True)
            owl_sdk = root / 'sdk/robot_sdk/owl'
            owl_sdk.mkdir(parents=True)
            if marker != 'no-ego':
                (owl_sdk / 'ego.py').touch()
                (owl_sdk / 'robot.py').write_text('from .ego import EgoControl\n', encoding='utf-8')
            original_config = json.dumps({'backend': original, 'server': {'port': 8801}, 'camera': 'gimbal'})
            config.write_text(original_config, encoding='utf-8')
            (root / 'bad-backend').write_text(failure or '', encoding='utf-8')
            if marker:
                (root / marker).touch()
            active = root / 'running'
            if running:
                active.write_text(original + '\n', encoding='utf-8')
            events = root / 'events'
            events.touch()
            # Load the production config helpers, then replace hardware and process I/O with fixture functions.
            setup = TEST_SWITCH.replace('root="$1"\n', 'root="$1"\n' + OWL_CONFIG)
            run = subprocess.run(
                [BASH, '-s', '--', root.as_posix(), target, str(int(running))],
                input=setup + OWL_SET_BACKEND,
                capture_output=True,
                encoding='utf-8',
                timeout=12,
                env={**os.environ, 'FLEET_TEST_PYTHON': Path(sys.executable).as_posix()},
            )
            return (
                run,
                config.read_text(encoding='utf-8'),
                original_config,
                active.read_text(encoding='utf-8').strip() if active.exists() else None,
                events.read_text(encoding='utf-8').splitlines(),
                sorted(p.name for p in config.parent.iterdir()),
            )

    def test_running_switch_in_all_six_directions(self):
        for original, target in itertools.permutations(OWL_BACKENDS, 2):
            with self.subTest(original=original, target=target):
                run, config, before, active, events, files = self.run_switch(original, target)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(json.loads(config), {**json.loads(before), 'backend': target})
                self.assertEqual(active, target)
                self.assertEqual(events, ['stop', f'start {target}'])
                self.assertEqual(files, ['robot.json'])

    def test_stopped_switch_and_repeated_application_do_not_start_or_restart(self):
        for running, original in ((False, 'native'), (True, 'captain')):
            with self.subTest(running=running):
                run, config, _, active, events, _ = self.run_switch(original, 'captain', running=running)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(json.loads(config)['backend'], 'captain')
                self.assertEqual(active, 'captain' if running else None)
                self.assertEqual(events, [])

    def test_missing_vendor_or_bad_readback_recovers_original_running_backend(self):
        for marker, failure, target in (
            ('no-captain', None, 'captain'),
            (None, 'captain', 'captain'),
            (None, 'ego_planner', 'ego_planner'),
        ):
            with self.subTest(marker=marker, failure=failure):
                run, config, before, active, events, files = self.run_switch(
                    'native', target, marker=marker, failure=failure
                )
                self.assertNotEqual(run.returncode, 0)
                self.assertIn('已恢复 native', run.stderr)
                self.assertEqual(config, before)
                self.assertEqual(active, 'native')
                self.assertEqual(events[-1], 'start native')
                self.assertEqual(files, ['robot.json'])

    def test_aircraft_not_confirmed_grounded_rejects_before_touching_config(self):
        run, config, before, active, events, files = self.run_switch('native', 'captain', marker='armed')
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(config, before)
        self.assertEqual(active, 'native')
        self.assertEqual(events, [])
        self.assertEqual(files, ['robot.json'])

    def test_older_sdk_blocks_ego_before_saving_even_with_sdk_stopped(self):
        run, config, before, active, events, files = self.run_switch(
            'native', 'ego_planner', running=False, marker='no-ego'
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('当前机上 SDK 不支持 EGO Planner', run.stderr)
        self.assertEqual(config, before)
        self.assertIsNone(active)
        self.assertEqual(events, [])
        self.assertEqual(files, ['robot.json'])

    def test_captain_prepares_vendor_controller_and_requires_control_subscriber(self):
        for subscriber in ('/captain', '/unrelated'):
            with self.subTest(subscriber=subscriber):
                # Exercise the production Captain branch against a simulated vendor ROS graph.
                script = (
                    OWL_SDK
                    + r"""
restore_vendor() { echo restored; }
timeout() { shift; "$@"; }
rosnode() { printf '/mavros_controller\n/captain\n'; }
rostopic() { printf 'Subscribers:\n * %s (http://device)\n' "$SUBSCRIBER"; }
prepare_vendor captain
"""
                )
                run = subprocess.run(
                    [BASH, '-s'],
                    input=script,
                    capture_output=True,
                    encoding='utf-8',
                    timeout=10,
                    env={**os.environ, 'SUBSCRIBER': subscriber},
                )
                self.assertIn('restored', run.stdout)
                self.assertEqual(run.returncode == 0, subscriber == '/captain')

    def test_ego_pauses_both_vendor_nodes_and_native_restores_only_captain(self):
        script = (
            OWL_SDK
            + r"""
set -eo pipefail
root="$1"
ros_nodes=$'/captain\n/mavros_controller\n/ego_planner_node'
timeout() { shift; "$@"; }
require_grounded() { return 0; }
sudo() { return 0; }
rosnode() {
    if [ "$1" = list ]; then
        printf '%s\n' "$ros_nodes"
    else
        ros_nodes="$(printf '%s\n' "$ros_nodes" | grep -Fvx "$2")"
    fi
}
restore_vendor() { printf 'restore %s\n' "$1"; }
prepare_vendor ego_planner
[ -f "$root/.fleet-captain-paused" ]
[ -f "$root/.fleet-vendor-paused" ]
printf '%s\n' "$ros_nodes"
prepare_vendor native
"""
        )
        with tempfile.TemporaryDirectory() as temp:
            run = subprocess.run(
                [BASH, '-s', '--', Path(temp).as_posix()],
                input=script,
                capture_output=True,
                encoding='utf-8',
                timeout=10,
            )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(), ['/ego_planner_node', 'restore captain'])

    def test_ego_requires_consecutive_ready_samples(self):
        script = (
            OWL_SDK
            + r"""
root="$1"
remote_state() {
    [ "$1" = ready ] || return 1
    index="$(cat "$root/sample")"
    printf '%s' "$((index + 1))" >"$root/sample"
    [ "$index" -ne 1 ] || return 3
    echo ego_planner
}
require_grounded() { echo grounded; }
sleep() { :; }
printf 0 >"$root/sample"
verify_sdk ego_planner
cat "$root/sample"
"""
        )
        with tempfile.TemporaryDirectory() as temp:
            run = subprocess.run(
                [BASH, '-s', '--', Path(temp).as_posix()],
                input=script,
                capture_output=True,
                encoding='utf-8',
                timeout=10,
            )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, 'grounded\n4')


class BackendDeviceTest(unittest.TestCase):
    def setUp(self):
        self.device = Device({'id': 'OWL-test'}, '#4660aa')
        self.device.linked = self.device.sdk = True
        self.link = Mock(
            capabilities={'flight', 'waypoint', 'camera', 'velocity'},
            axes={'x', 'y', 'z', 'yaw'},
            configured_backend='native',
            backend_options=OWL_BACKENDS,
            can_start=True,
            transport_lost=Mock(return_value=False),
            grounded=Mock(return_value=True),
        )
        self.device.link = self.link
        self.state = {'backend': 'native', 'landed_state': 1, 'armed': False, 'localisation_ok': True}
        self.link.request.return_value = {'state': self.state}

    def test_captain_keeps_waypoint_and_flight_and_denies_velocity(self):
        self.state.update(backend='captain', armed=True, airborne=True, landed_state=2)
        self.device.enabled = True
        view = self.device.view()
        self.assertEqual(set(view['capabilities']), {'flight', 'waypoint', 'camera'})
        self.device.check_motion('waypoint')
        self.device.check_motion('land')
        with self.assertRaisesRegex(FleetError, '不支持'):
            self.device.check_motion('jog')
        self.state['backend'] = 'ego_planner'
        self.assertIn('velocity', self.device.view()['capabilities'])

    def test_switch_denied_while_a_job_runs_or_when_browser_status_is_stale(self):
        self.device.job = {'status': 'running', 'id': 'job'}
        self.link.request.side_effect = [{'state': self.state}, {'status': 'running'}]
        with self.assertRaisesRegex(FleetError, '上一项动作'):
            self.device.set_backend('captain', running=True)
        self.link.request.side_effect = None
        self.device.job = None
        with self.assertRaisesRegex(FleetError, '运行状态已变化'):
            self.device.set_backend('captain', running=False)
        self.link.set_backend.assert_not_called()

    def test_uncertain_result_waits_for_config_and_telemetry_readback(self):
        self.link.set_backend.side_effect = FleetError('SSH 连接中断')
        self.link.backend_status.side_effect = FleetError('机上 SDK 正在处理另一项操作')
        with self.assertRaisesRegex(FleetError, 'SSH 连接中断'):
            self.device.set_backend('captain', running=True)
        self.assertTrue(self.device.view()['backend_pending'])
        self.assertIsNone(self.device.view()['backend'])
        self.link.backend_status.side_effect = None
        self.link.backend_status.return_value = True
        self.link.configured_backend = self.state['backend'] = 'captain'
        self.device.backend_poll = 0
        view = self.device.view()
        self.assertFalse(view['backend_pending'])
        self.assertEqual(view['configured_backend'], 'captain')
        self.assertEqual(view['backend'], 'captain')
        self.assertFalse(view['enabled'])

    def test_backend_api_requires_acknowledged_sdk_state_and_single_device(self):
        fleet = Fleet([{'id': 'one', 'interface': 'test-one'}, {'id': 'two', 'interface': 'test-two'}])
        try:
            for fields in (
                {'ids': ['one', 'two'], 'backend': 'native', 'running': False},
                {'ids': ['one'], 'backend': 'incorrect', 'running': True},
                {'ids': ['one'], 'backend': 'captain'},
            ):
                with self.assertRaises(FleetError):
                    fleet.batch({'action': 'set_backend', **fields})
        finally:
            fleet.close()
