"""Serialize operator overrides with the SDK's Agent command admission."""

import re
import threading
import time

from .owl import ControlError, SafetyError

API_VERSION = 1


class OperatorControl:
    def __init__(self, service):
        self.service = service
        self.lock = threading.RLock()
        self.owner = None
        self.phase = 'idle'
        self.intent = None
        self.error = None
        self.takeoff_cancel = threading.Event()
        self.landing_job = None
        self.link_watch = None
        self.revoked = set()

    def authorize(self, owner):
        if self.link_watch is not None and (
            self.link_watch.expired
            or self.link_watch.stop.is_set()
            or time.monotonic() - self.link_watch.beat >= self.link_watch.TIMEOUT
        ):
            raise SafetyError('Agent link heartbeat has expired')
        if (owner is not None and owner != self.owner) or (
            self.owner is not None and (owner != self.owner or self.phase != 'running')
        ):
            raise SafetyError('motion is reserved or the Agent run has been interrupted')

    @staticmethod
    def grounded(state):
        return state.get('grounded') is True and state.get('armed') is False

    def view(self):
        status = {'phase': self.phase, 'error': self.error}
        if self.link_watch is not None:
            status['link_watch'] = self.link_watch.view()
        return status

    def request(self, owner, action, *, sequence=None):
        if not isinstance(owner, str) or not re.fullmatch('[0-9a-f]{32}', owner):
            raise ControlError('invalid Agent run ID')
        with self.lock:
            if action == 'acquire':
                if owner == self.owner:
                    return self.view()
                if owner in self.revoked:
                    raise SafetyError('Agent run has been revoked')
                if self.owner is not None:
                    raise SafetyError('another Agent run owns this aircraft')
                state = self.service.robot.state()
                if state.get('backend') != 'ego_planner' or not self.grounded(state):
                    raise SafetyError('Agent control requires a grounded, disarmed EGO aircraft')
                if (
                    self.service.motion_lock.locked()
                    or (state.get('velocity') or {}).get('active')
                    or (state.get('navigation') or {}).get('state') in ('planning', 'executing')
                ):
                    raise SafetyError('another motion is active')
                self.owner, self.phase, self.intent, self.error = owner, 'running', None, None
                self.takeoff_cancel.clear()
                self.landing_job = None
            elif self.owner != owner:
                if self.owner is None and action in ('status', 'release', 'stop', 'land'):
                    if action != 'status':
                        self.revoked.add(owner)
                    return {'phase': 'idle', 'error': None}
                raise SafetyError('Agent run does not own this aircraft')
            elif action == 'link_watch':
                from .agent_link import AgentLinkWatch

                if self.link_watch is not None:
                    return self.view()
                if self.phase != 'running' or not self.grounded(self.service.robot.state()):
                    raise SafetyError('link monitor must start before flight')
                self.link_watch = AgentLinkWatch(self, owner)
                try:
                    self.link_watch.thread.start()
                except Exception:
                    self.link_watch = None
                    raise
            elif action == 'link_beat':
                if self.link_watch is None:
                    raise SafetyError('Agent link monitor is unavailable')
                self.link_watch.renew(sequence)
            elif action == 'release':
                if (
                    self.service.motion_lock.locked()
                    or self.phase in ('stopping', 'landing')
                    or (self.landing_job and self.landing_job.status == 'running')
                    or (self.link_watch and self.link_watch.pending)
                ):
                    raise SafetyError('aircraft is still finishing an operation')
                if not self.grounded(self.service.robot.state()):
                    raise SafetyError('landing and disarm are unverified')
                self.revoked.add(owner)
                if self.link_watch is not None:
                    self.link_watch.stop.set()
                    self.link_watch = None
                self.owner, self.phase, self.intent, self.error = None, 'idle', None, None
            elif action == 'land' and self.phase == 'stopping':
                self.intent, self.phase = 'land', 'landing'
            elif (action == 'stop' and self.phase == 'running') or (
                action == 'land' and self.phase in ('running', 'holding', 'unverified')
            ):
                self.intent = 'land' if self.landing_job else action
                self.phase = 'landing' if self.intent == 'land' else 'stopping'
                self.error = None
                self.takeoff_cancel.set()
                threading.Thread(target=self._interrupt, daemon=True, name='agent-operator').start()
            elif action not in ('stop', 'land', 'status'):
                raise ControlError('unknown Agent operator action')
            return self.view()

    def _interrupt(self):
        robot = self.service.robot
        try:
            if self.landing_job:
                self.service.wait(self.landing_job, 65)
                if self.grounded(robot.state()):
                    with self.lock:
                        self.phase = 'grounded'
                    return
                if self.landing_job.status == 'running':
                    raise SafetyError('landing is still unverified')
            else:
                state = robot.state()
                if state.get('mode') == 'OFFBOARD' and state.get('localisation_ok') is True:
                    prepare = getattr(robot, 'prepare_operator_landing', None)
                    if self.intent == 'land' and callable(prepare):
                        prepare()
                    else:
                        robot.hover()
            if not self.service.motion_lock.acquire(timeout=8):
                raise SafetyError('interrupted motion has not stopped')
            try:
                state = robot.state()
                with self.lock:
                    if self.grounded(state):
                        self.phase = 'grounded'
                        return
                    # Arming can finish while the stop request is in flight. An armed aircraft
                    # still on the ground must finish disarming instead of being left armed.
                    armed_on_ground = state.get('grounded') is True and state.get('armed') is True
                    if self.intent == 'stop' and not armed_on_ground:
                        if not (
                            state.get('armed') is True
                            and state.get('airborne') is True
                            and state.get('mode') == 'OFFBOARD'
                            and state.get('localisation_ok') is True
                        ):
                            raise SafetyError('airborne hold could not be verified')
                        robot.hover()
                        self.phase = 'holding'
                        return
                    self.phase = 'landing'
                if state.get('mode') == 'AUTO.LAND':
                    deadline = time.monotonic() + 65.0
                    while not self.grounded(robot.state()) and time.monotonic() < deadline:
                        time.sleep(0.1)
                elif state.get('mode') == 'OFFBOARD' or armed_on_ground:
                    robot.land_smooth()
                else:
                    raise SafetyError('aircraft has left OFFBOARD; operator takeover must be verified')
                if not self.grounded(robot.state()):
                    raise SafetyError('landing and disarm are unverified')
                with self.lock:
                    self.phase = 'grounded'
            finally:
                self.service.motion_lock.release()
        except Exception as exc:
            with self.lock:
                self.phase, self.error = 'unverified', str(exc)
