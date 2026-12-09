"""Explicit fleet registration; equal odometry frame names do not imply a shared origin."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .mission import MissionFrame, number, parse_bounds, point3


def localization_context(state: dict) -> tuple:
    context = tuple(state.get(key) for key in ('localization_session', 'odom_frame', 'odom_epoch'))
    if not all(isinstance(value, str) and value for value in context[:2]):
        raise ValueError('localization session and frame are required')
    if type(context[2]) is not int or context[2] < 0:
        raise ValueError('localization epoch is required')
    return context


@dataclass(frozen=True)
class Registration:
    frame: MissionFrame
    context: tuple
    uncertainty_m: float
    source: str
    revision: int


class FleetFrames:
    """Transforms are bound to a localization session and invalidated on reset.

    Freshness uses receipt time on this host, never clocks from different aircraft.
    A repeated source timestamp cannot keep a frozen pose alive.
    """

    def __init__(self, *, max_age_s=2.0, max_uncertainty_m=0.20, clock=time.monotonic):
        self.max_age_s = number(max_age_s, 'max_age_s')
        self.max_uncertainty_m = number(max_uncertainty_m, 'max_uncertainty_m')
        if self.max_age_s <= 0 or self.max_uncertainty_m < 0:
            raise ValueError('invalid fleet localization limits')
        self.clock = clock
        self.states: dict[str, dict] = {}
        self.received: dict[str, float] = {}
        self.registrations: dict[str, Registration] = {}
        self.invalid: dict[str, str] = {}
        self.revision = 0

    def update(self, device: str, state: dict) -> None:
        context = localization_context(state)
        point3(state.get('position'), 'position')
        reference = state.get('height_reference')
        if reference is not None:
            if (
                reference.get('ready') is not True
                or reference.get('frame') != context[1]
                or reference.get('epoch') != context[2]
            ):
                self.invalid[device] = 'localization unavailable'
                raise ValueError('fleet pose has an invalid navigation height reference')
            z = number(reference.get('ground_z_m'), 'ground_z_m') + number(
                reference.get('height_m'), 'height_m'
            )
            state = {**state, 'position': [*state['position'][:2], z]}
        number(state.get('heading'), 'heading')
        stamp = number(state.get('odom_stamp_s'), 'odom_stamp_s')
        old = self.states.get(device)
        if old and localization_context(old) == context and stamp <= old['odom_stamp_s']:
            if state.get('localisation_ok') is not True:
                self.invalid[device] = 'localization unavailable'
            return
        self.states[device] = dict(state)
        self.received[device] = self.clock()
        registration = self.registrations.get(device)
        if registration and registration.context != context:
            self.invalid[device] = 'localization reset; registration required'
        elif state.get('localisation_ok') is not True:
            self.invalid[device] = 'localization unavailable'
        elif self.invalid.get(device) == 'localization unavailable':
            self.invalid.pop(device)

    def register(self, device: str, pose, *, context: tuple, uncertainty_m=0.0, source='operator'):
        state = self.states.get(device)
        if not state or localization_context(state) != tuple(context):
            raise ValueError('registration does not match current localization context')
        if self.clock() - self.received[device] > self.max_age_s or state.get('localisation_ok') is not True:
            raise ValueError('registration requires fresh valid localization')
        if not isinstance(pose, (list, tuple)) or len(pose) != 4:
            raise ValueError('map_pose must be [x, y, z, yaw_deg]')
        offset = point3(pose[:3], 'map_pose')
        yaw = math.radians(number(pose[3], 'map_pose.yaw_deg'))
        uncertainty = number(uncertainty_m, 'uncertainty_m')
        if not 0 <= uncertainty <= self.max_uncertainty_m:
            raise ValueError('registration uncertainty exceeds fleet limit')
        if not isinstance(source, str) or not 0 < len(source) <= 128:
            raise ValueError('registration source is required')
        self.revision += 1
        self.registrations[device] = Registration(
            MissionFrame(offset, yaw, context[2]), tuple(context), uncertainty, source, self.revision
        )
        self.invalid.pop(device, None)

    def require(self, device: str) -> Registration:
        if device not in self.registrations:
            raise ValueError(f'{device}: shared frame is unregistered')
        if device in self.invalid:
            raise ValueError(f'{device}: {self.invalid[device]}')
        if self.clock() - self.received[device] > self.max_age_s:
            raise ValueError(f'{device}: localization is stale')
        return self.registrations[device]

    def to_shared(self, device: str, point) -> tuple:
        return self.require(device).frame.to_world(point3(point, 'local point'))

    def to_local(self, device: str, point) -> tuple:
        return self.require(device).frame.to_local(point3(point, 'shared point'))

    def relative(self, observer: str, target: str) -> dict:
        origin = self.to_shared(observer, self.states[observer]['position'])
        destination = self.to_shared(target, self.states[target]['position'])
        yaw = self.require(observer).frame.heading + self.states[observer]['heading']
        body = MissionFrame(origin, yaw, None).to_local(destination)
        return {
            'observer': observer,
            'target': target,
            'offset_body_m': body,
            'distance_m': math.dist(origin, destination),
            'heading_relative_deg': math.degrees(
                math.remainder(
                    self.require(target).frame.heading + self.states[target]['heading'] - yaw, 2 * math.pi
                )
            ),
            'uncertainty_m': self.require(observer).uncertainty_m + self.require(target).uncertainty_m,
        }

    def register_relative(
        self,
        observer: str,
        target: str,
        offset_body_m,
        heading_relative_deg,
        *,
        observer_context: tuple,
        target_context: tuple,
        uncertainty_m: float,
    ):
        """Accept a metric, yaw-resolved relative observation from a calibrated sensor.

        This consumes a measurement; it does not invent metric pose from an image
        label, a bearing alone, or an LLM response.
        """
        anchor = self.require(observer)
        if observer == target or target not in self.states:
            raise ValueError('relative registration needs two distinct device states')
        if anchor.context != tuple(observer_context) or localization_context(self.states[target]) != tuple(
            target_context
        ):
            raise ValueError('relative observation has a stale localization context')
        if abs(self.received[observer] - self.received[target]) > 0.25:
            raise ValueError('relative observation requires contemporaneous poses')
        source = self.states[observer]
        yaw = anchor.frame.heading + source['heading']
        target_position = MissionFrame(self.to_shared(observer, source['position']), yaw, None).to_world(
            point3(offset_body_m, 'relative offset')
        )
        target_yaw = yaw + math.radians(number(heading_relative_deg, 'relative heading'))
        rotation = target_yaw - self.states[target]['heading']
        rotated = MissionFrame((0, 0, 0), rotation, None).to_world(self.states[target]['position'])
        offset = tuple(a - b for a, b in zip(target_position, rotated))
        uncertainty = number(uncertainty_m, 'relative uncertainty')
        if uncertainty < 0:
            raise ValueError('relative uncertainty must be nonnegative')
        self.register(
            target,
            (*offset, math.degrees(rotation)),
            context=target_context,
            uncertainty_m=anchor.uncertainty_m + uncertainty,
            source=f'relative:{observer}',
        )

    def snapshot(self) -> dict:
        result = {}
        for device, state in self.states.items():
            try:
                registration = self.require(device)
                result[device] = dict(
                    status='aligned',
                    position=self.to_shared(device, state['position']),
                    context=registration.context,
                    revision=registration.revision,
                    uncertainty_m=registration.uncertainty_m,
                    source=registration.source,
                )
            except ValueError as exc:
                result[device] = dict(
                    status='unavailable',
                    reason=str(exc),
                    context=localization_context(state),
                    position_local=state['position'],
                    age_s=max(0.0, self.clock() - self.received[device]),
                )
        return result


@dataclass(frozen=True)
class FleetRegion:
    id: str
    lower: tuple
    upper: tuple

    @classmethod
    def parse(cls, name: str, bounds: dict):
        from .mission import label

        return cls(label(name, 'region id', 48), *parse_bounds(bounds))

    def contains(self, point) -> bool:
        return all(lo <= value <= hi for value, lo, hi in zip(point, self.lower, self.upper))

    def distance(self, other: FleetRegion) -> float:
        return math.sqrt(
            sum(
                max(0, a - d, c - b) ** 2
                for a, b, c, d in zip(self.lower, self.upper, other.lower, other.upper)
            )
        )

    def mission_bounds(self, frames: FleetFrames, device: str, home: MissionFrame) -> dict:
        # A rotated enclosing AABB would silently authorize flight outside the region.
        yaw = frames.require(device).frame.heading + home.heading
        if abs(math.sin(2 * yaw)) > 1e-6:
            raise ValueError('rectangular regions require aligned axes (multiples of 90 degrees)')
        corners = [
            home.to_local(frames.to_local(device, (x, y, z)))
            for x in (self.lower[0], self.upper[0])
            for y in (self.lower[1], self.upper[1])
            for z in (self.lower[2], self.upper[2])
        ]
        return {
            'min_m': [min(p[i] for p in corners) for i in range(3)],
            'max_m': [max(p[i] for p in corners) for i in range(3)],
        }
