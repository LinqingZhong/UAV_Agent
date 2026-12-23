"""Bounded local arrival: no global routes, turn pockets or translation recoveries."""

import math

from .navigation import NoObservedCorridor
from .recovery import scan_turn_safe


def heading_conflict(grid, position, heading, yaw):
    """Check the complete shortest rotation, including the clearance margin."""
    if grid.turn_clear(position):
        return None
    end = heading + math.remainder(yaw - heading, math.tau)
    sweep = grid.pivot_cells(position, heading, end)
    hits, unknown = sweep & grid.occupied, sweep - grid.free - grid.occupied
    if not hits and not unknown:
        return None
    body = grid.pivot_cells(position, heading, end, physical=True)
    return dict(
        check='heading_sweep',
        target_heading_rad=yaw,
        occupied_cells=len(hits),
        unknown_cells=len(unknown),
        physical_occupied_cells=len(body & hits),
        physical_unknown_cells=len(body & unknown),
        occupied_sample=sorted(hits)[:8],
        unknown_sample=sorted(unknown)[:8],
    )


class TerminalPose:
    AUTONOMOUS_VIEW = False
    ENTER_M = 0.35
    POSITION_TOLERANCE_M = 0.065
    YAW_TOLERANCE_RAD = 0.045
    # Align toward the target, then tolerate stance rebound after stopping.
    RELEASE_YAW_TOLERANCE_RAD = math.radians(15)
    SETTLE_YAW_TOLERANCE_RAD = RELEASE_YAW_TOLERANCE_RAD
    MAX_TRAVEL_M = 1.0
    MAX_DURATION_S = 20.0
    MAX_CORRECTIONS = 3

    def __init__(self, goal, position_only, state, now):
        self.goal = tuple(goal)
        self.scan_turn = False
        self.position_only = position_only
        self.started_at = now
        self.last_position = tuple(state['position'][:2])
        self.travelled_m = 0.0
        self.corrections = 0
        self.stage = (
            'heading'
            if not position_only and math.dist(self.last_position, goal[:2]) <= self.POSITION_TOLERANCE_M
            else 'position'
        )
        self.settled_at = None
        self.blocked_at = None
        self.blocked_generation = None
        self.heading_checked = False
        self.rejection = None
        self.short_approach = False
        self.progress_at = now
        self.best = math.inf
        self.done = False
        self.position_error_m = math.dist(self.last_position, goal[:2])
        self.heading_error_rad = math.remainder(goal[2] - state['heading'], math.tau)

    def _stage(self, name, now):
        self.stage = name
        self.heading_checked = False
        self.settled_at = None
        self.progress_at = now
        self.best = math.inf

    def _correct_position(self, now):
        self.corrections += 1
        if self.corrections > self.MAX_CORRECTIONS:
            raise ValueError('Go2 terminal position failed to settle after three corrections')
        self._stage('position', now)

    def record(self, now):
        return dict(
            target=list(self.goal),
            stage=self.stage,
            elapsed_s=now - self.started_at,
            travelled_m=self.travelled_m,
            corrections=self.corrections,
            position_error_m=self.position_error_m,
            heading_error_rad=self.heading_error_rad,
            position_tolerance_m=self.POSITION_TOLERANCE_M,
            heading_tolerance_rad=self.SETTLE_YAW_TOLERANCE_RAD,
            heading_required=not self.position_only,
            max_travel_m=self.MAX_TRAVEL_M,
            max_duration_s=self.MAX_DURATION_S,
            local_sweep_rejection=self.rejection,
        )

    def command(self, state, grid, limits, previous, dt, now, region):
        # Import at call time: motion owns these established control primitives.
        from .motion import differential_drive, drive, ramp, stationary

        zero = (0.0, 0.0, 0.0)
        position, heading = state['position'], state['heading']
        self.travelled_m += math.dist(position[:2], self.last_position)
        self.last_position = tuple(position[:2])
        distance = math.dist(position[:2], self.goal[:2])
        yaw_error = abs(math.remainder(self.goal[2] - heading, math.tau))
        self.position_error_m = distance
        self.heading_error_rad = math.remainder(self.goal[2] - heading, math.tau)
        if self.travelled_m > self.MAX_TRAVEL_M or distance > self.ENTER_M + 0.10:
            raise ValueError('Go2 terminal correction exceeded its local distance bound')
        if now - self.started_at > self.MAX_DURATION_S:
            raise ValueError('Go2 terminal correction exceeded 20 s')
        if self.stage in ('heading', 'settle_heading') and distance > 0.20:
            raise ValueError('Go2 translated too far during terminal heading alignment')

        if self.stage == 'position' and (
            distance <= self._brake_distance(previous, state)
            or (distance <= self.POSITION_TOLERANCE_M and stationary(state) and not any(previous[:2]))
        ):
            self._stage('settle_position', now)
        if self.stage == 'heading' and yaw_error <= self.YAW_TOLERANCE_RAD:
            self._stage('settle_heading', now)

        if self.stage in ('settle_position', 'settle_heading'):
            if self.stage == 'settle_heading' and yaw_error > self.SETTLE_YAW_TOLERANCE_RAD:
                self._stage('heading', now)
            else:
                self.settled_at = (
                    (self.settled_at if self.settled_at is not None else now) if stationary(state) else None
                )
                if self.settled_at is not None and now - self.settled_at >= 0.55:
                    if distance > self.POSITION_TOLERANCE_M:
                        self._correct_position(now)
                    elif self.position_only or self.stage == 'settle_heading':
                        self.done = True
                    else:
                        self._begin_heading(now)
                return zero, 'terminal_' + self.stage

        local_limits = dict(limits, max_speed_m_s=min(0.22, limits['max_speed_m_s']))
        local_limits['min_speed_m_s'] = min(local_limits['min_speed_m_s'], local_limits['max_speed_m_s'])
        if self.stage == 'heading':
            velocity, error = drive(
                state,
                (*position[:2], self.goal[2]),
                turn_only=True,
                limits=local_limits,
                correcting_yaw=previous[2] != 0,
            )
        else:
            velocity, error, _ = differential_drive(
                state,
                (*self.goal[:2], heading),
                local_limits,
                previous,
            )
        velocity = ramp(previous, velocity, dt, local_limits)
        if self.scan_turn:
            if distance > 0.065 or any(velocity[:2]):
                raise NoObservedCorridor('stationary observation shifted during scan')
            velocity = (0.0, 0.0, max(-0.52, min(0.52, velocity[2])))
        # Close to a wall, the normal correction can project past the goal.
        # Preserve the curvature and test the entire 0.8 s sweep at reduced speed.
        travel = math.hypot(*velocity[:2]) * 0.8
        if travel > distance and (
            self.short_approach or not grid.arc_clear(position, heading, velocity, 0.8, region)
        ):
            self.short_approach = True
            velocity = tuple(v * distance / travel for v in velocity)

        # A blocked local sweep may only cause zero speed and fresh observation.
        # It cannot send this latched terminal task back to the route planner.
        if self.blocked_at is not None:
            if now - self.blocked_at > 4.0:
                if (self.rejection or {}).get('check') == 'heading_sweep':
                    reason = 'occupied' if self.rejection['occupied_cells'] else 'unobserved'
                    raise NoObservedCorridor(
                        'Go2 terminal local sweep remains blocked: ' + reason + ' turn space'
                    )
                raise NoObservedCorridor('Go2 terminal local sweep remains blocked after fresh scans')
            if (
                now - self.blocked_at < 0.4
                or grid.generation < self.blocked_generation + 2
                or not stationary(state)
            ):
                return zero, 'terminal_blocked'
            if self.AUTONOMOUS_VIEW and grid.footprint_diagnostics(self.goal, self.goal[2])['occupied_cells']:
                # Recheck the viewpoint before a small ramped command can
                # restart an approach into the same occupied footprint.
                raise NoObservedCorridor('Go2 observation footprint occupied after braking and fresh scans')
        # A small ramped rate may clear 0.8 s even when the rest of the
        # rotation cannot fit. Check the entire arc before starting/restarting.
        # The normal prediction is still mandatory on every control tick.
        conflict = None
        if (
            self.stage == 'heading'
            and not self.AUTONOMOUS_VIEW
            and velocity[2]
            and (not self.heading_checked or not previous[2] or self.blocked_at is not None)
        ):
            conflict = heading_conflict(grid, position, heading, self.goal[2])
            self.heading_checked = conflict is None
        command_clear = not any(velocity) or (
            scan_turn_safe(grid, position, heading, heading + velocity[2] * 0.8, region)
            if self.scan_turn
            else grid.arc_clear(position, heading, velocity, 0.8, region)
        )
        if conflict or not command_clear:
            if self.blocked_at is None:
                self.blocked_at = now
            self.blocked_generation = grid.generation
            self.rejection = dict(
                position=list(position[:2]),
                heading_rad=heading,
                velocity=list(velocity),
                prediction_s=None if conflict else 0.8,
                scan_stamp_s=grid.stamp,
                generation=grid.generation,
                **(conflict or dict(check='command_sweep')),
            )
            return zero, 'terminal_blocked'
        if self.blocked_at is not None:
            # Waiting at zero is not a failed attempt to move. The four
            # second block limit and total terminal deadline still apply.
            self.progress_at += now - self.blocked_at
            self.blocked_at = self.blocked_generation = None
            self.rejection = None
        if error < self.best - 0.008:
            self.best, self.progress_at = error, now
        if now - self.progress_at > 3.5:
            if self.short_approach and self.stage == 'position':
                raise NoObservedCorridor('Go2 terminal approach cannot advance within the observed sweep')
            raise ValueError('Go2 terminal correction is not making progress')
        return velocity, 'terminal_' + self.stage

    def _brake_distance(self, previous, state):
        return 0.020 if previous[0] else 0.045

    def _begin_heading(self, now):
        self._stage('heading', now)


class ObservationShifted(ValueError):
    """An autonomous view settled just outside its sampling region."""


class ObservationPose(TerminalPose):
    """Stop near an autonomous viewpoint and leave room for rebound on release."""

    AUTONOMOUS_VIEW = True
    POSITION_TOLERANCE_M = 0.18
    MAX_SETTLED_OFFSET_M = 0.25
    MIN_APPROACH_PROGRESS_M = 0.06
    YAW_TOLERANCE_RAD = 0.12
    # Hysteresis keeps small stance oscillations from repeatedly restarting a turn.
    SETTLE_YAW_TOLERANCE_RAD = 0.16
    RELEASE_YAW_TOLERANCE_RAD = 0.20

    def __init__(self, goal, position_only, state, now):
        super().__init__(goal, position_only, state, now)
        self.entry_distance = self.position_error_m
        self.early_stop = None
        self.onboard_view = False

    def record(self, now):
        return dict(super().record(now), early_stop_position=self.early_stop)

    def _brake_distance(self, previous, state):
        # Approach alignment is measured against the line to the point.
        # The target yaw describes the scan *after* stopping and may differ
        # substantially. A missed view is still deferred, never credited.
        # A slow, aligned approach can run out of forward motion before
        # reaching a fixed 24 cm radius. Require actual progress since
        # terminal entry and positive closing speed while it is still moving.
        velocity = state.get('measured_velocity_world')
        if (
            self.onboard_view
            and not self.scan_turn
            and not self.position_only
            and previous[0] >= 0.20
            and self.POSITION_TOLERANCE_M < self.position_error_m
            and min(self.ENTER_M, self.entry_distance) - self.position_error_m >= self.MIN_APPROACH_PROGRESS_M
            and velocity is not None
            and len(velocity) == 3
            and math.hypot(*velocity[:2]) <= 0.10
        ):
            dx, dy = self.goal[0] - self.last_position[0], self.goal[1] - self.last_position[1]
            approach = math.remainder(math.atan2(dy, dx) - state['heading'], math.tau)
            closing = (dx * velocity[0] + dy * velocity[1]) / self.position_error_m
            if abs(approach) <= self.YAW_TOLERANCE_RAD and closing >= 0.025:
                self.early_stop = self.last_position
                return self.position_error_m
        # Leave room inside the 20 cm alignment guard for stance changes.
        return 0.11 if abs(self.heading_error_rad) > self.YAW_TOLERANCE_RAD else 0.14

    def _begin_heading(self, now):
        # Position and heading were measured together for the settled stop.
        if abs(self.heading_error_rad) <= self.YAW_TOLERANCE_RAD:
            self.done = True
            return
        if self.position_error_m > 0.14:
            raise ObservationShifted('Go2 observation has insufficient margin for heading alignment')
        super()._begin_heading(now)

    def _correct_position(self, now):
        # Repeatedly braking at the same point can reproduce the same rebound.
        # This branch is reached only after a verified stationary interval.
        if self.early_stop is not None and math.dist(self.last_position, self.early_stop) <= 0.08:
            raise ObservationShifted('Go2 braked on approach; replan from measured stop')
        if self.position_error_m <= self.MAX_SETTLED_OFFSET_M:
            raise ObservationShifted('Go2 observation shifted after stopping')
        raise ValueError('Go2 moved too far while stopping for an observation')
