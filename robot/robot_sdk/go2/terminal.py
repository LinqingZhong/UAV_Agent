"""Bounded local arrival: no global routes, turn pockets or translation recoveries."""

import math


class TerminalPose:
    ENTER_M = 0.35
    POSITION_TOLERANCE_M = 0.065
    YAW_TOLERANCE_RAD = 0.045
    MAX_TRAVEL_M = 1.0
    MAX_DURATION_S = 20.0
    MAX_CORRECTIONS = 3

    def __init__(self, goal, position_only, state, now):
        self.goal = tuple(goal)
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
        self.rejection = None
        self.progress_at = now
        self.best = math.inf
        self.done = False
        self.position_error_m = math.dist(self.last_position, goal[:2])
        self.heading_error_rad = math.remainder(goal[2] - state['heading'], math.tau)

    def _stage(self, name, now):
        self.stage = name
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
            distance <= (0.020 if previous[0] else 0.045)
            or (distance <= self.POSITION_TOLERANCE_M and stationary(state) and not any(previous[:2]))
        ):
            self._stage('settle_position', now)
        if self.stage == 'heading' and yaw_error <= self.YAW_TOLERANCE_RAD:
            self._stage('settle_heading', now)

        if self.stage in ('settle_position', 'settle_heading'):
            if self.stage == 'settle_heading' and yaw_error > self.YAW_TOLERANCE_RAD:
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
                        self._stage('heading', now)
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

        # A blocked local sweep may only cause zero speed and fresh observation.
        # It cannot send this latched terminal task back to the route planner.
        if self.blocked_at is not None:
            if now - self.blocked_at > 4.0:
                raise ValueError('Go2 terminal local sweep remains blocked after fresh scans')
            if (
                now - self.blocked_at < 0.4
                or grid.generation < self.blocked_generation + 2
                or not stationary(state)
            ):
                return zero, 'terminal_blocked'
        if any(velocity) and not grid.arc_clear(position, heading, velocity, 0.8, region):
            if self.blocked_at is None:
                self.blocked_at, self.blocked_generation = now, grid.generation
            self.rejection = dict(
                position=list(position[:2]),
                heading_rad=heading,
                velocity=list(velocity),
                prediction_s=0.8,
                scan_stamp_s=grid.stamp,
                generation=grid.generation,
            )
            return zero, 'terminal_blocked'
        if self.blocked_at is not None:
            self.blocked_at = self.blocked_generation = None
            self.progress_at = now
        if error < self.best - 0.008:
            self.best, self.progress_at = error, now
        if now - self.progress_at > 3.5:
            raise ValueError('Go2 terminal correction is not making progress')
        return velocity, 'terminal_' + self.stage
