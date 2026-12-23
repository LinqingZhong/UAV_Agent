"""Short, forward-only approaches to an observed turning area during Go2 mapping."""

import math

from .navigation import NoObservedCorridor, inside_region
from .recovery import BODY_MARGIN_M, advance


class EntryArc:
    LENGTH_M = 0.60
    ANGLES = (50, -50, 40, -40, 60, -60)
    CURVATURE = math.radians(30) / 0.30

    def __init__(self, position, heading, degrees):
        if type(degrees) is not int or degrees not in self.ANGLES:
            raise ValueError('invalid Go2 entry arc')
        self.start = tuple(position[:2])
        self.heading = heading
        self.degrees = degrees
        self.curvature = math.copysign(self.CURVATURE, degrees)
        self.curve_m = abs(degrees) / 100
        self.endpoint, self.end_heading = self.pose(self.LENGTH_M)
        self.started = self.progress_at = self.stopping = None
        self.best = self.settled = None
        self.done = False

    def pose(self, distance):
        length = min(distance, self.curve_m)
        p, a = advance(self.start, self.heading, (1.0, 0.0, self.curvature), length)
        return advance(p, a, (1.0, 0.0, 0.0), distance - length)

    @staticmethod
    def body_clear(grid, p, yaw):
        body = grid.swept_cells(p, p, yaw, BODY_MARGIN_M, physical=True)
        return not body & grid.occupied and body <= grid.free

    def clear(self, grid, region):
        # Test overlapping predictions in both phases. Unknown space behind
        # the tail is handled only by the normal receding-strip rules.
        if grid.side_clearance_m is None or not inside_region(self.start, region):
            return False
        if not grid.turn_clear(self.endpoint) or grid.cell(self.endpoint) not in grid.allowed():
            return False
        for index in range(7):
            distance = index / 10
            p, yaw = self.pose(distance)
            if not inside_region(p, region) or not self.body_clear(grid, p, yaw):
                return False
            if distance < self.LENGTH_M:
                w = 0.30 * self.curvature if distance < self.curve_m else 0.0
                if not grid.arc_clear(p, yaw, (0.30, 0.0, w), 0.8, region):
                    return False
        return True

    def command(self, state, grid, limits, previous, dt, now, region):
        from .motion import ramp, stationary

        zero = (0.0, 0.0, 0.0)
        p, yaw = state['position'][:2], state['heading']
        if self.started is None:
            self.started = self.progress_at = now
        if now - self.started > 8.0 or not inside_region(p, region):
            raise ValueError('Go2 entry arc exceeded time or region bound')
        if not self.body_clear(grid, p, yaw):
            raise NoObservedCorridor('Go2 entry arc body no longer clear')
        # Track against the measured pose, never the duration of a move.
        remaining = math.dist(p, self.endpoint)
        if self.best is None or remaining < self.best - 0.01:
            self.best, self.progress_at = remaining, now
        dx, dy = p[0] - self.start[0], p[1] - self.start[1]
        c, s = math.cos(self.heading), math.sin(self.heading)
        along, left = dx * c + dy * s, dy * c - dx * s
        k = self.curvature
        distance = math.atan2(k * along, 1 - k * left) / k
        if distance >= self.curve_m:
            join, a = self.pose(self.curve_m)
            distance = self.curve_m + (p[0] - join[0]) * math.cos(a) + (p[1] - join[1]) * math.sin(a)
        ref, angle = self.pose(max(0.0, min(distance, self.LENGTH_M)))
        yaw_error = math.remainder(angle - yaw, math.tau)
        if math.dist(ref, p) > 0.09 or abs(yaw_error) > 0.26:
            raise ValueError('Go2 entry arc tracking deviation')
        if distance >= self.LENGTH_M - 0.035 or self.stopping is not None:
            if self.stopping is None:
                self.stopping = grid.generation
            self.settled = (now if self.settled is None else self.settled) if stationary(state) else None
            if (
                self.settled is not None
                and now - self.settled >= 0.55
                and grid.generation >= self.stopping + 2
            ):
                if not grid.turn_clear(p) or not grid.swept_clear(p, p, yaw):
                    raise NoObservedCorridor('Go2 entry arc endpoint changed during braking')
                self.done = True
            return zero, 'entry_arc_braking'
        if now - self.progress_at > 3.5:
            raise ValueError('Go2 entry arc is not making progress')
        speed = min(0.30, limits['max_speed_m_s'], limits['max_yaw_rate_rad_s'] / abs(k))
        speed = min(speed, previous[0] + limits['acceleration_m_s2'] * max(0, min(0.1, dt)))
        # On mats the chassis can advance much less than commanded while
        # turning at nearly full rate. Phase the turn to measured travel.
        lateral = (p[1] - ref[1]) * math.cos(angle) - (p[0] - ref[0]) * math.sin(angle)
        rate = speed * k if distance < self.curve_m else 0.0
        requested = rate + 3.8 * yaw_error - 1.8 * lateral
        yaw_rate = 0.0
        if requested * k > 0 and math.remainder(self.end_heading - yaw, math.tau) * k > 0:
            yaw_rate = math.copysign(min(abs(requested), speed * abs(k)), k)
        velocity = ramp(previous, (speed, 0.0, yaw_rate), dt, limits)
        if not grid.arc_clear(p, yaw, velocity, 0.8, region):
            raise NoObservedCorridor('Go2 entry arc sweep no longer clear')
        return velocity, 'entry_arc_left' if k > 0 else 'entry_arc_right'
