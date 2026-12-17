"""Short pose history for accepting a slow demo turn despite velocity bias."""

import math
from collections import deque

from .hover_velocity import _at, _finite


class TurnStability:
    WINDOW_S = 0.5
    MAX_SPAN_M = 0.06
    MAX_SPEED_MPS = 0.30

    def __init__(self):
        self.rows = (deque(maxlen=60), deque(maxlen=60))
        self.context = None
        self.progress = [None, None]
        self.last = None

    def _reset(self, reason):
        for rows in self.rows:
            rows.clear()
        self.progress = [None, None]
        self.context = self.last = None
        return dict(status=reason)

    def observe(self, s, now):
        try:
            v = s['vision_height']
            velocity = s.get('linear_velocity', s.get('velocity'))
            context = s['odom_frame'], s['odom_epoch']
            if (
                s['armed'] is not True
                or s['airborne'] is not True
                or s['mode'] != 'OFFBOARD'
                or any(s.get(k) is not True for k in ('odom_fresh', 'vision_fresh', 'localisation_ok'))
                or s['jump_recent'] is not False
                or (v['frame'], v['epoch']) != context
                or not context[0]
                or context[1] is None
                or (self.context is not None and self.context != context)
                or (s.get('navigation') or {}).get('state') in ('planning', 'executing')
                or len(velocity) != 3
                or not all(map(_finite, velocity))
                or math.hypot(*velocity[:2]) > self.MAX_SPEED_MPS
                or abs(velocity[2]) > self.MAX_SPEED_MPS
            ):
                return self._reset('moving_or_invalid')
            if not _finite(now) or (self.last is not None and not 0 <= now - self.last <= 0.65):
                return self._reset('clock_gap')
            age = s['odom_age_s']
            if not _finite(age) or not 0 <= age <= 0.15:
                return self._reset('source_age')
            received = s['t'] + age
            for i, (rows, stamp, xyz, limit) in enumerate(
                zip(
                    self.rows, (s['odom_stamp_s'], v['stamp_s']), (s['position'], v['position']), (0.15, 0.22)
                )
            ):
                if (
                    not _finite(stamp)
                    or not -0.03 <= received - stamp <= limit
                    or len(xyz) != 3
                    or not all(map(_finite, xyz))
                ):
                    return self._reset('source_age')
                row = (stamp, *xyz)
                if not rows or stamp > rows[-1][0]:
                    if rows and stamp - rows[-1][0] > 0.65:
                        return self._reset('source_gap')
                    rows.append(row)
                    self.progress[i] = now
                elif row != rows[-1] or now - self.progress[i] > 0.25:
                    return self._reset('frozen_or_rewound')
            self.context, self.last = context, now
            end = min(rows[-1][0] for rows in self.rows)
            begin = end - self.WINDOW_S
            if any(rows[0][0] > begin for rows in self.rows):
                return dict(status='warming')
            spans = []
            for rows in self.rows:
                points = [
                    _at(rows, begin)[1:],
                    *[r[1:] for r in rows if begin < r[0] < end],
                    _at(rows, end)[1:],
                ]
                ranges = [max(axis) - min(axis) for axis in zip(*points)]
                spans.append(max(math.hypot(*ranges[:2]), ranges[2]))
            return dict(
                status='holding' if max(spans) <= self.MAX_SPAN_M else 'drifting',
                stamp_s=end,
                pose_span_m=spans,
                raw_speed_mps=math.hypot(*velocity[:2]),
                vz_mps=velocity[2],
            )
        except (KeyError, TypeError, ValueError, ArithmeticError, IndexError):
            return self._reset('invalid_sample')
