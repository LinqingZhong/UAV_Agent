"""Identify stationary time already observed before a Go2 depth capture."""

import math
import time
from collections import deque


class CaptureWindow:
    def __init__(self):
        self.samples = deque(maxlen=64)

    def observe(self, raw, generation):
        chassis = raw.get('chassis') or {}
        motion = (raw.get('monitor') or {}).get('motion') or {}
        odom = raw.get('odometry') or {}
        try:
            if not (
                chassis.get('forwarding') is False
                and chassis.get('manual_active') is False
                and chassis.get('lease_confirmed') is True
                and 0 <= motion['age_s'] < 0.2
                and motion['error_code'] == 0
                and len(motion['velocity_mps']) >= 2
                and math.hypot(*motion['velocity_mps'][:2]) <= 0.06
                and 0 <= odom['received_age_s'] < 0.2
                and odom['frame'].strip('/') == 'odom'
                and odom['child_frame'].strip('/') == 'base_link'
                and len(odom['position']) == 3
                and math.isfinite(odom['stamp_s'])
                and odom['stamp_s'] > 0
            ):
                self.samples.clear()
                return
            x, y, z, w = odom['orientation_xyzw']
            if not 0.99 <= math.hypot(x, y, z, w) <= 1.01:
                self.samples.clear()
                return
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            stamp = odom['stamp_s']
            if self.samples and (
                generation != self.samples[-1][0] or not 0 <= stamp - self.samples[-1][1] <= 0.40
            ):
                self.samples.clear()
            if not self.samples or stamp != self.samples[-1][1]:
                self.samples.append((generation, stamp, time.monotonic(), tuple(odom['position']), yaw))
        except (KeyError, TypeError, ValueError):
            # This optional optimization cannot substitute for live telemetry validation.
            self.samples.clear()

    def since(self, state):
        if not self.samples:
            return None
        _, end, received, _, _ = self.samples[-1]
        if not 0 <= time.monotonic() - received <= 0.25 or not 0 <= end - state['odom_stamp_s'] <= 0.25:
            return None
        for _, stamp, at, pos, heading in reversed(self.samples):
            if not (
                math.dist(state['position'], pos) <= 0.015
                and abs(math.remainder(state['heading'] - heading, math.tau)) <= math.radians(1.5)
            ):
                break
            if min(end - stamp, received - at) >= 0.65:
                return stamp
        return None
