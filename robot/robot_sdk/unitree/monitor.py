"""Read Go2 telemetry and request front-camera JPEGs from Unitree VideoHub."""

import math
import threading
import time


def finite(v):
    return float(v) if math.isfinite(v) else None


class Monitor:
    def __init__(self, node, cfg):
        from rclpy.qos import qos_profile_sensor_data
        from unitree_api.msg import Request, Response
        from unitree_go.msg import LowState, SportModeState

        self.battery = self.motion = None
        node.create_subscription(LowState, cfg['low_state_topic'], self._low, qos_profile_sensor_data)
        node.create_subscription(
            SportModeState, cfg['sport_state_topic'], self._sport, qos_profile_sensor_data
        )
        hub = cfg['video_service'].rstrip('/')
        self.request = node.create_publisher(Request, hub + '/request', 1)
        node.create_subscription(Response, hub + '/response', self._image, 1)
        self.lock = threading.Lock()
        self.pending = None
        self.frame = None

    def _low(self, m):
        soc = int(m.bms_state.soc)
        self.battery = (
            time.monotonic(),
            {'soc_pct': soc if 0 <= soc <= 100 else None, 'bus_voltage_v': finite(m.power_v)},
        )

    def _sport(self, m):
        self.motion = (
            time.monotonic(),
            {
                'mode': int(m.mode),
                'gait_type': int(m.gait_type),
                'error_code': int(m.error_code),
                'body_height_m': finite(m.body_height),
                'velocity_mps': [finite(v) for v in m.velocity],
                'rpy_deg': [finite(math.degrees(v)) for v in m.imu_state.rpy],
            },
        )

    def state(self):
        def latest(sample):
            if sample is None:
                return None
            return dict(sample[1], age_s=round(time.monotonic() - sample[0], 3))

        return {'battery': latest(self.battery), 'motion': latest(self.motion)}

    def _image(self, msg):
        with self.lock:
            call = self.pending
            if not call or msg.header.identity.id != call['id'] or msg.header.identity.api_id != 1001:
                return
            if msg.header.status.code:
                call['error'] = 'VideoHub error ' + str(msg.header.status.code)
            else:
                data = msg.binary.tobytes()
                if not data.startswith(b'\xff\xd8') or not data.endswith(b'\xff\xd9'):
                    call['error'] = 'invalid camera JPEG'
                else:
                    self.frame = (time.monotonic(), time.time(), data)
                    call['frame'] = self.frame
            self.pending = None
            call['done'].set()

    def capture(self, *, max_age=0.24):
        from unitree_api.msg import Request

        with self.lock:
            if self.frame and time.monotonic() - self.frame[0] < max_age:
                return self.frame[1:]
            call = self.pending
            if call is None:
                req = Request()
                req.header.identity.id = time.time_ns()
                req.header.identity.api_id = 1001
                call = {'id': req.header.identity.id, 'done': threading.Event()}
                self.pending = call
                try:
                    self.request.publish(req)
                except Exception:
                    self.pending = None
                    raise
        call['done'].wait(1.6)
        with self.lock:
            if 'frame' in call:
                return call['frame'][1:]
            if self.pending is call:
                self.pending = None
            raise ConnectionError(call.get('error', 'front camera timed out'))
