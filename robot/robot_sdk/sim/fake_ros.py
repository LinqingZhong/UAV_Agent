"""A tiny fake rospy so the SDK can be tested off the drone.

Records every published message on its topic; tests drive subscriber callbacks by name.
"""

from __future__ import annotations

import math
import struct
import threading
import time
from typing import Any, Callable, Dict, List


class _Msg:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class Header:
    def __init__(self):
        self.stamp = None
        self.frame_id = ''


class _Publisher:
    def __init__(self, topic, spy):
        self.topic, self._spy = topic, spy

    def publish(self, msg):
        self._spy.published.append((self.topic, msg, time.time()))
        cb = getattr(self._spy, 'rx_cb', None)
        if self.topic == '/mavros/setpoint_raw/local' and cb:
            cb(msg)

    def get_num_connections(self):
        if self.topic == '/mavros/setpoint_raw/local':
            return 1
        return 1 if self._spy.captain_running else 0

    def unregister(self):
        pass


class _Subscriber:
    def __init__(self, topic, cb):
        self.topic, self.cb = topic, cb

    def unregister(self):
        pass


class _Time:
    _last = 0.0
    _lock = threading.Lock()

    @staticmethod
    def now():
        with _Time._lock:
            stamp = _Time._last = max(time.time(), math.nextafter(_Time._last, math.inf))
        return _Msg(to_sec=lambda: stamp, to_nsec=lambda: round(stamp * 1_000_000_000))


class _Rate:
    def __init__(self, hz):
        self.hz = hz

    def sleep(self):
        time.sleep(min(1.0 / self.hz, 0.02))


class Spy:
    """Test handle: what the SDK published, and helpers to inject sensor messages."""

    def __init__(self):
        self.published: List[Any] = []
        self.subs: Dict[str, Callable] = {}
        self.captain_running = True
        self.services = {}
        self.service_calls: List[Any] = []
        self.service_times: List[float] = []
        self.mode_armed = False
        self.armed_allowed = True
        self.mode_override = None
        self.arm_override = None
        self.extra_stream = False
        self.stream_fresh = False  # set True by FakeDrone when it sees a setpoint_raw message (< 0.5 s ago)
        self.vision_enabled = True  # False = emulate a dead FAST-LIO: odom keeps coming, vision pose does not

    def last(self, topic):
        pubs = [p for p in self.published if p[0] == topic]
        return pubs[-1][1] if pubs else None

    def count(self, topic):
        return sum(1 for p in self.published if p[0] == topic)

    def control_cmds(self):
        """cmd values published on /control, in order."""
        return [m.cmd for t, m, _ in self.published if t == '/control']

    def order(self):
        """Topics in publish order, e.g. ['/control', '/move_base_simple/goal', '/control']."""
        return [t for t, _, _ in self.published]

    def odom(self, x, y, z, yaw=0.0, vx=0.0, vy=0.0, vz=0.0, frame='world', ekf_yaw_offset=0.0):
        """EKF odom with yaw = ``yaw + ekf_yaw_offset`` and (unless vision_enabled is False) the matching
        FAST-LIO vision pose with the true ``yaw``, same world frame - one call, one pose pair."""
        import math

        ey = yaw + ekf_yaw_offset
        q = (0.0, 0.0, math.sin(ey / 2), math.cos(ey / 2))
        self.subs['/mavros/local_position/odom'](
            _Msg(
                header=_Msg(frame_id=frame, stamp=_Time.now()),
                pose=_Msg(
                    pose=_Msg(position=_Msg(x=x, y=y, z=z), orientation=_Msg(x=q[0], y=q[1], z=q[2], w=q[3]))
                ),
                twist=_Msg(twist=_Msg(linear=_Msg(x=vx, y=vy, z=vz))),
            )
        )
        if self.vision_enabled and '/mavros/vision_pose/pose' in self.subs:
            self.vision_pose(x, y, z, yaw)  # the real stack: FAST-LIO pose in the same world frame

    def px4(self, mode='POSCTL', armed=False):
        self.mode_armed = armed
        self.mode = mode
        self.subs['/mavros/state'](_Msg(mode=mode, armed=armed))

    def vision_pose(self, x, y, z, yaw=0.0):
        """Inject /mavros/vision_pose/pose (FAST-LIO) in the same world frame as odom."""
        import math

        q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        self.subs['/mavros/vision_pose/pose'](
            _Msg(
                header=_Msg(frame_id='world', stamp=_Time.now()),
                pose=_Msg(position=_Msg(x=x, y=y, z=z), orientation=_Msg(x=q[0], y=q[1], z=q[2], w=q[3])),
            )
        )

    def battery(self, fraction=0.9, voltage=15.8):
        self.subs['/mavros/battery'](_Msg(percentage=fraction, voltage=voltage, current=8.0))

    def point_cloud(self, topic, points, *, frame='world', stamp=None):
        data = b''.join(struct.pack('<fff', *point) for point in points)
        fields = [_Msg(name=axis, offset=index * 4, datatype=7, count=1) for index, axis in enumerate('xyz')]
        self.subs[topic](
            _Msg(
                width=len(points),
                height=1,
                data=data,
                fields=fields,
                point_step=12,
                row_step=len(data),
                is_bigendian=False,
                header=_Msg(frame_id=frame, stamp=stamp or _Time.now()),
            )
        )

    def image(self, w=8, h=6, encoding='bgr8', data=None):
        import numpy as np

        if data is None:
            data = np.zeros((h, w, 3), np.uint8)
        self.subs['/visbot_media_g/gimbal_camera/image_raw'](
            _Msg(encoding=encoding, width=w, height=h, data=np.ascontiguousarray(data).tobytes())
        )

    def rc(self):
        self.subs['/mavros/rc/in'](_Msg(channels=[1000] * 8))

    def landed(self, state: int = 1, vtol: int = 0):
        """Inject /mavros/extended_state: landed_state 0 undefined, 1 on ground, 2 in air (PX4 land detector)."""
        self.subs['/mavros/extended_state'](_Msg(landed_state=state, vtol_state=vtol))


class _CvBridge:
    def imgmsg_to_cv2(self, msg, desired_encoding='passthrough'):
        import numpy as np

        if hasattr(msg, 'data') and isinstance(msg.data, (bytes, bytearray)):
            return np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        return np.zeros((getattr(msg, 'height', 4), getattr(msg, 'width', 4), 3), np.float32)


class _Core:
    @staticmethod
    def is_initialized():
        return True


def install(spy: Spy) -> None:
    """Install fake rospy / cv_bridge / vendor msg modules into sys.modules."""
    import sys
    import types

    rospy = types.ModuleType('rospy')
    rospy.core = _Core
    rospy.Time = _Time
    rospy.Rate = _Rate
    rospy.Publisher = lambda topic, type_, queue_size=1: _Publisher(topic, spy)

    def _subscriber(topic, type_, cb, queue_size=1, buff_size=None):
        spy.subs[topic] = cb
        if topic == '/mavros/setpoint_raw/local':
            spy.rx_cb = cb  # the SDK's own stream echoes back to its subscriber (ROS self-subscribe)
        return _Subscriber(topic, cb)

    rospy.Subscriber = _subscriber
    rospy.init_node = lambda name, disable_signals=False: None
    rospy.get_name = lambda: '/robot_sdk_owl_sim'
    rospy.ROSException = type('ROSException', (Exception,), {})
    rospy.wait_for_service = lambda *a, **k: None

    def _service_proxy(name, type_):
        def call(*args, **kwargs):
            spy.service_calls.append((name, kwargs))
            spy.service_times.append(time.time())
            if name == '/mavros/set_mode':
                mode = kwargs.get('custom_mode', 'POSCTL')
                spy.mode_override = mode  # FakeDrone adopts it on its next tick (PX4 is the owner of mode)
                spy.px4(mode, armed=spy.mode_armed)
                return _Msg(mode_sent=True)
            if name == '/mavros/cmd/arming':
                ok = True
                if kwargs.get('value'):
                    ok = (
                        spy.mode == 'OFFBOARD' and spy.armed_allowed and spy.stream_fresh
                    )  # PX4: arm needs OFFBOARD + live stream
                    spy.arm_override = ok
                else:
                    spy.arm_override = False
                return _Msg(success=ok, result=0 if ok else 1)
            return _Msg(success=True)

        return call

    rospy.ServiceProxy = _service_proxy
    rospy.logerr = lambda *a, **k: None
    rospy.logerr_throttle = lambda *a, **k: None
    sys.modules['rospy'] = rospy

    cvb = types.ModuleType('cv_bridge')
    cvb.CvBridge = _CvBridge
    sys.modules['cv_bridge'] = cvb

    def mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    class Control(_Msg):
        def __init__(self):
            self.header, self.cmd, self.drone_id = Header(), 0, 0

    class PoseStamped(_Msg):
        def __init__(self):
            self.header = Header()
            self.pose = _Msg(position=_Msg(x=0.0, y=0.0, z=0.0), orientation=_Msg(x=0.0, y=0.0, z=0.0, w=1.0))

    class Float32(_Msg):
        def __init__(self, data=0.0):
            self.data = data

    mod('controller_msgs')
    mod('controller_msgs.msg', Control=Control, cmd=_Msg)
    mod('std_msgs')
    mod('std_msgs.msg', Float32=Float32, Empty=_Msg)
    mod('geometry_msgs')
    mod('geometry_msgs.msg', PoseStamped=PoseStamped)
    mod('nav_msgs')
    mod('nav_msgs.msg', Odometry=_Msg)
    mod('sensor_msgs')
    mod('sensor_msgs.msg', Image=_Msg, BatteryState=_Msg, Imu=_Msg, PointCloud2=_Msg)
    mod('traj_utils')
    mod('traj_utils.msg', PolyTraj=_Msg)

    class PositionTarget(_Msg):
        FRAME_LOCAL_NED = 1
        # mavros_msgs/PositionTarget type_mask bits (same values as the real message)
        IGNORE_PX, IGNORE_PY, IGNORE_PZ = 1, 2, 4
        IGNORE_VX, IGNORE_VY, IGNORE_VZ = 8, 16, 32
        IGNORE_AFX, IGNORE_AFY, IGNORE_AFZ = 64, 128, 256
        FORCE = 512
        IGNORE_YAW = 1024
        IGNORE_YAW_RATE = 2048

        def __init__(self):
            super().__init__(
                header=_Msg(stamp=None, frame_id=''),
                position=_Msg(x=0.0, y=0.0, z=0.0),
                velocity=_Msg(x=0.0, y=0.0, z=0.0),
                acceleration_or_force=_Msg(x=0.0, y=0.0, z=0.0),
                yaw=0.0,
                yaw_rate=0.0,
                type_mask=0,
                coordinate_frame=0,
            )

    mod('mavros_msgs')
    mod(
        'mavros_msgs.msg',
        State=_Msg,
        RCIn=_Msg,
        ExtendedState=_Msg,
        PositionTarget=PositionTarget,
        StatusText=_Msg,
    )
    sys.modules['mavros_msgs.srv'] = types.ModuleType('mavros_msgs.srv')
    sys.modules['mavros_msgs.srv'].SetMode = _Msg
    sys.modules['mavros_msgs.srv'].CommandBool = _Msg
    rg = types.ModuleType('rosgraph')
    rg.Master = lambda name: _Msg(
        getSystemState=lambda: (
            [],
            [
                (t, ['robot_sdk_owl_sim'] if t == '/mavros/setpoint_raw/local' else [])
                for t in ['/mavros/setpoint_raw/local']
            ],
            [],
        )
    )  # no vendor controllers in sim
    sys.modules['rosgraph'] = rg
    rn = types.ModuleType('rosnode')
    rn.kill_nodes = lambda nodes: (nodes, [])
    sys.modules['rosnode'] = rn
    rospy.logerr_throttle = lambda *a, **k: None
