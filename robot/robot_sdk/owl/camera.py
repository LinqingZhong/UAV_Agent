"""Camera frames from the vendor image topics.

    cam = Camera(source='gimbal'); cam.start()
    rgb, meta = cam.grab()                  # uint8 (H, W, 3) RGB, newest frame
    rgb, depth, meta = cam.grab(depth=True) # source='stereo' only: depth float32 metres

Conversion is done with cv_bridge into bgr8 then flipped to RGB; depth via passthrough so the
vendor's 32FC1 metre encoding is preserved. Frames older than IMAGE_STALE_S raise CameraError.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import topics
from .stereo_depth import StereoProjection, pool_aligned


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(
        self,
        source: str = 'gimbal',
        *,
        stale_s: float = topics.IMAGE_STALE_S,
        aligned_range: bool = False,
        stereo_projection: Optional[dict] = None,
    ):
        if source not in ('gimbal', 'stereo'):
            raise ValueError("source must be 'gimbal' or 'stereo'")
        self.source = source
        self.fixed_mount = source == 'gimbal' and (stereo_projection or {}).get('fixed_mount') is True
        self.stale_s = stale_s
        self.aligned_range = aligned_range
        if aligned_range and source != 'gimbal':
            raise ValueError('aligned range currently requires the gimbal image source')
        self._lock = threading.Lock()
        self._rgb = None  # (msg, t)
        self._depth = None  # (msg, t)
        self._rgb_history = deque(maxlen=6)
        self._aligned_depth = None
        self._projection = (
            StereoProjection(stereo_projection) if aligned_range and stereo_projection else None
        )
        self._depth_info = None
        self._depth_history = deque(maxlen=3)
        self._pitch_history = deque(maxlen=20)
        self._subs = []
        self._cv = None

    @property
    def topic(self) -> str:
        return topics.t('camera_gimbal' if self.source == 'gimbal' else 'stereo_left')

    @property
    def has_depth(self) -> bool:
        return self.source == 'stereo'

    def start(self, *, namespace: str = '') -> None:
        import rospy
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image

        self._cv = CvBridge()
        self._subs.append(
            rospy.Subscriber(
                namespace + self.topic, Image, self._cb_rgb, queue_size=1, buff_size=30 * 1024 * 1024
            )
        )
        if self.has_depth or self._projection:
            self._subs.append(
                rospy.Subscriber(
                    namespace + topics.t('stereo_depth'),
                    Image,
                    self._cb_depth,
                    queue_size=1,
                    buff_size=10 * 1024 * 1024,
                )
            )
        if self._projection:
            from sensor_msgs.msg import CameraInfo, Imu

            self._subs.append(
                rospy.Subscriber(
                    namespace + '/stereo_cam/depth_info', CameraInfo, self._cb_info, queue_size=1
                )
            )
            if not self.fixed_mount:
                self._subs.append(
                    rospy.Subscriber(namespace + topics.t('gimbal_imu'), Imu, self._cb_pitch, queue_size=5)
                )
        elif self.aligned_range:
            self._subs.append(
                rospy.Subscriber(
                    namespace + '/stereo_cam/aligned_depth_to_color/depth',
                    Image,
                    self._cb_aligned_depth,
                    queue_size=1,
                    buff_size=10 * 1024 * 1024,
                )
            )

    def stop(self) -> None:
        for s in self._subs:
            s.unregister()
        self._subs = []

    def _cb_rgb(self, msg) -> None:
        with self._lock:
            self._rgb = (msg, time.time())
            if self.aligned_range:
                self._rgb_history.append(self._rgb)

    def _cb_depth(self, msg) -> None:
        with self._lock:
            self._depth = (msg, time.time())
            if self._projection:
                self._depth_history.append(self._depth)

    def _cb_aligned_depth(self, msg) -> None:
        with self._lock:
            self._aligned_depth = (msg, time.time())

    def _cb_info(self, msg) -> None:
        with self._lock:
            self._depth_info = msg

    def _cb_pitch(self, msg) -> None:
        q = msg.orientation
        norm = q.x**2 + q.y**2 + q.z**2 + q.w**2
        if not 0.81 <= norm <= 1.21:
            return
        angle = math.atan2(2 * (q.w * q.y - q.x * q.z), norm - 2 * (q.y**2 + q.z**2))
        with self._lock:
            self._pitch_history.append((msg.header.stamp.to_nsec(), angle, time.time()))

    def _stereo_pair(self, rgb):
        now = time.time()
        fresh = min(0.35, self.stale_s)
        depths = [
            item[0]
            for item in self._depth_history
            if 0 <= now - item[1] < fresh and item[0].header.stamp.to_nsec() > 0
        ]
        if not depths:
            return rgb, None, 'stereo_stale'
        if self._depth_info is None:
            return rgb, None, 'no_depth_intrinsics'
        # The newest depth can arrive before its RGB. Try the previous pair in that case.
        for paired in reversed(self._rgb_history):
            rgb_stamp = paired[0].header.stamp.to_nsec()
            if rgb_stamp <= 0 or not 0 <= now - paired[1] < fresh:
                continue
            dep = min(depths, key=lambda msg: abs(msg.header.stamp.to_nsec() - rgb_stamp))
            stamp = dep.header.stamp.to_nsec()
            if abs(rgb_stamp - stamp) <= 55_000_000:
                break
        else:
            return rgb, None, 'stereo_time_mismatch'
        skew_ms = (stamp - rgb_stamp) / 1e6
        if self.fixed_mount:
            return paired, (dep, self._depth_info, None, skew_ms), None
        angles = [
            (abs(t - rgb_stamp), angle)
            for t, angle, received in self._pitch_history
            if t > 0 and abs(t - rgb_stamp) <= 80_000_000 and 0 <= now - received < 0.45
        ]
        if not angles or min(angles)[0] > 55_000_000:
            return rgb, None, 'no_capture_pitch'
        if np.ptp([angle for _, angle in angles]) > math.radians(1):
            return rgb, None, 'gimbal_moving'
        return paired, (dep, self._depth_info, min(angles)[1], skew_ms), None

    def grab(
        self, depth: bool = False, *, include_range: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        with self._lock:
            rgb, dep = self._rgb, self._depth
            if include_range and self._projection:
                rgb, pair, reason = self._stereo_pair(rgb)
            elif include_range:
                if not self.aligned_range or self._aligned_depth is None:
                    raise CameraError('no aligned range frame available')
                dep = self._aligned_depth
                stamp = dep[0].header.stamp.to_nsec()
                rgb = next(
                    (
                        item
                        for item in reversed(self._rgb_history)
                        if stamp > 0
                        and item[0].header.stamp.to_nsec() == stamp
                        and item[0].header.frame_id == dep[0].header.frame_id
                    ),
                    None,
                )
                if rgb is None or time.time() - dep[1] > self.stale_s:
                    raise CameraError('no current image matched to the aligned depth stamp')
        if rgb is None or time.time() - rgb[1] > self.stale_s:
            raise CameraError(f'no fresh frame on {self.topic}')
        bgr = self._cv.imgmsg_to_cv2(rgb[0], desired_encoding='bgr8')
        frame = np.ascontiguousarray(bgr[:, :, ::-1])
        meta: Dict[str, Any] = {
            'topic': self.topic,
            't': rgb[1],
            'width': frame.shape[1],
            'height': frame.shape[0],
            'encoding': rgb[0].encoding,
        }
        stamp = getattr(getattr(rgb[0], 'header', None), 'stamp', None)
        if stamp is not None and stamp.to_nsec() > 0:
            meta['image_stamp_ns'] = stamp.to_nsec()
            meta['stamp_s'] = meta['image_stamp_ns'] / 1_000_000_000
        depth_arr = None
        if include_range and self._projection:
            meta['depth_source'] = 'stereo'
            meta['depth_projection'] = 'fixed_mount' if self.fixed_mount else 'gimbal'
            if pair is not None:
                depth_msg, info, pitch, delta = pair
                meta['depth_skew_ms'] = round(delta, 2)
                if pitch is not None:
                    meta['depth_pitch_rad'] = pitch
                if depth_msg.encoding != '32FC1' or self._projection.size != frame.shape[1::-1]:
                    reason = 'stereo_format_mismatch'
                else:
                    samples = self._cv.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
                    try:
                        grid = self._projection.project(samples, info, pitch)
                    except ValueError as exc:
                        reason = str(exc)
                    else:
                        meta['depth_valid_cells'] = int(np.count_nonzero(grid))
                        if meta['depth_valid_cells']:
                            meta['aligned_depth_mm'] = grid
                            meta['depth_rgb_intrinsics'] = self._projection.rgb.tolist()
                        else:
                            reason = 'empty_stereo'
            meta['depth_status'] = reason or 'ready'
        elif include_range:
            samples = self._cv.imgmsg_to_cv2(dep[0], desired_encoding='passthrough')
            if dep[0].encoding != '32FC1' or samples.shape != frame.shape[:2]:
                raise CameraError('aligned range must be matching 32FC1 metric depth')
            meta['aligned_depth_mm'] = pool_aligned(samples)
            meta['depth_source'] = 'vendor_aligned'
        elif depth:
            if not self.has_depth:
                raise CameraError('depth only available with source="stereo"')
            if dep is None or time.time() - dep[1] > self.stale_s:
                raise CameraError('no fresh depth frame')
            depth_arr = self._cv.imgmsg_to_cv2(dep[0], desired_encoding='passthrough')
            depth_arr = np.asarray(depth_arr, dtype=np.float32)
            meta.update(depth_encoding=dep[0].encoding, depth_t=dep[1])
        return frame, depth_arr, meta
