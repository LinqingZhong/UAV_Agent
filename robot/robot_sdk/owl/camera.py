"""Camera frames from the vendor image topics.

    cam = Camera(source='gimbal'); cam.start()
    rgb, meta = cam.grab()                  # uint8 (H, W, 3) RGB, newest frame
    rgb, depth, meta = cam.grab(depth=True) # source='stereo' only: depth float32 metres

Conversion is done with cv_bridge into bgr8 then flipped to RGB; depth via passthrough so the
vendor's 32FC1 metre encoding is preserved. Frames older than IMAGE_STALE_S raise CameraError.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import topics


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(
        self, source: str = 'gimbal', *, stale_s: float = topics.IMAGE_STALE_S, aligned_range: bool = False
    ):
        if source not in ('gimbal', 'stereo'):
            raise ValueError("source must be 'gimbal' or 'stereo'")
        self.source = source
        self.stale_s = stale_s
        self.aligned_range = aligned_range
        if aligned_range and source != 'gimbal':
            raise ValueError('aligned range currently requires the gimbal image source')
        self._lock = threading.Lock()
        self._rgb = None  # (msg, t)
        self._depth = None  # (msg, t)
        self._rgb_history = deque(maxlen=6)
        self._aligned_depth = None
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
        if self.has_depth:
            self._subs.append(
                rospy.Subscriber(
                    namespace + topics.t('stereo_depth'),
                    Image,
                    self._cb_depth,
                    queue_size=1,
                    buff_size=10 * 1024 * 1024,
                )
            )
        if self.aligned_range:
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

    def _cb_aligned_depth(self, msg) -> None:
        with self._lock:
            self._aligned_depth = (msg, time.time())

    def grab(
        self, depth: bool = False, *, include_range: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        with self._lock:
            rgb, dep = self._rgb, self._depth
            if include_range:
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
        if include_range:
            samples = self._cv.imgmsg_to_cv2(dep[0], desired_encoding='passthrough')
            if dep[0].encoding != '32FC1' or samples.shape != frame.shape[:2]:
                raise CameraError('aligned range must be matching 32FC1 metric depth')
            rows, cols = 36, 64
            y = ((np.arange(rows) + 0.5) * samples.shape[0] / rows).astype(int)
            x = ((np.arange(cols) + 0.5) * samples.shape[1] / cols).astype(int)
            sampled = samples[np.ix_(y, x)]
            valid = np.isfinite(sampled) & (sampled > 0) & (sampled < 60)
            millimetres = np.where(valid, sampled, 0) * 1000
            meta['aligned_depth_mm'] = millimetres.round().astype(int).tolist()
        elif depth:
            if not self.has_depth:
                raise CameraError('depth only available with source="stereo"')
            if dep is None or time.time() - dep[1] > self.stale_s:
                raise CameraError('no fresh depth frame')
            depth_arr = self._cv.imgmsg_to_cv2(dep[0], desired_encoding='passthrough')
            depth_arr = np.asarray(depth_arr, dtype=np.float32)
            meta.update(depth_encoding=dep[0].encoding, depth_t=dep[1])
        return frame, depth_arr, meta
