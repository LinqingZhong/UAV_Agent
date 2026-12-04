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
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import topics


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, source: str = 'gimbal', *, stale_s: float = topics.IMAGE_STALE_S):
        if source not in ('gimbal', 'stereo'):
            raise ValueError("source must be 'gimbal' or 'stereo'")
        self.source = source
        self.stale_s = stale_s
        self._lock = threading.Lock()
        self._rgb = None            # (msg, t)
        self._depth = None          # (msg, t)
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
        self._subs.append(rospy.Subscriber(namespace + self.topic, Image, self._cb_rgb, queue_size=1,
                                           buff_size=30 * 1024 * 1024))
        if self.has_depth:
            self._subs.append(rospy.Subscriber(namespace + topics.t('stereo_depth'), Image, self._cb_depth,
                                               queue_size=1, buff_size=10 * 1024 * 1024))

    def stop(self) -> None:
        for s in self._subs:
            s.unregister()
        self._subs = []

    def _cb_rgb(self, msg) -> None:
        with self._lock:
            self._rgb = (msg, time.time())

    def _cb_depth(self, msg) -> None:
        with self._lock:
            self._depth = (msg, time.time())

    def grab(self, depth: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        with self._lock:
            rgb, dep = self._rgb, self._depth
        if rgb is None or time.time() - rgb[1] > self.stale_s:
            raise CameraError(f'no fresh frame on {self.topic}')
        bgr = self._cv.imgmsg_to_cv2(rgb[0], desired_encoding='bgr8')
        frame = np.ascontiguousarray(bgr[:, :, ::-1])
        meta: Dict[str, Any] = {'topic': self.topic, 't': rgb[1], 'width': frame.shape[1], 'height': frame.shape[0],
                                'encoding': rgb[0].encoding}
        depth_arr = None
        if depth:
            if not self.has_depth:
                raise CameraError('depth only available with source="stereo"')
            if dep is None or time.time() - dep[1] > self.stale_s:
                raise CameraError('no fresh depth frame')
            depth_arr = self._cv.imgmsg_to_cv2(dep[0], desired_encoding='passthrough')
            depth_arr = np.asarray(depth_arr, dtype=np.float32)
            meta.update(depth_encoding=dep[0].encoding, depth_t=dep[1])
        return frame, depth_arr, meta