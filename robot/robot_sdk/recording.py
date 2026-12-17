"""One local desktop and FPV recording shared by the fleet console pages."""

from __future__ import annotations

import shutil
import sys
import threading
import time
from contextlib import ExitStack
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np

from .fleet_transport import FleetError

RECORDINGS = Path(__file__).resolve().parents[2] / 'recordings'
FPS = 12
CAMERA_INTERVAL = 1 / 8
CAMERA_TIMEOUT = 5
# Background browser timers can be throttled to one request a minute.
PAGE_TIMEOUT = 75
NAVIGATION_GRACE = 4


def desktop_source():
    from PIL import ImageGrab

    if sys.platform != 'win32':
        return ImageGrab.grab

    import ctypes
    from ctypes import wintypes

    class MonitorInfo(ctypes.Structure):
        _fields_ = [
            ('size', wintypes.DWORD),
            ('monitor', wintypes.RECT),
            ('work', wintypes.RECT),
            ('flags', wintypes.DWORD),
        ]

    # Use physical pixels on this capture thread, including on mixed-DPI desktops.
    user = ctypes.WinDLL('user32', use_last_error=True)
    user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    user.GetForegroundWindow.restype = wintypes.HWND
    user.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user.MonitorFromWindow.restype = wintypes.HANDLE
    monitor = user.MonitorFromWindow(user.GetForegroundWindow(), 2)
    info = MonitorInfo()
    info.size = ctypes.sizeof(info)
    if not user.GetMonitorInfoW(wintypes.HANDLE(monitor), ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    if info.flags & 1:
        return partial(ImageGrab.grab, include_layered_windows=True)
    rect = info.monitor
    bounds = rect.left, rect.top, rect.right, rect.bottom
    return partial(ImageGrab.grab, bbox=bounds, include_layered_windows=True, all_screens=True)


def camera_image(cv2, jpeg):
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FleetError('无法解码无人机画面')
    return image


class ConsoleRecording:
    def __init__(self, root=RECORDINGS):
        self.root = root
        self.lock = threading.Lock()
        self.closed = False
        self.worker = None
        self.stop_event = threading.Event()
        self.status = 'idle'
        self.device = None
        self.session = self.path = self.error = ''
        self.started = self.page_deadline = 0.0
        self.pages = {}
        self.frame = None

    def view(self, *, page=None):
        with self.lock:
            now = time.monotonic()
            if page and self.worker:
                self.page_deadline = now + PAGE_TIMEOUT
                self.pages[page] = self.page_deadline
            return {
                'status': self.status,
                'session': self.session,
                'device': self.device.id if self.device else None,
                'seconds': int(now - self.started) if self.status == 'recording' else 0,
                'path': self.path,
                'error': self.error,
            }

    def leave(self, page):
        with self.lock:
            if self.pages.pop(page, None) is not None:
                # A link to the other console page also triggers pagehide.
                self.page_deadline = max(
                    time.monotonic() + NAVIGATION_GRACE, max(self.pages.values(), default=0)
                )

    def start(self, device):
        if not device or device.kind != 'drone' or not device.sdk or 'camera' not in device.capabilities():
            raise FleetError('请先连接无人机并启动带相机的 SDK')
        with self.lock:
            if self.closed or self.worker is not None:
                raise FleetError('已有录制正在进行或保存中')
            self.device = device
            self.session = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + device.id
            self.path = self.error = ''
            self.status = 'starting'
            self.page_deadline = time.monotonic() + PAGE_TIMEOUT
            self.pages.clear()
            self.stop_event.clear()
            self.worker = threading.Thread(target=self._run, name='console-recording', daemon=True)
            try:
                self.worker.start()
            except RuntimeError as exc:
                self.worker = self.device = None
                self.status = 'idle'
                raise FleetError('无法启动录制线程') from exc

    def stop(self, session):
        with self.lock:
            if not session or session != self.session:
                raise FleetError('录制已变化，请刷新后重试')
            if self.worker:
                self.status = 'saving'
                self.stop_event.set()

    def close(self):
        with self.lock:
            self.closed = True
            worker = self.worker
            self.stop_event.set()
        if worker:
            worker.join()

    def preview(self, device):
        """Share the camera request with the live previews, never showing a frozen feed."""
        with self.lock:
            if device is self.device and self.frame and self.status == 'recording':
                stamp, jpeg = self.frame
                if not device.sdk or time.monotonic() - stamp > 0.8:
                    raise FleetError('等待相机画面')
                return jpeg
        return device.camera()

    def _read_camera(self):
        while not self.stop_event.is_set():
            before = time.monotonic()
            try:
                jpeg = self.device.camera()
                with self.lock:
                    self.frame = (time.monotonic(), jpeg)
            except (FleetError, OSError):
                if self.stop_event.wait(0.25):
                    return
            self.stop_event.wait(max(0, before + CAMERA_INTERVAL - time.monotonic()))

    def _run(self):
        path = error = ''
        try:
            try:
                import cv2
            except ImportError:
                raise FleetError('录制需要 OpenCV，请安装 opencv-python') from None
            path, error = self._capture(cv2)
        except Exception as exc:
            error = str(exc) or '录制失败'
        finally:
            with self.lock:
                self.path = path
                self.error = error
                self.status = 'idle'
                self.frame = self.worker = self.device = None

    def _capture(self, cv2):
        grab = desktop_source()
        jpeg = self.device.camera()
        if self.stop_event.is_set():
            return '', ''
        self.frame = time.monotonic(), jpeg
        camera = camera_image(cv2, jpeg)
        desktop = cv2.cvtColor(np.asarray(grab()), cv2.COLOR_RGB2BGR)
        if self.stop_event.is_set():
            return '', ''
        folder = self.root / self.session
        folder.mkdir(parents=True)
        paths = [folder / 'fpv.mp4', folder / 'screen.mp4']
        with ExitStack() as stack:
            writers = []
            for path, image in zip(paths, (camera, desktop)):
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), FPS, image.shape[1::-1])
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise FleetError(f'无法创建 {path.name}，请检查编码器和目录写入权限')
                writers.append(writer)
            with self.lock:
                self.started = time.monotonic()
                if not self.stop_event.is_set():
                    self.status = 'recording'
            error = ''
            reader = threading.Thread(target=self._read_camera, name='recording-camera', daemon=True)
            reader.start()
            try:
                self._write(cv2, grab, writers, camera, desktop, jpeg)
            except Exception as exc:
                error = str(exc) or '录制中断'
            finally:
                with self.lock:
                    self.status = 'saving'
                self.stop_event.set()
                reader.join()
        for path in paths:
            video = cv2.VideoCapture(str(path))
            try:
                if not video.read()[0]:
                    raise FleetError(f'{path.name} 保存失败，请检查磁盘空间')
            finally:
                video.release()
        return f'{self.root.name}/{folder.name}', error

    def _write(self, cv2, grab, writers, camera, desktop, jpeg):
        count = 0
        check_disk = self.started + 1
        while True:
            now = time.monotonic()
            with self.lock:
                stamp, latest = self.frame
                deadline = self.page_deadline
            if now > deadline:
                raise FleetError('控制页已断开，录制自动结束')
            if now - stamp > CAMERA_TIMEOUT:
                raise FleetError('相机已断开，录制自动结束')
            if now >= check_disk:
                if shutil.disk_usage(self.root).free < 64 * 1024 * 1024:
                    raise FleetError('录制磁盘空间不足')
                check_disk = now + 1
            # Keep both files on the same wall clock even when a capture misses a tick.
            target = int((now - self.started) * FPS)
            if target - count > FPS * 3:
                raise FleetError('录制速度过慢，已停止录制')
            while count < target:
                writers[0].write(camera)
                writers[1].write(desktop)
                count += 1
            if count:
                if jpeg is not latest:
                    jpeg = latest
                    new_camera = camera_image(cv2, jpeg)
                    if new_camera.shape != camera.shape:
                        raise FleetError('相机分辨率已变化，录制自动结束')
                    camera = new_camera
                new_desktop = cv2.cvtColor(np.asarray(grab()), cv2.COLOR_RGB2BGR)
                if new_desktop.shape != desktop.shape:
                    raise FleetError('屏幕分辨率已变化，录制自动结束')
                desktop = new_desktop
            writers[0].write(camera)
            writers[1].write(desktop)
            count += 1
            if self.stop_event.wait(max(0, self.started + count / FPS - time.monotonic())):
                break
