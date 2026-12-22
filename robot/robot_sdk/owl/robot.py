"""OwlRobot: the facade an agent uses on the drone. Wraps the vendor stack, nothing else.

    from robot_sdk.owl import OwlRobot
    robot = OwlRobot(drone_id=0, camera='gimbal').start()
    robot.state()                       # position / yaw / battery / mode / armed ...
    rgb, depth, meta = robot.camera()   # uint8 RGB (H, W, 3); depth only with camera='stereo'
    robot.takeoff(1.2); robot.goto(3.0, 2.0); robot.set_gimbal(math.radians(-30))
    robot.hover(); robot.land_smooth()         # descend under position control, then AUTO.LAND

Units: metres, radians. Frame: vendor 'world' (see topics.py). All calls block until done or raise
ControlError / SafetyError / CameraError. ``robot.close()`` stops subscribers.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import topics
from .camera import Camera, CameraError
from .control import Control, ControlError, SafetyError
from .map_feed import MapFeed
from .native import TAKEOFF_LEAD_M, TAKEOFF_SPEED_MPS, NativeControl
from .telemetry import Telemetry

__all__ = ['OwlRobot', 'ControlError', 'SafetyError', 'CameraError']


class OwlRobot:
    kind = 'owl_quadrotor'

    def __init__(
        self,
        *,
        drone_id: int = 0,
        camera: str = 'gimbal',
        namespace: str = '',
        hover_height_m: float = topics.HOVER_HEIGHT_M,
        use_captain: bool = True,
        min_takeoff_battery: float = 0.3,
        min_flight_battery: float = 0.2,
        ros_node_name: Optional[str] = None,
        max_position_m: Optional[float] = None,
        backend: str = 'native',
        stop_vendors: bool = False,
        max_vel_mps: float = 1.0,
        yaw_rate_dps: float = 45.0,
        ego: Optional[Dict[str, Any]] = None,
        mapping: Optional[Dict[str, Any]] = None,
        aligned_range: bool = False,
        stereo_projection: Optional[dict] = None,
        min_height_m: float = 0.3,
        flight_height_reference: str = 'odometry',
        takeoff_speed_mps: float = TAKEOFF_SPEED_MPS,
        takeoff_lead_m: float = TAKEOFF_LEAD_M,
        horizontal_velocity_compensation: bool = False,
        takeoff_horizontal_stability_action: str = 'abort',
    ):
        if horizontal_velocity_compensation and backend not in ('native', 'ego_planner'):
            raise ValueError('horizontal velocity compensation requires the native or ego_planner backend')
        self.tele = Telemetry(
            track_observations=True,
            **({'max_position_m': max_position_m} if max_position_m is not None else {}),
        )
        self.cam = Camera(camera, aligned_range=aligned_range, stereo_projection=stereo_projection)
        self.map_feed = MapFeed(self.tele, mapping, height_reference=flight_height_reference)
        if backend == 'native':
            self.ctrl = NativeControl(
                self.tele,
                hover_height_m=hover_height_m,
                stop_vendors=stop_vendors,
                min_takeoff_battery=min_takeoff_battery,
                min_flight_battery=min_flight_battery,
                max_vel_mps=max_vel_mps,
                yaw_rate_dps=yaw_rate_dps,
                min_height_m=min_height_m,
                flight_height_reference=flight_height_reference,
                takeoff_speed_mps=takeoff_speed_mps,
                takeoff_lead_m=takeoff_lead_m,
                horizontal_velocity_compensation=horizontal_velocity_compensation,
                takeoff_horizontal_stability_action=takeoff_horizontal_stability_action,
            )
        elif backend == 'ego_planner':
            from .ego import EgoControl

            self.ctrl = EgoControl(
                self.tele,
                hover_height_m=hover_height_m,
                stop_vendors=stop_vendors,
                min_takeoff_battery=min_takeoff_battery,
                min_flight_battery=min_flight_battery,
                max_vel_mps=max_vel_mps,
                yaw_rate_dps=yaw_rate_dps,
                min_height_m=min_height_m,
                flight_height_reference=flight_height_reference,
                takeoff_speed_mps=takeoff_speed_mps,
                takeoff_lead_m=takeoff_lead_m,
                horizontal_velocity_compensation=horizontal_velocity_compensation,
                takeoff_horizontal_stability_action=takeoff_horizontal_stability_action,
                ego=ego,
            )
        elif backend == 'captain':
            if takeoff_speed_mps != TAKEOFF_SPEED_MPS or takeoff_lead_m != TAKEOFF_LEAD_M:
                raise ValueError('captain does not support a custom takeoff speed or lead')
            if flight_height_reference != 'odometry':
                raise ValueError('captain supports only the odometry flight height reference')
            self.ctrl = Control(
                self.tele,
                drone_id=drone_id,
                hover_height_m=hover_height_m,
                use_captain=use_captain,
                min_takeoff_battery=min_takeoff_battery,
                min_flight_battery=min_flight_battery,
            )
        else:
            raise ValueError("backend must be 'native', 'ego_planner' or 'captain'")
        self.backend = backend
        self.namespace = namespace
        # ROS node names must be unique on the master: a second process registering the same name makes the
        # master shut the first node down (the HTTP service would silently lose every subscription). So the
        # default is per-process; pass ros_node_name explicitly only when you really want a fixed name.
        self._ros_node_name = ros_node_name or f'robot_sdk_owl_{drone_id}_{os.getpid()}'
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    def start(self, *, wait_odom_s: float = 10.0) -> 'OwlRobot':
        import rospy

        if not rospy.core.is_initialized():
            rospy.init_node(self._ros_node_name, disable_signals=True)
        self.tele.start(namespace=self.namespace)
        try:
            self.ctrl.start(namespace=self.namespace)
        except Exception:
            self.tele.stop()
            raise
        self.cam.start(namespace=self.namespace)
        try:
            self.tele.wait_for_odom(wait_odom_s)
        except TimeoutError:
            self.close()
            raise
        self._started = True
        return self

    def close(self) -> None:
        self.ctrl.stop()
        self.tele.stop()
        self.cam.stop()
        self._started = False

    def __enter__(self) -> 'OwlRobot':
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ reads
    @property
    def ground_z(self) -> Optional[float]:
        """Floor level in the odom frame (take-off z; see Control.ground_z)."""
        return self.ctrl.ground_z

    def _gimbal_status(self) -> Dict[str, Any]:
        status = self.ctrl.gimbal_status()
        if self.cam.fixed_mount:
            status['fixed_mount'] = True
            # IMU data is diagnostic only for a fixed camera. Keep an actual
            # out-of-range reading visible as a possible displaced mount.
            if status['fault'] == 'feedback_stale':
                status.update(feedback_fault='feedback_stale', fault=None)
            if not status['feedback_fresh']:
                status['usable_pitch'] = None
        return status

    def state(self) -> Dict[str, Any]:
        snap = self.tele.snapshot()
        snap['airborne'] = self.ctrl.airborne(snap)
        snap.update(
            kind=self.kind,
            captain=self.ctrl.captain_ok,
            goal=self.ctrl.current_goal(),
            camera_source=self.cam.source,
            ground_z=self.ground_z,
            backend=self.backend,
            localization_session=self.map_feed.session,
            linear_velocity=snap['velocity'],
            velocity=self.velocity_status(),
        )
        if self.backend == 'ego_planner':
            snap['navigation'] = self.ctrl.navigation_status()
            snap['planner'] = self.ctrl.planner_status()
            snap['turn_settle_action'] = self.ctrl.turn_settle_action
        if self.backend in ('ego_planner', 'native'):
            snap['gimbal'] = self._gimbal_status()
            snap['gimbal_pitch'] = snap['gimbal']['usable_pitch']
            snap['horizontal_compensation'] = self.ctrl._horizontal_compensation.status()
            snap['takeoff_horizontal_stability_action'] = self.ctrl.takeoff_horizontal_stability_action
            reference = self.ctrl.height_reference_status(snap)
            if reference is not None:
                snap['height_reference'] = reference
        else:
            snap['gimbal_pitch'] = self.ctrl._gimbal_pitch
        return snap

    def health(self) -> Dict[str, Any]:
        s = self.tele.snapshot()
        return {
            **({'transit_goal_api': 1} if self.backend == 'ego_planner' else {}),
            'ok': self._started,
            'kind': self.kind,
            'captain': self.ctrl.captain_ok,
            'mode': s['mode'],
            'armed': s['armed'],
            'airborne': self.ctrl.airborne(s),
            'landed_state': s['landed_state'],
            'position_ok': s['position_ok'],
            'jump_recent': s['jump_recent'],
            'localisation_ok': s['localisation_ok'],
            'battery_fraction': s['battery_fraction'],
            'battery_voltage': s['battery_voltage'],
            'camera': self.cam.topic,
            'ground_z': self.ground_z,
            'backend': self.backend,
        }

    def failsafe_land(self):
        return self.ctrl.failsafe_land()

    def camera(
        self, with_depth: bool = False, *, include_range: bool = False, sync_pose: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        rgb, depth, meta = self.cam.grab(depth=with_depth, include_range=include_range)
        if self.cam.source == 'gimbal' and self.backend in ('ego_planner', 'native'):
            # Current status at readout, not an attitude interpolated to the image timestamp.
            meta['gimbal'] = self._gimbal_status()
        if self.backend == 'ego_planner' and 'stamp_s' in meta:
            epoch = self.tele.localization_frame()[1]
            vision = self.ctrl.flight_height_reference == 'vision'
            if sync_pose:
                started = time.monotonic()
                self.tele.wait_for_capture(meta['stamp_s'], epoch, vision=vision)
                meta['pose_wait_ms'] = round(1000 * (time.monotonic() - started), 1)
            pose = self.tele.observation_pose(meta['stamp_s'], epoch)
            if pose is not None:
                meta['capture_pose'] = {key: pose[key] for key in ('position', 'heading', 'frame', 'epoch')}
                # Keep raw PX4 position intact for older clients. Navigation uses the
                # LiDAR datum only when we can interpolate it at this exact frame.
                if vision:
                    mapped = self.tele.mapping_pose(meta['stamp_s'], epoch)
                    if mapped and (mapped['frame'], mapped['epoch']) == (pose['frame'], pose['epoch']):
                        meta['capture_pose']['navigation_z_m'] = mapped['position'][2]
        return rgb, depth, meta

    def local_map(self, *, include_free: bool = False) -> Dict[str, Any]:
        return self.map_feed.read_free(self.namespace) if include_free else self.map_feed.read(self.namespace)

    def survey_scan(self) -> Dict[str, Any]:
        return self.map_feed.read_scan(self.namespace)

    # ------------------------------------------------------------------ motion (delegates)
    def takeoff(
        self, height_m: Optional[float] = None, timeout_s: float = 40.0, *, cancelled=None
    ) -> Dict[str, Any]:
        if cancelled is not None:
            return self.ctrl.takeoff(height_m, timeout_s, cancelled=cancelled)
        return self.ctrl.takeoff(height_m, timeout_s)

    def hover(self) -> Dict[str, Any]:
        return self.ctrl.hover()

    def prepare_operator_landing(self) -> None:
        """Interrupt motion without replacing an already settled takeoff reference."""
        prepare = getattr(self.ctrl, 'prepare_operator_landing', None)
        if callable(prepare):
            prepare()
        else:
            self.hover()

    def land(self, timeout_s: float = 60.0) -> Dict[str, Any]:
        return self.ctrl.land(timeout_s)

    def land_smooth(self, descend_to_m: float = 0.4, timeout_s: float = 60.0) -> Dict[str, Any]:
        """Gentle landing: vertical descent to ``descend_to_m`` then AUTO.LAND."""
        return self.ctrl.land_smooth(descend_to_m, timeout_s)

    def goto(
        self,
        x: float,
        y: float,
        z: Optional[float] = None,
        *,
        yaw: Optional[float] = None,
        timeout_s: float = 120.0,
    ) -> Dict[str, Any]:
        return self.ctrl.goto(x, y, z, yaw=yaw, timeout_s=timeout_s)

    def rotate(self, dyaw: float, timeout_s: float = 20.0) -> Dict[str, Any]:
        return self.ctrl.rotate(dyaw, timeout_s)

    def set_yaw(self, yaw: float, timeout_s: float = 20.0) -> Dict[str, Any]:
        return self.ctrl.rotate(math.remainder(yaw - self.tele.snapshot()['heading'], 2 * math.pi), timeout_s)

    def move_by(
        self, dx: float, dy: float, dz: float = 0.0, *, frame: str = 'body', timeout_s: float = 60.0
    ) -> Dict[str, Any]:
        """Relative move. body: dx forward, dy left (rotated by the current vision heading). world: vendor 'world' frame."""
        s = self.tele.snapshot()
        if frame == 'body':
            wx, wy = topics.body_to_world(dx, dy, s['heading'])
        elif frame == 'world':
            wx, wy = dx, dy
        else:
            raise ValueError("frame must be 'body' or 'world'")
        return self.ctrl.goto(
            s['position'][0] + wx, s['position'][1] + wy, s['position'][2] + dz, timeout_s=timeout_s
        )

    def set_gimbal(self, pitch: float) -> Dict[str, Any]:
        if self.cam.fixed_mount:
            raise ControlError('camera is mechanically fixed, gimbal commands are disabled')
        return self.ctrl.set_gimbal(pitch)

    def set_goal(
        self,
        x: float,
        y: float,
        z: Optional[float] = None,
        yaw: Optional[float] = None,
        restart: Optional[bool] = None,
        *,
        frame: str = 'world',
        observation_stamp_s: Optional[float] = None,
        odom_epoch: Optional[int] = None,
        turn_only: bool = False,
        expected_goal_id: Optional[str] = None,
        map_context: Optional[Dict[str, Any]] = None,
        trajectory_bounds: Optional[Dict[str, Any]] = None,
        arrival_mode: str = 'precise',
        queue_successor: bool = False,
    ) -> Dict[str, Any]:
        """Non-blocking goal for reactive control loops (see Control.set_goal)."""
        if self.backend == 'ego_planner':
            expected_localization = None
            if map_context is not None:
                if frame != 'world' or observation_stamp_s is not None or odom_epoch is not None or turn_only:
                    raise SafetyError('map goals require an absolute world waypoint')
                if (
                    not isinstance(map_context, dict)
                    or map_context.get('session') != self.map_feed.session
                    or not isinstance(map_context.get('frame'), str)
                    or type(map_context.get('epoch')) is not int
                ):
                    raise SafetyError('map goal belongs to a different localization session')
                expected_localization = map_context['frame'], map_context['epoch']
            return self.ctrl.set_goal(
                x,
                y,
                z,
                yaw,
                restart=restart,
                frame=frame,
                observation_stamp_s=observation_stamp_s,
                odom_epoch=odom_epoch,
                turn_only=turn_only,
                expected_goal_id=expected_goal_id,
                expected_localization=expected_localization,
                trajectory_bounds=trajectory_bounds,
                arrival_mode=arrival_mode,
                queue_successor=queue_successor,
            )
        if (
            frame != 'world'
            or observation_stamp_s is not None
            or odom_epoch is not None
            or expected_goal_id is not None
            or map_context is not None
            or trajectory_bounds is not None
            or arrival_mode != 'precise'
            or queue_successor
        ):
            raise ControlError('stamped observation goals require the ego_planner backend')
        if turn_only:
            x, y, z = self.tele.snapshot()['position']
        return self.ctrl.set_goal(x, y, z, yaw, restart=restart)

    def stop_navigation(self, expected_goal_id: str) -> dict:
        if self.backend != 'ego_planner':
            raise ControlError('conditional stop requires the ego_planner backend')
        return self.ctrl.stop_navigation(expected_goal_id)

    def set_velocity(
        self,
        vx: float,
        vy: float,
        vz: float = 0.0,
        *,
        yaw_rate: float = 0.0,
        frame: str = 'body',
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Fly at (vx, vy, vz) until stop_velocity()/hover() or timeout_s.
        body: vx forward, vy left; world: vendor 'world' frame. |v| clamped to max_vel_mps."""
        if not hasattr(self.ctrl, 'set_velocity'):
            raise ControlError('velocity control needs the native or ego_planner backend')
        return self.ctrl.set_velocity(vx, vy, vz, yaw_rate=yaw_rate, frame=frame, timeout_s=timeout_s)

    def stop_velocity(self) -> Dict[str, Any]:
        """Leave velocity mode and hold (= hover)."""
        return self.hover()

    def velocity_status(self) -> Dict[str, Any]:
        return self.ctrl.velocity_status() if hasattr(self.ctrl, 'velocity_status') else {'active': False}

    def stop_goal(self) -> None:
        self.ctrl.stop_goal()
