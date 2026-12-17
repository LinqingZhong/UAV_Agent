"""Direct connection to a dedicated local AirSim SimpleFlight scene, without the WRP launcher."""

from __future__ import annotations

import json
import math
import threading

import numpy as np


def _xyz(vector):
    return [vector.x_val, vector.y_val, vector.z_val]


class RpcScene:
    def __init__(self, command, port, pitch, target_actor):
        try:
            import airsim
        except ImportError as exc:
            raise RuntimeError('install the AirSim Python client or select --backend local') from exc
        self.api = airsim
        self.command = command
        self.actor = target_actor
        self.pitch = {}
        self.initial_pitch = math.degrees(pitch)
        self.port = port
        self.lock = threading.Lock()
        self.active = False

    def start(self):
        self.client = self.api.MultirotorClient(ip='127.0.0.1', port=self.port, timeout_value=10)
        # AirSimWorld has its own locking and owns the LiDAR client.
        self.sensor = self.api.MultirotorClient(ip='127.0.0.1', port=self.port, timeout_value=10)
        settings = json.loads(self.client.getSettingsString())
        self.names = sorted(self.client.listVehicles())
        count = 2 if self.command == 'encircle' else 1
        if settings.get('SimMode') != 'Multirotor' or len(self.names) != count:
            raise ValueError(f'expected a dedicated AirSim Multirotor scene with {count} vehicle(s)')
        self.origins = {}
        for v in self.names:
            config = settings.get('Vehicles', {}).get(v, {})
            if config.get('VehicleType') != 'SimpleFlight':
                raise ValueError('only simulated SimpleFlight vehicles are supported')
            lidar = config.get('Sensors', {}).get('Lidar', {})
            if not lidar.get('Enabled') or lidar.get('DataFrame') != 'SensorLocalFrame':
                raise ValueError(f'{v}: enable Lidar with DataFrame=SensorLocalFrame')
            self.origins[v] = [float(config.get(axis, 0)) for axis in 'XYZ']
            self.pitch[v] = 0.0
        if self.command != 'nav-test':
            self.target()
        self.client.reset()
        self.active = True
        for v in self.names:
            self.client.enableApiControl(True, vehicle_name=v)
            if not self.client.armDisarm(True, vehicle_name=v):
                raise RuntimeError(f'AirSim refused to arm simulated vehicle {v}')
            self.rotate_camera(v, 'up', self.initial_pitch)

    def close(self):
        if self.active:
            with self.lock:
                self.client.reset()
                self.active = False

    def target(self):
        with self.lock:
            xyz = _xyz(self.client.simGetObjectPose(self.actor).position)
        if not all(map(math.isfinite, xyz)):
            raise ValueError(f'cannot locate AirSim scene actor {self.actor!r}')
        return xyz

    def state(self, v):
        with self.lock:
            kin = self.client.getMultirotorState(vehicle_name=v).kinematics_estimated
            collision = self.client.simGetCollisionInfo(vehicle_name=v)
        q = kin.orientation
        return dict(
            position=[x + dx for x, dx in zip(_xyz(kin.position), self.origins[v])],
            velocity=_xyz(kin.linear_velocity),
            orientation_xyzw=[*_xyz(q), q.w_val],
            has_collided=collision.has_collided,
        )

    def act(self, actions):
        with self.lock:
            for v, action in actions.items():
                if action['type'] == 'Hover':
                    self.client.hoverAsync(vehicle_name=v)
                elif action['type'] == 'MoveByVelocity':
                    params = action['params']
                    self.client.moveByVelocityAsync(
                        *params['velocity'],
                        params['duration_s'],
                        yaw_mode=self.api.YawMode(True, params['yaw_rate_deg_s']),
                        vehicle_name=v,
                    )
                else:
                    raise ValueError(f'unhandled AirSim action {action["type"]}')

    def rotate_camera(self, v, direction, degrees):
        pitch = self.pitch[v] + (degrees if direction == 'up' else -degrees)
        rotation = self.api.to_quaternion(math.radians(pitch), 0, 0)
        with self.lock:
            self.client.simSetCameraPose(
                'FrontCamera', self.api.Pose(self.api.Vector3r(), rotation), vehicle_name=v
            )
            self.pitch[v] = pitch
        return {'pitch_deg': pitch}

    def image(self, v):
        api = self.api
        with self.lock:
            rgb, depth = self.client.simGetImages(
                [
                    api.ImageRequest('FrontCamera', api.ImageType.Scene, False, True),
                    api.ImageRequest('FrontCamera', api.ImageType.DepthPerspective, True, False),
                ],
                vehicle_name=v,
            )
        if not rgb.width or not depth.width or (rgb.width, rgb.height) != (depth.width, depth.height):
            raise ValueError('FrontCamera requires aligned RGB and DepthPerspective frames')
        grid = np.asarray(depth.image_data_float, np.float32).reshape(depth.height, depth.width)
        return {'data': bytes(rgb.image_data_uint8), 'depth_m': grid}
