"""Opt-in stationary-object approach through the Go2 waypoint planner."""

import asyncio
import base64
import math
import time

import numpy as np
from robot_sdk.client import RobotClientError

from ..mission import Waypoint
from ..robot import Observation, RobotUnavailable, SkillError
from .approach_sites import far_obstacles, select_site
from .fusion import Calibration, Frame, TargetFusion
from .instruction_agent import Go2InstructionAgent
from .open_search import DISPATCH_MARGIN_M

# The onboard executor can settle within 15 cm. Use the same wider band
# both when accepting a stop and when deciding whether to issue another leg.
STANDOFF_TOLERANCE_M = 0.18
REPEAT_EPSILON_M = 0.02


def decode(packet):
    if packet.get('frame') != 'base_link' or not packet.get('epoch'):
        raise ValueError('invalid fused frame')
    calibration = Calibration(**packet['calibration'])
    if not np.allclose(calibration.base_from_lidar, np.eye(3, 4)):
        raise ValueError('points must already be in base_link')
    jpeg = base64.b64decode(packet['jpeg'], validate=True)
    if not jpeg.startswith(b'\xff\xd8') or not jpeg.endswith(b'\xff\xd9'):
        raise ValueError('invalid synchronized JPEG')
    points = np.frombuffer(base64.b64decode(packet['points_f32'], validate=True), '<f4').reshape(-1, 3)
    if not 0 < len(points) <= 65536:
        raise ValueError('invalid point count')
    return calibration, jpeg, points


def approach_offset(position, target, max_leg, standoff=0.80):
    distance = math.dist(position[:2], target)
    if not math.isfinite(distance) or distance <= standoff + STANDOFF_TOLERANCE_M:
        return None
    travel = min(max_leg - DISPATCH_MARGIN_M, distance - standoff)
    if travel <= STANDOFF_TOLERANCE_M:
        return None
    ratio = travel / distance
    return (*[a + (b - a) * ratio for a, b in zip(position[:2], target)], position[2])


class Go2ApproachAgent(Go2InstructionAgent):
    """Only an explicit approach_target following a successful find opts in."""

    far_snapshot = None
    waypoint_prefix = 'tree'
    standoff_m = 0.80

    async def _locate(self, plan, target, previous_stamp=0.0):
        episode = None
        for _ in range(4):
            started = time.monotonic()
            packet = await self._current(asyncio.to_thread(self.skills.robot.client.fusion_frame), plan)
            cal, jpeg, points = decode(packet)
            ts = packet['camera_s']
            if time.monotonic() - started > 0.75:
                raise SkillError('fusion transfer took too long')
            if ts <= previous_stamp:
                await self._current(asyncio.sleep(0.08), plan)
                continue
            previous_stamp = ts
            identity = (packet['epoch'], packet['calibration'])
            if episode is not None and identity != episode:
                raise SkillError('fusion frame changed')
            episode = identity
            x, y, yaw = packet['pose']
            state = await self._current(self.skills._localized(moving=True), plan)
            obs = Observation(
                jpeg, {'stamp_s': ts}, (x, y, state['position'][2]), yaw, state['odom_epoch'], time.time()
            )
            detection = await self._current(self.model.detect(target, obs), plan)
            if not detection.confirmed or not detection.box:
                raise SkillError('target not confirmed in synchronized camera')
            frame = Frame(
                packet['now'], ts, packet['lidar_s'], packet['epoch'], (x, y, yaw), detection.box, points, 0.0
            )
            fix = TargetFusion(cal).measure(frame)
            self.record(
                'approach_fix',
                plan.revision,
                image=self.memory.store_image(obs),
                box_1000=detection.box,
                target_xy=fix.xy,
                returns=fix.returns,
                reason=fix.reason,
                delta_ms=round((ts - packet['lidar_s']) * 1000, 2),
                camera_s=ts,
            )
            state = await self._current(self.skills._localized(moving=True), plan)
            if (
                math.dist(state['position'][:2], (x, y)) > 0.06
                or abs(math.remainder(state['heading'] - yaw, math.tau)) > 0.08
                or not 0 <= state['odom_stamp_s'] - ts < 6.0
            ):
                raise SkillError('robot moved or synchronized observation expired')
            if fix.reason == 'sparse':
                continue
            if fix.xy is None:
                raise SkillError(fix.reason)
            return fix.xy, packet['epoch'], ts, state
        raise SkillError('no valid fused target after four attempts')

    async def _after_approach_leg(self, plan, target, stamp, anchor, epoch):
        return await self._locate(plan, target, stamp)

    async def _execute_step(self, plan, index, step):
        if step.skill != 'approach_target':
            return await super()._execute_step(plan, index, step)
        result = self.results[-1] if self.results else {}
        if (
            self._return_reason
            or result.get('skill') != 'find'
            or result.get('status') != 'found'
            or not result.get('target')
            or self.skills.robot.execution != 'live'
        ):
            return dict(status='inconclusive', reason='approach requires a confirmed live find')
        anchor = epoch = None
        previous_final = None
        stamp = 0.0
        for leg in range(4):
            try:
                if anchor is None:
                    xy, current, stamp, state = await self._locate(plan, result['target'], stamp)
                else:
                    xy, current, stamp, state = await self._after_approach_leg(
                        plan, result['target'], stamp, anchor, epoch
                    )
                if epoch is not None and (epoch != current or math.dist(xy, anchor) > 0.20):
                    raise SkillError('target or odometry changed during approach')
                if anchor is None:
                    anchor, epoch = xy, current
                position = state['position']
                distance = math.dist(position[:2], xy)
                relocation = state.get('relocation_scan')
                if (
                    relocation is None
                    and self.standoff_m - STANDOFF_TOLERANCE_M
                    <= distance
                    <= self.standoff_m + STANDOFF_TOLERANCE_M
                ):
                    self.record(
                        'standoff_verified',
                        plan.revision,
                        distance_m=distance,
                        desired_m=self.standoff_m,
                        tolerance_m=STANDOFF_TOLERANCE_M,
                        error_m=distance - self.standoff_m,
                        legs=leg,
                    )
                    return dict(status='completed', distance_m=distance, legs=leg)
                dest = approach_offset(position, xy, self.mission.max_leg_m, standoff=self.standoff_m)
                if relocation is not None:
                    dest = tuple(position)
                if dest is None or leg == 3:
                    raise SkillError('standoff not verified within approach budget')
                direct = dest
                selection = 'direct'
                far = None
                if epoch.startswith('static:'):
                    scan = relocation or await self._current(self.skills.robot.local_map(), plan)
                    if self.far_snapshot:
                        far = far_obstacles(self.far_snapshot(), position, time.time())
                    dest, selection = select_site(
                        scan,
                        state,
                        xy,
                        epoch,
                        direct,
                        self.standoff_m,
                        self.mission.max_leg_m,
                        lambda point: self.mission.contains(self.skills.frame.to_local(point)),
                        far,
                        relocate=relocation is not None,
                    )
                    if relocation is not None:
                        selection = 'relocate'
                if previous_final is not None:
                    last_pos, last_dest = previous_final
                    if (
                        math.dist(position[:2], last_pos) <= REPEAT_EPSILON_M
                        and math.dist(dest[:2], last_dest) <= REPEAT_EPSILON_M
                    ):
                        raise SkillError('no progress toward the same standoff waypoint')
                local = self.skills.frame.to_local(dest)
                if not self.mission.contains(local):
                    raise SkillError('approach outside mission bounds')
            except RobotUnavailable:
                raise
            except (RobotClientError, SkillError, ValueError, KeyError, TypeError) as exc:
                self.record('approach_unverified', plan.revision, reason=str(exc))
                return dict(status='inconclusive', reason=str(exc))
            self._assert_current(plan)
            # The follower can bias yaw during the last leg. Always verify the measured pose.
            heading = math.atan2(xy[1] - dest[1], xy[0] - dest[0])
            yaw = math.degrees(math.remainder(heading - self.skills.frame.heading, math.tau))
            waypoint = Waypoint(self.waypoint_prefix + '_standoff_' + str(leg + 1), local, yaw)
            final = math.dist(dest[:2], xy) <= self.standoff_m + STANDOFF_TOLERANCE_M
            previous_final = (tuple(position[:2]), dest[:2]) if final else None
            self.record(
                'approach_goal',
                plan.revision,
                target_xy=xy,
                distance_m=distance,
                standoff_m=self.standoff_m,
                tolerance_m=STANDOFF_TOLERANCE_M,
                offset=local,
                leg_m=math.dist(position[:2], dest[:2]),
                final=final,
                selection=selection,
                direct_xy=direct[:2],
                selected_xy=dest[:2],
                target_bearing_rad=heading,
                far_obstacles_used=far is not None,
            )
            self.skills.robot.approach_epoch = epoch
            if final and epoch.startswith('static:') and 0.6 <= math.dist(dest[:2], xy) <= 3.0:
                self.skills.robot.approach_target = tuple(xy)
            try:
                await self._navigate_waypoint(plan, waypoint)
            finally:
                self.skills.robot.approach_target = None
                self.skills.robot.approach_epoch = None
