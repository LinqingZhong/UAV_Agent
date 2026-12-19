"""Headless saved-map skills; live scans remain the authority for flight safety."""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Protocol

import numpy as np

from .frontier import FrontierMap, RegisteredSlice


class SurveyPort(Protocol):
    """Optional scan capability, separate from the base robot motion interface."""

    async def state(self) -> dict: ...
    async def survey_scan(self) -> dict: ...


class MapSkillError(ValueError):
    """A map operation cannot be completed with the current evidence."""


class MapSkills:
    """Use the console's portable map format without a console process or HTTP UI."""

    def __init__(
        self,
        robot: SurveyPort,
        device: str,
        directory: Path,
        *,
        initial: str | None = None,
        localization_timeout_s: float = 30,
        registrar_factory=None,
    ):
        self.robot = robot
        self.device = device
        self.directory = directory.resolve()
        self.initial = initial
        self.timeout_s = localization_timeout_s
        self.registrar_factory = registrar_factory
        self.reference = None
        self.transform = None
        self.context = None
        self.registrar = None
        self.capture = None
        self.path = None
        self.verified = 0.0
        self.last_scan = 0.0
        self.last_stamp = 0.0
        self._scan_context = None
        self.message = ''
        self._task = None
        self._rescan: tuple[tuple, asyncio.Future] | None = None
        self._frames = []
        self._plane = None
        self._saved_paths = {}

    @staticmethod
    def name(value: str) -> str:
        from robot_sdk.survey_map import map_stem

        return map_stem(value)

    def validate_name(self, name: str, *, exists: bool = False) -> Path:
        stem = self.name(name)
        path = self._saved_paths.get(stem, self.directory / (stem + '.uavmap'))
        if exists and not path.is_file():
            raise MapSkillError(f'saved map does not exist: {path}')
        return path

    def summary(self) -> dict:
        return dict(
            id=self.reference.id if self.reference else None,
            path=str(self.path) if self.path else None,
            ready=self.ready,
            capturing=self.capture is not None,
            message=self.message,
            frames=self.capture.count if self.capture else 0,
        )

    @property
    def ready(self) -> bool:
        return self.transform is not None and time.monotonic() - min(self.verified, self.last_scan) <= 7.0

    def check_context(self, state: dict) -> None:
        from robot_sdk.survey_map import state_context

        if self.capture is not None and state_context(state) != self.capture.context:
            raise MapSkillError('localization changed during map capture')
        if self.reference is not None and (
            not self.ready or state_context(state) != self.context or not state.get('localisation_ok')
        ):
            raise MapSkillError(self.message or 'saved-map alignment is stale or localization changed')

    def capture_slice(self, state: dict, local: dict, z: float) -> RegisteredSlice | None:
        """Only this flight's registered returns and ray-carved voxels, for coverage scoring."""
        from robot_sdk.survey_map import CELL_M, state_context

        capture = self.capture
        context = state_context(state)
        if (
            not context
            or not capture
            or capture.stop_reason
            or capture.context != context
            or local.get('frame_id') != context[1]
            or local.get('epoch') != f'{context[0]}:{context[2]}'
            or local.get('free_voxel_m') != CELL_M
        ):
            return None
        layer = math.floor(z / CELL_M + 1e-9)
        result = RegisteredSlice(voxel=CELL_M)
        result.free = {(int(x), int(y)) for x, y, k in capture.free if k == layer}
        result.occupied = {
            result.cell(point) for point in capture.points.values() if abs(point[2] - z) <= 0.28
        }
        # The broad obstacle band protects the vehicle. A registered free ray
        # in the exact layer can still reveal a sightline for a later rescan.
        result.sight_only = result.free & result.occupied
        if result.sight_only:
            result.sight_only.difference_update(
                result.cell(point)
                for point in capture.points.values()
                if math.floor(point[2] / CELL_M + 1e-9) == layer
            )
        result.free.difference_update(result.occupied)
        return result

    def preserve_survey_free(self, frontier: FrontierMap, state: dict, local: dict, z: float) -> int:
        """Persist measured map-feed rays missed between registered survey scans."""
        from robot_sdk.survey_map import CELL_LIMIT, CELL_M

        recorded = self.capture_slice(state, local, z)
        layer = math.floor(z / CELL_M + 1e-9)
        if recorded is None or frontier._key != (
            local['frame_id'],
            state['odom_epoch'],
            local['epoch'],
            CELL_M,
            layer,
        ):
            return 0
        extra = {(x, y, layer) for x, y in frontier.free - recorded.free - recorded.occupied}
        if len(self.capture.free) + len(extra) > CELL_LIMIT:
            self.capture.stop_reason = '地图达到容量上限，可保存已采集部分'
            return 0
        self.capture.free.update(extra)
        return len(extra)

    async def read_scan(self):
        from robot_sdk.survey_map import Scan, context_key, state_context

        data = await self.robot.survey_scan()
        state = await self.robot.state()
        context = context_key(data.get('context'))
        if not state.get('localisation_ok') or context is None or context != state_context(state):
            raise MapSkillError('scan and live localization sessions differ')
        if data.get('status') != 'ready':
            raise MapSkillError('waiting for a fresh registered LiDAR scan')
        scan = Scan.parse(data, context)
        if scan.context == self._scan_context and scan.stamp <= self.last_stamp:
            raise MapSkillError('waiting for a new LiDAR timestamp')
        self._scan_context = scan.context
        self.last_stamp = scan.stamp
        return scan

    async def load_map(self, name: str) -> dict:
        from robot_sdk.survey_map import FILE_LIMIT, SavedMap
        from robot_sdk.survey_registration import Registrar

        if self.capture is not None:
            raise MapSkillError('save the current map capture before importing another map')
        path = self.validate_name(name, exists=True)

        def read():
            with path.open('rb') as source:
                return SavedMap.decode(source.read(FILE_LIMIT + 1))

        reference = await asyncio.to_thread(read)
        await self.close()
        self.reference = self.transform = None
        self._plane = None
        registrar = (
            self.registrar_factory(reference.points)
            if self.registrar_factory
            else Registrar(reference.points, free=reference.free)
        )
        self.last_stamp = 0.0

        async def localize():
            deadline = time.monotonic() + self.timeout_s
            context = None
            frames = []
            viewpoints = deque(maxlen=3)
            proposal = None
            while True:
                try:
                    scan = await self.read_scan()
                except MapSkillError as exc:
                    self.message = str(exc)
                    await asyncio.sleep(0.15)
                    continue
                if context != scan.context:
                    context, frames, proposal = scan.context, [], None
                    viewpoints.clear()
                frames.append(scan.points)
                if len(frames) < 3:
                    continue
                points = np.concatenate(frames)
                frames.clear()
                if proposal is not None and await asyncio.to_thread(registrar.verify, points, proposal):
                    return proposal, context
                # If the operator provides another viewpoint on the ground, retain that independent
                # geometry for proposing an alignment. Verification still uses only a new scan batch.
                previous = [
                    cloud for position, cloud in viewpoints if math.dist(position, scan.position) >= 0.35
                ]
                combined = np.concatenate([*previous, points]) if previous else points
                proposal, self.message = await asyncio.to_thread(
                    registrar.locate, combined, deadline=deadline
                )
                if not viewpoints or math.dist(viewpoints[-1][0], scan.position) >= 0.35:
                    viewpoints.append((scan.position, points))

        try:
            transform, context = await asyncio.wait_for(localize(), self.timeout_s)
        except asyncio.TimeoutError as exc:
            raise MapSkillError(f'saved-map localization timed out: {self.message}') from exc
        from robot_sdk.survey_map import state_context

        state = await self.robot.state()
        if state_context(state) != context or not state.get('localisation_ok'):
            raise MapSkillError('localization changed while matching the saved map')
        self.reference, self.registrar = reference, registrar
        self.transform, self.context, self.path = transform, context, path
        self.verified = self.last_scan = time.monotonic()
        self.message = ''
        self._start_task()
        return {'status': 'completed', **self.summary()}

    async def start_mapping(self) -> dict:
        from robot_sdk.survey_map import Capture, state_context

        if self.capture is not None:
            raise MapSkillError('a map capture is already active')
        state = await self.robot.state()
        context = state_context(state)
        if context is None or not state.get('localisation_ok'):
            raise MapSkillError('mapping requires an SDK localization session and fresh odometry')
        await self.close()
        self.reference = self.transform = None
        self.last_stamp = 0.0
        scan = await self.read_scan()
        if scan.context != context:
            raise MapSkillError('localization changed while starting map capture')
        self.capture = Capture(self.device)
        self.capture.context = context
        self.capture.ingest(scan)
        self._start_task()
        return {'status': 'completed', **self.summary()}

    async def save_map(self, name: str) -> dict:
        self.validate_name(name)
        if self.capture is None:
            if self.reference is None:
                raise MapSkillError('start mapping or load a map before saving')
            path = await asyncio.to_thread(self.reference.save, self.directory, name)
        else:
            reference = self.capture.finish()
            path = await asyncio.to_thread(reference.save, self.directory, name)
            await self.close()
            self.capture = None
            # A saved capture becomes usable only after independent relocalization.
            self.reference = self.transform = None
        self.path = path
        self._saved_paths[self.name(name)] = path
        return {'status': 'completed', 'path': str(path)}

    def _start_task(self) -> None:
        self._frames.clear()
        self._task = asyncio.create_task(self._collect(), name=f'saved-map-{self.device}')

    async def wait_for_rescan(self, position: tuple, *, timeout_s: float = 1.0) -> bool:
        """Let the existing collector sample the new view before leaving it."""
        if self.capture is None or self.capture.stop_reason or self._task is None:
            return False
        ready = asyncio.get_running_loop().create_future()
        self._rescan = position, ready
        try:
            return await asyncio.wait_for(ready, timeout_s)
        except asyncio.TimeoutError:
            return False
        finally:
            self._rescan = None

    async def _collect(self) -> None:
        while True:
            try:
                scan = await self.read_scan()
                if self.capture is not None:
                    if scan.context != self.capture.context:
                        self.capture.stop_reason = 'localization changed; save the valid captured portion'
                    elif not self.capture.stop_reason:
                        rescan = self._rescan
                        if (
                            rescan
                            and not rescan[1].done()
                            and scan.stamp > self.capture.stamp
                            and math.dist(scan.position, rescan[0]) <= 0.2
                        ):
                            self.capture.ingest(scan, full_rays=True)
                            rescan[1].set_result(not self.capture.stop_reason)
                        else:
                            self.capture.ingest(scan)
                elif self.reference is not None:
                    if scan.context != self.context:
                        self.transform = None
                        raise MapSkillError('saved-map localization session changed')
                    self.last_scan = time.monotonic()
                    self._frames.append(scan.points)
                    if len(self._frames) >= 3:
                        points = np.concatenate(self._frames)
                        self._frames.clear()
                        if self.transform is None or not await asyncio.to_thread(
                            self.registrar.verify, points, self.transform
                        ):
                            self.transform = None
                            raise MapSkillError('latest scans no longer confirm saved-map alignment')
                        self.verified = time.monotonic()
                self.message = ''
            except (ValueError, OSError, RuntimeError) as exc:
                self.message = str(exc)
            await asyncio.sleep(0.25)

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def guidance(self, frame, state: dict, exploration, height: float):
        """Return a potential toward an unsearched area through the saved free-space topology.

        This scores only candidates that have already passed the live-map checks.
        It never turns historical free cells into current corridor evidence.
        """
        from robot_sdk.survey_map import CELL_M
        from robot_sdk.survey_registration import apply, inverse

        self.check_context(state)
        transform = self.transform
        reference = self.reference
        level = math.floor(apply(transform, frame.to_world((0, 0, height)))[2] / CELL_M)
        key = reference.id, level
        if self._plane is None or self._plane[0] != key:
            blocked = set()
            radius = math.ceil(exploration.mission.clearance_m / CELL_M) + 1
            for x, y, z in reference.occupied:
                if abs(z - level) <= 2:
                    blocked.update(
                        (x + dx, y + dy)
                        for dx in range(-radius, radius + 1)
                        for dy in range(-radius, radius + 1)
                        if math.hypot(max(0, abs(dx) - 0.5), max(0, abs(dy) - 0.5)) * CELL_M
                        <= exploration.mission.clearance_m
                    )
            cells = {
                (x, y)
                for x, y, z in reference.free
                if z == level
                and (x, y) not in blocked
                and all((x, y, z + dz) in reference.free for dz in (-1, 1))
                and exploration.mission.contains(
                    frame.to_local(
                        tuple(
                            inverse(
                                transform, ((x + 0.5) * CELL_M, (y + 0.5) * CELL_M, (level + 0.5) * CELL_M)
                            )
                        )
                    )
                )
            }
            self._plane = key, cells
        cells = self._plane[1]
        position = apply(transform, state['position'])
        origin = tuple(np.floor(position[:2] / CELL_M).astype(int))
        if origin not in cells:
            nearby = [cell for cell in cells if math.dist(cell, origin) <= 3]
            if not nearby:
                return None
            origin = min(nearby, key=lambda cell: math.dist(cell, origin))
        distances = {origin: 0}
        pending = deque([origin])
        goal = None
        while pending:
            cell = pending.popleft()
            world = inverse(
                transform, ((cell[0] + 0.5) * CELL_M, (cell[1] + 0.5) * CELL_M, (level + 0.5) * CELL_M)
            )
            local = frame.to_local(tuple(world))
            if (
                distances[cell] * CELL_M >= exploration.mission.spacing_m
                and exploration.cell(local) not in exploration.visited
                and exploration.mission.contains(local)
            ):
                goal = cell
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor = cell[0] + dx, cell[1] + dy
                if neighbor in cells and neighbor not in distances:
                    distances[neighbor] = distances[cell] + 1
                    pending.append(neighbor)
        if goal is None:
            return None
        costs = {goal: 0}
        pending = deque([goal])
        while pending:
            x, y = pending.popleft()
            for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if neighbor in cells and neighbor not in costs:
                    costs[neighbor] = costs[x, y] + 1
                    pending.append(neighbor)

        def score(offset):
            target = apply(transform, frame.to_world(offset))
            cell = tuple(np.floor(target[:2] / CELL_M).astype(int))
            remaining = costs.get(cell)
            if remaining is None:
                return 0.0, None
            progress = (costs[origin] - remaining) * CELL_M
            return 1.5 * progress / exploration.mission.max_leg_m, round(remaining * CELL_M, 2)

        return score
