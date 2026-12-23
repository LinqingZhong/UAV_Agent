"""Passive, persistent onboard map capture, independent of all motion ownership."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from pathlib import Path

from ..ground_route import new_grid
from ..mapping import finite_point
from ..survey_map import Capture, Scan, context_key, map_stem, state_context


class ManualMappingManager:
    POLL_S = 0.2
    CHECKPOINT_S = 30.0
    PERSIST_S = 1.0

    def __init__(self, controller, directory, *, is_busy=None):
        self.controller = controller
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.is_busy = is_busy or (lambda: False)
        self.lock = threading.RLock()
        self.records = {}
        self.active = None
        self.closed = False
        for path in self.directory.glob('*/manifest.json'):
            try:
                record = json.loads(path.read_text(encoding='utf-8'))
                key = record.get('mapping_id')
                if (
                    not isinstance(key, str)
                    or len(key) != 32
                    or any(c not in '0123456789abcdef' for c in key)
                    or key != path.parent.name
                ):
                    continue
                map_file = record.get('map_file')
                if map_file is not None and (
                    not isinstance(map_file, str)
                    or '/' in map_file
                    or '\\' in map_file
                    or not map_file.endswith('.uavmap')
                ):
                    continue
                if record.get('status') == 'capturing':
                    record.update(
                        status='interrupted',
                        paused=False,
                        updated_at=time.time(),
                        message='onboard mapping process restarted',
                    )
                    self._write(path, record)
                self.records[key] = record
            except (ValueError, OSError):
                continue

    @staticmethod
    def _atomic(path, raw):
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)

    @classmethod
    def _write(cls, path, data):
        cls._atomic(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8'))

    def _busy(self):
        return getattr(self.controller, 'autonomy_owner', None) is not None or bool(self.is_busy())

    def _update(self, run, **values):
        record = run['record']
        changed = any(
            record.get(key) != value
            for key, value in values.items()
            if key in ('status', 'map_file', 'paused', 'message')
        )
        record.update(values, updated_at=time.time())
        now = time.monotonic()
        if changed or now - run.get('persisted_at', -math.inf) >= self.PERSIST_S:
            self._write(run['path'] / 'manifest.json', record)
            run['persisted_at'] = now

    def _key(self, key):
        if key is None:
            key = (
                self.active['id']
                if self.active
                else max(
                    self.records, key=lambda value: self.records[value].get('created_at', 0), default=None
                )
            )
        if key not in self.records:
            raise ValueError('unknown onboard mapping session')
        return key

    def status(self, mapping_id=None):
        with self.lock:
            return json.loads(json.dumps(self.records[self._key(mapping_id)], allow_nan=False))

    def list_tasks(self):
        with self.lock:
            return [self.status(key) for key in self.records]

    def start(self, settings=None):
        if settings is not None and not isinstance(settings, dict):
            raise ValueError('manual mapping settings must be an object')
        settings = {} if settings is None else dict(settings)
        if set(settings) - {'device_id', 'map_name', 'request_id'}:
            raise ValueError('unsupported manual mapping settings')
        config = dict(device_id='GO2-01', map_name='final')
        config.update(settings)
        name = config['map_name']
        config['map_name'] = map_stem(
            'final' if name is None or (isinstance(name, str) and not name.strip()) else name
        )
        device = config['device_id']
        if not isinstance(device, str) or not 1 <= len(device) <= 128:
            raise ValueError('invalid manual mapping device_id')
        key = config.get('request_id')
        if key is None:
            key = uuid.uuid4().hex
        if not isinstance(key, str) or len(key) != 32 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError('invalid manual mapping request_id')
        with self.lock:
            if key in self.records:
                if self.records[key]['settings'] != config:
                    raise ValueError('mapping request_id conflicts with existing settings')
                return self.status(key)
            if self.closed or self.active is not None or self._busy():
                raise ValueError('manual mapping manager is closed, capturing or autonomous task is active')
            state = self.controller.state()
            context = state_context(state)
            if not context or not state.get('localisation_ok') or not finite_point(state.get('position')):
                raise ValueError('manual mapping requires a current pose and localization context')
            path = self.directory / key
            path.mkdir()
            record = dict(
                mapping_id=key,
                status='capturing',
                frames=0,
                context=list(context),
                stamp_s=0.0,
                created_at=time.time(),
                updated_at=time.time(),
                map_file=None,
                paused=False,
                message=None,
                settings=config,
            )
            capture = Capture(device, ground=new_grid(state))
            capture.context = context
            run = dict(
                id=key,
                path=path,
                record=record,
                capture=capture,
                context=context,
                stop=threading.Event(),
                checkpoint_at=time.monotonic(),
            )
            self.records[key] = record
            self._update(run)
            self.active = run
            run['thread'] = threading.Thread(
                target=self._collect, args=(run,), daemon=True, name='go2-manual-mapping'
            )
            run['thread'].start()
            return self.status(key)

    def _finalize(self, run, status, *, name=None, message=None, require_map=False):
        """Called under the capture lock. Only this collector is stopped."""
        path = None
        error = None
        if status != 'discarded':
            try:
                reference = run['capture'].finish()
                path = reference.save(run['path'], name or run['record']['settings']['map_name'])
            except (ValueError, OSError) as exc:
                error = str(exc)
                if require_map:
                    raise
        run['stop'].set()
        try:
            self._update(
                run,
                status=status,
                paused=False,
                message=message or error,
                map_file=path.name if path else None if status == 'discarded' else run['record']['map_file'],
                frames=run['capture'].count,
                stamp_s=run['capture'].stamp,
                finished_at=time.time(),
            )
        finally:
            if self.active is run:
                self.active = None
        return self.status(run['id'])

    def finish(self, mapping_id, name=None):
        if name is not None:
            name = map_stem(name)
        with self.lock:
            key = self._key(mapping_id)
            run = self.active
            if not run or run['id'] != key:
                return self.status(key)
            result = self._finalize(run, 'saved', name=name, require_map=True)
        if threading.current_thread() is not run['thread']:
            run['thread'].join(2)
        return result

    def discard(self, mapping_id):
        with self.lock:
            key = self._key(mapping_id)
            run = self.active
            if not run or run['id'] != key:
                return self.status(key)
            result = self._finalize(run, 'discarded', message='capture explicitly discarded')
        run['thread'].join(2)
        return result

    def _collect(self, run):
        while not run['stop'].wait(self.POLL_S):
            try:
                # Sensor calls never hold the capture lock or acquire movement ownership.
                busy = self._busy()
                state = self.controller.state()
                frame = self.controller.hw.frame() if not busy else None
                with self.lock:
                    if self.active is not run or run['stop'].is_set():
                        return
                    if busy or self._busy():
                        self._finalize(run, 'interrupted', message='autonomous task became active')
                        return
                    context = state_context(state)
                    if context is not None and context != run['context']:
                        self._finalize(run, 'partial', message='localization context changed')
                        return
                    height = state.get('body_height_m')
                    if (
                        context is None
                        or not state.get('localisation_ok')
                        or type(height) not in (int, float)
                        or not math.isfinite(height)
                        or not 0.20 <= height <= 0.50
                        or not finite_point(state.get('position'))
                        or not state.get('lidar_ok')
                        or frame.get('status') != 'ready'
                    ):
                        self._update(run, paused=True, message='waiting for supported pose and fresh lidar')
                        continue
                    frame_context = context_key(frame.get('context'))
                    if frame_context is None:
                        self._update(run, paused=True, message='waiting for a valid registered scan context')
                        continue
                    if frame_context != run['context']:
                        self._finalize(run, 'partial', message='registered scan context changed')
                        return
                    capture = run['capture']
                    scan = Scan.parse(frame, run['context'])
                    capture.ingest(scan)
                    if capture.stop_reason:
                        self._finalize(run, 'partial', message=capture.stop_reason)
                        return
                    capture.ground.mark_support(state['position'])
                    self._update(
                        run,
                        frames=capture.count,
                        stamp_s=capture.stamp,
                        paused=False,
                        message=capture.message,
                        position=list(state['position']),
                        heading=state.get('heading'),
                    )
                    if capture.count and time.monotonic() - run['checkpoint_at'] >= self.CHECKPOINT_S:
                        raw = capture.finish().encode()
                        self._atomic(run['path'] / 'map_live.uavmap', raw)
                        self._update(run, map_file='map_live.uavmap')
                        run['checkpoint_at'] = time.monotonic()
            except Exception as exc:
                with self.lock:
                    if self.active is run and not run['stop'].is_set():
                        try:
                            self._update(run, paused=True, message=str(exc))
                        except OSError:
                            # Capture failure cannot propagate to the controller threads.
                            run['record'].update(paused=True, message=str(exc))

    def snapshot(self, mapping_id):
        with self.lock:
            key = self._key(mapping_id)
            record = self.status(key)
            reference = None
            if record['status'] != 'discarded':
                if self.active and self.active['id'] == key:
                    try:
                        reference = self.active['capture'].finish()
                    except ValueError:
                        pass
                elif record.get('map_file'):
                    from ..survey_map import SavedMap

                    reference = SavedMap.decode((self.directory / key / record['map_file']).read_bytes())
            grid = (
                reference.ground
                if reference
                else (self.active['capture'].ground if self.active and self.active['id'] == key else None)
            )
            return dict(
                manifest=record,
                map=json.loads(reference.encode()) if reference else None,
                grid=dict(cell_m=grid.cell_m, free=list(grid.free), occupied=list(grid.occupied))
                if grid
                else None,
            )

    def close(self):
        with self.lock:
            self.closed = True
            run = self.active
            if not run:
                return
            self._finalize(run, 'interrupted', message='onboard mapping process stopped')
        run['thread'].join(2)
