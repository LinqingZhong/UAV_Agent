"""Submit and observe onboard Go2 missions without owning their control heartbeat."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from urllib.parse import quote


def build_onboard_settings(profile, instruction, run_id):
    from .go2 import compile_ground
    from .mission import InstructionMission

    steps = compile_ground(instruction, profile.device)
    explore = [s for s in steps if s.skill == 'explore']
    if (
        len(explore) != 1
        or explore[0].bounds not in (None, 0)
        or any(s.skill not in ('start_mapping', 'explore', 'save_map', 'return_home') for s in steps)
    ):
        return None
    mission = InstructionMission.parse({**profile.mission, 'instruction': instruction})
    names = [s.map_name for s in steps if s.skill == 'save_map']
    return dict(
        request_id=run_id,
        device_id=profile.device,
        max_leg_m=mission.max_leg_m,
        spacing_m=mission.spacing_m,
        timeout_s=mission.timeout_s,
        max_actions=mission.max_actions,
        distance_budget_m=profile.mission.get('max_distance_m', 200),
        return_time_reserve_s=max(60, mission.return_time_reserve_s),
        return_home=any(s.skill == 'return_home' for s in steps),
        map_name=names[-1]
        if names and re.search(r'(保存地图|保存为)\s*[\w.-]+', instruction)
        else 'Go2_Map_' + run_id[:12],
    )


async def execute_onboard(
    profile,
    client,
    instruction,
    memory,
    run_id,
    *,
    execute=True,
    stop_requested=lambda: False,
    settings=None,
    resume_status=None,
):
    settings = settings or build_onboard_settings(profile, instruction, run_id)
    if settings is None:
        raise ValueError('instruction is not an onboard global mapping task')
    device = profile.device
    task_id = settings['request_id']

    def record(kind, **payload):
        memory.record(device, 1, kind, native_task_id=task_id, **payload)

    if not execute:
        state = await asyncio.to_thread(client.state)
        return dict(
            device=device,
            status='ready',
            state=state,
            execution='onboard',
            native_task_id=task_id,
            settings=settings,
        )
    # Save the request ID before POST. An uncertain reply is reconciled with this
    # ID rather than starting another mission under a new ID.
    if resume_status is None:
        record('native_task_submit_requested', settings=settings)
    status = resume_status
    try:
        if resume_status is None:
            reply = await asyncio.to_thread(client._json, 'POST', '/autonomy', settings)
            status = reply['task']
        if status.get('task_id') != task_id:
            raise ValueError('onboard task ID differs from submitted request')
        record(
            'native_task_submitted' if resume_status is None else 'native_task_observer_reattached',
            task=status,
        )
        previous = None
        cancelled = False
        while status.get('status') in ('running', 'cancelling'):
            marker = status.get('status'), status.get('phase'), status.get('updated_at')
            if marker != previous:
                record('native_task_status', task=status)
                previous = marker
            if stop_requested() and not cancelled:
                status = (
                    await asyncio.to_thread(client._json, 'POST', '/autonomy/' + task_id + '/cancel', {})
                )['task']
                cancelled = True
                record('native_task_cancel_requested')
            await asyncio.sleep(0.6)
            status = (await asyncio.to_thread(client._json, 'GET', '/autonomy/' + task_id))['task']
    except asyncio.CancelledError:
        record('native_task_observer_detached', detail='observer cancelled; onboard task continues')
        raise
    except Exception as exc:
        record('native_task_observer_detached', detail=str(exc), task=status)
        return dict(
            device=device,
            status='detached',
            error=str(exc),
            cleanup='onboard_unobserved',
            execution='onboard',
            native_task_id=task_id,
            native_task=status,
            message='机载任务可能仍在运行，请按任务编号重新查询',
        )
    record('native_task_finished', task=status)
    artifacts = []
    artifact_errors = []
    if status.get('map_file'):
        try:
            from robot_sdk.survey_map import SavedMap

            raw, _ = await asyncio.to_thread(client._request, 'GET', '/autonomy/' + task_id + '/map')
            saved = SavedMap.decode(raw)
            name = Path(status['map_file']).stem + '_' + task_id[:8]
            path = await asyncio.to_thread(saved.save, profile.directory, name)
            artifacts.append(dict(skill='save_map', status='completed', path=str(path)))
            record('native_map_downloaded', path=str(path))
        except Exception as exc:
            artifact_errors.append(str(exc))
    for index, (label, name) in enumerate(status.get('images', {}).items()):
        try:
            from .robot import Observation

            raw, headers = await asyncio.to_thread(
                client._request, 'GET', '/autonomy/' + task_id + '/images/' + quote(name, safe='')
            )
            obs = Observation(raw, {}, (), None, None, time.time())
            image = memory.store_image(obs)
            path = memory.save_photo(index, 'go2_' + label, image)
            record('photo_saved', image=image, path=path, source='onboard', label=label)
        except Exception as exc:
            artifact_errors.append(str(exc))
    if artifact_errors:
        record('native_artifact_download_incomplete', errors=artifact_errors)
    completed = status.get('status') == 'completed'
    return dict(
        device=device,
        execution='onboard',
        native_task_id=task_id,
        native_task=status,
        status='completed'
        if completed
        else 'cancelled'
        if status.get('status') == 'cancelled'
        else 'blocked',
        cleanup='stopped' if status.get('stopped') is True else status.get('status'),
        error=status.get('error'),
        results=artifacts,
        artifact_errors=artifact_errors,
        exploration=dict(status.get('progress') or {}, complete=status.get('complete', False)),
        returned_home=status.get('returned_home', False),
        distance_travelled_m=status.get('distance_travelled_m', 0),
        distance_budget_m=settings.get('distance_budget_m'),
    )
