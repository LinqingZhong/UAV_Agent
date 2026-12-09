"""Merge registered local survey artifacts without treating unregistered maps as aligned."""

import math
import uuid

import numpy as np

from .fleet_frames import FleetFrames


def merge_surveys(surveys: dict, frames: FleetFrames, contexts: dict):
    from robot_sdk.survey_map import CELL_LIMIT, CELL_M, POINT_LIMIT, POINT_M, SavedMap, cell_keys

    points, free = [], set()
    for device, survey in surveys.items():
        registration = frames.require(device)
        if registration.context != tuple(contexts[device]) or survey.frame != registration.context[1]:
            raise ValueError(f'{device}: survey provenance does not match registration')
        frame = registration.frame
        # Free cells may be unioned only when their entire cubes remain cells of
        # the shared grid. Never expand a rotated cube into a free enclosing box.
        aligned = abs(math.sin(2 * frame.heading)) < 1e-6 and all(
            abs(value / CELL_M - round(value / CELL_M)) < 1e-6 for value in frame.position
        )
        points.extend(frame.to_world(point) for point in survey.points)
        if aligned:
            free.update(
                tuple(
                    math.floor(v / CELL_M + 1e-7)
                    for v in frame.to_world(tuple((cell + 0.5) * CELL_M for cell in key))
                )
                for key in survey.free
            )
    if not points:
        raise ValueError('no registered survey points')
    points = np.asarray(points)
    _, indices = np.unique(cell_keys(points, POINT_M), axis=0, return_index=True)
    points = points[indices]
    occupied = set(map(tuple, cell_keys(points)))
    free.difference_update(occupied)
    if len(points) > POINT_LIMIT or len(free) > CELL_LIMIT:
        raise ValueError('merged survey exceeds portable map capacity')
    result = SavedMap(uuid.uuid4().hex, 'fleet', 'fleet', points, frozenset(free))
    # Enforce the same readable-map criteria used by imports and the console.
    SavedMap.decode(result.encode())
    return result
