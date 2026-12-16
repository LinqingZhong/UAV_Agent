"""PointCloud2 decoding and metric occupancy sampling shared by ROS 1 and ROS 2 feeds."""

import math

import numpy as np


def cloud_xyz(message, max_samples=65536):
    """Read XYZ from a PointCloud2, including organized rows with padding."""
    if not message.width or not message.height:
        return np.empty((0, 3))
    fields = {field.name: field for field in message.fields}
    xyz = [fields.get(name) for name in 'xyz']
    types = {7: 'f4', 8: 'f8'}
    if any(field is None or field.datatype not in types or field.count != 1 for field in xyz):
        raise ValueError('map cloud requires scalar FLOAT32/FLOAT64 x, y and z')
    endian = '>' if message.is_bigendian else '<'
    dtype = np.dtype(
        dict(
            names=list('xyz'),
            formats=[endian + types[field.datatype] for field in xyz],
            offsets=[field.offset for field in xyz],
            itemsize=message.point_step,
        )
    )
    if (
        message.row_step < message.width * message.point_step
        or len(message.data) < message.row_step * message.height
    ):
        raise ValueError('map cloud payload is incomplete')
    rows = np.ndarray(
        (message.height, message.width),
        dtype=dtype,
        buffer=message.data,
        strides=(message.row_step, message.point_step),
    )
    count = message.height * message.width
    idx = np.arange(0, count, max(1, math.ceil(count / max_samples)))
    sample = rows[idx // message.width, idx % message.width]
    points = np.stack([sample[name] for name in 'xyz'], axis=1)
    return points[np.isfinite(points).all(axis=1)]


def occupied_centers(points, resolution, limit, max_coord):
    points = points[np.max(np.abs(points), axis=1) <= max_coord]
    keys = np.unique(np.floor(points / resolution).astype(np.int32), axis=0)
    keys = keys[:: max(1, math.ceil(len(keys) / limit))]
    return np.round((keys + 0.5) * resolution, 4).tolist()
