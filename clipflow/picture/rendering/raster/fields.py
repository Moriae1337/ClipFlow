"""Shape and cache reusable coordinate maps, masks and textures."""

from collections import OrderedDict
from functools import wraps
from threading import Lock

import numpy as np

_LIMIT = 64 * 1024 * 1024
_fields: OrderedDict[tuple, tuple[object, int]] = OrderedDict()
_lock = Lock()


def pixel_axes(h: int, w: int, dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """Return broadcastable x and y pixel indices without allocating full grids."""
    return np.arange(w, dtype=dtype)[None, :], np.arange(h, dtype=dtype)[:, None]


def smoothstep(t):
    """Ease normalized scalar or array values with flat endpoints."""
    return t * t * (3 - 2 * t)


def cached_field(build):
    """Reuse read-only arrays keyed only by canvas and sampled parameters."""
    @wraps(build)
    def get(*args, **kwargs):
        key = (build, args, tuple(kwargs.items()))
        with _lock:
            if key in _fields:
                _fields.move_to_end(key)
                return _fields[key][0]
        # Independent frames can build different fields concurrently.
        result = build(*args, **kwargs)
        if result is None:
            return None
        arrays = result if isinstance(result, tuple) else (result,)
        size = sum(a.nbytes for a in arrays)
        for array in arrays:
            array.flags.writeable = False
        if size <= _LIMIT:
            with _lock:
                _fields[key] = result, size
                _fields.move_to_end(key)
                total = sum(entry[1] for entry in _fields.values())
                while total > _LIMIT or len(_fields) > 128:
                    total -= _fields.popitem(last=False)[1][1]
        return result

    return get
