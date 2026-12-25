"""Run per-pixel work on bands of rows, in parallel and within the CPU cache."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import local
from typing import Callable

# A 1080p float RGBA band is under 1 MB. Larger bands leave the CPU cache, and their temporaries make threads
# queue for memory: measured on a 1080p glow, 48 and 96 rows were up to twice as slow.
ROWS = 24
_state = local()


@lru_cache(maxsize=1)
def _pool() -> ThreadPoolExecutor:
    """One pool for the process: shots rendered together share it instead of multiplying threads."""
    return ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2)), thread_name_prefix="rows")


def by_rows(work: Callable[[slice], None], height: int, rows: int = ROWS) -> None:
    """Call `work` once for every band. Each call must write only its own rows.

    Work that is already inside a band runs in place, because waiting for the shared pool there could deadlock.
    """
    if height <= rows or getattr(_state, "inside", False):
        work(slice(0, height))
        return

    def run(band):
        _state.inside = True
        try:
            work(band)
        finally:
            _state.inside = False

    for _ in _pool().map(run, [slice(y, min(y + rows, height)) for y in range(0, height, rows)]):
        pass
