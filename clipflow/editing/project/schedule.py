"""Schedule independent picture pieces without running two neural models together."""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Lock

from clipflow.core.hardware import available_memory

MAX_WORKERS = 3
# A 1080p effect shot with its encoder takes up to 0.8 GB. With 2.7 GB free, three shots left 0.7 GB for the
# whole computer and rendered slower than fewer would, so plan for more than the shots themselves need.
MEMORY_PER_SHOT = 1_300_000_000


def shot_limit(workers: int) -> int:
    """Limit simultaneous shots by CPU and by the memory free right now."""
    memory = available_memory()
    fitting = workers if memory is None else max(1, memory // MEMORY_PER_SHOT)
    return min(workers, max(2, (os.cpu_count() or 1) // 4), fitting)


def render_blocks(blocks, edit, build, *, workers=MAX_WORKERS):
    """Render independent shots together and return results in timeline order.

    Retimed shots stay on the calling thread, one at a time. Repeated cuts from one source position also
    run in order, because they may share a cache entry.

    Args:
        blocks: Offset, clip index, clip indices joined by transitions or `None` for a gap, and frame count.
        workers: Most shots rendered at once, including the calling thread. Small CPUs or low memory use
            fewer.

    Raises:
        Exception: The failure of the earliest failing block, as in a sequential render.
    """
    lanes = {}
    for position, (_, index, _) in enumerate(blocks):
        members = () if index is None else index if isinstance(index, tuple) else (index,)
        clip = edit.clips[members[0]] if members else None
        if clip is None:
            key = "gap"
        elif any(edit.clips[i].time_map is not None for i in members):
            key = "retimed"
        else:
            key = (clip.asset_path, clip.source_start)
        lanes.setdefault(key, []).append(position)
    retimed = lanes.pop("retimed", [])
    waiting = deque(lanes.values())
    results, failures, lock = [None] * len(blocks), {}, Lock()

    def run(lane):
        for position in lane:
            with lock:
                # Earlier blocks still run, so the reported failure does not depend on thread timing.
                if failures and position > min(failures):
                    return
            try:
                results[position] = build(blocks[position])
            except BaseException as exc:
                with lock:
                    failures[position] = exc
                    if not isinstance(exc, Exception):
                        failures[-1] = exc
                return

    def drain():
        while True:
            try:
                lane = waiting.popleft()
            except IndexError:
                return
            run(lane)

    helpers = min(shot_limit(workers) - 1, len(waiting) - (not retimed))
    if helpers < 1:
        run(retimed)
        drain()
    else:
        with ThreadPoolExecutor(max_workers=helpers, thread_name_prefix="clipflow-picture") as pool:
            for _ in range(helpers):
                pool.submit(copy_context().run, drain)
            run(retimed)
            drain()
    if failures:
        raise failures[min(failures)]
    return results
