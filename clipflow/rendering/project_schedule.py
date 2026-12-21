"""Schedule independent picture pieces without running two neural models together."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context


def render_blocks(blocks, edit, build):
    """Pair distinct ordinary shots or overlap a CPU shot with a retimed shot in timeline order."""
    if len(blocks) < 2:
        return [build(block) for block in blocks]

    def ordinary(clip):
        return clip.speed == 1 and clip.time_map is None and not getattr(clip, "effect_stack", None)

    results = []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="clipflow-picture") as pool:
        i = 0
        while i < len(blocks):
            first = blocks[i]
            second = blocks[i + 1] if i + 1 < len(blocks) else None
            if first[1] is None or second is None or second[1] is None:
                results.append(build(first))
                i += 1
                continue
            a, b = edit.clips[first[1]], edit.clips[second[1]]
            # Repeated cuts may share a cache entry. Keep their lookup and publication ordered.
            if (a.asset_path, a.source_start) == (b.asset_path, b.source_start) or not ordinary(b):
                results.append(build(first))
                i += 1
                continue
            pending = pool.submit(copy_context().run, build, second)
            results.append(build(first))
            results.append(pending.result())
            i += 2
    return results
