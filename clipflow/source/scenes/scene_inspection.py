"""Worker bounding policy and safe source-span inspection for selected scenes."""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from threading import Event
from typing import Optional

from clipflow.core.contracts.media import CandidateSegment


def validate_scene_workers(requested: Optional[int]) -> None:
    """Reject worker limits other than a positive integer or automatic selection.

    Args:
        requested: Worker count or None for automatic sizing.

    Raises:
        ValueError: If requested is not a positive integer or None.
    """
    if requested is not None and (
        isinstance(requested, bool) or not isinstance(requested, int) or requested < 1
    ):
        raise ValueError("scene_workers must be a positive integer or None (auto)")


def resolve_scene_workers(scene_count: int, requested: Optional[int] = None) -> int:
    """Bound explicit limits by work size; auto uses half the CPUs, capped at four.

    Args:
        scene_count: Total scenes to inspect.
        requested: Requested worker count or None for automatic.

    Returns:
        Effective worker count.
    """
    validate_scene_workers(requested)
    if requested is None:
        cpu_count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        # Each native decoder can use several threads of its own.
        requested = min(4, max(1, cpu_count // 2))
    return max(1, min(scene_count, requested))


def inspect_visual_sources(
    selected_ids: Sequence[int],
    candidates: Sequence[CandidateSegment],
    *,
    scene_workers: Optional[int] = None,
) -> dict[str, list[tuple[float, float]]]:
    """Inspect selected candidate extents and return their measured safe source spans.

    Args:
        selected_ids: Candidate indices to inspect.
        candidates: Full sequence of candidate segments.
        scene_workers: Worker pool size or None for auto.

    Returns:
        Original-video seconds keyed by candidate index; empty means unusable.

    Raises:
        ValueError: If candidate indices are invalid or inspection fails; the first failure in
            `selected_ids` order wins, before any decoder release failure.
    """
    if any(type(index) is not int or not 0 <= index < len(candidates) for index in selected_ids):
        raise ValueError("Selected candidate IDs must be valid integer indices")
    validate_scene_workers(scene_workers)
    selected = list(dict.fromkeys(selected_ids))
    if not selected:
        return {}
    from clipflow.source.scenes.span_decoder import SelectedSceneInspector

    pending: Queue = Queue()
    for index in selected:
        pending.put(index)
    stopped = Event()

    def inspect_pending():
        """Inspect queued scenes with decoders owned and closed by this worker."""
        inspector = SelectedSceneInspector(candidates)
        spans, errors, cleanup = {}, {}, None
        try:
            while not stopped.is_set():
                try:
                    index = pending.get_nowait()
                except Empty:
                    break
                try:
                    spans[index] = inspector.safe_spans(index)
                except Exception as error:
                    errors[index] = error
        except BaseException:
            stopped.set()
            raise
        finally:
            try:
                inspector.close()
            except Exception as error:
                # Cleanup must not replace an inspection failure.
                cleanup = error
        return spans, errors, cleanup

    workers = resolve_scene_workers(len(selected), scene_workers)
    if workers == 1:
        results = [inspect_pending()]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clipflow-inspect") as executor:
            try:
                futures = [executor.submit(inspect_pending) for _ in range(workers)]
                results = [future.result() for future in futures]
            finally:
                stopped.set()
    measured = {index: found for spans, _, _ in results for index, found in spans.items()}
    failures = {index: error for _, errors, _ in results for index, error in errors.items()}
    for index in selected:
        if index in failures:
            raise failures[index]
    for _, _, cleanup in results:
        if cleanup is not None:
            raise cleanup
    return {str(index): measured[index] for index in selected}
