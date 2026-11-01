"""Find stable source ranges for clips selected by the director."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from queue import Empty, Queue
from threading import Event
from typing import Any, Optional

import cv2

from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.plan import EditPlan
from clipflow.scenes.adapters.inspection import SelectedSceneInspector
from clipflow.scenes.models import RefinementDecision, RefinementStats
from clipflow.scenes.refinement.inspection import resolve_scene_workers, validate_scene_workers
from clipflow.scenes.refinement.motion_window import TemporalWindowSelector
from clipflow.scenes.refinement.selection import nearby_candidate_ids, select_source_range
from clipflow.scenes.settings import (
    PEAK_WINDOW_FRACTION,
    SOURCE_SHIFT_TOLERANCE,
)
from clipflow.tracing import annotate_trace, submit_with_trace, traced

logger = logging.getLogger(__name__)


class SelectedShotRefiner:
    """Choose local motion windows while avoiding clear source shot changes."""

    def __init__(self, candidates: Sequence[CandidateSegment]) -> None:
        self.candidates = candidates
        self._preparation_error: Optional[Exception] = None
        self._preparation_workers = 1
        self._selector = TemporalWindowSelector()
        self.stats = RefinementStats()
        self._inspection = SelectedSceneInspector(candidates, self.stats)
        self.decisions: list[RefinementDecision] = []

    def close(self) -> None:
        """Release inspection decoders without replacing an active failure."""
        self._inspection.close()

    def _best_range(
        self, index: int, duration: float, preferred_start: float, preserve_end: bool = False
    ) -> Optional[tuple[float, float]]:
        """Select the optimal duration-constrained source range inside stable spans."""
        spans = self._inspection.stable_spans(index)
        return select_source_range(
            self.candidates[index],
            spans,
            self._inspection.edges[index],
            self._inspection.profiles[index],
            self._selector,
            duration=duration,
            preferred_start=preferred_start,
            preserve_end=preserve_end,
            index=index,
        )

    def _find_alternative_replacement(
        self,
        selected_id: int,
        duration: float,
        preserve_end: bool,
        used: set[int],
    ) -> Optional[tuple[int, tuple[float, float]]]:
        """Search nearby candidate scenes to replace a selected shot that has an internal cut."""
        alternatives = nearby_candidate_ids(self.candidates, selected_id, duration, used)
        for alternative in alternatives:
            candidate = self.candidates[alternative]
            peak = candidate.peak_motion_time
            preferred = (
                peak - duration * PEAK_WINDOW_FRACTION
                if peak is not None
                else (candidate.source_start + candidate.source_end - duration) / 2.0
            )
            try:
                replacement = self._best_range(alternative, duration, preferred, preserve_end)
            except (ValueError, cv2.error) as error:
                self.stats.inspection_errors += 1
                logger.warning("Could not inspect fallback scene %d: %s", alternative, error)
                continue
            if replacement is not None:
                self.stats.replacements += 1
                logger.info(
                    "Replacing selected scene %d with nearby scene %d to avoid an internal cut",
                    selected_id,
                    alternative,
                )
                used.add(alternative)
                return alternative, replacement
        return None

    def _refine_single_clip(
        self,
        clip_index: int,
        clip: Any,
        selected_id: int,
        is_final_clip: bool,
        used: set[int],
    ) -> None:
        """Inspect and refine one timeline clip's source bounds."""
        before_range = (clip.source_start, clip.source_end)
        decision = RefinementDecision(
            clip_index,
            selected_id,
            selected_id,
            before_range,
            before_range,
        )
        self.decisions.append(decision)
        if not 0 <= selected_id < len(self.candidates):
            decision.outcome, decision.reason = "retained", "invalid_candidate"
            return

        duration = clip.timeline_end - clip.timeline_start
        try:
            current = self._best_range(selected_id, duration, clip.source_start, is_final_clip)
        except (ValueError, cv2.error) as error:
            self.stats.inspection_errors += 1
            logger.warning("Keeping source window for scene %d: %s", selected_id, error)
            decision.outcome, decision.reason = "retained", "inspection_failed"
            return

        if current is not None and abs(current[0] - clip.source_start) < SOURCE_SHIFT_TOLERANCE:
            decision.outcome, decision.reason = "retained", "within_shift_tolerance"
            return

        if current is None:
            alternative_match = self._find_alternative_replacement(selected_id, duration, is_final_clip, used)
            if alternative_match is not None:
                decision.chosen_index, current = alternative_match

        if current is None:
            self.stats.unresolved_cuts += 1
            logger.warning("Could not avoid an internal cut in selected scene %d", selected_id)
            decision.outcome, decision.reason = "retained", "unresolved_cut"
            return

        self.stats.shifted_clips += 1
        logger.debug(
            "Refining source clip %.3f-%.3f to %.3f-%.3f",
            clip.source_start,
            clip.source_end,
            current[0],
            current[1],
        )
        clip.source_start, clip.source_end = current
        decision.after_range = current
        if decision.chosen_index == selected_id:
            decision.outcome, decision.reason = "shifted", "stable_window"
        else:
            decision.outcome, decision.reason = "replaced", "nearby_stable_window"

    def _inspect_pending(
        self, pending: Queue, stopped: Event
    ) -> tuple[SelectedShotRefiner, dict[int, Exception]]:
        """Inspect queued scenes with decoders owned and closed by this worker."""
        worker = SelectedShotRefiner(self.candidates)
        errors: dict[int, Exception] = {}
        try:
            while not stopped.is_set():
                try:
                    index = pending.get_nowait()
                except Empty:
                    break
                try:
                    worker._inspection.stable_spans(index)
                except Exception as error:
                    # Replay failures when ordered refinement reaches this scene.
                    errors[index] = error
        except BaseException:
            stopped.set()
            raise
        finally:
            try:
                worker.close()
            except Exception as error:
                # Cleanup must not replace a deferred inspection failure.
                worker._inspection.cleanup_errors.append(error)
        return worker, errors

    @traced("video.prepare_selected_scenes")
    def _prepare(
        self, selected_ids: Sequence[int], worker_count: int, stopped: Optional[Event] = None
    ) -> None:
        """Execute parallel pre-inspection of candidate scenes across a worker pool."""
        pending: Queue = Queue()
        for index in selected_ids:
            pending.put(index)
        annotate_trace(scene_count=len(selected_ids), worker_count=worker_count)
        logger.info(
            "Preparing %d selected scenes with %d inspection workers", len(selected_ids), worker_count
        )
        self._preparation_workers = worker_count
        stopped = stopped if stopped is not None else Event()
        if worker_count == 1:
            self._accept_inspections(*self._inspect_pending(pending, stopped))
            return
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="clipflow-inspect") as executor:
            try:
                futures = [
                    submit_with_trace(executor, self._inspect_pending, pending, stopped)
                    for _ in range(worker_count)
                ]
                for future in futures:
                    worker, errors = future.result()
                    self._accept_inspections(worker, errors)
            finally:
                stopped.set()

    def _accept_inspections(self, worker: SelectedShotRefiner, errors: dict[int, Exception]) -> None:
        """Adopt completed evidence after the inspecting worker has released its decoders."""
        self._inspection.cleanup_errors.extend(worker._inspection.cleanup_errors)
        self.stats.inspected_scenes += worker.stats.inspected_scenes
        self.stats.edge_cleanups += worker.stats.edge_cleanups
        self._inspection.prepared_errors.update(errors)
        for index, spans in worker._inspection.spans.items():
            self._inspection.spans[index] = spans
            self._inspection.profiles[index] = worker._inspection.profiles[index]
            self._inspection.edges[index] = worker._inspection.edges[index]

    def refine(
        self,
        plan: EditPlan,
        selected_ids: Sequence[int],
        *,
        parallel: bool = False,
        scene_workers: Optional[int] = None,
    ) -> None:
        """Refine source bounds in place, using nearby scenes only when necessary.

        :param plan: Plan whose source bounds may change; timeline bounds are preserved.
        :param selected_ids: Candidate indices aligned with ``plan.clips``.
        :param scene_workers: Maximum concurrent inspectors; ``None`` selects automatically.

        Inspection failures retain the current source bounds.
        """
        validate_scene_workers(scene_workers)
        if self._preparation_error is not None:
            raise self._preparation_error
        worker_count = self._preparation_workers if parallel else 1
        if parallel:
            unique_ids = list(
                dict.fromkeys(
                    index
                    for index in selected_ids[: len(plan.clips)]
                    if 0 <= index < len(self.candidates)
                    and index not in self._inspection.spans
                    and index not in self._inspection.prepared_errors
                )
            )
            if unique_ids:
                worker_count = resolve_scene_workers(len(unique_ids), scene_workers)
                if worker_count > 1:
                    self._prepare(unique_ids, worker_count)
        annotate_trace(
            scene_workers=worker_count,
            scene_workers_requested=scene_workers if scene_workers is not None else "auto",
        )
        used = set(selected_ids)
        total_clips = len(plan.clips)
        for clip_index, (clip, selected_id) in enumerate(zip(plan.clips, selected_ids)):
            is_final_clip = clip_index == total_clips - 1
            self._refine_single_clip(clip_index, clip, selected_id, is_final_clip, used)


def prepare_selected_shots(
    candidates: Sequence[CandidateSegment],
    selected_ids: Sequence[int],
    *,
    scene_workers: Optional[int] = None,
    stopped: Optional[Event] = None,
) -> SelectedShotRefiner:
    """Prepare reusable scene evidence without retaining decoders or changing a plan.

    :param candidates: Target candidate segments.
    :param selected_ids: Candidate indices to prepare.
    :param scene_workers: Worker pool size or None for auto.
    :param stopped: Optional cancellation signal checked before starting another scene.
    :returns: Refiner bound to these candidates; ordinary failures replay during refinement.
    """
    validate_scene_workers(scene_workers)
    refiner = SelectedShotRefiner(candidates)
    unique_ids = list(dict.fromkeys(index for index in selected_ids if 0 <= index < len(candidates)))
    if unique_ids:
        try:
            refiner._prepare(unique_ids, resolve_scene_workers(len(unique_ids), scene_workers), stopped)
        except Exception as error:
            refiner._preparation_error = error
    return refiner


@traced("video.refine_selected_shots")
def refine_selected_shots(
    plan: EditPlan,
    candidates: Sequence[CandidateSegment],
    selected_ids: Sequence[int],
    *,
    parallel: bool = True,
    scene_workers: Optional[int] = None,
    prepared: Optional[SelectedShotRefiner] = None,
) -> EditPlan:
    """Refine selected source windows while retaining their timeline slots.

    :param selected_ids: Candidate indices aligned with ``plan.clips``.
    :param scene_workers: Maximum concurrent inspectors; ``None`` selects automatically.
    :param prepared: Unconsumed evidence prepared for the same candidate sequence.
    :returns: The same plan, with source bounds updated in place where inspection succeeds.
    """
    validate_scene_workers(scene_workers)
    if prepared is not None and prepared.candidates is not candidates:
        raise ValueError("Prepared scene evidence belongs to a different candidate sequence")
    logger.info("Inspecting source windows and scene edges for %d selected clips", len(plan.clips))
    refiner = prepared if prepared is not None else SelectedShotRefiner(candidates)
    try:
        refiner.refine(plan, selected_ids, parallel=parallel, scene_workers=scene_workers)
    except (ValueError, cv2.error) as error:
        refiner.stats.inspection_errors += 1
        logger.warning("Selected-shot refinement could not finish: %s", error)
    finally:
        refiner.close()
        annotate_trace(
            clip_count=len(plan.clips),
            **asdict(refiner.stats),
            refinement_decisions=[asdict(item) for item in refiner.decisions],
        )
        logger.info(
            "Source refinement: %d shifted clips, %d edge cleanups, %d replacements, "
            "%d inspection errors, %d unresolved cuts",
            refiner.stats.shifted_clips,
            refiner.stats.edge_cleanups,
            refiner.stats.replacements,
            refiner.stats.inspection_errors,
            refiner.stats.unresolved_cuts,
        )
    return plan
