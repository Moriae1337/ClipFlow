"""Decode selected scenes into guarded spans, edge bounds and motion evidence."""

from __future__ import annotations

import logging
import sys
from collections import deque
from collections.abc import Sequence
from typing import Optional

import cv2
import numpy as np

from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.adapters.analysis import release_capture
from clipflow.scenes.adapters.motion import MotionProfileBuilder
from clipflow.scenes.models import RefinementStats, WindowMotionProfile
from clipflow.scenes.refinement.edge_cleanup import SceneEdgeRefiner
from clipflow.scenes.refinement.shot_bounds import (
    CUT_SIDE_FRAMES,
    CUT_WINDOW_FRAMES,
    guarded_source_spans,
    is_persistent_cut,
)
from clipflow.scenes.settings import (
    EDGE_CONTEXT_SECONDS,
    EDGE_THUMBNAIL_SIZE,
    JUMP_THRESHOLD,
    MOTION_PROXY_SIZE,
    PERSISTENT_CHANGE_THRESHOLD,
    SOURCE_FRAME_TOLERANCE,
    STABLE_SIDE_THRESHOLD,
)
from clipflow.tracing import annotate_trace, traced

logger = logging.getLogger(__name__)


class SelectedSceneInspector:
    """Own worker-local decoders and cached source-clock inspection evidence."""

    def __init__(self, candidates: Sequence[CandidateSegment], stats: RefinementStats) -> None:
        self.candidates = candidates
        self.stats = stats
        self.captures: dict[str, cv2.VideoCapture] = {}
        self.spans: dict[int, list[tuple[float, float]]] = {}
        self.profiles: dict[int, WindowMotionProfile] = {}
        self.edges: dict[int, tuple[float, float]] = {}
        self.prepared_errors: dict[int, Exception] = {}
        self.cleanup_errors: list[Exception] = []
        self._edge_refiner = SceneEdgeRefiner()

    def close(self) -> None:
        """Release all cached decoders, preserving active inspection errors."""
        captures = list(self.captures.values())
        self.captures.clear()
        first_error: Optional[BaseException] = self.cleanup_errors[0] if self.cleanup_errors else None
        self.cleanup_errors.clear()
        for capture in captures:
            try:
                release_capture(capture)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None and sys.exc_info()[0] is None:
            raise first_error

    def capture(self, path: str) -> cv2.VideoCapture:
        """Reuse the current decoder; retain at most one open source per worker."""
        capture = self.captures.get(path)
        if capture is None:
            try:
                self.close()
            except Exception as error:
                # Defer release failures so the next source still gets inspected.
                self.cleanup_errors.append(error)
            capture = cv2.VideoCapture(path)
            try:
                if not capture.isOpened():
                    raise ValueError(f"Cannot inspect selected video source: {path}")
            except BaseException:
                release_capture(capture)
                raise
            self.captures[path] = capture
        return capture

    def _scan_shot_frames(
        self,
        candidate: CandidateSegment,
        capture: cv2.VideoCapture,
        fps: float,
    ) -> tuple[
        int,
        int,
        int,
        list[float],
        WindowMotionProfile,
        tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]],
    ]:
        """Decode frames across a candidate shot, accumulating motion and cut evidence."""
        first = max(0, int(np.ceil(candidate.source_start * fps - SOURCE_FRAME_TOLERANCE)))
        last = int(np.ceil(candidate.source_end * fps - SOURCE_FRAME_TOLERANCE))
        context = max(CUT_SIDE_FRAMES, round(EDGE_CONTEXT_SECONDS * fps))
        edge_length = context + CUT_SIDE_FRAMES
        decode_first = max(0, first - context)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        decode_last = min(frame_count, last + context) if frame_count > 0 else last
        capture.set(cv2.CAP_PROP_POS_FRAMES, decode_first)

        context_before: list[np.ndarray] = []
        head: list[np.ndarray] = []
        tail: deque[np.ndarray] = deque(maxlen=edge_length)
        context_after: list[np.ndarray] = []
        window: deque[np.ndarray] = deque(maxlen=CUT_WINDOW_FRAMES)
        cuts: list[float] = []
        frames_read = 0
        profile_builder = MotionProfileBuilder()

        for frame_index in range(decode_first, decode_last):
            ok, frame = capture.read()
            if not ok:
                break
            thumbnail = cv2.resize(frame, EDGE_THUMBNAIL_SIZE)
            if frame_index < first:
                context_before.append(thumbnail)
                continue
            if frame_index >= last:
                context_after.append(thumbnail)
                continue
            frames_read += 1
            if len(head) < edge_length:
                head.append(thumbnail)
            tail.append(thumbnail)
            gray = cv2.cvtColor(cv2.resize(frame, MOTION_PROXY_SIZE), cv2.COLOR_BGR2GRAY)
            profile_builder.add(frame_index / fps, gray)
            window.append(gray)
            if len(window) < CUT_WINDOW_FRAMES:
                continue
            if is_persistent_cut(
                list(window),
                cv2.absdiff,
                JUMP_THRESHOLD,
                PERSISTENT_CHANGE_THRESHOLD,
                STABLE_SIDE_THRESHOLD,
            ):
                cut = (frame_index - (CUT_SIDE_FRAMES - 1)) / fps
                if candidate.source_start + 1.0 / fps < cut < candidate.source_end - 1.0 / fps:
                    cuts.append(cut)

        return (
            frames_read,
            first,
            last,
            cuts,
            profile_builder.build(),
            (context_before, head, list(tail), context_after),
        )

    @traced("video.inspect_selected_scene")
    def stable_spans(self, index: int) -> list[tuple[float, float]]:
        """Extract cut-guarded stable source spans for the specified candidate index."""
        annotate_trace(candidate_id=index, profile_cache_hit=index in self.spans)
        if index in self.prepared_errors:
            raise self.prepared_errors.pop(index)
        if index in self.spans:
            return self.spans[index]

        candidate = self.candidates[index]
        self.stats.inspected_scenes += 1
        capture = self.capture(candidate.file_path)
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0

        frames_read, first, last, cuts, profile, (context_before, head, tail, context_after) = (
            self._scan_shot_frames(candidate, capture, fps)
        )

        if frames_read < last - first:
            annotate_trace(frames_read=frames_read, expected_frames=last - first)
            raise ValueError(f"Incomplete decode of selected scene {index}")

        self.profiles[index] = profile
        self.edges[index] = self._edge_refiner.refine(
            candidate.source_start,
            candidate.source_end,
            fps,
            first,
            last,
            context_before,
            head,
            tail,
            context_after,
        )
        if self.edges[index] != (candidate.source_start, candidate.source_end):
            self.stats.edge_cleanups += 1
            logger.debug(
                "Scene %d edge cleanup: %.3f-%.3f -> %.3f-%.3f",
                index,
                candidate.source_start,
                candidate.source_end,
                *self.edges[index],
            )
        annotate_trace(
            frames_read=frames_read,
            internal_cuts=len(cuts),
            source_start=candidate.source_start,
            source_end=candidate.source_end,
            safe_start=self.edges[index][0],
            safe_end=self.edges[index][1],
        )
        if frames_read < CUT_WINDOW_FRAMES:
            spans = [(candidate.source_start, candidate.source_end)]
            self.spans[index] = spans
            return spans

        spans = guarded_source_spans(candidate.source_start, candidate.source_end, cuts, 1.0 / fps)
        self.spans[index] = spans
        return spans
