"""Decode shot spans, refine their edges and measure motion."""

from __future__ import annotations

import sys
from collections import deque
from collections.abc import Sequence
from typing import Optional

import cv2
import numpy as np

from clipflow.core.contracts.media import CandidateSegment
from clipflow.source.scenes.motion_analysis import capture_rate, release_capture
from clipflow.source.scenes.shot_bounds import (
    CUT_SIDE_FRAMES,
    CUT_WINDOW_FRAMES,
    EDGE_CONTEXT_SECONDS,
    EDGE_THUMBNAIL_SIZE,
    JUMP_THRESHOLD,
    MOTION_PROXY_SIZE,
    PERSISTENT_CHANGE_THRESHOLD,
    SOURCE_FRAME_TOLERANCE,
    STABLE_SIDE_THRESHOLD,
    guarded_source_spans,
    is_persistent_cut,
    trimmed_source_spans,
)
from clipflow.source.scenes.video_reader import VideoReader


class SceneEdgeRefiner:
    """Require matching outside context before removing an edge frame.

    Color distributions tolerate modest subject/camera motion. Spatial color
    differences provide a second cue. Brightness alone never triggers cleanup.
    This detects neighboring-shot contamination, not arbitrary transition effects.
    """

    @staticmethod
    def _distance(first: np.ndarray, second: np.ndarray) -> float:
        """Compute combined color histogram and spatial difference distance."""
        import cv2

        def histogram(frame: np.ndarray) -> np.ndarray:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            result = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
            return cv2.normalize(result, result, norm_type=cv2.NORM_L1)

        color = cv2.compareHist(histogram(first), histogram(second), cv2.HISTCMP_BHATTACHARYYA)
        spatial = float(np.mean(cv2.absdiff(first, second))) / 255.0
        return 0.75 * color + 0.25 * spatial

    def _contaminated_count(
        self,
        outside: Sequence[np.ndarray],
        inside: Sequence[np.ndarray],
        limit: int,
    ) -> int:
        """Count contaminated boundary frames matching outside context."""
        if len(outside) < 3 or len(inside) < limit + 3:
            return 0
        # Both references must represent persistent shots, not a one-frame flash.
        external = outside[-3:]
        anchor = inside[limit : limit + 3]
        if any(self._distance(group[0], frame) > 0.18 for group in (external, anchor) for frame in group[1:]):
            return 0
        before = np.median(np.stack(external), axis=0).astype(np.uint8)
        after = np.median(np.stack(anchor), axis=0).astype(np.uint8)
        if self._distance(before, after) < 0.4:
            return 0
        count = 0
        for frame in inside[:limit]:
            previous_distance = self._distance(frame, before)
            current_distance = self._distance(frame, after)
            if (
                previous_distance <= 0.18
                and current_distance >= 0.35
                and previous_distance < current_distance * 0.5
            ):
                count += 1
            else:
                break
        return count

    def refine(
        self,
        start: float,
        end: float,
        fps: float,
        first_frame: int,
        last_frame: int,
        before: Sequence[np.ndarray],
        head: Sequence[np.ndarray],
        tail: Sequence[np.ndarray],
        after: Sequence[np.ndarray],
    ) -> tuple[float, float]:
        """Inspect at most 0.2 seconds at each edge, retaining short scenes.

        Args:
            start: Candidate source start time in seconds.
            end: Candidate source end time in seconds.
            fps: Video frame rate.
            first_frame: First decoded frame index.
            last_frame: Last decoded frame index.
            before: Context thumbnails decoded before start.
            head: Head thumbnails inside candidate.
            tail: Tail thumbnails inside candidate.
            after: Context thumbnails decoded after end.

        Returns:
            Cleaned (safe_start, safe_end) in seconds.
        """
        limit = max(1, round(0.2 * fps))
        left = self._contaminated_count(before, head, limit)
        # Reverse time for the ending: future context becomes preceding context.
        right = self._contaminated_count(list(reversed(after)), list(reversed(tail)), limit)
        safe_start = max(start, (first_frame + left) / fps) if left else start
        safe_end = min(end, (last_frame - right) / fps) if right else end
        if safe_end <= safe_start:
            return start, end
        return safe_start, safe_end


class SelectedSceneInspector:
    """Measure safe source spans with decoders owned by one worker."""

    def __init__(self, candidates: Sequence[CandidateSegment]) -> None:
        self.candidates = candidates
        self.captures: dict[str, VideoReader] = {}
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

    def capture(self, path: str) -> VideoReader:
        """Reuse the current decoder; retain at most one open source per worker."""
        capture = self.captures.get(path)
        if capture is None:
            try:
                self.close()
            except Exception as error:
                # Defer release failures so the next source still gets inspected.
                self.cleanup_errors.append(error)
            capture = VideoReader(path)
            try:
                if not capture.opened:
                    raise ValueError(f"Cannot inspect selected video source: {path}")
            except BaseException:
                release_capture(capture)
                raise
            self.captures[path] = capture
        return capture

    def _scan_shot_frames(
        self,
        candidate: CandidateSegment,
        capture: VideoReader,
        fps: float,
    ) -> tuple[
        int,
        int,
        int,
        list[float],
        tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]],
    ]:
        """Decode frames across a candidate shot, accumulating edge and cut evidence."""
        first = max(0, int(np.ceil(candidate.source_start * fps - SOURCE_FRAME_TOLERANCE)))
        last = int(np.ceil(candidate.source_end * fps - SOURCE_FRAME_TOLERANCE))
        context = max(CUT_SIDE_FRAMES, round(EDGE_CONTEXT_SECONDS * fps))
        edge_length = context + CUT_SIDE_FRAMES
        decode_first = max(0, first - context)
        frame_count = capture.frame_count
        decode_last = min(frame_count, last + context) if frame_count > 0 else last
        if not capture.seek_frame(decode_first):
            raise ValueError("Cannot seek to selected scene")

        context_before: list[np.ndarray] = []
        head: list[np.ndarray] = []
        tail: deque[np.ndarray] = deque(maxlen=edge_length)
        context_after: list[np.ndarray] = []
        window: deque[np.ndarray] = deque(maxlen=CUT_WINDOW_FRAMES)
        cuts: list[float] = []
        frames_read = 0

        for frame_index in range(decode_first, decode_last):
            ok, frame = capture.read()
            if not ok or frame is None:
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
            (context_before, head, list(tail), context_after),
        )

    def safe_spans(self, index: int) -> list[tuple[float, float]]:
        """Measure where a candidate is free of internal cuts and transition edges.

        Returns:
            Ordered spans in original-video seconds; empty means unusable.

        Raises:
            ValueError: The source cannot be opened or decodes incompletely.
        """
        candidate = self.candidates[index]
        capture = self.capture(candidate.file_path)
        fps = capture_rate(capture)
        frames_read, first, last, cuts, (context_before, head, tail, context_after) = (
            self._scan_shot_frames(candidate, capture, fps)
        )
        if frames_read < last - first:
            raise ValueError(f"Incomplete decode of selected scene {index}")

        safe_start, safe_end = self._edge_refiner.refine(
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
        if frames_read < CUT_WINDOW_FRAMES:
            spans = [(candidate.source_start, candidate.source_end)]
        else:
            spans = guarded_source_spans(candidate.source_start, candidate.source_end, cuts, 1.0 / fps)
        return [(start, end) for start, end in trimmed_source_spans(spans, safe_start, safe_end) if end > start]
