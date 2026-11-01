"""Conservative cleanup of neighboring-shot frames at selected scene edges."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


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

        :param start: Candidate source start time in seconds.
        :param end: Candidate source end time in seconds.
        :param fps: Video frame rate.
        :param first_frame: First decoded frame index.
        :param last_frame: Last decoded frame index.
        :param before: Context thumbnails decoded before start.
        :param head: Head thumbnails inside candidate.
        :param tail: Tail thumbnails inside candidate.
        :param after: Context thumbnails decoded after end.
        :returns: Cleaned (safe_start, safe_end) in seconds.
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
