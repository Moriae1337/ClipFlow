"""Whole-phrase placement and complete-story scheduling on explicit time axes."""

import math
from typing import Any, Mapping, Optional, Sequence

from clipflow.dialogue.constants import MIN_PHRASE_PAUSE_SECONDS, TIMING_EPSILON_SECONDS


class DialoguePlacementPolicy:
    """Check whether a whole phrase can occupy a timeline interval."""

    def check(
        self,
        option: Mapping[str, Any],
        start: float,
        edit_end: float,
        intervals: Sequence[tuple[float, float]],
        used_options: Sequence[Mapping[str, Any]],
    ) -> tuple[float, Optional[str]]:
        """Check phrase fit, minimum pause and reuse without mutating placement state.

        :param start: Phrase start in edit-relative seconds.
        :param edit_end: Edit duration in seconds.
        :param intervals: Previously accepted intervals on the same edit axis.
        :returns: Proposed end and an issue string, or None when accepted.
        """
        try:
            duration = float(option["duration"])
        except (KeyError, TypeError, ValueError):
            duration = float("nan")

        end = start + duration

        if not math.isfinite(duration) or duration <= 0:
            return end, "invalid phrase duration"

        if end > edit_end + TIMING_EPSILON_SECONDS:
            return end, "phrase extends beyond the edit ending"

        if any(
            start < old_end + MIN_PHRASE_PAUSE_SECONDS - TIMING_EPSILON_SECONDS
            and end + MIN_PHRASE_PAUSE_SECONDS > old_start + TIMING_EPSILON_SECONDS
            for old_start, old_end in intervals
        ):
            return end, "phrases overlap or leave less than 0.25 seconds of pause"

        if "source_start" in option and "source_end" in option:
            for old in used_options:
                if (
                    old.get("source_id") == option.get("source_id")
                    and "source_start" in old
                    and "source_end" in old
                    and min(option["source_end"], old["source_end"])
                    > max(option["source_start"], old["source_start"]) + TIMING_EPSILON_SECONDS
                ):
                    return end, "selected dialogue repeats overlapping source speech"

        return end, None
