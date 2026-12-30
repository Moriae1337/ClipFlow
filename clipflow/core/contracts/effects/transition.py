"""Place a pair of editable layer stacks on an existing output timeline."""

from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Tuple

from pydantic import Field

from clipflow.core.contracts.effects.visual_recipe import VisualRecipe


@dataclass(frozen=True)
class TransitionWindow:
    """Use half-open output frames. Handles are available after time remapping."""

    start: int
    cut: int
    end: int
    mode: Literal["cut", "over"]
    held_tail: int
    held_head: int

    @property
    def required_tail(self) -> int:
        return self.end - self.cut if self.mode == "over" else 0

    @property
    def required_head(self) -> int:
        return self.cut - self.start if self.mode == "over" else 0

    def _check_frame(self, frame: int) -> None:
        if type(frame) is not int or not self.start <= frame < self.end:
            raise ValueError("Frame outside the transition window.")

    def progress(self, frame: int) -> float:
        """Sample at frame start, with 1 reserved for the exclusive end boundary."""
        self._check_frame(frame)
        return (frame - self.start) / (self.end - self.start)

    def sources(self, frame: int) -> Tuple[Optional[int], Optional[int]]:
        """Return outgoing and incoming output positions to map to media, or None."""
        self._check_frame(frame)
        if self.mode == "cut":
            return (frame, None) if frame < self.cut else (None, frame)
        return min(frame, self.end - self.held_tail - 1), max(frame, self.start + self.held_head)


class Transition(VisualRecipe):
    """Anchor an effect window to a cut or nearby beat without moving the cut.

    Cut processes the visible layer only. Over composites incoming over outgoing.
    Center places the extra frame of an odd duration after the anchor.
    """

    after_clip: int = Field(strict=True, ge=0)
    duration_frames: int = Field(strict=True, gt=0)
    alignment: Literal["start", "center", "end"] = "center"
    shortage: Literal["error", "hold"] = "error"

    def preview_window(self, frames: int) -> TransitionWindow:
        """Place a cut between two equal preview clips with full handles."""
        return self.window(
            left_start=0,
            left_end=frames,
            right_start=frames,
            right_end=2 * frames,
            left_tail=frames,
            right_head=frames,
        )

    def window(
        self,
        *,
        left_start: int,
        left_end: int,
        right_start: int,
        right_end: int,
        left_tail: int = 0,
        right_head: int = 0,
        beat_frame: Optional[int] = None,
    ) -> TransitionWindow:
        """Validate adjacent clips, output-frame handles and the selected anchor.

        Args:
            beat_frame: Optional absolute output frame, replacing the cut as anchor.

        Raises:
            ValueError: If placement would leave the clip pair or miss the cut.
        """
        anchor = left_end if beat_frame is None else beat_frame
        if any(
            type(i) is not int or i < 0
            for i in (left_start, left_end, right_start, right_end, left_tail, right_head, anchor)
        ):
            raise ValueError("Expected nonnegative integer frame positions and handles.")
        if not left_start < left_end == right_start < right_end:
            raise ValueError("Expected two adjacent nonempty clips.")
        n = self.duration_frames
        start = anchor - {"start": 0, "center": n // 2, "end": n}[self.alignment]
        end = start + n
        if not left_start <= start <= left_end <= end <= right_end:
            raise ValueError("Window must touch the cut and fit the clip pair.")
        tail = max(0, end - left_end - left_tail) if self.mode == "over" else 0
        head = max(0, left_end - start - right_head) if self.mode == "over" else 0
        if self.shortage == "error" and (tail or head):
            raise ValueError(f"Missing output frames: outgoing tail={tail}, incoming head={head}.")
        return TransitionWindow(start, left_end, end, self.mode, tail, head)


def validate_windows(windows: Iterable[TransitionWindow]) -> None:
    """Allow touching windows but reject overlapping work on one track."""
    ordered = sorted(windows, key=lambda window: window.start)
    if any(a.end > b.start for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Transition windows overlap.")
