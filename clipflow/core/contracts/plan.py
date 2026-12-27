"""Edit plan schemas."""

from math import isfinite
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.transition import Transition, TransitionWindow, validate_windows
from clipflow.core.contracts.retiming import playback_duration
from clipflow.core.contracts.time_map import TimeKeyframe, TimeMap


class Framing(BaseModel):
    """Fill the output frame with a crop taken from the source at full resolution.

    x and y are the crop center as fractions of the source picture, kept inside it. zoom above 1 crops tighter.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    x: float = Field(default=0.5, ge=0, le=1)
    y: float = Field(default=0.5, ge=0, le=1)
    zoom: float = Field(default=1.0, ge=1, le=20)


class TimelineClip(BaseModel):
    """Timeline clip placement instruction.

    :ivar asset_path: Path to source video.
    :ivar source_start: Source in-point in seconds.
    :ivar source_end: Source out-point in seconds.
    :ivar timeline_start: In-point on the original music file's time axis.
    :ivar timeline_end: Out-point on the original music file's time axis.
    """

    asset_path: str = Field(..., description="File path to the raw video media file")
    source_start: float = Field(..., ge=0.0, description="In-point in original video file in seconds")
    source_end: float = Field(..., gt=0.0, description="Out-point in original video file in seconds")
    timeline_start: float = Field(
        ..., ge=0.0, description="Placement start in seconds on the original music file's time axis"
    )
    timeline_end: float = Field(
        ..., gt=0.0, description="Placement end in seconds on the original music file's time axis"
    )
    speed: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Constant playback speed multiplier",
    )
    time_map: Optional[TimeMap] = Field(
        default=None,
        description="Optional clip-local playback time mapping",
    )
    interpolation: Literal["off", "rife", "film", "auto"] = "off"
    effect_stack: Optional[EffectStack] = Field(
        default=None,
        description="Ordered layer effects over clip-local playback progress, before transitions.",
    )

    framing: Optional[Framing] = Field(
        default=None,
        description="Crop that fills the output frame, before effects. Null fits the whole picture inside it.",
    )

    @model_serializer(mode="wrap")
    def serialize_clip(self, handler):
        """Preserve the serialized shape of constant-speed clips."""
        data = handler(self)
        if self.time_map is None:
            data.pop("time_map", None)
        if self.interpolation == "off":
            data.pop("interpolation", None)
        if self.effect_stack is None:
            data.pop("effect_stack", None)
        if self.framing is None:
            data.pop("framing", None)
        return data

    @property
    def clip_duration(self) -> float:
        """Return timeline duration in seconds on the original music axis."""
        return self.timeline_end - self.timeline_start

    @model_validator(mode="after")
    def validate_clip_timestamps(self) -> "TimelineClip":
        """Require increasing intervals with speed-adjusted playback duration.

        Raises:
            ValueError: For reversed ranges or a duration mismatch over 1 ms.
        """
        if self.source_end <= self.source_start:
            raise ValueError(
                f"source_end ({self.source_end}s) must be greater than source_start ({self.source_start}s)"
            )
        if self.timeline_end <= self.timeline_start:
            raise ValueError(
                f"timeline_end ({self.timeline_end}s) must be greater than timeline_start ({self.timeline_start}s)"
            )

        if self.time_map is not None:
            if self.speed != 1.0:
                raise ValueError("Cannot combine time_map with constant speed.")

            first = self.time_map.keyframes[0]
            last = self.time_map.keyframes[-1]
            low, high = self.time_map.source_range
            if low == high:  # One held frame only has to lie inside the interval.
                matches = self.source_start <= low < self.source_end
            else:
                matches = abs(low - self.source_start) <= 1e-3 and abs(high - self.source_end) <= 1e-3
            if abs(first.at) > 1e-3 or abs(last.at - self.clip_duration) > 1e-3 or not matches:
                raise ValueError(
                    "Time map must match clip boundaries: source_start is its lowest source, source_end the highest."
                )
            return self

        if self.interpolation != "off" and self.speed == 1.0:
            raise ValueError("Interpolation requires a time_map or a constant speed other than 1.")
        source_dur = self.source_end - self.source_start
        timeline_dur = self.timeline_end - self.timeline_start
        expected_dur = playback_duration(source_dur, self.speed)

        if abs(expected_dur - timeline_dur) > 1e-3:
            if self.speed == 1.0:
                raise ValueError(
                    f"Source duration ({source_dur:.3f}s) does not match "
                    f"timeline duration ({timeline_dur:.3f}s)"
                )

            raise ValueError(
                f"Playback duration ({expected_dur:.3f}s at {self.speed:g}x) "
                f"does not match timeline duration ({timeline_dur:.3f}s)"
            )
        if self.interpolation != "off":
            # Only mapped clips are interpolated, so keep one constant-speed form with a straight map.
            self.time_map = TimeMap((
                TimeKeyframe(0.0, self.source_start), TimeKeyframe(timeline_dur, self.source_end)
            ))
            self.speed = 1.0
        return self


class DialogueOverlay(BaseModel):
    """An isolated source-voice excerpt placed over the music bed."""

    # Source bounds address the prepared stem; timeline_start uses the music clock.
    asset_path: str = Field(..., description="Path to the isolated voice stem")
    source_start: float = Field(..., ge=0.0, description="Phrase in-point in the isolated source stem")
    source_end: float = Field(..., gt=0.0, description="Phrase out-point in the isolated source stem")
    timeline_start: float = Field(
        ..., ge=0.0, description="Phrase start in seconds on the original music file's time axis"
    )
    gain: float = Field(default=1.0, gt=0.0, le=4.0, description="Linear gain applied to the isolated voice")
    music_duck: Optional[float] = Field(
        default=None, gt=0.0, le=1.0, description="Music gain under this line; null uses the default duck"
    )

    @model_validator(mode="after")
    def validate_dialogue_timestamps(self) -> "DialogueOverlay":
        """Require increasing source bounds for the prepared voice stem.

        Raises:
            ValueError: If the source end is not later than its start.
        """
        if self.source_end <= self.source_start:
            raise ValueError("source_end must be greater than source_start")
        return self


class PlanTransition(Transition):
    """Bind a transition to music seconds and declared post-retiming handles.

    Clip indices are zero-based. Handles count available output frames beyond
    each trim at the plan's transition FPS. Media availability needs a separate check.
    """

    beat_time: Optional[float] = Field(
        default=None, strict=True, ge=0, allow_inf_nan=False, description="Anchor in original song seconds."
    )
    left_tail: int = Field(default=0, strict=True, ge=0)
    right_head: int = Field(default=0, strict=True, ge=0)

    @model_validator(mode="before")
    @classmethod
    def from_recipe(cls, value):
        """Accept a standalone transition with default placement at the cut."""
        return value.model_dump() if type(value) is Transition else value


class EditPlan(BaseModel):
    """Main EditPlan artifact.

    :ivar music_path: Path to music track.
    :ivar music_start: Music in-point in seconds.
    :ivar music_end: Music out-point in seconds.
    :ivar clips: Ordered timeline clips.
    """

    music_path: str = Field(..., description="File path to the selected music track")
    music_start: float = Field(default=0.0, ge=0.0, description="In-point of the music track in seconds")
    music_end: float = Field(..., gt=0.0, description="Out-point of the music track in seconds")
    clips: List[TimelineClip] = Field(
        default_factory=list, description="Ordered list of visual clips placed on the timeline"
    )
    dialogue_overlays: List[DialogueOverlay] = Field(
        default_factory=list, description="Isolated dialogue phrases mixed over music"
    )
    transition_fps: Optional[int] = Field(
        default=None, strict=True, gt=0, description="Output frame rate for transition durations and handles."
    )
    transitions: Tuple[PlanTransition, ...] = ()

    @model_serializer(mode="wrap")
    def serialize_plan(self, handler):
        """Keep legacy plan snapshots unchanged when no new fields are used."""
        data = handler(self)
        if self.transition_fps is None:
            data.pop("transition_fps", None)
        if not self.transitions:
            data.pop("transitions", None)
        return data

    @model_validator(mode="after")
    def validate_transitions(self) -> "EditPlan":
        """Check transition placement during construction and JSON reload."""
        self.transition_windows()
        return self

    def transition_windows(self) -> Tuple[TransitionWindow, ...]:
        """Resolve windows in recipe order without moving clips or changing music.

        Frame zero is the music in-point. Both boundaries round independently
        on this clock. Transition indices address adjacent entries in clip order.
        """
        if not self.transitions:
            return ()
        fps = self.transition_fps
        if fps is None:
            raise ValueError("Transitions require transition_fps.")

        def frame(seconds: float) -> int:
            position = (seconds - self.music_start) * fps
            if not isfinite(position):
                raise ValueError("Transition timing must be finite.")
            return round(position)

        total = frame(self.music_end)
        spans = []
        previous = self.music_start
        cursor = 0
        for clip in self.clips:
            start, end = frame(clip.timeline_start), frame(clip.timeline_end)
            if (
                clip.timeline_start < previous - 1e-3
                or clip.timeline_end > self.music_end + 1e-3
                or not cursor <= start < end <= total
            ):
                raise ValueError(
                    "Transitions require ordered, non-overlapping clips inside the music window."
                )
            spans.append((start, end))
            previous, cursor = clip.timeline_end, end

        windows = []
        seen = set()
        for step in self.transitions:
            i = step.after_clip
            if i + 1 >= len(spans) or i in seen:
                raise ValueError(f"Invalid or duplicate transition after clip {i}.")
            seen.add(i)
            if abs(self.clips[i].timeline_end - self.clips[i + 1].timeline_start) > 1e-3:
                raise ValueError(f"Transition after clip {i} crosses a gap.")
            if step.beat_time is not None and not self.music_start <= step.beat_time <= self.music_end:
                raise ValueError("Transition beat lies outside the music window.")
            windows.append(
                step.window(
                    left_start=spans[i][0],
                    left_end=spans[i][1],
                    right_start=spans[i + 1][0],
                    right_end=spans[i + 1][1],
                    beat_frame=None if step.beat_time is None else frame(step.beat_time),
                    left_tail=step.left_tail,
                    right_head=step.right_head,
                )
            )
        validate_windows(windows)
        return tuple(windows)
