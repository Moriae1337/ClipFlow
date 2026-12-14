"""Place a pair of editable layer stacks on an existing output timeline."""

from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from clipflow.contracts.compositing import BlendMode as BlendMode
from clipflow.contracts.effect_sampling import Animated, resolve
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.fractal_noise import FractalNoise
from clipflow.contracts.scalar_curve import ScalarCurve
from clipflow.contracts.surfaces import Surface
from clipflow.contracts.wipes import GradientWipe, Wipe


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


class TrackMatte(BaseModel):
    """Gate the incoming layer with a still PNG or one source frame per output frame."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    asset_path: Optional[str] = Field(default=None, min_length=1)
    noise: Optional[FractalNoise] = None
    mode: Literal["alpha", "alpha_inverted", "luma", "luma_inverted"]
    start_frame: int = Field(default=0, strict=True, ge=0)
    strength: Animated = 1.0

    @model_validator(mode="after")
    def validate_source(self) -> "TrackMatte":
        if (self.asset_path is None) == (self.noise is None):
            raise ValueError("Choose exactly one matte source: asset_path or noise.")
        if self.noise is not None and self.start_frame:
            raise ValueError("Procedural mattes start at the window origin.")
        if self.start_frame and self.asset_path and self.asset_path.lower().endswith(".png"):
            raise ValueError("A still PNG matte must start at frame zero.")
        value = self.strength
        keys = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        if any(not 0 <= v <= 1 for v in keys):
            raise ValueError("Matte strength must stay in [0, 1].")
        return self

    def strength_at(self, progress: float) -> float:
        """Evaluate mix over the transition, checking Bézier excursions."""
        value = resolve(self.strength, progress)
        if not -1e-12 <= value <= 1 + 1e-12:
            raise ValueError("Sampled matte strength must stay in [0, 1].")
        return min(1.0, max(0.0, value))


class LightWrap(BaseModel):
    """Illuminate the incoming silhouette from visible outgoing pixels."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    radius: Animated = 0.03
    intensity: Animated = 1.0

    @field_validator("radius", "intensity")
    @classmethod
    def validate_keys(cls, value, info):
        keys = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for v in keys:
            cls._checked(info.field_name, v)
        return value

    @staticmethod
    def _checked(name, value):
        high = 0.25 if name == "radius" else 4.0
        if not -1e-12 <= value <= high + 1e-12:
            raise ValueError(f"Light wrap {name} outside [0, {high}].")
        return min(high, max(0, value))

    def sample(self, progress: float) -> Tuple[float, float]:
        return self._checked("radius", resolve(self.radius, progress)), self._checked(
            "intensity", resolve(self.intensity, progress)
        )


class Transition(BaseModel):
    """Anchor an effect window to a cut or nearby beat without moving the cut.

    Cut processes the visible layer only. Over composites incoming over outgoing.
    Center places the extra frame of an odd duration after the anchor.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    after_clip: int = Field(strict=True, ge=0)
    duration_frames: int = Field(strict=True, gt=0)
    alignment: Literal["start", "center", "end"] = "center"
    mode: Literal["cut", "over"] = "cut"
    shortage: Literal["error", "hold"] = "error"
    outgoing: EffectStack = EffectStack()
    incoming: EffectStack = EffectStack()
    post: Optional[EffectStack] = Field(default=None, exclude_if=lambda value: value is None)
    track_matte: Optional[TrackMatte] = None

    surface: Optional[Surface] = Field(default=None, exclude_if=lambda value: value is None)
    wipe: Optional[Wipe] = Field(default=None, exclude_if=lambda value: value is None)
    light_wrap: Optional[LightWrap] = Field(default=None, exclude_if=lambda value: value is None)
    blend_mode: BlendMode = "normal"
    blend_strength: Animated = 1.0
    blend_matrix: Literal["bt601", "bt709"] = "bt601"

    @model_validator(mode="after")
    def validate_blending(self) -> "Transition":
        """Require two layers and reject ineffective or out-of-range mix controls."""
        if self.surface is not None and (
            self.mode != "over" or self.wipe or self.track_matte or self.light_wrap or self.blend_mode != "normal"
        ):
            raise ValueError("Surface transitions require plain over with no wipe, matte or light wrap.")
        if self.wipe is not None and self.mode != "over":
            raise ValueError("A procedural wipe requires mode='over'.")
        if self.light_wrap is not None and self.mode != "over":
            raise ValueError("Light wrap requires mode='over'.")
        if self.track_matte is not None and self.mode != "over":
            raise ValueError("Track matte requires mode='over'.")
        if self.blend_mode == "normal":
            luma = isinstance(self.wipe, GradientWipe) and self.wipe.source == "incoming"
            if self.blend_strength != 1.0 or (not luma and self.light_wrap is None and self.blend_matrix != "bt601"):
                raise ValueError("Blend controls require a non-normal blend_mode.")
        elif self.mode != "over":
            raise ValueError("A blend_mode requires mode='over'.")
        value = self.blend_strength
        keys = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
        if any(not 0 <= v <= 1 for v in keys):
            raise ValueError("blend_strength must stay in [0, 1].")
        return self

    def blend_at(self, progress: float) -> float:
        """Evaluate the blend mix independently of layer opacity."""
        value = resolve(self.blend_strength, progress)
        if not -1e-12 <= value <= 1 + 1e-12:
            raise ValueError("Sampled blend_strength must stay in [0, 1].")
        return min(1.0, max(0.0, value))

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

        :param beat_frame: Optional absolute output frame, replacing the cut as anchor.
        :raises ValueError: If placement would leave the clip pair or miss the cut.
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
