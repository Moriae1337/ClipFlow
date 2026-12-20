"""Reusable visual operations without timeline indices, asset selection or clip timing."""

from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from clipflow.contracts.compositing import BlendMode
from clipflow.contracts.effect_sampling import Animated, resolve
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.fractal_noise import FractalNoise
from clipflow.contracts.scalar_curve import ScalarCurve
from clipflow.contracts.surfaces import Surface
from clipflow.contracts.vfx_usage import VFXUsage
from clipflow.contracts.wipes import GradientWipe, Wipe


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


InputMode = Literal["cut", "over"]


class VisualRecipe(BaseModel):
    """Process one visible source or composite two prepared sources, then apply post effects."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: InputMode = "cut"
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
    def validate_blending(self) -> "VisualRecipe":
        """Require two layers and reject ineffective or out-of-range mix controls."""
        if self.surface is not None and self.mode != "over":
            raise ValueError("Surface transitions require mode='over'.")
        if self.wipe is not None and self.mode != "over":
            raise ValueError("A procedural wipe requires mode='over'.")
        if self.light_wrap is not None and self.mode != "over":
            raise ValueError("Light wrap requires mode='over'.")
        if self.track_matte is not None and self.mode != "over":
            raise ValueError("Track matte requires mode='over'.")
        if self.blend_mode == "normal":
            luma = isinstance(self.wipe, GradientWipe) and self.wipe.source == "incoming"
            if self.blend_strength != 1.0 or (
                not luma and self.light_wrap is None and self.blend_matrix != "bt601"
            ):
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

    @property
    def standalone(self) -> bool:
        """Return whether a single post stack preserves the entire treatment."""
        return bool(
            self.mode == "cut"
            and self.post
            and self.post.effects
            and not self.outgoing.effects
            and not self.incoming.effects
        )

    @property
    def usage(self) -> VFXUsage:
        """Describe supported placements without consulting preset names."""
        if self.standalone:
            return VFXUsage(placements=("shot", "transition"))
        if self.mode == "over":
            return VFXUsage(placements=("transition",), requires=("frame", "second_frame", "cut_frame"))
        return VFXUsage(placements=("transition",), requires=("frame", "cut_frame"))


class TimedRecipe(VisualRecipe):
    """Keep authored duration and default alignment independently of clip placement."""

    duration_frames: int = Field(strict=True, gt=0)
    alignment: Literal["start", "center", "end"] = "center"
