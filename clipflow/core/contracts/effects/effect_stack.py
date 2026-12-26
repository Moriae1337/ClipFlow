"""Sample ordered layer operations without depending on a rendering engine."""

from dataclasses import dataclass
from typing import Annotated, Callable, Literal, Optional, Tuple, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    StrictBool,
    StrictInt,
    model_validator,
)

from clipflow.core.contracts.effects.blur import (
    AberrationSample,
    BlurEffect,
    BlurSample,
    BoxBlurEffect,
    BoxBlurSample,
    CameraLensBlurEffect,
    CameraLensBlurSample,
    ChromaticAberrationEffect,
    CompoundBlurEffect,
    CompoundBlurSample,
    DirectionalBlurEffect,
    DirectionalBlurSample,
    SharpenEffect,
    SharpenSample,
    SpinBlurEffect,
    SpinBlurSample,
    ZoomBlurEffect,
    ZoomBlurSample,
)
from clipflow.core.contracts.effects.compositing import BlendMode, Strength
from clipflow.core.contracts.effects.effect_sampling import (
    Animated,
    check_canvas,
    check_progress,
)
from clipflow.core.contracts.effects.fractal_noise import FractalNoise, NoiseSample
from clipflow.core.contracts.effects.generators import (
    CheckerboardEffect,
    FourColorGradientEffect,
    GeneratorSample,
    GradientRampEffect,
    GridEffect,
)
from clipflow.core.contracts.effects.layer_effects import MotionBlur, Opacity
from clipflow.core.contracts.effects.lights import (
    FlareSample,
    LeakSample,
    LensFlareEffect,
    LightEffect,
    LightLeaksEffect,
    LightRaysEffect,
    LightSample,
    LightSweepEffect,
    RaySample,
    SweepSample,
)
from clipflow.core.contracts.effects.parameter_links import ControlName, ParameterLink, bind_parameter
from clipflow.core.contracts.effects.pixel_code import PixelEffect, PixelSample
from clipflow.core.contracts.effects.stylization import (
    CartoonEffect,
    ChromaticBlurEffect,
    EdgeGlowEffect,
    EmbossEffect,
    FindEdgesEffect,
    PixelSortEffect,
    ScanlinesEffect,
    StyleSample,
)
from clipflow.core.contracts.effects.transform import (
    CameraShakeEffect,
    MotionTileEffect,
    MotionTileSample,
    TransformEffect,
    TransformSample,
)
from clipflow.core.contracts.effects.warps import (
    BezierWarpEffect,
    BezierWarpSample,
    BulgeEffect,
    BulgeSample,
    CornerPinEffect,
    CornerPinSample,
    DisplacementEffect,
    DisplacementSample,
    MeshSample,
    MeshWarpEffect,
    MirrorEffect,
    MirrorSample,
    OpticsEffect,
    OpticsSample,
    PolarCoordinatesEffect,
    PolarSample,
    RippleEffect,
    RippleSample,
    TurbulentDisplaceEffect,
    TwirlEffect,
    TwirlSample,
    WaveWarpEffect,
)
from clipflow.core.contracts.mask import Mask, MaskSample


class MaskEffect(Mask):
    kind: Literal["mask"] = "mask"


class OpacityEffect(Opacity):
    kind: Literal["opacity"] = "opacity"


class PythonEffect(BaseModel):
    """Reference a saved single-frame effect by immutable library revision."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["python"]
    id: str = Field(pattern=r"^python:[0-9a-f]{64}$")
    params: dict[str, JsonValue] = Field(default_factory=dict)
    _render: Callable | None = PrivateAttr(default=None)


@dataclass(frozen=True)
class PythonSample:
    effect: PythonEffect
    frame_count: int


PlainEffect = Union[
    PythonEffect,
    TransformEffect, MotionTileEffect, CameraShakeEffect, MaskEffect, BlurEffect,
    DirectionalBlurEffect, ZoomBlurEffect, SpinBlurEffect, SharpenEffect, CameraLensBlurEffect,
    CompoundBlurEffect, BoxBlurEffect, DisplacementEffect, TurbulentDisplaceEffect,
    WaveWarpEffect, TwirlEffect, BulgeEffect, RippleEffect, OpticsEffect,
    CornerPinEffect, BezierWarpEffect, PolarCoordinatesEffect, MeshWarpEffect,
    MirrorEffect, ChromaticAberrationEffect, LightRaysEffect, LightSweepEffect,
    GradientRampEffect, FourColorGradientEffect, GridEffect, CheckerboardEffect,
    ChromaticBlurEffect, EdgeGlowEffect, FindEdgesEffect, EmbossEffect, PixelSortEffect, ScanlinesEffect, CartoonEffect,
    LensFlareEffect, LightLeaksEffect, LightEffect, FractalNoise, OpacityEffect, PixelEffect,
]


class _Node(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str = Field(min_length=1, max_length=80, pattern=r"\S")


class ApplyNode(_Node):
    """Process the stack input or one earlier result."""

    kind: Literal["apply"] = "apply"
    source: str = "input"
    effect: Annotated[PlainEffect, Field(discriminator="kind")]

    @property
    def inputs(self) -> Tuple[str, ...]:
        return (self.source,)


class MergeNode(_Node):
    """Place the foreground over the background with independent opacity."""

    kind: Literal["merge"] = "merge"
    background: str
    foreground: str
    blend_mode: BlendMode = "normal"
    opacity: Strength = 1.0

    @property
    def inputs(self) -> Tuple[str, ...]:
        return self.background, self.foreground


GraphNode = Annotated[Union[ApplyNode, MergeNode], Field(discriminator="kind")]


class EffectGraph(BaseModel):
    """Evaluate ordered spatial nodes once per shutter pose. The last node is the output."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["effect_graph"] = "effect_graph"
    nodes: Tuple[GraphNode, ...] = Field(min_length=1, max_length=32)
    controllers: dict[ControlName, Animated] = Field(default_factory=dict, exclude_if=lambda v: not v)
    links: Tuple[ParameterLink, ...] = Field(default=(), exclude_if=lambda v: not v)

    def resolved_nodes(
        self, progress: float = 0.0, transform_progress: Optional[float] = None, *, frame_count: Optional[int] = None
    ) -> Tuple[GraphNode, ...]:
        """Return ordinary nodes with expressions sampled on each target clock."""
        return self._resolve(progress, transform_progress, frame_count)

    def _resolve(
        self, progress: Optional[float], transform_progress: Optional[float], frame_count: Optional[int]
    ) -> Tuple[GraphNode, ...]:
        if not self.links:
            return self.nodes
        nodes = {node.id: node for node in self.nodes}
        targets = set()
        for link in self.links:
            key = (link.node, link.parameter)
            if key in targets:
                raise ValueError(f"Duplicate parameter target: {key}")
            targets.add(key)
            if link.controller not in self.controllers or link.node not in nodes:
                raise ValueError(f"Unknown controller or node: {link.controller}, {link.node}")
            node = nodes[link.node]
            control = self.controllers[link.controller]
            target = node.effect if isinstance(node, ApplyNode) else node
            if not link.expression and (progress is None or not link.offset_frames):
                value = link.mapped(control)
            elif progress is None:
                value, other = link.limits(control)
                bind_parameter(target, link.parameter, other)
            else:
                clock = _sample_clock(target, progress, transform_progress)
                value = link.sample_expression(control, clock, frame_count=frame_count)
            bound = bind_parameter(target, link.parameter, value)
            nodes[link.node] = node.model_copy(update={"effect": bound}) if isinstance(node, ApplyNode) else bound
        return tuple(nodes.values())

    @model_validator(mode="after")
    def validate_links(self) -> "EffectGraph":
        seen = {"input"}
        used: set[str] = set()
        for node in self.nodes:
            if node.id in seen:
                raise ValueError(f"Duplicate or reserved graph ID: {node.id}")
            if not seen.issuperset(node.inputs):
                raise ValueError(f"{node.id} requires input or an earlier graph node.")
            if isinstance(node, ApplyNode) and isinstance(node.effect, DisplacementEffect) and node.effect.asset_path:
                raise ValueError("Graph displacement requires a procedural map.")
            seen.add(node.id)
            used.update(node.inputs)
        if seen - used != {self.nodes[-1].id}:
            raise ValueError("All graph nodes must contribute to the last node.")
        self._resolve(None, None, None)
        return self


@dataclass(frozen=True)
class GraphSample:
    """An effect graph with the progress at which one frame evaluates it."""

    graph: EffectGraph
    progress: float
    transform_progress: Optional[float]
    frame_count: Optional[int] = None


Effect = Annotated[Union[PlainEffect, EffectGraph], Field(discriminator="kind")]
LayerSample = Union[
    GraphSample,
    TransformSample, MotionTileSample, MaskSample, BlurSample, DirectionalBlurSample, ZoomBlurSample,
    SpinBlurSample, SharpenSample, CameraLensBlurSample, CompoundBlurSample, BoxBlurSample,
    DisplacementSample, TwirlSample, BulgeSample, RippleSample, OpticsSample,
    CornerPinSample, BezierWarpSample, PolarSample, MeshSample, MirrorSample, AberrationSample,
    PythonSample, PixelSample, StyleSample, GeneratorSample, FlareSample, LeakSample, RaySample, SweepSample, LightSample, NoiseSample, float,
]


def _sample_clock(effect, progress: float, transform_progress: Optional[float]) -> float:
    if isinstance(effect, (TransformEffect, MotionTileEffect, CameraShakeEffect)) and transform_progress is not None:
        return transform_progress
    return progress


def sample_leaf(
    effect: PlainEffect, progress: float, width: int, height: int, transform_progress: Optional[float],
    frame_count: int | None = None,
) -> LayerSample:
    """Use the same shutter clock for transforms in branches and sequential stacks."""
    if isinstance(effect, PythonEffect):
        if not frame_count:
            raise ValueError("Python effects require a frame count.")
        return PythonSample(effect, frame_count)
    if isinstance(effect, OpacityEffect):
        return effect.sample(progress)
    progress = _sample_clock(effect, progress, transform_progress)
    return effect.sample(progress, width=width, height=height)


class EffectStack(BaseModel):
    """Apply effects in order on a fixed canvas, preserving repeated operations.

    For motion blur, average the premultiplied results of complete passes over
    the same picture. Only transform progress varies between shutter samples.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    effects: Tuple[Effect, ...] = ()
    motion_blur: MotionBlur = MotionBlur()

    def sample(
        self, progress: float, *, width: int, height: int, transform_progress: Optional[float] = None,
        frame_count: Optional[int] = None,
    ) -> Tuple[LayerSample, ...]:
        """Evaluate one pass, optionally at a separate normalized shutter position."""
        check_canvas(width, height)
        check_progress(progress)
        if transform_progress is not None:
            check_progress(transform_progress)
        return tuple(
            GraphSample(effect, progress, transform_progress, frame_count)
            if isinstance(effect, EffectGraph)
            else sample_leaf(effect, progress, width, height, transform_progress, frame_count)
            for effect in self.effects
        )


class OperationWindow(BaseModel):
    """Limit one operation to [start, end) and mix its result within an optional mask."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    index: StrictInt = Field(ge=0)
    start: StrictInt = Field(default=0, ge=0)
    end: Optional[StrictInt] = Field(default=None, gt=0)
    enabled: StrictBool = True
    mix: Animated = 1.0
    mask: Optional[Mask] = None

    @model_validator(mode="after")
    def validate_window(self) -> "OperationWindow":
        if self.end is not None and self.end <= self.start:
            raise ValueError("Empty operation interval.")
        Opacity(value=self.mix)
        return self

    def active(self, frame: int, frames: int) -> bool:
        return self.enabled and self.start <= frame < (self.end or frames)


class WindowedStack(EffectStack):
    """Give selected operations independent clocks inside one shutter group."""

    windows: tuple[OperationWindow, ...]

    @model_validator(mode="after")
    def validate_windows(self) -> "WindowedStack":
        seen = set()
        for w in self.windows:
            if w.index >= len(self.effects) or w.index in seen:
                raise ValueError("Window indices must be unique and point to existing operations.")
            seen.add(w.index)
        return self
