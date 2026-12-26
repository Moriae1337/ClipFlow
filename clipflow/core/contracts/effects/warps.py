"""Deform a layer: pins, meshes, displacement maps, waves and radial warps."""

from dataclasses import dataclass
from math import cos, radians, sin
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core.contracts.effects.effect_sampling import (
    Animated,
    Bounded,
    check_canvas,
    check_progress,
    resolve,
)
from clipflow.core.contracts.effects.fractal_noise import FractalNoise, NoiseSample
from clipflow.core.contracts.effects.transform import TileMode

Point = Tuple[float, float]
Quad = Tuple[Point, Point, Point, Point]


class PinPoint(Bounded):
    """Locate a canvas point with independently animated axes."""

    x: Animated
    y: Animated
    limits = {"x": (-4, 5), "y": (-4, 5)}

    def sample(self, progress: float) -> Point:
        """Validate the interpolated point including Bézier overshoot."""
        return self.at("x", progress), self.at("y", progress)


@dataclass(frozen=True)
class CornerPinSample:
    """Store pixel-edge destinations clockwise from top left."""

    corners: Quad


class CornerPinEffect(BaseModel):
    """Map the entire layer onto a convex clockwise quadrilateral."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["corner_pin"] = "corner_pin"
    top_left: PinPoint = PinPoint(x=0, y=0)
    top_right: PinPoint = PinPoint(x=1, y=0)
    bottom_right: PinPoint = PinPoint(x=1, y=1)
    bottom_left: PinPoint = PinPoint(x=0, y=1)

    def _quad(self, progress: float) -> Quad:
        points = (
            self.top_left.sample(progress),
            self.top_right.sample(progress),
            self.bottom_right.sample(progress),
            self.bottom_left.sample(progress),
        )
        for i, (x, y) in enumerate(points):
            ax, ay = points[i - 1]
            bx, by = points[(i + 1) % 4]
            if (x - ax) * (by - y) - (y - ay) * (bx - x) <= 1e-6:
                raise ValueError("Corner pin requires a convex clockwise quad without collapsed edges.")
        return points

    @model_validator(mode="after")
    def validate_endpoints(self) -> "CornerPinEffect":
        self._quad(0.0)
        self._quad(1.0)
        return self

    def sample(self, progress: float, *, width: int, height: int) -> CornerPinSample:
        """Convert normalized edges into pixel-center coordinates at this frame."""
        check_canvas(width, height)
        a, b, c, d = ((x * width - 0.5, y * height - 0.5) for x, y in self._quad(progress))
        return CornerPinSample((a, b, c, d))


Handles = Tuple[PinPoint, PinPoint]
Pair = Tuple[Point, Point]
_ZERO = PinPoint(x=0, y=0)


@dataclass(frozen=True)
class BezierWarpSample:
    """Store normalized handle offsets from straight edges at one and two thirds."""

    top: Pair
    bottom: Pair
    left: Pair
    right: Pair


def _bound(a: Pair, b: Pair, axis: int) -> float:
    """Bound both partial derivatives of a linearly blended pair of cubic offsets."""
    slopes = max(max(abs(p[axis]), abs(q[axis] - p[axis]), abs(q[axis])) for p, q in (a, b))
    gap = max(abs(p[axis] - q[axis]) for p, q in zip(a, b))
    return 3 * slopes + 0.75 * gap


class BezierWarpEffect(BaseModel):
    """Bend edges via normalized cubic handle offsets while keeping corners fixed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["bezier_warp"] = "bezier_warp"
    top: Handles = (_ZERO, _ZERO)
    bottom: Handles = (_ZERO, _ZERO)
    left: Handles = (_ZERO, _ZERO)
    right: Handles = (_ZERO, _ZERO)

    @model_validator(mode="after")
    def validate_endpoints(self) -> "BezierWarpEffect":
        self.sample(0, width=1, height=1)
        self.sample(1, width=1, height=1)
        return self

    def sample(self, progress: float, *, width: int, height: int) -> BezierWarpSample:
        """Require a contraction for the inverse map at each sampled frame."""
        check_canvas(width, height)

        def pair(handles: Handles) -> Pair:
            return handles[0].sample(progress), handles[1].sample(progress)

        s = BezierWarpSample(pair(self.top), pair(self.bottom), pair(self.left), pair(self.right))
        for axis in (0, 1):
            if _bound(s.top, s.bottom, axis) + _bound(s.left, s.right, axis) > 0.85:
                raise ValueError("Bézier warp exceeds the safe slope bound. Reduce handle offsets.")
        return s


class MeshPoint(BaseModel):
    """Offset a zero-based interior node by fractions of canvas width and height."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    row: int = Field(strict=True, ge=1, le=15)
    column: int = Field(strict=True, ge=1, le=15)
    dx: Animated = 0.0
    dy: Animated = 0.0


@dataclass(frozen=True)
class MeshSample:
    """Store normalized destination nodes in row-major order."""

    nodes: Tuple[Tuple[Point, ...], ...]
    identity: bool
    interpolation: Literal["bilinear", "smooth"] = "bilinear"


def _check_smooth_cell(quad: Tuple[Point, ...], nx: int, ny: int) -> None:
    """Bound the forward Jacobian over the entire cell, including between nodes."""
    a, b, c, d = quad
    # The determinant is affine in each column. Each column lies in the
    # triangle spanned by identity and the two edge slopes at maximum gain 1.5.
    horizontal = [(1.0, 0.0)]
    vertical = [(0.0, 1.0)]
    for p, q in ((a, b), (d, c)):
        horizontal.append((1.5 * nx * (q[0] - p[0]) - 0.5, 1.5 * ny * (q[1] - p[1])))
    for p, q in ((a, d), (b, c)):
        vertical.append((1.5 * nx * (q[0] - p[0]), 1.5 * ny * (q[1] - p[1]) - 0.5))
    if any(x * v - y * u <= 1e-5 for x, y in horizontal for u, v in vertical):
        raise ValueError("Unsafe smooth mesh cell. Reduce offsets or use bilinear interpolation.")


class MeshWarpEffect(BaseModel):
    """Move interior nodes of a bilinear grid with a fixed perimeter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["mesh_warp"] = "mesh_warp"
    rows: int = Field(default=5, strict=True, ge=3, le=17)
    columns: int = Field(default=5, strict=True, ge=3, le=17)
    interpolation: Literal["bilinear", "smooth"] = "bilinear"
    points: Tuple[MeshPoint, ...] = Field(default=(), max_length=225)

    @model_validator(mode="after")
    def validate_grid(self) -> "MeshWarpEffect":
        seen = set()
        for point in self.points:
            key = (point.row, point.column)
            if key in seen:
                raise ValueError("Duplicate mesh node.")
            if point.row >= self.rows - 1 or point.column >= self.columns - 1:
                raise ValueError("Only interior mesh nodes can move.")
            seen.add(key)
        self.sample(0, width=1, height=1)
        self.sample(1, width=1, height=1)
        return self

    def sample(self, progress: float, *, width: int, height: int) -> MeshSample:
        """Reject folded or near-collapsed cells at the sampled time."""
        check_canvas(width, height)
        check_progress(progress)
        nx, ny = self.columns - 1, self.rows - 1
        nodes = [[(i / nx, j / ny) for i in range(self.columns)] for j in range(self.rows)]
        identity = True
        for point in self.points:
            x, y = nodes[point.row][point.column]
            dx, dy = resolve(point.dx, progress), resolve(point.dy, progress)
            if not 0 < x + dx < 1 or not 0 < y + dy < 1:
                raise ValueError("Mesh node must stay inside the canvas.")
            if dx or dy:
                identity = False
                nodes[point.row][point.column] = (x + dx, y + dy)
        # The Jacobian determinant of a bilinear map is affine over each cell.
        for upper, lower in zip(nodes, nodes[1:]):
            for i in range(nx):
                quad = (upper[i], upper[i + 1], lower[i + 1], lower[i])
                if self.interpolation == "smooth":
                    _check_smooth_cell(quad, nx, ny)
                for k, (x, y) in enumerate(quad):
                    ax, ay = quad[k - 1]
                    bx, by = quad[(k + 1) % 4]
                    if (x - ax) * (by - y) - (y - ay) * (bx - x) <= 1e-5 / (nx * ny):
                        raise ValueError("Folded or collapsed mesh cell.")
        return MeshSample(tuple(tuple(row) for row in nodes), identity, self.interpolation)


PolarMode = Literal["wrap", "unwrap"]
PolarEdge = Literal["transparent", "mirror", "repeat"]


@dataclass(frozen=True)
class PolarSample:
    """Store pixel-center coordinates and clockwise rotation in turns."""

    mode: PolarMode
    amount: float
    radius_px: float
    rotation: float
    x_px: float
    y_px: float
    edge: PolarEdge


class PolarCoordinatesEffect(Bounded):
    """Wrap columns clockwise from the top or unwrap a disk into a strip."""

    kind: Literal["polar_coordinates"] = "polar_coordinates"
    mode: PolarMode = "wrap"
    amount: Animated = 1.0
    radius: Animated = 0.5
    rotation_deg: Animated = 0.0
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: PolarEdge = "transparent"
    limits = {
        "amount": (0, 1),
        "radius": (0.005, 8),
        "rotation_deg": (-36000, 36000),
        "center_x": (0, 1),
        "center_y": (0, 1),
    }

    def sample(self, progress: float, *, width: int, height: int) -> PolarSample:
        """Resolve curves and scale radius by the short side."""
        check_canvas(width, height)
        return PolarSample(
            self.mode,
            self.at("amount", progress),
            self.at("radius", progress) * min(width, height),
            (self.at("rotation_deg", progress) % 360) / 360,
            self.at("center_x", progress) * width - 0.5,
            self.at("center_y", progress) * height - 0.5,
            self.edge,
        )


MapChannel = Literal["red", "green", "blue", "luma"]
WaveShape = Literal["sine", "triangle", "square", "sawtooth"]


@dataclass(frozen=True)
class WaveSample:
    """Describe a traveling wave with a unit propagation vector and phase in cycles."""

    shape: WaveShape
    wavelength_px: float
    ux: float
    uy: float
    phase: float


class WaveWarpEffect(Bounded):
    """Move pixels perpendicular to a traveling wave anchored at the top-left pixel."""

    kind: Literal["wave_warp"] = "wave_warp"
    shape: WaveShape = "sine"
    amplitude: Animated = 0.02
    wavelength: Animated = 0.25
    direction_deg: Animated = 0.0
    phase: Animated = 0.0
    pin_edges: float = Field(default=0.0, strict=True, ge=0, le=0.5)
    edge: TileMode = "mirror"
    limits = {
        "amplitude": (-1, 1),
        "wavelength": (0.005, 8),
        "direction_deg": (-36000, 36000),
        "phase": (-10000, 10000),
    }

    def sample(self, progress: float, *, width: int, height: int) -> "DisplacementSample":
        """Convert short-side lengths to pixels and clockwise direction to canvas axes."""
        check_canvas(width, height)
        side = min(width, height)
        angle = radians(self.at("direction_deg", progress) % 360)
        ux, uy = round(cos(angle), 15), round(sin(angle), 15)
        amount = side * self.at("amplitude", progress)
        wave = WaveSample(self.shape, side * self.at("wavelength", progress), ux, uy, self.at("phase", progress) % 1)
        return DisplacementSample(
            asset_path=None,
            start_frame=0,
            x_px=-uy * amount,
            y_px=ux * amount,
            channel_x="red",
            channel_y="green",
            edge=self.edge,
            pin_px=side * self.pin_edges,
            wave=wave,
        )


@dataclass(frozen=True)
class DisplacementSample:
    """Store signed displacement limits in pixels and map decoding settings."""

    asset_path: Optional[str]
    start_frame: int
    x_px: float
    y_px: float
    channel_x: MapChannel
    channel_y: MapChannel
    edge: TileMode
    noise: Optional[NoiseSample] = None
    pin_px: float = 0.0
    wave: Optional[WaveSample] = None


class DisplacementEffect(Bounded):
    """Warp a layer with a PNG or frame-indexed video, using 128 as neutral."""

    kind: Literal["displacement_map"] = "displacement_map"
    asset_path: Optional[str] = Field(default=None, min_length=1)
    noise: Optional[FractalNoise] = None
    start_frame: int = Field(default=0, strict=True, ge=0)
    amount_x: Animated = 0.02
    amount_y: Animated = 0.02
    channel_x: MapChannel = "red"
    channel_y: MapChannel = "green"
    edge: TileMode = "mirror"
    limits = {"amount_x": (-1, 1), "amount_y": (-1, 1)}

    @model_validator(mode="after")
    def validate_source(self) -> "DisplacementEffect":
        if (self.asset_path is None) == (self.noise is None):
            raise ValueError("Choose exactly one displacement source: asset_path or noise.")
        if self.start_frame and (self.asset_path is None or self.asset_path.lower().endswith(".png")):
            raise ValueError("Only video displacement maps support a nonzero start_frame.")
        return self

    def sample(self, progress: float, *, width: int, height: int) -> DisplacementSample:
        """Convert signed short-side fractions to pixels after curve evaluation."""
        check_canvas(width, height)
        side = min(width, height)
        return DisplacementSample(
            self.asset_path, self.start_frame, side * self.at("amount_x", progress), side * self.at("amount_y", progress),
            self.channel_x, self.channel_y, self.edge,
            self.noise.sample(progress, width=width, height=height) if self.noise else None,
        )


class TurbulentDisplaceEffect(Bounded):
    """Warp selected axes with fractal noise and optionally anchor the canvas perimeter."""

    kind: Literal["turbulent_displace"] = "turbulent_displace"
    noise: FractalNoise = Field(default_factory=FractalNoise)
    amount: Animated = 0.02
    axis: Literal["both", "x", "y"] = "both"
    pin_edges: float = Field(default=0.0, strict=True, ge=0, le=0.5)
    edge: TileMode = "mirror"
    limits = {"amount": (-1, 1)}

    def sample(self, progress: float, *, width: int, height: int) -> DisplacementSample:
        """Convert amplitude and border fade width from short-side fractions to pixels."""
        check_canvas(width, height)
        side = min(width, height)
        amount = side * self.at("amount", progress)
        return DisplacementSample(
            asset_path=None,
            start_frame=0,
            x_px=0 if self.axis == "y" else amount,
            y_px=0 if self.axis == "x" else amount,
            channel_x="red",
            channel_y="green",
            edge=self.edge,
            noise=self.noise.sample(progress, width=width, height=height),
            pin_px=side * self.pin_edges,
        )


@dataclass(frozen=True)
class TwirlSample:
    """Store clockwise twist in degrees and pixel coordinates at pixel centers."""

    angle_deg: float
    radius_px: float
    x_px: float
    y_px: float
    falloff: float
    edge: TileMode


class TwirlEffect(Bounded):
    """Rotate pixels around a normalized pivot with a radial power falloff."""

    kind: Literal["twirl"] = "twirl"
    angle_deg: Animated = 90.0
    radius: Animated = 0.5
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    falloff: Animated = 1.5
    edge: TileMode = "mirror"
    limits = {
        "angle_deg": (-3600, 3600),
        "radius": (0, 8),
        "center_x": (0, 1),
        "center_y": (0, 1),
        "falloff": (0.25, 8),
    }

    def sample(self, progress: float, *, width: int, height: int) -> TwirlSample:
        """Use the same pixel-center convention as spin blur."""
        check_canvas(width, height)
        return TwirlSample(
            self.at("angle_deg", progress),
            self.at("radius", progress) * min(width, height),
            self.at("center_x", progress) * width - 0.5,
            self.at("center_y", progress) * height - 0.5,
            self.at("falloff", progress),
            self.edge,
        )


@dataclass(frozen=True)
class BulgeSample:
    """Store signed radial strength and pixel coordinates at pixel centers."""

    strength: float
    radius_px: float
    x_px: float
    y_px: float
    edge: TileMode


class BulgeEffect(Bounded):
    """Magnify or pinch the interior of a disk with a smooth edge."""

    kind: Literal["bulge"] = "bulge"
    strength: Animated = 0.4
    radius: Animated = 0.5
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: TileMode = "mirror"
    limits = {
        "strength": (-0.95, 0.95),
        "radius": (0, 8),
        "center_x": (0, 1),
        "center_y": (0, 1),
    }

    def sample(self, progress: float, *, width: int, height: int) -> BulgeSample:
        """Use the same pixel-center convention as zoom blur."""
        check_canvas(width, height)
        return BulgeSample(
            self.at("strength", progress),
            self.at("radius", progress) * min(width, height),
            self.at("center_x", progress) * width - 0.5,
            self.at("center_y", progress) * height - 0.5,
            self.edge,
        )


@dataclass(frozen=True)
class RippleSample:
    """Store wave geometry in pixels and phase in cycles."""

    amplitude_px: float
    wavelength_px: float
    phase: float
    radius_px: float
    x_px: float
    y_px: float
    edge: TileMode


class RippleEffect(Bounded):
    """Displace pixels along radial rays with a traveling sinusoid."""

    kind: Literal["ripple"] = "ripple"
    amplitude: Animated = 0.015
    wavelength: Animated = 0.2
    phase: Animated = 0.0
    radius: Animated = 0.5
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: TileMode = "mirror"
    limits = {
        "amplitude": (-1, 1),
        "wavelength": (0.005, 8),
        "phase": (-10000, 10000),
        "radius": (0, 8),
        "center_x": (0, 1),
        "center_y": (0, 1),
    }

    def sample(self, progress: float, *, width: int, height: int) -> RippleSample:
        """Use the same pixel-center convention as zoom blur."""
        check_canvas(width, height)
        return RippleSample(
            self.at("amplitude", progress) * min(width, height),
            self.at("wavelength", progress) * min(width, height),
            self.at("phase", progress) % 1,
            self.at("radius", progress) * min(width, height),
            self.at("center_x", progress) * width - 0.5,
            self.at("center_y", progress) * height - 0.5,
            self.edge,
        )


@dataclass(frozen=True)
class OpticsSample:
    """Store a sampled field of view, scale compensation and pivot in pixels."""

    mode: Literal["fisheye", "reverse"]
    fov_deg: float
    compensation: float
    x_px: float
    y_px: float
    edge: TileMode


class OpticsEffect(Bounded):
    """Apply an equidistant fisheye projection or its inverse."""

    kind: Literal["optics_compensation"] = "optics_compensation"
    mode: Literal["fisheye", "reverse"] = "fisheye"
    fov_deg: Animated = 75.0
    compensation: Animated = 1.0
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: TileMode = "mirror"
    limits = {
        "fov_deg": (0, 160),
        "compensation": (0, 1),
        "center_x": (0, 1),
        "center_y": (0, 1),
    }

    def sample(self, progress: float, *, width: int, height: int) -> OpticsSample:
        """Use the same pixel-center convention as zoom blur."""
        check_canvas(width, height)
        return OpticsSample(
            self.mode,
            self.at("fov_deg", progress),
            self.at("compensation", progress),
            self.at("center_x", progress) * width - 0.5,
            self.at("center_y", progress) * height - 0.5,
            self.edge,
        )


@dataclass(frozen=True)
class MirrorSample:
    """Store reflection direction, blend amount and pivot in pixel coordinates."""

    angle_deg: float
    amount: float
    x_px: float
    y_px: float
    edge: TileMode


class MirrorEffect(Bounded):
    """Reflect the source half-plane along a clockwise normal from screen right."""

    kind: Literal["mirror"] = "mirror"
    angle_deg: Animated = 0.0
    amount: Animated = 1.0
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    edge: TileMode = "mirror"
    limits = {
        "angle_deg": (-36000, 36000),
        "amount": (0, 1),
        "center_x": (0, 1),
        "center_y": (0, 1),
    }

    def sample(self, progress: float, *, width: int, height: int) -> MirrorSample:
        """Resolve the line pivot and controls at the current layer time."""
        check_canvas(width, height)
        return MirrorSample(
            self.at("angle_deg", progress),
            self.at("amount", progress),
            self.at("center_x", progress) * width - 0.5,
            self.at("center_y", progress) * height - 0.5,
            self.edge,
        )
