"""Describe a regular mesh with sparse animated interior offsets."""

from dataclasses import dataclass
from typing import Literal, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, check_progress, resolve

Point = Tuple[float, float]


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
