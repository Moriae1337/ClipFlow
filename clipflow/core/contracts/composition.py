"""Describe an ordered visual composition on a shared output frame grid."""

from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from clipflow.core.contracts.layer import VisualLayer


class Composition(BaseModel):
    """Place independent visual layers on a constant-rate canvas.

    :ivar layers: Ordered from the bottom layer to the top, including disabled layers.
    :ivar duration_frames: Exclusive end of the zero-based output interval.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal["clipflow.composition/1"] = "clipflow.composition/1"
    id: str = Field(min_length=1, pattern=r"\S")
    width: StrictInt = Field(gt=0)
    height: StrictInt = Field(gt=0)
    fps_num: StrictInt = Field(gt=0)
    fps_den: StrictInt = Field(default=1, gt=0)
    duration_frames: StrictInt = Field(gt=0)
    layers: tuple[VisualLayer, ...] = ()

    @property
    def fps(self) -> Fraction:
        return Fraction(self.fps_num, self.fps_den)

    def walk(self):
        """Yield groups and descendants in depth-first order."""

        def visit(layers):
            for layer in layers:
                yield layer
                yield from visit(layer.children)

        yield from visit(self.layers)

    @model_validator(mode="after")
    def check_layers(self) -> "Composition":
        """Require unique layer IDs and placements within the canvas timeline."""
        seen = set()

        def check(layers):
            siblings = {layer.id: layer for layer in layers}
            graph = TopologicalSorter()
            for layer in layers:
                if layer.id in seen:
                    raise ValueError(f"Duplicate layer ID: {layer.id}")
                seen.add(layer.id)
                if layer.start_frame + layer.duration_frames > self.duration_frames:
                    raise ValueError(f"Layer {layer.id} extends beyond the composition.")
                if layer.children:
                    check(layer.children)
                if layer.track_matte is not None:
                    source = layer.track_matte.layer_id
                    if source not in siblings:
                        raise ValueError(f"Unknown matte layer: {source}")
                    if siblings[source].adjustment:
                        raise ValueError("Adjustment layers cannot supply mattes.")
                    graph.add(layer.id, source)
            try:
                graph.prepare()
            except CycleError as exc:
                raise ValueError("Cycle in layer mattes: " + " -> ".join(exc.args[1])) from exc

        check(self.layers)
        return self

    def active_layers(self, frame: int) -> tuple[VisualLayer, ...]:
        """Return enabled layers in stacking order at an absolute output frame."""
        if type(frame) is not int or not 0 <= frame < self.duration_frames:
            raise ValueError("Expected a frame index inside the composition.")
        return tuple(layer for layer in self.layers if layer.is_active(frame))
