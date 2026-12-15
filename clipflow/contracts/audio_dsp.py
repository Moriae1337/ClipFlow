"""Bounded feed-forward signal graphs for short sound effects."""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Node(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    source: int = Field(ge=0, le=15)


class Binary(_Node):
    op: Literal["add", "multiply"]
    other: int = Field(ge=0, le=15)


class Scale(_Node):
    op: Literal["scale"]
    factor: float = Field(ge=-8, le=8)


class Window(_Node):
    op: Literal["delay", "mean"]
    frames: int = Field(ge=1, le=4096)


class Absolute(_Node):
    op: Literal["abs"]


Node = Annotated[Union[Binary, Scale, Window, Absolute], Field(discriminator="op")]


class AudioDSP(BaseModel):
    """Read input 0 and earlier nodes by number, starting at 1. The last node is the output."""

    model_config = ConfigDict(extra="forbid", strict=True)
    format: Literal["clipflow.audio-dsp/1"]
    nodes: list[Node] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def check_order(self):
        for index, node in enumerate(self.nodes, 1):
            if node.source >= index or (isinstance(node, Binary) and node.other >= index):
                raise ValueError(f"Node {index} must read input 0 or earlier nodes.")
        return self
