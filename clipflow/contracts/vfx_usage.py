"""Describe how a visual treatment can be placed independently of its storage format."""

from dataclasses import dataclass
from typing import Literal

Placement = Literal["shot", "transition", "overlay"]
Requirement = Literal["frame", "second_frame", "frame_history", "cut_frame", "overlay", "mask", "external_assets"]


@dataclass(frozen=True)
class VFXUsage:
    """Describe supported placements and inputs common to every advertised placement."""

    engine: str = "native"
    placements: tuple[Placement, ...] = ("shot",)
    requires: tuple[Requirement, ...] = ("frame",)
