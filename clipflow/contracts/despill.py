"""Describe optional color spill removal on a visual layer."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from clipflow.contracts.compositing import Strength
from clipflow.contracts.layer_mask import LayerMask


class Despill(BaseModel):
    """Suppress excess screen color globally or near the object's alpha boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    screen: Literal["green", "blue"] = "green"
    strength: Strength = 1.0
    scope: Literal["global", "edge"] = "edge"
    edge_width_px: StrictInt = Field(default=4, ge=1, le=255)
    protection_mask: Optional[LayerMask] = None
