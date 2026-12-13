"""Share project mask references across layer controls."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt


class LayerMask(BaseModel):
    """Reference a project mask by name, following its active version unless pinned."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mask_id: str = Field(min_length=1, pattern=r"\S")
    version: Optional[StrictInt] = Field(default=None, ge=1)
    invert: StrictBool = False

    time_space: Literal["composition", "source"] = Field(default="composition", exclude_if=lambda v: v == "composition")
