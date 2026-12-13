"""Share project mask references across layer controls."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_serializer


class LayerMask(BaseModel):
    """Reference a project mask by name, following its active version unless pinned."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mask_id: str = Field(min_length=1, pattern=r"\S")
    version: Optional[StrictInt] = Field(default=None, ge=1)
    invert: StrictBool = False

    time_space: Literal["composition", "source"] = "composition"

    @model_serializer(mode="wrap")
    def serialize_mask(self, handler):
        """Keep composition-clock references byte-compatible with earlier recipes."""
        data = handler(self)
        if self.time_space == "composition":
            data.pop("time_space", None)
        return data
