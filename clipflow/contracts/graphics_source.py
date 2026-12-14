"""Describe editable graphics independently of the rendering engine."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictInt


class GraphicsSource(BaseModel):
    """Describe one editable graphics revision and its rendered media."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    version: Literal["clipflow.graphics/1"] = "clipflow.graphics/1"

    id: str = Field(min_length=1, pattern=r"\S")
    revision: StrictInt = Field(ge=1)

    engine: str = Field(min_length=1, pattern=r"\S")
    engine_version: str = Field(min_length=1, pattern=r"\S")

    entrypoint: str = Field(min_length=1, pattern=r"\S")
    assets: tuple[str, ...] = ()
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    width: StrictInt = Field(gt=0)
    height: StrictInt = Field(gt=0)
    fps_num: StrictInt = Field(gt=0)
    fps_den: StrictInt = Field(default=1, gt=0)
    duration_frames: StrictInt = Field(gt=0)

    alpha_mode: Literal["straight", "premultiplied", "opaque"]
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
