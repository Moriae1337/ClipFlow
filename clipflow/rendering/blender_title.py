"""Define editable parameters for a Blender title scene."""

from pydantic import BaseModel, ConfigDict, Field, StrictInt


class BlenderTitleParameters(BaseModel):
    """Describe an editable 3D title and its particle field."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )

    text: str = Field(min_length=1, pattern=r"\S")
    extrusion: float = Field(default=0.18, ge=0)
    bevel: float = Field(default=0.025, ge=0)
    color: str = Field(
        default="#FFD700",
        pattern=r"^#[0-9A-Fa-f]{6}$",
    )
    particle_count: StrictInt = Field(default=1500, ge=0)
    seed: StrictInt = Field(default=42, ge=0)
