"""Ordered audio processing controls shared by mix plans and editors."""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from clipflow.contracts.scalar_curve import ScalarCurve

Frequency = Annotated[float, Field(gt=0, lt=24000)]


class LowPass(BaseModel):
    """Attenuate frequencies above the cutoff and blend with the input."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["lowpass"] = "lowpass"
    enabled: bool = True
    cutoff_hz: Union[Frequency, ScalarCurve]
    mix: float = Field(default=1, ge=0, le=1)

    @field_validator("cutoff_hz")
    @classmethod
    def valid_cutoff(cls, value: Union[float, ScalarCurve]) -> Union[float, ScalarCurve]:
        if isinstance(value, ScalarCurve):
            for key in value.keys:
                for point in (key, key.incoming, key.outgoing):
                    if point is not None and not 0 < point.value < 24000:
                        raise ValueError("Cutoff keys and handles must be between 0 and 24000 Hz, exclusive.")
        return value
