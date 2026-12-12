"""Ordered audio processing controls shared by mix plans and editors."""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from clipflow.contracts.scalar_curve import ScalarCurve

Frequency = Annotated[float, Field(gt=0, lt=24000)]


class PassFilter(BaseModel):
    """Use a fixed cutoff in Hz or keys spanning the entire track."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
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


class LowPass(PassFilter):
    """Attenuate frequencies above the cutoff and blend with the input."""

    kind: Literal["lowpass"] = "lowpass"


class HighPass(PassFilter):
    """Attenuate frequencies below the cutoff and blend with the input."""

    kind: Literal["highpass"] = "highpass"


class ParametricEQ(BaseModel):
    """Boost or cut one band around a center frequency in Hz. Higher Q narrows the band."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["parametric_eq"]
    enabled: bool = True
    frequency_hz: Frequency
    gain_db: float = Field(ge=-24, le=24)
    q: float = Field(default=1, ge=0.1, le=30)
    mix: float = Field(default=1, ge=0, le=1)


AudioEffect = Union[LowPass, HighPass, ParametricEQ]
