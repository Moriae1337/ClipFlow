"""Ordered audio processing controls shared by mix plans and editors."""

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from clipflow.core.contracts.scalar_curve import ScalarCurve, keep_within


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


class ShelfEQ(BaseModel):
    """Boost or cut frequencies below or above a transition frequency in Hz."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1)
    kind: Literal["low_shelf", "high_shelf"]
    enabled: bool = True
    frequency_hz: float = Field(ge=20, le=20000)
    gain_db: float = Field(default=0, ge=-24, le=24)
    slope: float = Field(default=1, ge=.1, le=1)
    mix: float = Field(default=1, ge=0, le=1)


class ParametricEQ(BaseModel):
    """Boost or cut one band around a center frequency in Hz. Higher Q narrows the band."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["parametric_eq"]
    enabled: bool = True
    frequency_hz: Union[Frequency, ScalarCurve]
    gain_db: Union[Annotated[float, Field(ge=-24, le=24)], ScalarCurve]
    q: Union[Annotated[float, Field(ge=0.1, le=30)], ScalarCurve] = 1
    mix: float = Field(default=1, ge=0, le=1)

    @field_validator("frequency_hz", "gain_db", "q")
    @classmethod
    def valid_curve(cls, value: Union[float, ScalarCurve], info: ValidationInfo) -> Union[float, ScalarCurve]:
        if isinstance(value, ScalarCurve):
            for key in value.keys:
                for point in (key, key.incoming, key.outgoing):
                    if point is None:
                        continue
                    v = point.value
                    if ((info.field_name == "frequency_hz" and not 0 < v < 24000)
                            or (info.field_name == "gain_db" and not -24 <= v <= 24)
                            or (info.field_name == "q" and not .1 <= v <= 30)):
                        raise ValueError(f"EQ {info.field_name} key or handle outside the allowed range.")
        return value


class DownwardDynamics(BaseModel):
    """Attenuate quiet passages below a linked stereo RMS threshold in dBFS."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1)
    enabled: bool = True
    threshold_db: float = Field(default=-30, ge=-90, le=0)
    range_db: float = Field(default=30, ge=0, le=90)
    attack_ms: float = Field(default=2, ge=.01, le=2000)
    release_ms: float = Field(default=180, ge=.01, le=9000)
    mix: float = Field(default=1, ge=0, le=1)


class Expander(DownwardDynamics):
    """Reduce quiet sounds with the FFmpeg agate RMS ratio, capped at range_db attenuation."""

    kind: Literal["expander"]
    ratio: float = Field(default=2, ge=1, le=100)


class NoiseGate(DownwardDynamics):
    """Suppress pauses with a high FFmpeg agate RMS ratio, capped at range_db attenuation."""

    kind: Literal["noise_gate"]
    ratio: float = Field(default=20, ge=1, le=100)


class DeEsser(BaseModel):
    """Reduce high-band energy above a stereo-linked RMS threshold in dBFS."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1)
    kind: Literal["deesser"]
    enabled: bool = True
    frequency_hz: float = Field(default=5000, ge=2000, le=12000)
    threshold_db: float = Field(default=-36, ge=-80, le=0)
    reduction_db: float = Field(default=7, ge=0, le=24)
    mix: float = Field(default=1, ge=0, le=1)


class Compressor(BaseModel):
    """Reduce peaks above a dBFS threshold using one gain envelope for both channels."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["compressor"]
    enabled: bool = True
    threshold_db: float = Field(default=-24, ge=-60, le=0)
    ratio: float = Field(default=4, ge=1, le=20)
    attack_ms: float = Field(default=2, ge=.01, le=2000)
    release_ms: float = Field(default=120, ge=.01, le=9000)
    makeup_db: float = Field(default=0, ge=0, le=36)
    sidechain_track: Optional[str] = Field(
        default=None, min_length=1, description="Track name controlling compression after its effects and gain."
    )
    mix: float = Field(default=1, ge=0, le=1)


class Reverb(BaseModel):
    """Blend synthetic stereo reflections into a track within the timeline duration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["reverb"]
    enabled: bool = True
    decay_s: float = Field(default=1.5, ge=0.1, le=12)
    pre_delay_ms: float = Field(default=20, ge=0, le=500)
    damping_hz: Frequency = 6000
    mix: float = Field(default=0.25, ge=0, le=1)


class Delay(BaseModel):
    """Repeat a track at a fixed delay_ms or every beats at a constant bpm."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["delay"]
    enabled: bool = True
    delay_ms: Optional[float] = Field(default=None, ge=1, le=60000)
    bpm: Optional[float] = Field(default=None, ge=1, le=1000)
    beats: Optional[float] = Field(default=None, ge=1 / 32, le=16)
    repeats: int = Field(default=4, ge=1, le=32, strict=True)
    feedback: float = Field(default=0.58, ge=0, le=1)
    mix: float = Field(default=0.35, ge=0, le=1)

    @model_validator(mode="after")
    def timing(self):
        if self.delay_ms is None:
            if self.bpm is None or self.beats is None:
                raise ValueError("Provide delay_ms or both bpm and beats.")
        elif self.bpm is not None or self.beats is not None:
            raise ValueError("Use either delay_ms or beat timing, never both.")
        return self


class Modulation(BaseModel):
    """Trim the processed signal in dB before blending it with the original track."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1)
    enabled: bool = True
    output_db: float = Field(default=0, ge=-24, le=12)
    mix: Union[Annotated[float, Field(ge=0, le=1)], ScalarCurve] = 1

    @field_validator("mix")
    @classmethod
    def valid_mix(cls, value: Union[float, ScalarCurve]) -> Union[float, ScalarCurve]:
        return keep_within("mix", value, 0, 1)


class Doppler(Modulation):
    """Simulate a straight flyby with closest audible passage at timeline time at_s."""

    kind: Literal["doppler"]
    at_s: float = Field(ge=0)
    speed_mps: float = Field(default=60, ge=1, le=150)
    distance_m: float = Field(default=10, ge=.5, le=500)
    direction: Literal["left_to_right", "right_to_left"] = "left_to_right"
    pan_amount: float = Field(default=.9, ge=0, le=1)


class FrequencyShifter(Modulation):
    """Shift spectral components by a fixed signed offset in Hz."""

    kind: Literal["frequency_shifter"]
    shift_hz: float = Field(default=0, ge=-2000, le=2000)


class RingModulation(Modulation):
    """Multiply both channels by a cosine at a fixed carrier frequency in Hz."""

    kind: Literal["ring_modulation"]
    carrier_hz: float = Field(default=110, ge=1, le=2000)


class Vibrato(Modulation):
    """Oscillate pitch at speed_hz with peak frequency deviation in percent at full mix."""

    kind: Literal["vibrato"]
    speed_hz: float = Field(default=5, ge=.5, le=12)
    depth_pct: float = Field(default=1.5, ge=0, le=20)


class Tremolo(Modulation):
    """Pulse track gain at speed_hz or every beats at fixed bpm, peaking at peak_at_s on the timeline."""

    kind: Literal["tremolo"]
    speed_hz: Optional[float] = Field(default=None, ge=.1, le=40)
    bpm: Optional[float] = Field(default=None, ge=1, le=400)
    beats: Optional[float] = Field(default=None, ge=1 / 32, le=16)
    peak_at_s: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def timing(self):
        if self.speed_hz is None:
            if self.bpm is None or self.beats is None:
                raise ValueError("Provide speed_hz or both bpm and beats.")
        elif self.bpm is not None or self.beats is not None:
            raise ValueError("Use either speed_hz or beat timing, never both.")
        return self


class Phaser(Modulation):
    """Apply a sinusoidal phaser sweep at a fixed rate in Hz."""

    kind: Literal["phaser"]
    speed_hz: float = Field(default=.65, ge=.1, le=2)
    delay_ms: float = Field(default=2.5, ge=.1, le=5)
    feedback: float = Field(default=.65, ge=0, le=.95)


class Flanger(Modulation):
    """Sweep a stereo delay over depth_ms with signed feedback."""

    kind: Literal["flanger"]
    speed_hz: float = Field(default=.65, ge=.1, le=10)
    delay_ms: float = Field(default=.5, ge=0, le=30)
    depth_ms: float = Field(default=5, ge=0, le=10)
    feedback: float = Field(default=.55, ge=-.95, le=.95)


class ChorusVoice(BaseModel):
    """Modulate one delayed stereo copy around delay_ms with linear gain."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    delay_ms: float = Field(ge=1, le=100)
    depth_ms: float = Field(ge=0, le=15)
    speed_hz: float = Field(ge=.1, le=5)
    gain: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def valid_delay(self):
        if self.depth_ms >= self.delay_ms:
            raise ValueError("Chorus depth_ms must be less than delay_ms.")
        return self


class Chorus(Modulation):
    """Blend up to eight modulated copies with the track using normalized mix keys."""

    kind: Literal["chorus"]
    voices: list[ChorusVoice] = Field(min_length=1, max_length=8)


class Bitcrusher(BaseModel):
    """Quantize stereo samples and hold each pair for hold_samples frames at 48 kHz."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1)
    kind: Literal["bitcrusher"]
    enabled: bool = True
    bits: int = Field(default=8, ge=2, le=24, strict=True)
    hold_samples: int = Field(default=4, ge=1, le=128, strict=True)
    mix: Union[Annotated[float, Field(ge=0, le=1)], ScalarCurve] = 1

    @field_validator("mix")
    @classmethod
    def valid_mix(cls, value: Union[float, ScalarCurve]) -> Union[float, ScalarCurve]:
        return keep_within("mix", value, 0, 1)


class Drive(BaseModel):
    """Shape peaks with soft saturation or hard distortion, then trim the wet signal."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["saturation", "distortion"]
    enabled: bool = True
    drive_db: Union[Annotated[float, Field(ge=0, le=48)], ScalarCurve] = 12
    output_db: Union[Annotated[float, Field(ge=-60, le=12)], ScalarCurve] = -12
    mix: Union[Annotated[float, Field(ge=0, le=1)], ScalarCurve] = 1

    @field_validator("drive_db", "output_db", "mix")
    @classmethod
    def valid_curve(cls, value: Union[float, ScalarCurve], info: ValidationInfo) -> Union[float, ScalarCurve]:
        if isinstance(value, ScalarCurve):
            low, high = {"drive_db": (0, 48), "output_db": (-60, 12), "mix": (0, 1)}[str(info.field_name)]
            for key in value.keys:
                for point in (key, key.incoming, key.outgoing):
                    if point is not None and not low <= point.value <= high:
                        raise ValueError(f"{info.field_name} keys and handles must be within [{low}, {high}].")
        return value


class StereoWidth(BaseModel):
    """Scale stereo differences across the track from mono (0) through original (1) to double (2)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["stereo_width"]
    enabled: bool = True
    width: Union[Annotated[float, Field(ge=0, le=2)], ScalarCurve] = 1
    mix: float = Field(default=1, ge=0, le=1)

    @field_validator("width")
    @classmethod
    def valid_width(cls, value: Union[float, ScalarCurve]) -> Union[float, ScalarCurve]:
        return keep_within("width", value, 0, 2)


class TapeStop(BaseModel):
    """Slow a track to silence, then resume at its original timeline position in seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["tape_stop"]
    enabled: bool = True
    start_s: float = Field(ge=0)
    duration_s: float = Field(ge=.01)
    resume_s: float = Field(gt=0)
    speed: Optional[ScalarCurve] = None
    mix: float = Field(default=1, ge=0, le=1)

    @model_validator(mode="after")
    def validate_stop(self):
        if self.start_s + self.duration_s > self.resume_s + 1e-9:
            raise ValueError("Tape stop must finish before or at resume_s.")
        if self.speed is not None:
            keys = self.speed.keys
            if keys[0].value != 1 or keys[-1].value != 0:
                raise ValueError("Tape speed must start at 1 and end at 0.")
            keep_within("speed", self.speed, 0, 1)
        return self


class Stutter(BaseModel):
    """Replay one track fragment in beat slots, optionally changing playback pitch per hit."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["stutter"]
    enabled: bool = True
    start_s: float = Field(ge=0)
    bpm: float = Field(ge=1, le=400)
    pattern_beats: list[Annotated[float, Field(ge=1 / 32, le=16)]] = Field(min_length=1, max_length=128)
    semitones: Optional[list[Annotated[float, Field(ge=-12, le=12)]]] = None
    gate: float = Field(default=.78, ge=.05, le=1)
    mix: float = Field(default=1, ge=0, le=1)

    @model_validator(mode="after")
    def matching_notes(self):
        if self.semitones is not None and len(self.semitones) != len(self.pattern_beats):
            raise ValueError("Provide one semitone offset per stutter hit.")
        return self


def delay_seconds(delay_ms: Optional[float], bpm: Optional[float], beats: Optional[float]) -> float:
    """Return the interval of an effect timed by `delay_ms` or, without it, by `beats` at `bpm`."""
    if delay_ms is not None:
        return delay_ms / 1000
    assert bpm is not None and beats is not None, "The models require one of the two timings."
    return 60 * beats / bpm


class ReverseDelay(BaseModel):
    """Add reversed copies of a track fragment before its timeline anchor in seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["reverse_delay"]
    enabled: bool = True
    at_s: float = Field(ge=0)
    source_s: float = Field(default=.24, ge=.01, le=12)
    delay_ms: Optional[float] = Field(default=None, ge=1, le=60000)
    bpm: Optional[float] = Field(default=None, ge=1, le=400)
    beats: Optional[float] = Field(default=None, ge=1 / 32, le=16)
    repeats: int = Field(default=4, ge=1, le=32, strict=True)
    feedback: float = Field(default=.68, ge=0, le=1)
    mix: float = Field(default=.8, ge=0, le=1)

    @property
    def interval_s(self) -> float:
        return delay_seconds(self.delay_ms, self.bpm, self.beats)

    @property
    def count(self) -> int:
        return self.repeats if self.feedback else 1

    @model_validator(mode="after")
    def timing(self):
        if self.delay_ms is None:
            if self.bpm is None or self.beats is None:
                raise ValueError("Provide delay_ms or both bpm and beats.")
        elif self.bpm is not None or self.beats is not None:
            raise ValueError("Use either delay_ms or beat timing, never both.")
        if self.count > 1 and self.source_s > self.interval_s + 1e-9:
            raise ValueError("Reverse delay repeats cannot overlap.")
        if self.source_s + (self.count - 1) * self.interval_s > self.at_s + 1e-9:
            raise ValueError("Reverse delay needs more time before the anchor.")
        return self


class ReverseReverb(BaseModel):
    """Add a reversed reflection before at_s using source_s seconds from that track time."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    kind: Literal["reverse_reverb"]
    enabled: bool = True
    at_s: float = Field(ge=0)
    lead_s: float = Field(default=1.5, ge=.1, le=12)
    source_s: float = Field(default=.32, ge=.001, le=12)
    damping_hz: Frequency = 4800
    mix: float = Field(default=.9, ge=0, le=1)


AudioEffect = Union[
    LowPass, HighPass, ParametricEQ, Compressor, Reverb, Delay, Drive, StereoWidth, TapeStop, Stutter,
    ReverseReverb, Bitcrusher, Phaser, Flanger, Chorus, Tremolo, Vibrato, RingModulation, FrequencyShifter, Doppler,
    ReverseDelay, DeEsser, Expander, NoiseGate, ShelfEQ,
]
