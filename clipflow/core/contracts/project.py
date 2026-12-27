"""Portable edit envelope. Layer windows are half-open on the output frame clock."""

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from clipflow.core.contracts.layer import VisualLayer
from clipflow.core.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.core.contracts.sound.audio_timeline import AudioLock, AudioTimeline

MAX_WAIT_SECONDS = 120
WaitSeconds = Annotated[float, Field(ge=0, le=MAX_WAIT_SECONDS)]


class ReviewPolicy(BaseModel):
    """Use 8-bit luma units for image differences and seconds for durations."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)
    black_luma: float = Field(default=4.0, ge=0, le=255)
    black_frames: int = Field(default=2, ge=1)
    still_mae: float = Field(default=0.3, ge=0, le=255)
    still_seconds: float = Field(default=0.5, gt=0, le=3600)
    match_mae: float = Field(default=6.0, ge=0, le=255)
    match_margin: float = Field(default=1.0, ge=0, le=255)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Adjustment(_Record):
    """Apply a static grade over a frame interval, in list order."""

    start: int = Field(default=0, ge=0)
    end: Optional[int] = Field(default=None, gt=0)
    contrast: float = Field(default=1, ge=0, le=3)
    brightness: float = Field(default=0, ge=-1, le=1)
    saturation: float = Field(default=1, ge=0, le=3)
    gamma: float = Field(default=1, ge=0.1, le=10)


class Marker(_Record):
    frame: int = Field(ge=0)
    label: str = Field(min_length=1)


class ProjectPlan(_Record):
    """Keep source edits on the music clock and finishing layers on the preview clock."""

    version: Literal[1] = 1
    edit: EditPlan
    animation: list[dict] = Field(
        default_factory=list,
        max_length=64,
        description="Ordered Animation effects in project frames, applied before the LUT.",
    )
    audio: Optional[AudioTimeline] = None
    audio_lock: Optional[AudioLock] = None
    lut: Optional[str] = None
    adjustments: list[Adjustment] = Field(default_factory=list)
    markers: list[Marker] = Field(default_factory=list)
    width: int = Field(default=1280, ge=2, le=7680, multiple_of=2)
    height: int = Field(default=720, ge=2, le=7680, multiple_of=2)
    fps: int = Field(default=24, ge=1, le=120)
    crf: int = Field(default=17, ge=0, le=51)
    layers: tuple[VisualLayer, ...] = ()

    @model_serializer(mode="wrap")
    def serialize_project(self, handler):
        """Preserve legacy project JSON without layers or a checked mix."""
        data = handler(self)
        if self.audio_lock is None:
            data.pop("audio_lock", None)
        if not self.layers:
            data.pop("layers", None)
        return data

    @model_validator(mode="before")
    @classmethod
    def drop_empty_titles(cls, value):
        """Open projects saved while ClipFlow drew titles and ASS subtitles, unless they contain any."""
        former = ("typography", "subtitles")
        if isinstance(value, dict) and any(key in value for key in former):
            if any(value.get(key) for key in former):
                raise ValueError(
                    "ClipFlow no longer draws titles or ASS subtitles. Render them with HyperFrames and add a layer.")
            value = {key: item for key, item in value.items() if key not in former}
        return value

    @field_validator("edit", mode="before")
    @classmethod
    def reject_unknown_edit_fields(cls, value):
        """Refuse fields from newer clip and edit schemas before legacy parsing drops them."""
        if isinstance(value, dict):

            def check(item, schema):
                if isinstance(item, dict) and set(item).difference(schema.model_fields):
                    raise ValueError(
                        f"Unsupported {schema.__name__} fields: {sorted(set(item) - schema.model_fields.keys())}"
                    )

            check(value, EditPlan)
            for name, schema in (("clips", TimelineClip), ("dialogue_overlays", DialogueOverlay)):
                if isinstance(value.get(name), (list, tuple)):
                    for item in value[name]:
                        check(item, schema)
        return value
