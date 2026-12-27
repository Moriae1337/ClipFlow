"""Keep portable motion, color and sound settings pinned to their content."""

import json
import os
import re
from dataclasses import asdict, replace
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from clipflow.core.contracts.effects.compositing import MotionBlur
from clipflow.core.contracts.effects.transform import CameraShakeEffect, MotionTileEffect, TransformEffect
from clipflow.core.contracts.time_map import TimeMap
from clipflow.core.files import digest_json, direct, write_json_atomic
from clipflow.core.paths import library_root
from clipflow.picture.rendering import grade
from clipflow.sound import dsp_library

FOLDERS = {"motion": "motion-presets", "color": "color-presets", "dsp": "audio-dsp"}
KINDS = {"motion": "Motion preset", "color": "Color preset", "dsp": "Audio DSP"}
_PATTERN = r"^(motion|color|dsp):[a-f0-9]{64}$"
_LIMIT = 256 * 1024


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class Named(Options):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[^\x00-\x1f]+$")


class Motion(Named):
    """Stack transforms and shakes. Optional time_map uses 0..1 for both timeline and source."""

    kind: Literal["motion"]
    effects: list[Annotated[TransformEffect | CameraShakeEffect | MotionTileEffect,
                            Field(discriminator="kind")]] = Field(default_factory=list, max_length=64)
    motion_blur: MotionBlur | None = None
    time_map: TimeMap | None = None

    @model_validator(mode="after")
    def validate_motion(self):
        if not self.effects and not self.time_map:
            raise ValueError("Supply motion effects or a time map.")
        if self.motion_blur and not self.effects:
            raise ValueError("Motion blur requires motion effects.")
        if self.time_map:
            keys = self.time_map.keyframes
            if keys[0].at != 0 or keys[-1].at != 1 or self.time_map.source_range != (0, 1):
                raise ValueError("Normalize timeline and source to 0..1.")
        return self


class Color(Named):
    """Store grade settings without the source video or preview interval."""

    kind: Literal["color"]
    gradient: list[str] | None = None
    mix: float = 0.65
    curves: dict[str, list[list[float]]] | None = None
    exposure: float = 0
    contrast: float = 1
    saturation: float = 1
    selective: list[grade.SelectiveColor] | None = None
    luma_mask: grade.LumaMask | None = None
    color_mask: grade.ColorMask | None = None
    bloom: grade.Bloom | None = None
    glow: grade.Glow | None = None
    grain: grade.FilmGrain | None = None
    vignette: grade.Vignette | None = None

    @model_validator(mode="after")
    def validate_color(self):
        primary = grade.PrimaryGrade(self.exposure, self.contrast, self.saturation)
        grade.validate_grade(self.gradient, self.mix, self.curves, primary, self.selective,
                             self.bloom, self.glow, self.grain, self.vignette)
        return self


Preset = Annotated[Motion | Color, Field(discriminator="kind")]
_ADAPTER: TypeAdapter[Preset] = TypeAdapter(Preset)


class SaveComponent(Options):
    """Save locally for the next chat offer. For DSP use mix_audio.save_dsp."""

    preset: Preset


class PublishComponent(Options):
    """Copy a local preset to Library only on explicit request."""

    ref: str = Field(pattern=_PATTERN)


class Component(Options):
    """Open a preset. For ramps supply the target duration and source interval in seconds."""

    ref: str = Field(pattern=_PATTERN)
    duration: float = Field(default=1, gt=0)
    source_start: float = Field(default=0, ge=0)
    source_end: float = Field(default=1, gt=0)


class ListComponents(Options):
    """Find project and Library presets by kind."""

    kind: Literal["motion", "color", "dsp"] | None = None


def _path(ws, ref, personal):
    if not re.fullmatch(_PATTERN, ref):
        raise ValueError("Invalid component reference.")
    kind, key = ref.split(":")
    root = library_root() if personal else ws.root / ".clipflow-library"
    if root is None:
        raise ValueError("No shared Library configured.")
    return direct(root / FOLDERS[kind] / (key + ".json"))


def read(ws, ref, personal):
    """Verify a single revision in the requested scope."""
    path = _path(ws, ref, personal)
    kind, key = ref.split(":")
    if kind == "dsp":
        return dsp_library.inspect_audio_dsp(ws, key, personal=personal)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Missing or unsafe preset file.")
    with path.open("rb") as stream:
        raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError("Preset exceeds 256 KiB.")
    preset = _ADAPTER.validate_json(raw)
    if preset.kind != kind or digest_json(preset.model_dump(mode="json", exclude_none=True)) != key:
        raise ValueError("Preset ID mismatch.")
    return preset


def _store(ws, preset, personal):
    data = preset.model_dump(mode="json", exclude_none=True)
    ref = preset.kind + ":" + digest_json(data)
    path = _path(ws, ref, personal)
    if len(json.dumps(data, indent=2).replace("\n", os.linesep)) > _LIMIT:
        raise ValueError("Preset exceeds 256 KiB.")
    try:
        write_json_atomic(path, data, overwrite=False)
    except FileExistsError:
        read(ws, ref, personal)
    return dict(ref=ref, name=preset.name)


def save_component(ws, request):
    return _store(ws, request.preset, False)


def available(ws, ref, personal):
    try:
        read(ws, ref, personal)
        return True
    except (ValueError, OSError):
        return False


def publish(ws, ref):
    preset = read(ws, ref, False)
    if ref.startswith("dsp:"):
        dsp_library.save_audio_dsp(ws, preset, personal=True)
    else:
        _store(ws, preset, True)
    return {"ref": ref}


def publish_component(ws, request):
    return publish(ws, request.ref)


def title(preset):
    if isinstance(preset, Named):
        return preset.name
    labels = []
    for node in preset.nodes:
        if node.op == "scale":
            labels.append(f"Gain ×{node.factor:g}")
        elif node.op in ("delay", "mean"):
            labels.append(f"{node.op.title()} {node.frames} frames")
        else:
            labels.append(node.op.title())
    return " + ".join(labels)[:100]


def list_components(ws, request):
    rows = {}
    for personal, root in ((False, ws.root / ".clipflow-library"), (True, library_root())):
        for kind, folder in FOLDERS.items():
            if not root or request.kind and request.kind != kind:
                continue
            for path in sorted(direct(root / folder).glob("*.json")):
                ref = kind + ":" + path.stem
                try:
                    preset = read(ws, ref, personal)
                except (OSError, ValueError):
                    continue
                rows[ref] = dict(ref=ref, name=title(preset), shared=personal)
    return {"components": list(rows.values())}


def _retime(mapping, target):
    span = target.source_end - target.source_start
    if span <= 0:
        raise ValueError("Expected source_end after source_start.")

    def scale(handle):
        return replace(handle, speed=handle.speed * span / target.duration) if handle else None

    return TimeMap(tuple(replace(key, at=key.at * target.duration, source=target.source_start + key.source * span,
                                 incoming=scale(key.incoming), outgoing=scale(key.outgoing))
                         for key in mapping.keyframes))


def open_component(ws, request, *, shared=False):
    """Return parameters ready for the clip, grade preview or WAV processor."""
    ref = request.ref
    preset = read(ws, ref, shared or not _path(ws, ref, False).exists())
    row = dict(ref=ref, name=title(preset))
    if isinstance(preset, Color):
        row["grade"] = preset.model_dump(mode="json", exclude={"kind", "name"}, exclude_none=True)
    elif isinstance(preset, Motion):
        update = {}
        if preset.effects:
            update["effect_stack"] = preset.model_dump(mode="json", include={"effects", "motion_blur"}, exclude_none=True)
        if preset.time_map:
            update.update(speed=1.0, time_map=asdict(_retime(preset.time_map, request)))
        row["clip_update"] = update
    else:
        row["recipe_id"] = ref.split(":")[1]
        row["recipe"] = preset.model_dump()
    return row
