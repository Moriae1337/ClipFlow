"""Prepare comparable audio and motion candidates without selecting a winner."""

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core.contracts.plan import EditPlan
from clipflow.core.contracts.sound.audio_timeline import AudioLock, AudioTimeline
from clipflow.core.files import file_digest
from clipflow.sound.mix_revision import publish_audio_revision, read_audio_version
from clipflow.sound.sound_timeline import mix_audio, separate_audio


class SourceComparison(BaseModel):
    """Compare an excerpt on its source clock, optionally over an existing bed without that source."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    path: str
    start: float = Field(ge=0)
    end: float
    model: Literal["bandit", "demucs", "both", "auto", "adaptive"] = "both"
    environment: bool = True
    bed: str | None = None
    bed_start: float = Field(default=0, ge=0)
    stems: list[Literal["speech", "demucs_vocals", "effects"]] | None = Field(
        default=None, min_length=1, max_length=3
    )

    @model_validator(mode="after")
    def check_window(self):
        if not 0 < self.end - self.start <= 10:
            raise ValueError("Choose up to ten seconds for comparison, or separate a longer excerpt.")
        if self.stems:
            if self.model_fields_set & {"model", "environment", "bed", "bed_start"}:
                raise ValueError("For dry stems supply only path, start, end and stems.")
            if len(set(self.stems)) != len(self.stems):
                raise ValueError("Choose each stem once.")
        if self.environment and self.model == "demucs":
            raise ValueError("Environment requires BandIt. Use both or set environment=false.")
        if self.bed_start and not self.bed:
            raise ValueError("bed_start requires bed")
        return self


def compare_source(ws, request: SourceComparison) -> dict:
    """Audition dry stems at source gain or level-match full mixes when measurable."""
    import soundfile as sf

    model = request.model
    if request.stems:
        model = "bandit"
        if "demucs_vocals" in request.stems:
            model = "demucs" if len(request.stems) == 1 else "both"
    report = separate_audio(ws, request.path, request.start, request.end, model)
    stems = report["stems"]
    duration = report["samples"] / report["sample_rate"]
    if request.stems:
        previews = {key: stems[key] for key in ("original", *request.stems)}
        return dict(stem_origin=report["stem_origin"], duration=duration, stems=previews,
                    levels="source_gain", listening="not_verified")

    def track(label, role, path, offset=0):
        event = dict(path=path, offset=offset, at=0, duration=duration)
        return dict(name=label, role=role, events=[event])

    rows = []
    for name, key in (("Original", "original"), ("BandIt", "speech"), ("Demucs", "demucs_vocals")):
        if key not in stems:
            continue
        tracks = []

        if request.bed:
            tracks.append(track("Context", "scene", request.bed, request.bed_start))
        tracks.append(track(name, "scene" if key == "original" else "voice", stems[key]))
        if key != "original" and request.environment and "effects" in stems:
            tracks.append(track("Environment", "scene", stems["effects"]))
        mix = mix_audio(ws, AudioTimeline(duration=duration, tracks=tracks))
        warnings = list(mix.get("warnings", []))
        if key != "original" and request.environment and "effects" not in stems:
            warnings.append("Voice only. No environment stem available. Review original ambience separately.")
        if any(event["source_short"] or event["trimmed"] for event in mix["events"]):
            warnings.append("An input was short or trimmed. Check the comparison window.")
        rows.append(dict(name=name, warnings=warnings,
                         **{k: mix[k] for k in ("master", "plan", "audio_lock", "lufs", "peak_dbtp")}))
    levels = [row["lufs"] for row in rows if row["lufs"] is not None]
    target = min(levels) if len(levels) == len(rows) else None
    for row in rows:
        path = ws.contained(ws.root / row["master"])
        preview = path.with_name("comparison.wav")
        gain = target - row["lufs"] if target is not None else 0
        pcm, rate = sf.read(path)
        sf.write(preview, pcm * 10 ** (gain / 20), rate, subtype="PCM_24")
        row.update(preview=preview.relative_to(ws.root).as_posix(), preview_gain_db=gain)
    return dict(**report, duration=duration, takes=rows, target_lufs=target, listening="not_verified")


class PlaceTake(BaseModel):
    """Append a prepared source take to a versioned mix at a preview-relative time."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    path: str
    expected_version: str
    take: AudioLock
    at: float = Field(ge=0)
    prefix: str = ""


def place_take(ws, request: PlaceTake) -> dict:
    """Copy only a source comparison's dry tracks, excluding its listening bed."""
    data, target = read_audio_version(ws, request.path, request.expected_version)
    _, take = read_audio_version(ws, request.take.path, request.take.version)
    master = ws.contained((ws.root / request.take.path).with_name("master.wav"))
    if file_digest(master) != request.take.master_sha256:
        raise ValueError("The listening master has changed. Compare again.")
    if request.at + take.duration > target.duration + 1e-6:
        raise ValueError("The selected take exceeds the destination timeline.")
    layers = [track for track in take.tracks if track.name != "Context"]
    names = tuple(track.name for track in layers)
    if names not in {("Original",), ("BandIt",), ("Demucs",), ("BandIt", "Environment"),
                     ("Demucs", "Environment")}:
        raise ValueError("Expected a source take from prepare_audio.")
    warnings = []
    if any(t.role in ("scene", "voice") and not t.muted for t in target.tracks):
        warnings.append("Existing scene or voice tracks remain. Check for doubled sound before export.")
    for track in layers:
        if len(track.events) != 1 or track.effects or track.envelope or track.events[0].at != 0:
            raise ValueError("Expected unmodified source tracks.")
        layer = track.model_dump(mode="json")
        layer["events"][0]["at"] = request.at
        layer["name"] = request.prefix + track.name
        data["tracks"].append(layer)
    result = publish_audio_revision(ws, data, len(target.tracks))
    return dict(path=result["path"], version=result["version"], warnings=warnings,
                added=[request.prefix + name for name in names])


class MotionComparison(BaseModel):
    """Use a continuous source interval and a fixed starting point in the supplied audio."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    video: str
    start: float = Field(ge=0)
    end: float
    audio: str
    music_start: float = Field(ge=0, default=0)
    speed: float = Field(gt=0, lt=1, default=0.5)
    interpolation: Literal["off", "rife", "film", "auto"] = "auto"
    width: int = Field(default=640, gt=0, multiple_of=2)
    height: int = Field(default=360, gt=0, multiple_of=2)
    fps: int = Field(default=30, ge=1, le=120)


def compare_motion(ws, request: MotionComparison) -> dict:
    """Render the same action at 1x, slowed, and optionally interpolated."""
    from clipflow.editing.project.time_map_render import render_time_map

    length = request.end - request.start
    if not 0 < length or not math.isfinite(length / request.speed) or length / request.speed > 30:
        raise ValueError("Choose a positive source interval with at most 30 seconds of slowed playback.")
    variants = [("normal", 1, "off"), ("slow", request.speed, "off")]
    if request.interpolation != "off":
        variants.append(("interpolated", request.speed, request.interpolation))
    takes = []
    for name, speed, method in variants:
        duration = length / speed
        end = request.music_start + duration
        clip: Any = dict(asset_path=request.video, source_start=request.start, source_end=request.end,
                    timeline_start=request.music_start, timeline_end=end, interpolation=method,
                    time_map=dict(keyframes=[dict(at=0, source=request.start), dict(at=duration, source=request.end)]))
        plan = EditPlan(music_path=request.audio, music_start=request.music_start, music_end=end, clips=[clip])
        try:
            result = render_time_map(ws, plan, request.width, request.height, request.fps)
        except (ValueError, RuntimeError, OSError) as exc:
            if name != "interpolated":
                raise
            result = {"error": str(exc)}
        takes.append(dict(name=name, speed=speed, requested_interpolation=method, **result))
    return dict(takes=takes, note="Check emitted frames and warnings. Source dialogue is not retimed here.")
