"""Translate sound accents on a finished video to a stereo timeline."""

from pydantic import BaseModel, ConfigDict, Field

from clipflow.core.contracts.sound.audio_timeline import AudioEvent, AudioTimeline, AudioTrack
from clipflow.core.workspace import Workspace
from clipflow.sound.mix.pcm import RATE, decode_excerpt


class SoundCue(BaseModel):
    """Align the loudest 10 ms of a local excerpt to video time in seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    path: str
    at: float = Field(ge=0)
    offset: float = Field(default=0, ge=0)
    duration: float = Field(default=3, gt=0, le=15)
    peak_db: float = Field(default=-18, ge=-60, le=-3)
    duck_db: float = Field(default=0, ge=-18, le=0)
    pan: float = Field(default=0, ge=-1, le=1)
    reverse: bool = False


def _event(cue: SoundCue) -> AudioEvent:
    """Convert linear channel attenuation to equal-power pan before peak normalization."""
    left, right = 1 - max(0, cue.pan), 1 + min(0, cue.pan)
    edge = min(cue.duration / 3, 0.005)
    return AudioEvent(
        path=cue.path, at=cue.at, offset=cue.offset, duration=cue.duration, reverse=cue.reverse,
        pan=(right**2 - left**2) / (right**2 + left**2), anchor="energy",
        normalize="peak", level_db=cue.peak_db, duck_db=cue.duck_db, fade_in=edge, fade_out=edge,
    )


def overlay_sounds(workspace: Workspace, video: str, cues: list[SoundCue], dry_run: bool = False) -> dict:
    """Measure cue placements or render a replayable mix with the original picture."""
    from clipflow.sound.mix.mix_render import place_event
    from clipflow.sound.sound_timeline import mix_audio
    from clipflow.source.inventory import probe_video

    source = workspace.video(video, allow_generated=True)
    sounds = {cue.path: workspace.sound_effect(cue.path) for cue in cues}
    meta = probe_video(source)
    if not meta["has_audio"]:
        raise ValueError("Expected a finished video with audio")
    seconds = meta["duration_seconds"]
    size = round(seconds * RATE)
    if not 1 <= len(cues) <= 16 or not 0 < seconds <= 180:
        raise ValueError("Use 1-16 cues on a video up to 180 seconds")
    if any(round(cue.at * RATE) >= size for cue in cues):
        raise ValueError("Sound accent outside video")
    accents = AudioTrack(name="Accents", role="sfx", events=[_event(cue) for cue in cues])
    result = dict(duration_seconds=seconds)
    if dry_run:
        def read(path, offset, duration):
            return decode_excerpt(sounds[path], offset, duration)

        placements = [place_event(accents, i, read, size)[1] for i in range(len(cues))]
    else:
        # Only the music bus responds to the cues' ducking envelopes.
        original = AudioTrack(name="Original", role="music", events=[
            AudioEvent(path=video, at=0, duration=seconds)
        ])
        report = mix_audio(workspace, AudioTimeline(duration=seconds, tracks=[accents, original]), video)
        placements = [row for row in report["events"] if row["track"] == accents.name]
        result.update(output=report["output"], plan=report["plan"], audio_lock=report["audio_lock"])
    result["cues"] = [
        dict(**cue.model_dump(), start=row["first_sample"] / RATE, end=row["end_exclusive"] / RATE,
             anchor_in_excerpt=row["anchor_sample"] / RATE, trimmed=row["trimmed"])
        for cue, row in zip(cues, placements, strict=True)
    ]
    return result
