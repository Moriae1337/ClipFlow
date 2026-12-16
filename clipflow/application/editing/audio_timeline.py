"""Prepare workspace audio inputs and publish independently replayable mixes."""

from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from clipflow.application.mcp.workspace import VIDEO_SUFFIXES, Workspace
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.rendering.audio_timeline import render_mix, replace_sound


def audio_digest(path: Path) -> str:
    """Hash the complete file in bounded chunks."""
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _media(workspace, path, *, sfx=False):
    if Path(path).suffix.lower() in VIDEO_SUFFIXES:
        return workspace.video(path, allow_generated=True)
    return workspace.sound_effect(path) if sfx else workspace.audio(path)


def mix_audio(workspace: Workspace, plan: AudioTimeline, video: Optional[str] = None,
              timing: Optional[dict] = None) -> dict:
    """Export a stereo master and optionally replace a matching video's audio."""
    paths = {(event.path, track.role == "sfx") for track in plan.tracks for event in track.events}
    paths.update((event.stem, False) for track in plan.tracks for event in track.events if event.stem)
    sources = {name: _media(workspace, name, sfx=sfx) for name, sfx in sorted(paths)}
    source = workspace.video(video, allow_generated=True) if video else None
    if source:
        from clipflow.rendering.animation_video import probe_video

        info = probe_video(source)
        fps = Fraction(info["avg_frame_rate"])
        if (
            fps <= 0
            or "duration" not in info
            or abs(float(info["duration"]) - plan.duration) > 1 / float(fps)
        ):
            raise ValueError("Provide matching video and audio durations within one frame.")
    if timing is not None:
        from clipflow.rendering.audio_diagnostics import timing_window

        timing = timing_window(plan, timing)
    folder = workspace.create_run("audio-" + uuid4().hex)
    master = folder / "master.wav"
    snapshot = folder / "audio.json"
    write_json_atomic(snapshot, plan.model_dump(mode="json"), overwrite=False)
    report = render_mix(plan, sources, master, timing=timing)
    report["master"] = master.relative_to(workspace.root).as_posix()
    report["plan"] = snapshot.relative_to(workspace.root).as_posix()
    report["audio_lock"] = dict(path=report["plan"], version=audio_digest(snapshot),
                                master_sha256=audio_digest(master))
    if source:
        target = folder / "remix.mp4"
        report["encoded"] = replace_sound(source, master, target)
        report["output"] = target.relative_to(workspace.root).as_posix()
    write_json_atomic(folder / "report.json", report, overwrite=False)
    return report


def separate_audio(
    workspace: Workspace, path: str, start: float, end: float,
    model: Literal["bandit", "demucs", "both"] = "bandit",
) -> dict:
    """Write aligned stems and the original from one decoded source interval."""
    import numpy as np
    import soundfile as sf

    from clipflow.application.editing.effects import _read_audio
    from clipflow.bootstrap import create_dialogue_separator, create_effects_separator
    from clipflow.dialogue.constants import AUDIO_SAMPLE_RATE

    if not 0 <= start < end < float("inf"):
        raise ValueError("Expected a positive source interval.")
    source = _media(workspace, path)
    if model not in ("bandit", "demucs", "both"):
        raise ValueError("Expected model bandit, demucs or both.")
    rate = AUDIO_SAMPLE_RATE
    x = _read_audio(str(source), rate, start, end - start)
    if not len(x):
        raise ValueError("No audio in the requested interval.")
    layers = {}
    if model in ("bandit", "both"):
        layers.update(create_effects_separator().stems(x))
    if model in ("demucs", "both"):
        layers["demucs_vocals"] = create_dialogue_separator().vocals(x)
    layers["original"] = x
    folder = workspace.create_run("stems-" + uuid4().hex)
    stems = {}
    for name, data in layers.items():
        if data.shape != x.shape or not np.isfinite(data).all():
            raise ValueError("Invalid separated waveform.")
        target = folder / f"{name}.wav"
        sf.write(target, data, rate, subtype="FLOAT")
        stems[name] = target.relative_to(workspace.root).as_posix()
    report = dict(source=path, stem_origin=round(start, 3), sample_rate=rate, samples=len(x), stems=stems)
    write_json_atomic(folder / "stems.json", report, overwrite=False)
    return report
