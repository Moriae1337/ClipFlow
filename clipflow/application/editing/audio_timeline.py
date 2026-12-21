"""Prepare workspace audio inputs and publish independently replayable mixes."""

from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Literal, Optional
from uuid import uuid4
from weakref import WeakKeyDictionary

from clipflow.application.mcp.workspace import VIDEO_SUFFIXES, Workspace
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.observability import record_operation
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


def _video_mix(plan, video, source, sources, reason):
    """Preserve a single soundtrack when adding effects to a finished video."""
    from clipflow.application.sources.inventory import probe_audio_streams
    from clipflow.contracts.audio_timeline import AudioEvent, AudioTrack

    if reason is not None:
        if not reason.strip():
            raise ValueError("Explain why the original mix is being replaced.")
        return plan, "explicit"
    streams = probe_audio_streams(source)
    if not streams:
        return plan, "silent_video"
    if len(streams) > 1:
        raise ValueError("Review all streams with select_source_audio and supply replacement_reason.")
    uses = [(t, e) for t in plan.tracks for e in t.events
            if sources[e.path] == source or (e.stem and sources[e.stem] == source)]
    if len(uses) == 1:
        track, event = uses[0]
        if (not track.muted and sources[event.path] == source and not event.blend
                and event.at == event.offset == 0 and event.duration >= plan.duration
                and event.rate == event.tempo == 1 and not event.reverse and event.anchor == "start"):
            return plan, "in_plan"
    if uses or any(t.role != "sfx" for t in plan.tracks):
        raise ValueError("Keep the complete original track or supply replacement_reason after reviewing dialogue and ambience.")
    names = {t.name for t in plan.tracks}
    name = "Original"
    while name in names:
        name += "_"
    base = AudioTrack(name=name, role="scene", events=[
        AudioEvent(path=video, at=0, duration=plan.duration)
    ])
    sources[video] = source
    return plan.model_copy(update={"tracks": [base, *plan.tracks]}), "added"


def mix_audio(workspace: Workspace, plan: AudioTimeline, video: Optional[str] = None,
              timing: Optional[dict] = None, replacement_reason: Optional[str] = None) -> dict:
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
        plan, decision = _video_mix(plan, video, source, sources, replacement_reason)
    elif replacement_reason is not None:
        raise ValueError("replacement_reason requires a video.")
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
        report["video_audio"] = dict(action=decision, reason=replacement_reason)
        target = folder / "remix.mp4"
        report["encoded"] = replace_sound(source, master, target)
        report["output"] = target.relative_to(workspace.root).as_posix()
    write_json_atomic(folder / "report.json", report, overwrite=False)
    return report


_SEPARATORS = WeakKeyDictionary()
_LAST_TAKES = WeakKeyDictionary()
_INFERENCE = Lock()


def _infer(workspace, name, audio, *, reuse_take=False):
    """Serialize inference and retain one loaded instance per model per workspace."""
    import numpy as np

    from clipflow.bootstrap import create_dialogue_separator, create_effects_separator
    from clipflow.dialogue.constants import AUDIO_SAMPLE_RATE

    factory = create_effects_separator if name == "bandit" else create_dialogue_separator
    key = None
    if reuse_take and len(audio) <= 5 * AUDIO_SAMPLE_RATE:
        key = (audio.shape, audio.dtype.str, sha256(audio.tobytes()).digest())
    queued = monotonic()
    with _INFERENCE:
        start = monotonic()
        pool = _SEPARATORS.setdefault(workspace, {})
        reused = name in pool and pool[name][0] is factory
        failed = False
        cached = False
        takes = _LAST_TAKES.setdefault(workspace, {})
        try:
            if not reused:
                takes.pop(name, None)
                pool[name] = (factory, factory())
            if key is not None and name in takes and takes[name][0] == key:
                cached = True
                return takes[name][1]
            separator = pool[name][1]
            if name == "bandit":
                result = separator.stems(audio)
            else:
                result = {"demucs_vocals": separator.vocals(audio)}
            if key is not None and ("speech" if name == "bandit" else "demucs_vocals") in result and all(
                y.shape == audio.shape and np.isfinite(y).all() for y in result.values()
            ):
                takes[name] = key, {stem: data.copy() for stem, data in result.items()}
            return result
        except Exception:
            failed = True
            pool.pop(name, None)
            takes.pop(name, None)
            raise
        finally:
            record_operation("audio." + name, monotonic() - start, queue_s=start - queued,
                             reused=reused, cache_hit=cached, failed=failed, samples=len(audio))


def separate_audio(
    workspace: Workspace, path: str, start: float, end: float,
    model: Literal["bandit", "demucs", "both", "auto", "adaptive"] = "bandit",
) -> dict:
    """Write aligned stems and the original from one decoded source interval."""
    import numpy as np
    import soundfile as sf

    from clipflow.application.editing.effects import _read_audio
    from clipflow.dialogue.constants import AUDIO_SAMPLE_RATE

    if not 0 <= start < end < float("inf"):
        raise ValueError("Expected a positive source interval.")
    source = _media(workspace, path)
    if model not in ("bandit", "demucs", "both", "auto", "adaptive"):
        raise ValueError("Expected model bandit, demucs, both, auto or adaptive.")
    rate = AUDIO_SAMPLE_RATE
    x = _read_audio(str(source), rate, start, end - start)
    if not len(x):
        raise ValueError("No audio in the requested interval.")
    layers = {}
    selection = {}
    if model in ("auto", "adaptive"):
        errors = {}
        for name in ("bandit", "demucs"):
            try:
                candidate = _infer(workspace, name, x.copy(), reuse_take=model == "adaptive")
                voice = "speech" if name == "bandit" else "demucs_vocals"
                if voice not in candidate or any(
                    y.shape != x.shape or not np.isfinite(y).all() for y in candidate.values()
                ):
                    raise RuntimeError("Invalid separated waveform")
            except (RuntimeError, OSError, ImportError, ValueError) as exc:
                errors[name] = str(exc)
                continue
            layers.update(candidate)
            selection = dict(selected_model=name, failures=errors, environment_available="effects" in layers)
            if model == "adaptive" and name == "bandit" and _voice_gap(x, candidate[voice], rate):
                selection["review_reason"] = "Low voice energy against active input. Check the original."
                continue
            break
        else:
            if not layers:
                raise RuntimeError(f"No usable local voice model: {errors}")
        if model == "adaptive":
            selection["selected_stem"] = "speech" if selection["selected_model"] == "bandit" else "demucs_vocals"
            if "speech" in layers and "demucs_vocals" in layers:
                selection["review_reason"] = "Low voice energy against active input. Check both takes."
                if _voice_gap(x, layers["demucs_vocals"], rate):
                    selection.update(selected_model="bandit", selected_stem="speech")
    else:
        for name in (("bandit", "demucs") if model == "both" else (model,)):
            layers.update(_infer(workspace, name, x))
    layers["original"] = x
    folder = workspace.create_run("stems-" + uuid4().hex)
    stems = {}
    for name, data in layers.items():
        if data.shape != x.shape or not np.isfinite(data).all():
            raise ValueError("Invalid separated waveform.")
        target = folder / f"{name}.wav"
        sf.write(target, data, rate, subtype="FLOAT")
        stems[name] = target.relative_to(workspace.root).as_posix()
    report = dict(source=path, stem_origin=round(start, 3), sample_rate=rate, samples=len(x), stems=stems, **selection)
    write_json_atomic(folder / "stems.json", report, overwrite=False)
    return report


def _voice_gap(source, voice, rate):
    """Flag two consecutive 50 ms blocks of near-silence over active input for audition."""
    import numpy as np

    block = max(1, round(rate * 0.05))
    count = len(source) // block
    if count < 2:
        return False

    def power(samples):
        frames = samples[:count * block].reshape(count, -1)
        return np.mean(np.square(frames, dtype=np.float64), axis=1)

    original = power(source)
    weak = (original > 1e-5) & (power(voice) < original * 1e-5)
    return bool((weak[:-1] & weak[1:]).any())
