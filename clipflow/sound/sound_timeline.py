"""Prepare workspace audio inputs and publish independently replayable mixes."""

from fractions import Fraction
from hashlib import sha256
from math import log10
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any, Literal, Optional
from uuid import uuid4
from weakref import WeakKeyDictionary

from clipflow.core.contracts.plan import EditPlan
from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
from clipflow.core.files import file_digest, write_json_atomic
from clipflow.core.processes import record_operation
from clipflow.core.workspace import VIDEO_SUFFIXES, Workspace
from clipflow.picture.rendering.commands import MUSIC_DUCK_GAIN
from clipflow.sound.mix.mix_render import render_mix, replace_sound


def audio_media(workspace, path, *, sfx=False):
    if Path(path).suffix.lower() in VIDEO_SUFFIXES:
        return workspace.video(path, allow_generated=True)
    return workspace.sound_effect(path) if sfx else workspace.audio(path)


def _video_mix(plan, video, source, sources, reason):
    """Preserve a single soundtrack when adding effects to a finished video."""
    from clipflow.core.contracts.sound.audio_timeline import AudioEvent, AudioTrack
    from clipflow.source.inventory import probe_audio_streams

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
    sources = {name: audio_media(workspace, name, sfx=sfx) for name, sfx in sorted(paths)}
    source = workspace.video(video, allow_generated=True) if video else None
    if source:
        from clipflow.picture.rendering.animation_video import probe_stream

        info = probe_stream(source)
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
        from clipflow.sound.mix.mix_measure import timing_window

        timing = timing_window(plan, timing)
    folder = workspace.create_run("audio-" + uuid4().hex)
    master = folder / "master.wav"
    snapshot = folder / "audio.json"
    write_json_atomic(snapshot, plan.model_dump(mode="json"), overwrite=False)
    report = render_mix(plan, sources, master, timing=timing)
    report["master"] = master.relative_to(workspace.root).as_posix()
    report["plan"] = snapshot.relative_to(workspace.root).as_posix()
    report["audio_lock"] = dict(path=report["plan"], version=file_digest(snapshot),
                                master_sha256=file_digest(master))
    if source:
        report["video_audio"] = dict(action=decision, reason=replacement_reason)
        target = folder / "remix.mp4"
        report["encoded"] = replace_sound(source, master, target)
        report["output"] = target.relative_to(workspace.root).as_posix()
    write_json_atomic(folder / "report.json", report, overwrite=False)
    return report


_SEPARATORS: WeakKeyDictionary[Workspace, dict] = WeakKeyDictionary()
_LAST_TAKES: WeakKeyDictionary[Workspace, Any] = WeakKeyDictionary()
_INFERENCE = Lock()
_VOICE_STEMS = {"bandit": "speech", "demucs": "demucs_vocals"}


def _infer(workspace, name, audio, *, reuse_take=False):
    """Serialize inference and retain one loaded instance per model per workspace."""
    import numpy as np

    from clipflow.core.contracts.sound.speech import AUDIO_SAMPLE_RATE
    from clipflow.sound.bandit import BanditEffectsSeparator
    from clipflow.source.dialogue.demucs import DemucsDialogueSeparator

    factory = BanditEffectsSeparator if name == "bandit" else DemucsDialogueSeparator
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


def _try_models(workspace: Workspace, x, rate: int, *, adaptive: bool) -> tuple[dict, dict]:
    """Separate with BandIt, then with Demucs if BandIt fails or, when `adaptive`, leaves the voice weak.

    Returns:
        The stems by name and which model was chosen, with the reason to review it.
    """
    import numpy as np

    layers: dict[str, Any] = {}
    selection: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for name in ("bandit", "demucs"):
        try:
            candidate = _infer(workspace, name, x.copy(), reuse_take=adaptive)
            voice = _VOICE_STEMS[name]
            if voice not in candidate or any(
                y.shape != x.shape or not np.isfinite(y).all() for y in candidate.values()
            ):
                raise RuntimeError("Invalid separated waveform")
        except (RuntimeError, OSError, ImportError, ValueError) as exc:
            errors[name] = str(exc)
            continue
        layers.update(candidate)
        selection = dict(selected_model=name, failures=errors, environment_available="effects" in layers)
        if adaptive and name == "bandit" and _voice_gap(x, candidate[voice], rate):
            selection["review_reason"] = "Low voice energy against active input. Check the original."
            continue
        break
    if not layers:
        raise RuntimeError(f"No usable local voice model: {errors}")
    if adaptive:
        selection["selected_stem"] = _VOICE_STEMS[selection["selected_model"]]
        if all(stem in layers for stem in _VOICE_STEMS.values()):
            selection["review_reason"] = "Low voice energy against active input. Check both takes."
            gaps = {stem: _gap_blocks(x, layers[stem], rate) for stem in _VOICE_STEMS.values()}
            selection["weak_blocks_50ms"] = gaps
            if gaps["speech"] <= gaps["demucs_vocals"]:
                selection.update(selected_model="bandit", selected_stem="speech")
    return layers, selection


def separate_audio(
    workspace: Workspace, path: str, start: float, end: float,
    model: Literal["bandit", "demucs", "both", "auto", "adaptive"] = "bandit",
) -> dict:
    """Write aligned stems and the original from one decoded source interval."""
    import numpy as np
    import soundfile as sf

    from clipflow.core.contracts.sound.speech import AUDIO_SAMPLE_RATE
    from clipflow.sound.source_effects import read_audio

    if not 0 <= start < end < float("inf"):
        raise ValueError("Expected a positive source interval.")
    source = audio_media(workspace, path)
    if model not in ("bandit", "demucs", "both", "auto", "adaptive"):
        raise ValueError("Expected model bandit, demucs, both, auto or adaptive.")
    rate = AUDIO_SAMPLE_RATE
    x = read_audio(str(source), rate, start, end - start)
    if not len(x):
        raise ValueError("No audio in the requested interval.")
    layers: dict[str, Any] = {}
    selection: dict[str, Any] = {}
    if model in ("auto", "adaptive"):
        layers, selection = _try_models(workspace, x, rate, adaptive=model == "adaptive")
    else:
        for name in (("bandit", "demucs") if model == "both" else (model,)):
            layers.update(_infer(workspace, name, x, reuse_take=True))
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
    return _gap_blocks(source, voice, rate) > 0


def _gap_blocks(source, voice, rate):
    """Count weak 50 ms blocks belonging to runs of at least two under active input."""
    import numpy as np

    block = max(1, round(rate * 0.05))
    count = len(source) // block
    if count < 2:
        return 0

    def power(samples):
        frames = samples[:count * block].reshape(count, -1)
        return np.mean(np.square(frames, dtype=np.float64), axis=1)

    original = power(source)
    weak = (original > 1e-5) & (power(voice) < original * 1e-5)
    pairs = weak[:-1] & weak[1:]
    return int(np.count_nonzero(pairs) + np.count_nonzero(pairs & ~np.r_[False, pairs[:-1]]))


def cut_audio_plan(ws, result):
    """Keep prepared voice offsets and convert song seconds to preview seconds."""
    scene = result.get("scene_audio") or {}
    if scene.get("status") not in {"included", "disabled", "empty"}:
        raise ValueError("Scene audio is missing or unverified. Keep the preview and review the cut.")
    if bool(result.get("source_effects")) != (scene["status"] == "included"):
        raise ValueError("Inconsistent scene audio status.")
    source = ws.contained(ws.root / result["plan"])
    edit = EditPlan.model_validate_json(source.read_bytes())
    audio, warnings = build_edit_audio(edit, scene)
    for track in audio.tracks:
        for event in track.events:
            audio_media(ws, event.path)
    return dict(plan=audio.model_dump(mode="json"), warnings=warnings,
                preview=result["preview"], edit_plan=result["plan"],
                edit=edit.model_dump(mode="json"), scene_status=scene["status"])


def build_edit_audio(edit: EditPlan, scene: dict) -> tuple[AudioTimeline, list[str]]:
    """Convert the music clock to one editable preview timeline without decoding media."""
    if scene.get("status") not in {"included", "disabled", "empty", "not_prepared"}:
        raise ValueError("Scene audio is missing or unverified.")
    duration = edit.music_end - edit.music_start
    warnings = [
        "Approximate mix. Legacy voice processing, ducking and limiting differ.",
        "Use the preview alone for a flattened mix. Do not add it to these tracks.",
    ]
    tracks: list = [dict(name="Music", role="music", events=[
        dict(path=edit.music_path, offset=edit.music_start, at=0, duration=duration)
    ])]
    voices = []
    for i, line in enumerate(edit.dialogue_overlays):
        at = line.timeline_start - edit.music_start
        length = line.source_end - line.source_start
        if at < 0 or at + length > duration:
            warnings.append(f"Voice event {i} crosses the preview boundary. Check placement and trims.")
        voices.append(dict(
            path=line.asset_path, offset=line.source_start, at=max(0, at), duration=length,
            gain_db=20 * log10(line.gain), duck_db=20 * log10(line.music_duck or MUSIC_DUCK_GAIN),
            fade_in=.035, fade_out=.06, highpass=90, lowpass=10000,
        ))
    if voices:
        tracks.append(dict(name="Dialogue", role="voice", events=voices))
    if scene["status"] == "included":
        if not scene.get("path"):
            raise ValueError("Missing scene WAV path.")
        tracks.append(dict(name="Scene", role="scene", events=[
            dict(path=scene["path"], at=0, duration=duration)
        ]))
        warnings.append("The scene WAV can omit quiet or short clips and nonlinear or accelerated time maps. Uniform slow motion lowers the pitch of scene effects.")
    else:
        warnings.append(f"No separate scene track. Scene audio was {scene['status']}.")
    return AudioTimeline(duration=duration, tracks=tracks), warnings


def save_edit_audio(ws, edit: EditPlan, folder: Path) -> dict:
    """Save a full-length editable candidate for a legacy preview, never a checked master."""
    try:
        audio, warnings = build_edit_audio(edit, {"status": "not_prepared"})
    except ValueError as error:
        return dict(state="unavailable", error=str(error))
    snapshot = folder / "audio.json"
    write_json_atomic(snapshot, audio.model_dump(mode="json"), overwrite=False)
    return dict(state="candidate", path=snapshot.relative_to(ws.root).as_posix(),
                version=file_digest(snapshot), warnings=warnings,
                roles=[t.role for t in audio.tracks], scene_status="not_prepared")
