"""Prepare workspace audio inputs and publish independently replayable mixes."""

import subprocess
import tempfile
from fractions import Fraction
from hashlib import sha256
from math import log10
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Optional
from uuid import uuid4
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core import processes
from clipflow.core.contracts.plan import EditPlan
from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
from clipflow.core.files import file_digest, write_json_atomic
from clipflow.core.processes import record_operation
from clipflow.core.workspace import VIDEO_SUFFIXES, Workspace
from clipflow.sound.mix.mix_render import render_mix, replace_sound

if TYPE_CHECKING:
    import numpy as np


def read_audio(path: str, sr: int, start: Optional[float] = None, duration: Optional[float] = None) -> "np.ndarray":
    """Decode stereo float audio with FFmpeg; empty when the range has no audio."""
    import soundfile as sf

    with tempfile.TemporaryDirectory(prefix="clipflow_fx_") as folder:
        wav = Path(folder) / "audio.wav"
        seek = ["-ss", f"{start:.3f}"] if start is not None else []
        length = ["-t", f"{duration:.3f}"] if duration is not None else []
        processes.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *seek, "-i", path, *length, "-map", "0:a:0",
                        "-vn", "-ac", "2", "-ar", str(sr), str(wav)],
                       check=True, capture_output=True, stdin=subprocess.DEVNULL)
        audio, _ = sf.read(wav, dtype="float32", always_2d=True)
    return audio


def audio_media(workspace, path, *, sfx=False):
    if Path(path).suffix.lower() in VIDEO_SUFFIXES:
        return workspace.video(path, allow_generated=True)
    return workspace.sound_effect(path) if sfx else workspace.audio(path)


def _audio_stream_count(source: Path) -> int:
    """Count audio streams before deciding whether to preserve the original mix."""
    result = processes.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
         "-of", "csv=p=0", str(source)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return len(result.stdout.splitlines())


def _video_mix(plan, video, source, sources, reason):
    """Preserve a single soundtrack when adding effects to a finished video."""
    from clipflow.core.contracts.sound.audio_timeline import AudioEvent, AudioTrack

    if reason is not None:
        if not reason.strip():
            raise ValueError("Explain why the original mix is being replaced.")
        return plan, "explicit"
    streams = _audio_stream_count(source)
    if not streams:
        return plan, "silent_video"
    if streams > 1:
        raise ValueError("Review all streams with ffprobe and supply replacement_reason.")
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
              replacement_reason: Optional[str] = None) -> dict:
    """Export a stereo master and optionally replace a matching video's audio."""
    paths = {(event.path, track.role == "sfx") for track in plan.tracks for event in track.events}
    paths.update((event.stem, False) for track in plan.tracks for event in track.events if event.stem)
    sources = {name: audio_media(workspace, name, sfx=sfx) for name, sfx in sorted(paths)}
    source = workspace.video(video, allow_generated=True) if video else None
    if source:
        from clipflow.picture.rendering.stream_info import probe_stream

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
    folder = workspace.create_run("audio-" + uuid4().hex)
    master = folder / "master.wav"
    snapshot = folder / "audio.json"
    write_json_atomic(snapshot, plan.model_dump(mode="json"), overwrite=False)
    report = render_mix(plan, sources, master)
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


def _valid_waveform(data, reference) -> bool:
    import numpy as np

    return data.shape == reference.shape and bool(np.isfinite(data).all())


def _valid_take(name, layers, audio) -> bool:
    return _VOICE_STEMS[name] in layers and all(_valid_waveform(data, audio) for data in layers.values())


def _infer(workspace, name, audio, *, reuse_take):
    """Serialize inference and retain one loaded instance per model per workspace."""
    from clipflow.core.contracts.sound.speech import AUDIO_SAMPLE_RATE

    if name == "bandit":
        from clipflow.sound.bandit import BanditEffectsSeparator as factory
    else:
        from clipflow.sound.demucs import DemucsDialogueSeparator as factory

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
                result = {_VOICE_STEMS[name]: separator.vocals(audio)}
            if key is not None and _valid_take(name, result, audio):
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
    layers: dict[str, Any] = {}
    selection: dict[str, Any] = {}
    errors: dict[str, str] = {}
    gaps: dict[str, int] = {}
    for name in ("bandit", "demucs"):
        try:
            candidate = _infer(workspace, name, x.copy(), reuse_take=adaptive)
            if not _valid_take(name, candidate, x):
                raise RuntimeError("Invalid separated waveform")
        except (RuntimeError, OSError, ImportError, ValueError) as exc:
            errors[name] = str(exc)
            continue
        layers.update(candidate)
        selection = dict(selected_model=name, failures=errors, environment_available="effects" in layers)
        if adaptive and name == "bandit":
            gaps["speech"] = _gap_blocks(x, candidate["speech"], rate)
            if gaps["speech"]:
                selection["review_reason"] = "Low voice energy against active input. Check the original."
                continue
        break
    if not layers:
        raise RuntimeError(f"No usable local voice model: {errors}")
    if adaptive:
        selection["selected_stem"] = _VOICE_STEMS[selection["selected_model"]]
        if "speech" in gaps and "demucs_vocals" in layers:
            selection["review_reason"] = "Low voice energy against active input. Check both takes."
            gaps["demucs_vocals"] = _gap_blocks(x, layers["demucs_vocals"], rate)
            selection["weak_blocks_50ms"] = gaps
            if gaps["speech"] <= gaps["demucs_vocals"]:
                selection.update(selected_model="bandit", selected_stem="speech")
    return layers, selection


def separate_audio(
    workspace: Workspace, path: str, start: float, end: float,
    model: Literal["bandit", "demucs", "both", "auto", "adaptive"] = "bandit",
) -> dict:
    """Write aligned stems and the original from one decoded source interval."""
    import soundfile as sf

    from clipflow.core.contracts.sound.speech import AUDIO_SAMPLE_RATE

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
        if not _valid_waveform(data, x):
            raise ValueError("Invalid separated waveform.")
        target = folder / f"{name}.wav"
        sf.write(target, data, rate, subtype="FLOAT")
        stems[name] = target.relative_to(workspace.root).as_posix()
    report = dict(source=path, stem_origin=round(start, 3), sample_rate=rate, samples=len(x), stems=stems, **selection)
    write_json_atomic(folder / "stems.json", report, overwrite=False)
    return report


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


def compare_source(ws: Workspace, request: SourceComparison) -> dict:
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


DEFAULT_DUCK_DB = -4.0


def build_edit_audio(edit: EditPlan) -> AudioTimeline:
    """Place the song and isolated lines on the preview clock."""
    duration = edit.music_end - edit.music_start
    tracks: list = [dict(name="Music", role="music", events=[
        dict(path=edit.music_path, offset=edit.music_start, at=0, duration=duration)
    ])]
    voices = []
    for line in edit.dialogue_overlays:
        at = line.timeline_start - edit.music_start
        length = line.source_end - line.source_start
        voices.append(dict(
            path=line.asset_path, offset=line.source_start, at=max(0, at), duration=length,
            gain_db=max(-120, 20 * log10(line.gain)),
            duck_db=DEFAULT_DUCK_DB if line.music_duck is None else max(-60, 20 * log10(line.music_duck)),
            duck_ramp=.4,
            fade_in=.035, fade_out=.06, highpass=90, lowpass=10000,
        ))
    if voices:
        tracks.append(dict(name="Dialogue", role="voice", dialogue_processing=True, events=voices))
    return AudioTimeline(duration=duration, tracks=tracks)


def save_edit_audio(ws, edit: EditPlan, folder: Path) -> dict:
    """Save the timeline used for the preview with workspace-relative media paths."""
    audio = build_edit_audio(edit)
    snapshot = folder / "audio.json"
    write_json_atomic(snapshot, audio.model_dump(mode="json"), overwrite=False)
    return dict(state="rendered", path=snapshot.relative_to(ws.root).as_posix(),
                version=file_digest(snapshot), warnings=[],
                roles=[t.role for t in audio.tracks], scene_status="not_prepared")
