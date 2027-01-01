"""Split a source excerpt into voice, music and effects with local models."""

from pathlib import Path
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, get_args
from uuid import uuid4
from weakref import WeakKeyDictionary

from clipflow.core.files import write_json_atomic
from clipflow.core.processes import record_operation
from clipflow.core.workspace import VIDEO_SUFFIXES, Workspace
from clipflow.sound.audio import AUDIO_SAMPLE_RATE, decode_excerpt

if TYPE_CHECKING:
    import numpy as np

SeparationModel = Literal["bandit", "demucs", "both", "auto"]

_VOICE_STEMS = {"bandit": "speech", "demucs": "demucs_vocals"}
# Models stay loaded for each workspace and run one at a time.
_SEPARATORS: WeakKeyDictionary[Workspace, dict] = WeakKeyDictionary()
_INFERENCE = Lock()


def _valid_waveform(data: "np.ndarray", reference: "np.ndarray") -> bool:
    import numpy as np

    return data.shape == reference.shape and bool(np.isfinite(data).all())


def _valid_take(name: str, layers: dict, audio: "np.ndarray") -> bool:
    return _VOICE_STEMS[name] in layers and all(_valid_waveform(data, audio) for data in layers.values())


def _separator(name: str) -> Any:
    if name == "bandit":
        from clipflow.sound.separation.bandit import BanditEffectsSeparator

        return BanditEffectsSeparator()
    from clipflow.sound.separation.demucs import DemucsDialogueSeparator

    return DemucsDialogueSeparator()


def _infer(workspace: Workspace, name: str, audio: "np.ndarray") -> dict:
    """Return the stems of one model by name, dropping the model after a failure."""
    queued = monotonic()
    with _INFERENCE:
        start = monotonic()
        loaded = _SEPARATORS.setdefault(workspace, {})
        reused, failed = name in loaded, True
        try:
            if not reused:
                loaded[name] = _separator(name)
            separator = loaded[name]
            stems = separator.stems(audio) if name == "bandit" else {_VOICE_STEMS[name]: separator.vocals(audio)}
            failed = False
            return stems
        finally:
            if failed:
                loaded.pop(name, None)
            record_operation("audio." + name, monotonic() - start, queue_s=start - queued,
                             reused=reused, failed=failed, samples=len(audio))


def _first_working(workspace: Workspace, audio: "np.ndarray") -> tuple[dict, dict]:
    """Separate with BandIt, or with Demucs when BandIt is missing or fails.

    Returns:
        The stems by name and which model was used, with the errors of the other one.
    """
    errors: dict[str, str] = {}
    for name in ("bandit", "demucs"):
        try:
            layers = _infer(workspace, name, audio)
            if not _valid_take(name, layers, audio):
                raise RuntimeError("Invalid separated waveform")
        except (RuntimeError, OSError, ImportError, ValueError) as exc:
            errors[name] = str(exc)
            continue
        return layers, dict(selected_model=name, failures=errors, environment_available="effects" in layers)
    raise RuntimeError(f"No usable local voice model: {errors}")


def separate_audio(
    workspace: Workspace, path: str, start: float, end: float,
    model: SeparationModel = "bandit",
) -> dict:
    """Write the stems of one source interval beside its original sound.

    Args:
        workspace: Project that holds the source and gets the files.
        path: Sound or video, relative to the project.
        start: Start in source seconds.
        end: End in source seconds.
        model: `both` runs the two models; `auto` takes the first one that works.

    Returns:
        Paths of the 44.1 kHz stems, all as long as the original, and their `stem_origin` in source
        seconds.

    Raises:
        ValueError: The interval, the model name or a separated sound is invalid.
        RuntimeError: The model is missing or failed.
    """
    import soundfile as sf

    if not 0 <= start < end < float("inf"):
        raise ValueError("Expected a positive source interval.")
    if Path(path).suffix.lower() in VIDEO_SUFFIXES:
        source = workspace.video(path, allow_generated=True)
    else:
        source = workspace.audio(path)
    if model not in get_args(SeparationModel):
        raise ValueError("Expected model bandit, demucs, both or auto.")
    rate = AUDIO_SAMPLE_RATE
    x = decode_excerpt(source, round(start, 3), round(end - start, 3), rate)
    layers: dict[str, Any] = {}
    selection: dict[str, Any] = {}
    if model == "auto":
        layers, selection = _first_working(workspace, x)
    else:
        for name in (("bandit", "demucs") if model == "both" else (model,)):
            layers.update(_infer(workspace, name, x))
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
