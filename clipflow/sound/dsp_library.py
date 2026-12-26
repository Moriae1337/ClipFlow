"""Store immutable DSP recipes and render workspace sound effects."""

import io
import re
import wave
from hashlib import sha256
from threading import Lock
from time import monotonic
from typing import Optional
from uuid import uuid4

import numpy as np

from clipflow.core.contracts.sound.audio_effects import AudioDSP
from clipflow.core.files import digest_json, direct, write_json_atomic
from clipflow.core.paths import library_root
from clipflow.core.workspace import Workspace

MAX_SECONDS = 3
MAX_RATE = 48000


def _levels(signal: np.ndarray) -> dict:
    return dict(peak=float(np.max(np.abs(signal))), rms=float(np.sqrt(np.mean(signal * signal))))


def process_pcm(pcm: bytes, channels: int, rate: int, recipe: AudioDSP) -> tuple[bytes, dict]:
    """Process little-endian signed PCM16, preserving channel count and frame count."""
    if channels not in (1, 2) or not 8000 <= rate <= MAX_RATE:
        raise ValueError("Expected mono or stereo at 8000 to 48000 Hz.")
    frames, remainder = divmod(len(pcm), 2 * channels)
    if remainder or not 0 < frames <= MAX_SECONDS * rate:
        raise ValueError("Expected complete PCM frames up to three seconds.")
    deadline = monotonic() + 2
    signals = [np.frombuffer(pcm, dtype="<i2").reshape(-1, channels) / 32768.0]
    peaks = []
    for index, node in enumerate(recipe.nodes, 1):
        x = signals[node.source]
        if node.op == "add":
            y = x + signals[node.other]
        elif node.op == "multiply":
            y = x * signals[node.other]
        elif node.op == "scale":
            y = x * node.factor
        elif node.op == "abs":
            y = np.abs(x)
        elif node.op == "delay":
            y = np.zeros_like(x)
            y[node.frames :] = x[: -node.frames]
        elif node.op == "mean":
            # A fixed denominator includes zero padding before the first frame.
            y = np.cumsum(x, axis=0)
            y[node.frames :] -= y[: -node.frames].copy()
            y /= node.frames
        else:
            raise ValueError("Unsupported DSP operation.")
        peak = float(np.max(np.abs(y)))
        if not np.isfinite(peak) or peak > 64:
            raise ValueError(f"Node {index} exceeds the finite signal limit of 64.")
        peaks.append(peak)
        signals.append(y)
        if monotonic() > deadline:
            raise TimeoutError("DSP exceeded two seconds.")

    # Attenuate both channels together, leaving quiet signals untouched.
    gain = 0.95 / peak if peak > 0.95 else 1.0
    output = np.rint(y * gain * 32768).astype("<i2")
    return output.tobytes(), dict(
        frames=frames,
        channels=channels,
        sample_rate=rate,
        node_peaks=peaks,
        input_levels=_levels(signals[0]),
        output_levels=_levels(output / 32768.0),
        gain=gain,
    )


_BUSY = Lock()


def _path(ws: Workspace, recipe_id: str, personal: bool):
    if not re.fullmatch("[a-f0-9]{64}", recipe_id):
        raise ValueError("Expected a DSP recipe SHA-256 ID.")
    if personal:
        root = library_root()
        if root is None:
            raise ValueError("No shared Library configured.")
        return direct(root / "audio-dsp" / f"{recipe_id}.json")
    return ws.direct(ws.root / ".clipflow-library" / "audio-dsp" / f"{recipe_id}.json")


def inspect_audio_dsp(ws: Workspace, recipe_id: str, *, personal: Optional[bool] = None) -> AudioDSP:
    """Revalidate stored bytes and pin the normalized graph to its ID."""
    path = _path(ws, recipe_id, bool(personal))
    if personal is None and not path.exists() and library_root():
        path = _path(ws, recipe_id, True)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Expected a regular DSP recipe file.")
    with path.open("rb") as stream:
        raw = stream.read(8193)
    if len(raw) > 8192:
        raise ValueError("DSP recipe exceeds 8 KiB.")
    recipe = AudioDSP.model_validate_json(raw)
    if digest_json(recipe.model_dump()) != recipe_id:
        raise ValueError("DSP recipe ID mismatch.")
    return recipe


def save_audio_dsp(ws: Workspace, recipe: AudioDSP, *, personal: bool = False) -> dict:
    """Reuse an identical recipe without replacing any existing file."""
    data = recipe.model_dump()
    recipe_id = digest_json(data)
    path = _path(ws, recipe_id, personal)
    try:
        write_json_atomic(path, data, overwrite=False)
    except FileExistsError:
        inspect_audio_dsp(ws, recipe_id, personal=personal)
    return dict(recipe_id=recipe_id, path=str(path) if personal else path.relative_to(ws.root).as_posix())


def render_wav(raw: bytes, recipe: AudioDSP) -> tuple[bytes, dict]:
    try:
        with wave.open(io.BytesIO(raw), "rb") as source:
            channels, width, rate, frames, encoding, _ = source.getparams()
            if width != 2 or encoding != "NONE":
                raise ValueError("Expected uncompressed PCM16 WAV.")
            pcm = source.readframes(frames + 1)
            if len(pcm) != frames * channels * width:
                raise ValueError("Incomplete WAV data.")
    except (wave.Error, EOFError, RuntimeError) as error:
        raise ValueError("Invalid PCM16 WAV.") from error
    samples, report = process_pcm(pcm, channels, rate, recipe)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setparams((channels, width, rate, frames, "NONE", "not compressed"))
        target.writeframes(samples)
    return buffer.getvalue(), report


def apply_audio_dsp(
    ws: Workspace, audio: str, recipe: Optional[AudioDSP], recipe_id: Optional[str], measure_only: bool
) -> dict:
    """Measure the exact quantized render and optionally publish a new WAV."""
    if recipe is None and recipe_id is not None:
        recipe = inspect_audio_dsp(ws, recipe_id)
    elif recipe is None or recipe_id is not None:
        raise ValueError("Supply exactly one of recipe or recipe_id.")
    path = ws.audio(audio)
    if path.suffix.lower() != ".wav":
        raise ValueError("Expected WAV input.")
    if not _BUSY.acquire(blocking=False):
        raise RuntimeError("DSP renderer busy. Retry after the current render.")
    try:
        with path.open("rb") as stream:
            raw = stream.read(1048577)
        if len(raw) > 1048576:
            raise ValueError("DSP input exceeds 1 MiB.")
        payload, report = render_wav(raw, recipe)
        report.update(
            recipe_sha256=digest_json(recipe.model_dump()),
            input_sha256=sha256(raw).hexdigest(),
            output_sha256=sha256(payload).hexdigest(),
        )
        if not measure_only:
            target = ws.create_run(f"dsp_{uuid4().hex}") / "sound.wav"
            with target.open("xb") as stream:
                stream.write(payload)
            write_json_atomic(
                target.with_name("provenance.json"),
                dict(
                    source=path.relative_to(ws.root).as_posix(),
                    input_sha256=report["input_sha256"],
                    output_sha256=report["output_sha256"],
                    recipe=recipe.model_dump(mode="json"),
                ),
                overwrite=False,
            )
            report["output"] = target.relative_to(ws.root).as_posix()
        return report
    finally:
        _BUSY.release()
