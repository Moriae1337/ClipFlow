"""Store immutable DSP recipes and render workspace sound effects."""

import io
import re
import wave
from hashlib import sha256
from threading import Lock
from typing import Optional
from uuid import uuid4

from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.audio_dsp import AudioDSP
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.rendering.audio_dsp import process_pcm

_BUSY = Lock()


def _path(ws: Workspace, recipe_id: str):
    if not re.fullmatch("[a-f0-9]{64}", recipe_id):
        raise ValueError("Expected a DSP recipe SHA-256 ID.")
    path = ws.root / ".clipflow-library" / "audio-dsp" / f"{recipe_id}.json"
    if ws.contained(path) != path or path.resolve() != path:
        raise ValueError("Redirected DSP recipe path.")
    return path


def inspect_audio_dsp(ws: Workspace, recipe_id: str) -> AudioDSP:
    """Revalidate stored bytes and pin the normalized graph to its ID."""
    path = _path(ws, recipe_id)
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


def save_audio_dsp(ws: Workspace, recipe: AudioDSP) -> dict:
    """Reuse an identical recipe without replacing any existing file."""
    data = recipe.model_dump()
    recipe_id = digest_json(data)
    path = _path(ws, recipe_id)
    try:
        write_json_atomic(path, data, overwrite=False)
    except FileExistsError:
        inspect_audio_dsp(ws, recipe_id)
    return dict(recipe_id=recipe_id, path=path.relative_to(ws.root).as_posix())


def _render(raw: bytes, recipe: AudioDSP) -> tuple[bytes, dict]:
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
    if (recipe is None) == (recipe_id is None):
        raise ValueError("Supply exactly one of recipe or recipe_id.")
    if recipe is None:
        recipe = inspect_audio_dsp(ws, recipe_id)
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
        payload, report = _render(raw, recipe)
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
