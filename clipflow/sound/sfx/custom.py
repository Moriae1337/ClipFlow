"""Publish, compare and check out generated sounds without importing library code."""

import ast
import csv
import inspect
import re
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf

from clipflow.core.contracts.sound.sfx import SoundControls, SoundManifest
from clipflow.core.files import StagingDirectory, digest_json, direct
from clipflow.core.project_folder import REFERENCE, save_location
from clipflow.core.workspace import Workspace
from clipflow.sound.mix.accents import RATE


def render_pcm(render, controls: SoundControls) -> np.ndarray:
    """Return 48 kHz PCM16 with a peak ceiling and a one-millisecond edge fade."""
    raw = np.asarray(render(sample_rate=RATE, seed=controls.seed, **controls.parameters))
    if raw.ndim not in (1, 2) or raw.ndim == 2 and raw.shape[1] not in (1, 2):
        raise ValueError("Return mono or stereo samples in frame-major order.")
    if not 480 <= len(raw) <= 480000 or raw.dtype.kind != "f" or not np.isfinite(raw).all():
        raise ValueError("Return 0.01 to 10 seconds of finite floating-point audio.")
    samples = raw.astype(np.float64, copy=True).reshape(len(raw), -1)
    samples[:48] *= np.linspace(0, 1, 48)[:, None]
    samples[-48:] *= np.linspace(1, 0, 48)[:, None]
    peak = np.abs(samples).max()
    if not np.isfinite(peak) or peak < 1e-12:
        raise ValueError("Generator returned silence or invalid samples.")
    return np.rint(samples / peak * np.floor(32768 * 10 ** (controls.peak_db / 20))).astype("<i2")


def fingerprint(pcm: np.ndarray) -> list[float]:
    """Summarize eight time slices and twelve frequency bands for advisory comparisons."""
    features = []
    for block in np.array_split(pcm, 8):
        windows = np.pad(block, ((0, -len(block) % 2048), (0, 0))).reshape(-1, 2048, pcm.shape[1])
        power = (abs(np.fft.rfft(windows, axis=1)) ** 2).sum(axis=(0, 2))
        features.extend(np.add.reduceat(power, [0, 2, 4, 7, 11, 19, 32, 54, 92, 156, 267, 456]))
    vector = np.sqrt(features)
    return (vector / np.linalg.norm(vector)).round(7).tolist()


def wav_bytes(pcm: np.ndarray) -> bytes:
    """Encode a canonical recording for exact replay and duplicate checks."""
    buffer = BytesIO()
    sf.write(buffer, pcm, RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


_DRAFT = r"output/mcp/custom-sfx-[a-f0-9]{32}/sfxs"
_LIBRARY = rf"(?:shared:sfx|{REFERENCE}|sfxs)/custom/[a-f0-9]{{24}}"
_NAME = r"/[a-z0-9-]{1,40}-[a-f0-9]{20}\.wav"


def _read(path: Path, size: int) -> bytes:
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Expected a direct custom sound file.")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if not 0 < len(data) <= size:
        raise ValueError("Invalid custom sound file size.")
    return data


def _name(info: SoundManifest) -> str:
    slug = re.sub("[^a-z0-9]+", "-", info.title.lower()).strip("-")[:40] or "sound"
    return f"{slug}-{digest_json(info.model_dump())[:20]}.wav"


def _record(path: str, info: SoundManifest) -> dict:
    duration = info.samples / RATE
    return dict(path=path, title=info.title, description=info.description, tags=info.tags,
                parameters=info.parameters, seed=info.seed, peak_db=info.peak_db,
                sha256=info.wav_sha256, duration=duration, channels=info.channels,
                event=dict(path=path, at=0, duration=duration, anchor="energy"))


def _write(folder, info, script, wav):
    folder.mkdir()
    (folder / "generator.py").write_bytes(script)
    (folder / "manifest.json").write_text(info.model_dump_json(indent=2), encoding="utf8")
    sheet = StringIO()
    writer = csv.writer(sheet)
    writer.writerow(["path", "title", "caption_1", "tags"])
    writer.writerow([_name(info), info.title, info.description, ";".join(info.tags)])
    (folder / "CREDITS.csv").write_bytes(sheet.getvalue().encode())
    (folder / _name(info)).write_bytes(wav)


def render_sfx_draft(workspace, render, parameters, *, title, description, tags, seed=0, peak_db=-12) -> dict:
    """Snapshot a reviewed standalone generator and verify repeatability before writing a draft."""
    ws = Workspace(Path(workspace))
    if not inspect.isfunction(render) or render.__qualname__ != "render":
        raise ValueError("Supply a reviewed top-level render function.")
    path = Path(inspect.getfile(render)).absolute()
    if path != ws.contained(path) or path.suffix != ".py":
        raise ValueError("Keep the generator in a direct workspace Python file.")
    script = _read(path, 256 * 1024)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "render" for n in ast.parse(script).body):
        raise ValueError("Missing render function in generator file.")
    controls = SoundControls(parameters=parameters, seed=seed, peak_db=peak_db)
    pcm = render_pcm(render, controls)
    if not np.array_equal(pcm, render_pcm(render, controls)) or script != _read(path, 256 * 1024):
        raise ValueError("Generator or samples changed during replay. Use a fixed seed.")
    wav = wav_bytes(pcm)
    info = SoundManifest(**controls.model_dump(), title=title, description=description, tags=tags,
                         samples=len(pcm), channels=pcm.shape[1], generator_sha256=sha256(script).hexdigest(),
                         wav_sha256=sha256(wav).hexdigest(), fingerprint=fingerprint(pcm))
    folder = ws.create_run("custom-sfx-" + uuid4().hex) / "sfxs"
    _write(folder, info, script, wav)
    return _record((folder / _name(info)).relative_to(ws.root).as_posix(), info)


def _verify(ws, path):
    if not re.fullmatch(f"(?:{_DRAFT}|{_LIBRARY}){_NAME}", path):
        raise ValueError("Expected a generated custom sound path.")
    file = ws.sound_effect(path)
    if ":" not in path and file != ws.root / path:
        raise ValueError("Redirected custom sound.")
    folder = file.parent
    info = SoundManifest.model_validate_json(_read(folder / "manifest.json", 65536))
    script = _read(folder / "generator.py", 256 * 1024)
    wav = _read(file, 2_000_000)
    if (file.name != _name(info) or sha256(script).hexdigest() != info.generator_sha256
            or sha256(wav).hexdigest() != info.wav_sha256
            or (not path.startswith("output/") and folder.name != info.wav_sha256[:24])):
        raise ValueError("Custom sound checksum mismatch.")
    with sf.SoundFile(BytesIO(wav)) as sound:
        if (sound.format, sound.subtype, sound.samplerate, sound.frames, sound.channels) != (
            "WAV", "PCM_16", RATE, info.samples, info.channels
        ):
            raise ValueError("Custom sound format mismatch.")
        pcm = sound.read(dtype="int16", always_2d=True)
    if wav_bytes(pcm) != wav or not np.allclose(fingerprint(pcm), info.fingerprint, atol=1e-6):
        raise ValueError("Custom sound fingerprint mismatch.")
    return info, script, wav


def _library(personal):
    root, prefix = save_location("sfx", personal)
    return direct(root / "custom"), prefix + "/custom"


def _similar(folder, prefix, info):
    matches = []
    for item in folder.glob("*/manifest.json"):
        if not re.fullmatch("[a-f0-9]{24}", item.parent.name):
            continue
        try:
            other = SoundManifest.model_validate_json(_read(item, 65536))
        except (OSError, ValueError):
            continue
        if item.parent.name != other.wav_sha256[:24]:
            continue
        score = float(np.dot(info.fingerprint, other.fingerprint))
        score *= min(info.samples, other.samples) / max(info.samples, other.samples)
        if score >= .9 and other.wav_sha256 != info.wav_sha256:
            matches.append(dict(path=f"{prefix}/{item.parent.name}/{_name(other)}",
                                similarity=round(min(score, 1), 4)))
    return sorted(matches, key=lambda row: (-row["similarity"], row["path"]))[:3]


def publish_sfx(ws: Workspace, path: str, personal=False, check_only=False) -> dict:
    """Check exact WAV identity and suggest similar custom recordings before publication.

    Args:
        personal: Save to the shared library even when the user chose a project folder.
    """
    info, script, wav = _verify(ws, path)
    folder, prefix = _library(personal)
    target = folder / info.wav_sha256[:24]
    similar = _similar(folder, prefix, info)
    reused = target.exists()
    if not reused and check_only:
        return dict(status="new", similar=similar, **_record(path, info))
    if not reused:
        folder.mkdir(parents=True, exist_ok=True)
        with StagingDirectory(dir=folder, prefix=".sfx-stage-") as temp:
            stage = Path(temp) / "revision"
            _write(stage, info, script, wav)
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
                reused = True
    saved = SoundManifest.model_validate_json(_read(target / "manifest.json", 65536))
    reference = f"{prefix}/{target.name}/{_name(saved)}"
    _verify(ws, reference)
    if saved.wav_sha256 != info.wav_sha256:
        raise ValueError("Conflicting custom sound identity.")
    return dict(status="reused" if reused else "saved", similar=similar,
                same_generator=saved.generator_sha256 == info.generator_sha256, **_record(reference, saved))


def checkout_sfx(ws: Workspace, path: str) -> dict:
    """Copy a verified package into the project without executing its Python code."""
    info, script, wav = _verify(ws, path)
    folder = ws.create_run("custom-sfx-" + uuid4().hex) / "sfxs"
    _write(folder, info, script, wav)
    local = folder.relative_to(ws.root).as_posix()
    return dict(source=f"{local}/generator.py", manifest=f"{local}/manifest.json",
                next="Review the copied Python before importing. Use render_sfx_draft with changed controls.",
                **_record(f"{local}/{_name(info)}", info))


def enrich_sounds(ws: Workspace, result: dict) -> dict:
    """Expose controls only for verified custom hits on the returned search page."""
    for row in result.get("results", []):
        path = row.get("path", "")
        if re.fullmatch(_LIBRARY + _NAME, path):
            try:
                info, _, _ = _verify(ws, path)
                row.update(title=info.title, parameters=info.parameters, duration=info.samples / RATE,
                           editable="python", action="source")
            except (OSError, ValueError):
                row["editable"] = False
    return result
