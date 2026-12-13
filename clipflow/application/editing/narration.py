"""Compose local or explicitly approved speech into a portable audio timeline."""

import hashlib
import io
import json
import math
from uuid import uuid4

from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.contracts.narration import Narration
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.narration import cloud, windows

RATE = 48000


def capabilities() -> dict:
    """Discover local engines without contacting providers."""
    try:
        local = windows.inventory()
    except ValueError as exc:
        local = dict(voices=[], error=str(exc))
    return dict(
        wav=dict(channels=[1, 2], word_times=None),
        windows=dict(**local, word_times="SpeakProgress starts when available"),
        cloud={name: cloud.settings(name) for name in cloud.PROVIDERS},
        sample_rate=RATE,
        native_narration=dict.fromkeys(
            ("After Effects", "Resolve Free/Fusion", "CapCut Free"), "unsupported"
        ),
    )


def _settings(request):
    name = request.provider
    if name == "wav":
        return dict(provider=name)
    if name == "windows":
        local = windows.inventory()
        voice = request.voice or local["default"]
        for item in local["voices"]:
            if voice == item["name"]:
                return dict(provider=name, voice=voice, model=item["id"])
        raise ValueError("Choose an installed Windows voice from narration_capabilities.")
    defaults = cloud.settings(name)
    voice = request.voice or defaults["voice"]
    model = request.model or defaults["model"]
    if not voice or not model:
        raise ValueError(f"Specify a voice and model for {name}.")
    return dict(provider=name, voice=voice, model=model)


def _normalize(raw, target):
    """Resample the entire mono or stereo WAV without peak clipping."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if raw[:4] != b"RIFF" or int.from_bytes(raw[4:8], "little") + 8 > len(raw):
        raise ValueError("Expected a complete RIFF WAV.")
    try:
        with sf.SoundFile(io.BytesIO(raw)) as src:
            if (
                src.format not in ("WAV", "WAVEX")
                or src.channels not in (1, 2)
                or not 8000 <= src.samplerate <= 192000
                or not 0 < len(src) <= 300 * src.samplerate
            ):
                raise ValueError("Use a mono or stereo WAV, 8–192 kHz, up to five minutes per phrase.")
            rate = src.samplerate
            x = src.read(dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        raise ValueError("Could not decode narration WAV.") from None
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        x = resample_poly(x, RATE // divisor, rate // divisor, axis=0)
    if not np.isfinite(x).all() or not np.any(x):
        raise ValueError("Silent or invalid narration WAV.")
    sf.write(target, x, RATE, subtype="FLOAT")
    return len(x)


def _cached(ws, index, key):
    if index.is_symlink() or not index.is_file():
        return None
    try:
        entry = json.loads(index.read_bytes())
        checksum = entry.pop("checksum")
        if entry["key"] != key or checksum != digest_json(entry):
            return None
        wav = ws.audio(entry["path"])
        if hashlib.sha256(wav.read_bytes()).hexdigest() == entry["sha256"]:
            return entry
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return None
    return None


def _asset(ws, folder, number, phrase, settings, reuse):
    name = settings["provider"]
    if phrase.wav:
        source = ws.audio(phrase.wav)
        if source.suffix.lower() != ".wav" or source.stat().st_size > 64 * 1024**2:
            raise ValueError("Supply a workspace WAV up to 64 MiB.")
        raw = source.read_bytes()
        identity = hashlib.sha256(raw).hexdigest()
    else:
        identity = phrase.text
    key = digest_json(dict(version=1, settings=settings, input=identity))
    index = ws.contained(ws.root / "output" / "mcp" / "narration-cache") / f"{key}.json"
    if reuse:
        hit = _cached(ws, index, key)
        if hit:
            return hit, True

    words = []
    if name == "windows":
        raw, words = windows.speak(phrase.text, settings["voice"])
    elif name != "wav":
        raw, words = cloud.speak(name, phrase.text, settings["voice"], settings["model"])
    path = folder / f"phrase-{number:03}.wav"
    samples = _normalize(raw, path)
    entry = dict(
        key=key,
        path=path.relative_to(ws.root).as_posix(),
        samples=samples,
        words=words,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    _check_words(words, samples / RATE)
    if reuse:
        write_json_atomic(index, dict(**entry, checksum=digest_json(entry)))
    return entry, False


def _check_words(words, duration):
    previous = 0
    for word in words:
        start = word["start"]
        end = word.get("end", start)
        if (
            not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or not previous <= start <= end <= duration
        ):
            raise ValueError("Word timing is outside the WAV or out of order.")
        previous = start


def narrate(ws: Workspace, request: Narration) -> dict:
    """Publish an editable take with source-relative words and playback-relative phrases."""
    settings = _settings(request)
    folder = ws.create_run("narration-" + uuid4().hex)
    cursor = round(request.start * RATE)
    phrases, events = [], []
    for i, phrase in enumerate(request.phrases):
        asset, hit = _asset(ws, folder, i, phrase, settings, request.reuse)
        start = cursor / RATE
        cursor += asset["samples"]
        phrases.append(dict(**asset, cached=hit, start=start, end=cursor / RATE, **phrase.model_dump()))
        events.append(dict(path=asset["path"], at=start, duration=asset["samples"] / RATE))
        cursor += round(phrase.pause * RATE)
    plan = AudioTimeline(duration=cursor / RATE, tracks=[dict(name="Narration", role="voice", events=events)])
    snapshot = folder / "narration.json"
    result = dict(
        **settings,
        sample_rate=RATE,
        phrases=phrases,
        word_clock="phrase source seconds",
        audio=plan.model_dump(mode="json", exclude_unset=True),
        manifest=snapshot.relative_to(ws.root).as_posix(),
    )
    write_json_atomic(snapshot, result, overwrite=False, ensure_ascii=False)
    return result
