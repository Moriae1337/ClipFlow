"""Record one ordered narration take with a local or cloud voice."""

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core.files import digest_json, file_digest, write_json_atomic
from clipflow.core.workspace import Workspace
from clipflow.sound.audio import RATE
from clipflow.sound.speech import voices

Cloud = Literal["elevenlabs", "gemini", "fish"]


class Phrase(BaseModel):
    """One complete WAV or one utterance, followed by optional silence in seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    text: str = Field(default="", max_length=2500)
    wav: Optional[str] = Field(default=None, min_length=1)
    pause: float = Field(default=0, ge=0, le=60)


class Narration(BaseModel):
    """Render ordered phrases to independent assets on a 48 kHz timeline."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    provider: Literal["wav", "windows", "elevenlabs", "gemini", "fish"]
    phrases: list[Phrase] = Field(min_length=1, max_length=100)
    voice: Optional[str] = Field(default=None, min_length=1, max_length=200)
    model: Optional[str] = Field(default=None, min_length=1, max_length=120)
    start: float = Field(default=0, ge=0, le=3600)
    reuse: bool = True
    preview: bool = False
    allow_cloud: Optional[Cloud] = None
    reference_wav: Optional[str] = Field(default=None, min_length=1,
        description="Approved workspace WAV uploaded to Fish Audio instead of a voice ID.")
    reference_text: Optional[str] = Field(default=None, min_length=1, max_length=2500,
        description="Exact transcript of the Fish Audio reference clip.")

    @model_validator(mode="after")
    def check_inputs(self) -> "Narration":
        """Reject ambiguous input before calling a provider."""
        if self.reference_wav is not None or self.reference_text is not None:
            if self.provider != "fish" or self.voice or not self.reference_wav or not (self.reference_text or "").strip():
                raise ValueError("Use reference_wav and reference_text together for Fish Audio without a voice ID.")
        if self.preview and (len(self.phrases) != 1 or len(self.phrases[0].text) > 240):
            raise ValueError("Preview one phrase of up to 240 characters.")
        if self.provider == "wav":
            if self.voice or self.model or any(not p.wav for p in self.phrases):
                raise ValueError("Supply one WAV per phrase without a voice or model.")
        elif any(p.wav or not p.text.strip() for p in self.phrases):
            raise ValueError("Supply nonempty text without WAV paths for synthesis.")
        if self.provider == "windows" and self.model:
            raise ValueError("Windows uses System.Speech. Select a voice only.")
        if self.provider not in ("windows", "wav") and self.allow_cloud != self.provider:
            raise ValueError("External synthesis requires explicit approval for this provider.")
        if self.allow_cloud and self.allow_cloud != self.provider:
            raise ValueError("Mismatched provider approval.")
        return self


def _settings(request: Narration) -> dict:
    """Choose the provider, voice and model that identify a take in the cache.

    Raises:
        ValueError: The voice is not installed, or a cloud provider has no voice or model.
    """
    name = request.provider
    if name == "wav":
        return dict(provider=name)
    if name == "windows":
        local = voices.windows_voices()
        voice = request.voice or local["default"]
        for item in local["voices"]:
            if voice == item["name"]:
                return dict(provider=name, voice=voice, model=item["id"])
        names = ", ".join(item["name"] for item in local["voices"]) or "none"
        raise ValueError(f"Choose an installed Windows voice: {names}.")
    model, voice = voices.defaults(name)
    voice = None if request.reference_wav else request.voice or voice
    model = request.model or model
    if (not voice and not request.reference_wav) or not model:
        raise ValueError(f"Specify a voice and model for {name}.")
    return dict(provider=name, voice=voice, model=model)


def _valid_wav(source: Any, max_seconds: int) -> bool:
    """Check the format, channels, rate and length of an open sound file."""
    return (
        source.format in ("WAV", "WAVEX")
        and source.channels in (1, 2)
        and 8000 <= source.samplerate <= 192000
        and 0 < len(source) <= max_seconds * source.samplerate
    )


def _normalize(raw: bytes, target: Path) -> int:
    """Write a whole mono or stereo WAV at 48 kHz without limiting its peaks.

    Returns:
        The number of frames.

    Raises:
        ValueError: The WAV is incomplete, silent, over five minutes or in an unsupported format.
    """
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if raw[:4] != b"RIFF" or int.from_bytes(raw[4:8], "little") + 8 > len(raw):
        raise ValueError("Expected a complete RIFF WAV.")
    try:
        with sf.SoundFile(io.BytesIO(raw)) as src:
            if not _valid_wav(src, max_seconds=300):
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


def _cached(ws: Workspace, index: Path, key: str) -> dict | None:
    """Return a saved phrase whose record and WAV are both intact, or `None`."""
    if index.is_symlink() or not index.is_file():
        return None
    try:
        entry = json.loads(index.read_bytes())
        checksum = entry.pop("checksum")
        if entry["key"] != key or checksum != digest_json(entry):
            return None
        wav = ws.audio(entry["path"])
        if file_digest(wav) == entry["sha256"]:
            return entry
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return None
    return None


def _fish_reference(ws: Workspace, wav: str, transcript: str | None) -> tuple[bytes, str | None]:
    """Decode the reference voice once and keep only mono PCM, without the file's metadata.

    Returns:
        The WAV to upload and its transcript.

    Raises:
        ValueError: The WAV is silent, over 30 seconds or 32 MiB, or in an unsupported format.
    """
    import numpy as np
    import soundfile as sf

    path = ws.audio(wav)
    if path.suffix.lower() != ".wav" or path.stat().st_size > 32 * 1024**2:
        raise ValueError("Use a workspace WAV up to 32 MiB.")
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        if not _valid_wav(source, max_seconds=30):
            raise ValueError("Use a mono or stereo reference WAV up to 30 seconds at 8–192 kHz.")
        samples = source.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError("Silent or invalid reference WAV.")
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue(), transcript


def _asset(ws: Workspace, folder: Path, number: int, phrase: Phrase, settings: dict, reuse: bool,
           reference: tuple[bytes, Any] | None = None) -> tuple[dict, bool]:
    """Speak or import one phrase unless the same one is cached.

    Args:
        ws: Project that keeps the sounds.
        folder: Folder of this take.
        number: Position of the phrase, for its file name.
        phrase: Text to speak or WAV to import.
        settings: Provider, voice and model from `_settings`.
        reuse: Read and write the cache.
        reference: Fish Audio reference WAV and its transcript.

    Returns:
        The phrase's record and whether it came from the cache.
    """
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

    words: list[dict] = []
    if name == "windows":
        raw, words = voices.speak_windows(phrase.text, settings["voice"])
    elif reference:
        raw, words = voices.speak(name, phrase.text, None, settings["model"], reference=reference)
    elif name != "wav":
        raw, words = voices.speak(name, phrase.text, settings["voice"], settings["model"])
    path = folder / f"phrase-{number:03}.wav"
    samples = _normalize(raw, path)
    entry = dict(
        key=key,
        path=path.relative_to(ws.root).as_posix(),
        samples=samples,
        words=words,
        sha256=file_digest(path),
    )
    _check_words(words, samples / RATE)
    if reuse:
        write_json_atomic(index, dict(**entry, checksum=digest_json(entry)))
    return entry, False


def _check_words(words: list[dict], duration: float) -> None:
    """Require ordered word times, in seconds, inside the WAV.

    Raises:
        ValueError: A word is out of order or outside the WAV.
    """
    previous = 0.0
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


def narrate(workspace: Workspace, request: Narration) -> dict:
    """Record every phrase in order and save the take with its manifest.

    Args:
        workspace: Project that gets the files.
        request: Phrases and voice.

    Returns:
        The manifest. Phrase times are on the take's clock, which begins at `request.start`; word
        times count from the start of their phrase.

    Raises:
        ValueError: The voice, the input or the provider's answer is unusable.
    """
    settings = _settings(request)
    reference = _fish_reference(workspace, request.reference_wav, request.reference_text) if request.reference_wav else None
    if reference:
        settings["reference_digest"] = digest_json([hashlib.sha256(reference[0]).hexdigest(), reference[1]])
    folder = workspace.create_run("narration-" + uuid4().hex)
    cursor = round(request.start * RATE)
    phrases = []
    for i, phrase in enumerate(request.phrases):
        asset, hit = _asset(workspace, folder, i, phrase, settings, request.reuse, reference)
        start = cursor / RATE
        cursor += asset["samples"]
        phrases.append(dict(**asset, cached=hit, start=start, end=cursor / RATE, **phrase.model_dump()))
        cursor += round(phrase.pause * RATE)
    snapshot = folder / "narration.json"
    result = dict(
        **settings,
        sample_rate=RATE,
        phrases=phrases,
        word_clock="phrase source seconds",
        duration=cursor / RATE,
        manifest=snapshot.relative_to(workspace.root).as_posix(),
    )
    write_json_atomic(snapshot, result, overwrite=False, ensure_ascii=False)
    return result
