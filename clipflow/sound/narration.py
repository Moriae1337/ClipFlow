"""Record one ordered narration take with a local or cloud voice."""

import hashlib
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from clipflow.core import processes
from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
from clipflow.core.contracts.sound.speech import Narration
from clipflow.core.files import digest_json, write_json_atomic
from clipflow.core.workspace import Workspace
from clipflow.sound import cloud_voices

# The script is fixed. User text travels only as JSON on stdin.
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$s = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $p = [Console]::In.ReadToEnd()
    $p = ConvertFrom-Json -InputObject $p
    if (!$p.path) {
        $voices = @(foreach ($v in $s.GetInstalledVoices()) {
            if ($v.Enabled) {
                @{name=$v.VoiceInfo.Name; language=$v.VoiceInfo.Culture.Name; id=$v.VoiceInfo.Id}
            }
        })
        ConvertTo-Json -InputObject @{voices=$voices; default=$s.Voice.Name} -Depth 4 -Compress
    } else {
        $s.SelectVoice($p.voice)
        if ($s.Voice.Name -cne $p.voice) { throw 'Voice unavailable' }
        # Zira's default 22050 Hz file can report progress on a 16000 Hz clock.
        $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
            16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
            [System.Speech.AudioFormat.AudioChannel]::Mono)
        $s.SetOutputToWaveFile($p.path, $format)
        Register-ObjectEvent -InputObject $s -EventName SpeakProgress -SourceIdentifier word
        $s.Speak([string]$p.text)
        $s.SetOutputToNull()
        Unregister-Event -SourceIdentifier word
        $words = @(foreach ($e in Get-Event -SourceIdentifier word -ErrorAction SilentlyContinue) {
            @{text=$e.SourceEventArgs.Text; start=$e.SourceEventArgs.AudioPosition.TotalSeconds}
        })
        ConvertTo-Json -InputObject $words -Compress
    }
} finally { $s.Dispose() }
exit 0
"""


def _run(**payload):
    if sys.platform != "win32":
        raise ValueError("Windows System.Speech is unavailable on this platform.")
    try:
        powershell = (
            Path(os.environ.get("SystemRoot", "C:/Windows"))
            / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        result = processes.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", _SCRIPT],
            input=json.dumps(payload).encode(),
            capture_output=True,
            check=True,
            timeout=120,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ValueError("Windows System.Speech failed. Check installed voices and PowerShell.") from None


def inventory() -> dict:
    """List enabled local voices and the current default."""
    return _run()


def speak(text: str, voice: str) -> tuple[bytes, list]:
    """Return complete WAV bytes and SpeakProgress word starts, when emitted."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "voice.wav"
        words = _run(text=text, voice=voice, path=str(path))
        # PowerShell queues progress callbacks asynchronously.
        return path.read_bytes(), sorted(words, key=lambda item: item["start"])


RATE = 48000


def capabilities() -> dict:
    """Discover local engines without contacting providers."""
    try:
        local = inventory()
    except ValueError as exc:
        local = dict(voices=[], error=str(exc))
    return dict(
        wav=dict(channels=[1, 2], word_times=None),
        windows=dict(**local, word_times="SpeakProgress starts when available"),
        cloud={name: cloud_voices.settings(name) for name in cloud_voices.PROVIDERS},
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
        local = inventory()
        voice = request.voice or local["default"]
        for item in local["voices"]:
            if voice == item["name"]:
                return dict(provider=name, voice=voice, model=item["id"])
        raise ValueError("Choose an installed Windows voice from prepare_audio.voices.")
    defaults = cloud_voices.settings(name)
    voice = None if request.reference_wav else request.voice or defaults["voice"]
    model = request.model or defaults["model"]
    if (not voice and not request.reference_wav) or not model:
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


def _fish_reference(ws, request):
    """Decode once and send only mono PCM, excluding embedded file metadata."""
    import numpy as np
    import soundfile as sf

    path = ws.audio(request.reference_wav)
    if path.suffix.lower() != ".wav" or path.stat().st_size > 32 * 1024**2:
        raise ValueError("Use a workspace WAV up to 32 MiB.")
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        if (source.format not in ("WAV", "WAVEX") or source.channels not in (1, 2)
                or not 8000 <= rate <= 192000 or not 0 < len(source) <= 30 * rate):
            raise ValueError("Use a mono or stereo reference WAV up to 30 seconds at 8–192 kHz.")
        samples = source.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError("Silent or invalid reference WAV.")
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue(), request.reference_text


def _asset(ws, folder, number, phrase, settings, reuse, reference=None):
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
        raw, words = speak(phrase.text, settings["voice"])
    elif reference:
        raw, words = cloud_voices.speak(name, phrase.text, None, settings["model"], reference=reference)
    elif name != "wav":
        raw, words = cloud_voices.speak(name, phrase.text, settings["voice"], settings["model"])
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
    reference = _fish_reference(ws, request) if request.reference_wav else None
    if reference:
        settings["reference_digest"] = digest_json([hashlib.sha256(reference[0]).hexdigest(), reference[1]])
    folder = ws.create_run("narration-" + uuid4().hex)
    cursor = round(request.start * RATE)
    phrases, events = [], []
    for i, phrase in enumerate(request.phrases):
        asset, hit = _asset(ws, folder, i, phrase, settings, request.reuse, reference)
        start = cursor / RATE
        cursor += asset["samples"]
        phrases.append(dict(**asset, cached=hit, start=start, end=cursor / RATE, **phrase.model_dump()))
        events.append(dict(path=asset["path"], at=start, duration=asset["samples"] / RATE))
        cursor += round(phrase.pause * RATE)
    tracks: list = [dict(name="Narration", role="voice", events=events)]
    plan = AudioTimeline(duration=cursor / RATE, tracks=tracks)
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
