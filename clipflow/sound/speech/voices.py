"""Speak with cloud providers and the voices installed in Windows.

Cloud requests never follow redirects or retry billable calls.
"""

import base64
import json
import os
import re
import subprocess
import sys
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from clipflow.core import processes

# Environment prefix, key variable, default model, default voice.
PROVIDERS = {
    "elevenlabs": ("ELEVENLABS", "ELEVENLABS_API_KEY", "eleven_multilingual_v2", None),
    "gemini": ("GEMINI_TTS", "GEMINI_API_KEY", "gemini-3.8-flash-tts", "Kore"),
    "fish": ("FISH", "FISH_API_KEY", "s3-pro", None),
}
_LIMIT = 32 * 1024 * 1024


def defaults(provider: str) -> tuple[str, str | None]:
    """Return the model and voice set in the environment, or the built-in ones."""
    prefix, _, model, voice = PROVIDERS[provider]
    return os.getenv(prefix + "_MODEL", model), os.getenv(prefix + "_VOICE", voice)


def _request(provider: str, host: str, path: str, headers: dict[str, str], body: dict | bytes | None = None) -> bytes:
    """Send one GET, or a POST when there is a body, and return the complete answer.

    Raises:
        ValueError: The connection failed, or the answer was refused, empty or over 32 MiB.
    """
    conn = HTTPSConnection(host, timeout=90)
    try:
        data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        conn.request("GET" if body is None else "POST", path, data, headers)
        response = conn.getresponse()
        if response.status != 200:
            reason = {
                401: "check key",
                403: "check permissions or tier",
                422: "invalid input",
                429: "rate limit or quota",
            }.get(response.status, "request rejected")
            raise ValueError(f"{provider} HTTP {response.status} ({reason}). No automatic retry.")
        payload = response.read(_LIMIT + 1)
        if not payload or len(payload) > _LIMIT:
            raise ValueError(f"{provider} returned empty or oversized audio data.")
        return payload
    except (OSError, HTTPException, UnicodeError):
        raise ValueError(f"{provider} connection failed. Check usage before retrying.") from None
    finally:
        conn.close()


def _headers(provider: str) -> dict[str, str]:
    """Build the request headers with the key from this process's environment.

    Raises:
        ValueError: The key is missing or malformed.
    """
    key = PROVIDERS[provider][1]
    secret = os.getenv(key)
    if not secret or not secret.isascii() or not secret.isprintable():
        raise ValueError(f"{key} is missing or invalid in this process. Check services with clipflow doctor.")
    field = {"gemini": "x-goog-api-key", "elevenlabs": "xi-api-key", "fish": "Authorization"}[provider]
    return {field: "Bearer " + secret if provider == "fish" else secret, "Content-Type": "application/json"}


def check_fish() -> dict:
    """Check account access without following redirects or exposing the answer.

    Returns:
        `state` (authenticated, no_usable_key, unauthorized, forbidden, rate_limited, network_error or
        unexpected_response) and, for a refusal, the HTTP `status`.
    """
    try:
        headers = _headers("fish")
    except ValueError:
        return dict(state="no_usable_key")
    conn = HTTPSConnection("api.fish.audio", timeout=10)
    try:
        conn.request("GET", "/wallet/self/api-credit", headers=headers)
        response = conn.getresponse()
        if response.status == 200:
            data = json.loads(response.read(65536))
            return dict(state="authenticated" if isinstance(data, dict) else "unexpected_response")
        return dict(state={401: "unauthorized", 403: "forbidden", 429: "rate_limited"}.get(
            response.status, "unexpected_response"), status=response.status)
    except (OSError, HTTPException):
        return dict(state="network_error")
    except ValueError:
        return dict(state="unexpected_response")
    finally:
        conn.close()


def eleven_voices() -> dict:
    """List the first 100 ElevenLabs voices.

    Raises:
        ValueError: The key, the connection or the answer is unusable.
    """
    raw = _request("elevenlabs", "api.elevenlabs.io", "/v2/voices?page_size=100", _headers("elevenlabs"))
    try:
        page = json.loads(raw)
        return dict(
            voices=[dict(id=v["voice_id"], name=v["name"]) for v in page["voices"]],
            has_more=page.get("has_more"),
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("Invalid ElevenLabs voice list.") from None


def _words(alignment: dict | None) -> list[dict]:
    """Group consecutive non-space characters with measured endpoints."""
    if not alignment:
        return []
    chars = alignment["characters"]
    starts = alignment["character_start_times_seconds"]
    ends = alignment["character_end_times_seconds"]
    if not len(chars) == len(starts) == len(ends) or any(len(c) != 1 for c in chars):
        raise ValueError("Invalid character alignment.")
    return [
        dict(text=m.group(), start=starts[m.start()], end=ends[m.end() - 1])
        for m in re.finditer(r"\S+", "".join(chars))
    ]


def _fish_wav(raw: bytes) -> bytes:
    """Finalize Fish streaming length placeholders after the complete HTTP body arrives."""
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE" or int.from_bytes(raw[4:8], "little") < 0xFFFFFF00:
        return raw
    pos = 12
    while pos + 8 <= len(raw):
        length = int.from_bytes(raw[pos + 4:pos + 8], "little")
        if raw[pos:pos + 4] == b"data" and length in (0xFFFFFF00, 0xFFFFFFFF):
            size = len(raw) - pos - 8
            if not size or size % 2:
                raise ValueError("Incomplete Fish PCM data.")
            return (raw[:4] + (len(raw) - 8).to_bytes(4, "little") + raw[8:pos + 4]
                    + size.to_bytes(4, "little") + raw[pos + 8:])
        pos += 8 + length + length % 2
    return raw


def speak(provider: str, text: str, voice: str | None, model: str, *,
          reference: tuple[bytes, str] | None = None) -> tuple[bytes, list]:
    """Ask a cloud provider for one complete recording. This call is billed.

    Args:
        provider: Key of `PROVIDERS`.
        text: Words to say.
        voice: Voice ID, or `None` with a reference clip.
        model: Model ID.
        reference: Fish Audio reference WAV and its transcript.

    Returns:
        The WAV and its word times in seconds, empty when the provider sends none.

    Raises:
        ValueError: The IDs, the key or the answer is unusable.
    """
    if reference is not None and (provider != "fish" or voice is not None):
        raise ValueError("A reference clip replaces the Fish voice ID.")
    ids = (model,) if reference else (voice, model)
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", value or "") for value in ids):
        raise ValueError("Supply a valid voice and model ID.")
    headers = _headers(provider)
    if provider == "fish":
        body = dict(text=text, reference_id=voice, format="wav")
        if reference:
            import msgpack

            audio, transcript = reference
            headers["Content-Type"] = "application/msgpack"
            body = msgpack.packb(dict(text=text, format="wav", latency="normal",
                                      references=[dict(audio=audio, text=transcript)]), use_bin_type=True)
        wav = _request(
            provider,
            "api.fish.audio",
            "/v1/tts",
            {**headers, "model": model},
            body,
        )
        return _fish_wav(wav), []
    if provider == "elevenlabs":
        raw = _request(
            provider,
            "api.elevenlabs.io",
            f"/v1/text-to-speech/{voice}/with-timestamps?output_format=wav_24000",
            headers,
            dict(text=text, model_id=model),
        )
    else:
        raw = _request(
            provider,
            "generativelanguage.googleapis.com",
            "/v1beta/interactions",
            headers,
            dict(
                model=model,
                store=False,
                input=[dict(type="user_input", content=[dict(type="text", text=text)])],
                response_format=dict(type="audio", mime_type="audio/wav"),
                generation_config=dict(speech_config=[dict(voice=voice)]),
            ),
        )
    try:
        result = json.loads(raw)
        if provider == "elevenlabs":
            encoded = result["audio_base64"]
            words = _words(result.get("alignment") or result.get("normalized_alignment"))
        else:
            if result.get("status") != "completed":
                raise ValueError("Incomplete response.")
            (encoded,) = [
                item["data"]
                for step in result["steps"]
                if step["type"] == "model_output"
                for item in step["content"]
                if item["type"] == "audio"
            ]
            words = []
        return base64.b64decode(encoded, validate=True), words
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError(f"Malformed or incomplete {provider} speech response.") from None


# The script is fixed. User text travels only as JSON on stdin.
_WINDOWS_SCRIPT = r"""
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


def _powershell(**payload: str) -> Any:
    """Run the fixed script with this JSON input and decode its answer.

    Raises:
        ValueError: This is not Windows, or the script failed.
    """
    if sys.platform != "win32":
        raise ValueError("Windows System.Speech is unavailable on this platform.")
    try:
        powershell = (
            Path(os.environ.get("SystemRoot", "C:/Windows"))
            / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        result = processes.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_SCRIPT],
            input=json.dumps(payload).encode(),
            capture_output=True,
            check=True,
            timeout=120,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ValueError("Windows System.Speech failed. Check installed voices and PowerShell.") from None


def windows_voices() -> dict:
    """List enabled local voices and the current default."""
    return _powershell()


def speak_windows(text: str, voice: str) -> tuple[bytes, list]:
    """Speak with an installed Windows voice.

    Returns:
        The WAV and the start of each word in seconds, when Windows reports them.
    """
    with TemporaryDirectory() as folder:
        path = Path(folder) / "voice.wav"
        words = _powershell(text=text, voice=voice, path=str(path))
        # PowerShell queues progress callbacks asynchronously.
        return path.read_bytes(), sorted(words, key=lambda item: item["start"])
