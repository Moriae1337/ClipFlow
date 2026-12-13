"""Single-request speech providers. Never follow redirects or retry billable calls."""

import base64
import json
import os
import re
from http.client import HTTPException, HTTPSConnection

# Environment prefix, key variable, default model, default voice.
PROVIDERS = {
    "elevenlabs": ("ELEVENLABS", "ELEVENLABS_API_KEY", "eleven_multilingual_v2", None),
    "gemini": ("GEMINI_TTS", "GEMINI_API_KEY", "gemini-3.8-flash-tts", "Kore"),
    "fish": ("FISH", "FISH_API_KEY", "s3-pro", None),
}
_LIMIT = 32 * 1024 * 1024


def settings(provider: str) -> dict:
    """Report local configuration without credentials or remote discovery."""
    prefix, key, model, voice = PROVIDERS[provider]
    return dict(
        key_present=bool(os.getenv(key)),
        model=os.getenv(prefix + "_MODEL", model),
        voice=os.getenv(prefix + "_VOICE", voice),
        word_times="character alignment if supplied" if provider == "elevenlabs" else None,
    )


def _request(provider, host, path, headers, body=None):
    conn = HTTPSConnection(host, timeout=90)
    try:
        data = None if body is None else json.dumps(body).encode()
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


def _headers(provider):
    key = PROVIDERS[provider][1]
    secret = os.getenv(key)
    if not secret or not secret.isascii() or not secret.isprintable():
        raise ValueError(f"Set {key} in the MCP server environment.")
    field = {"gemini": "x-goog-api-key", "elevenlabs": "xi-api-key", "fish": "Authorization"}[provider]
    return {field: "Bearer " + secret if provider == "fish" else secret, "Content-Type": "application/json"}


def eleven_voices() -> dict:
    """Read the first voice page only after explicit discovery."""
    raw = _request("elevenlabs", "api.elevenlabs.io", "/v2/voices?page_size=100", _headers("elevenlabs"))
    try:
        page = json.loads(raw)
        return dict(
            voices=[dict(id=v["voice_id"], name=v["name"]) for v in page["voices"]],
            has_more=page.get("has_more"),
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("Invalid ElevenLabs voice list.") from None


def _words(alignment):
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


def speak(provider: str, text: str, voice: str, model: str) -> tuple[bytes, list]:
    """Request a single complete WAV with optional word intervals in source seconds."""
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in (voice, model)):
        raise ValueError("Supply a valid voice and model ID.")
    headers = _headers(provider)
    if provider == "fish":
        wav = _request(
            provider,
            "api.fish.audio",
            "/v1/tts",
            {**headers, "model": model},
            dict(text=text, reference_id=voice, format="wav"),
        )
        return wav, []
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
