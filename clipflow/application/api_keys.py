"""Keep API keys out of settings.json: in the system's credential store, else in a separate owner-only file.

The environment always wins, so CI, agents and existing setups keep working unchanged.
"""

import json
import os
import stat
from pathlib import Path
from typing import MutableMapping, Optional

from clipflow.application import settings
from clipflow.infrastructure.json_io import write_json_atomic

SERVICE = "clipflow"
# variable, label, what it turns on
KEYS = (
    ("PIXABAY_API_KEY", "Pixabay", "Search and import overlays, video and images from Pixabay."),
    ("ELEVENLABS_API_KEY", "ElevenLabs", "Cloud narration voices from ElevenLabs."),
    ("GEMINI_API_KEY", "Gemini", "Cloud narration voices from Google Gemini text to speech. Only for "
     "voice-over; the agent's own model is set up in the agent."),
    ("FISH_API_KEY", "Fish Audio", "Cloud narration voices from Fish Audio."),
    ("FREESOUND_API_KEY", "Freesound", "Search Freesound's large library of sound effects. Each result keeps its "
     "licence (CC0, CC BY or CC BY-NC) and author; check them before publishing."),
)
NAMES = {key: label for key, label, _ in KEYS}
# What the key is for, in a few words, so "Gemini" is not mistaken for the agent's own model.
USES = dict(PIXABAY_API_KEY="stock overlays, video, images", ELEVENLABS_API_KEY="voice-over (text to speech)",
            GEMINI_API_KEY="voice-over (text to speech)", FISH_API_KEY="voice-over (text to speech)",
            FREESOUND_API_KEY="sound effects library")
_applied: set[str] = set()


def file() -> Path:
    """The fallback file, beside settings.json so tests and portable setups move both."""
    return settings.path().parent / "secrets.json"


def _keyring():
    """The system credential store, or None when there is none (headless Linux, Docker, no package)."""
    try:
        import keyring
        from keyring.backends import fail

        store = keyring.get_keyring()
        if isinstance(store, fail.Keyring) or getattr(store, "priority", 0) <= 0:
            return None
        return keyring
    except Exception:
        return None


def store_name() -> str:
    """Where a new key would go, in plain words."""
    store = _keyring()
    if store is None:
        return f"a file only you can read ({file()})"
    backend = type(store.get_keyring()).__module__.rsplit(".", 1)[-1]
    return dict(Windows="Windows Credential Manager", macOS="macOS Keychain",
                SecretService="the system keyring", kwallet="KWallet").get(backend, "the system keyring")


def _read_file() -> dict[str, str]:
    path = file()
    try:
        if path.is_symlink() or not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if k in NAMES and isinstance(v, str) and v} if isinstance(data, dict) else {}


def _write_file(data: dict[str, str]) -> None:
    path = file()
    if path.is_symlink():
        raise ValueError("The secrets file must be a regular file.")
    if not data:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, dict(sorted(data.items())))
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)  # Owner only; on Windows the profile folder already is.


def get(key: str) -> tuple[str, str]:
    """The stored key and where it is: "keyring", "file" or "" when none is stored."""
    store = _keyring()
    if store is not None:
        try:
            value = store.get_password(SERVICE, key)
        except Exception:
            value = None
        if value:
            return value, "keyring"
    value = _read_file().get(key, "")
    return value, "file" if value else ""


def save(key: str, value: str) -> str:
    """Store a key; returns "keyring" or "file". Saving in the keyring removes any copy in the file."""
    if key not in NAMES:
        raise ValueError("Unknown key.")
    value = value.strip()
    if not value or len(value) > 4096 or any(c.isspace() for c in value):
        raise ValueError("Paste the key on its own, without spaces.")
    store = _keyring()
    if store is not None:
        try:
            store.set_password(SERVICE, key, value)
        except Exception:
            store = None
        else:
            data = _read_file()
            if data.pop(key, None) is not None:
                _write_file(data)
            return "keyring"
    data = _read_file()
    data[key] = value
    _write_file(data)
    return "file"


def remove(key: str) -> None:
    """Forget a key in both places. A value set in the environment is not touched."""
    if key not in NAMES:
        raise ValueError("Unknown key.")
    store = _keyring()
    if store is not None:
        try:
            store.delete_password(SERVICE, key)
        except Exception:
            pass  # Nothing stored there.
    data = _read_file()
    if data.pop(key, None) is not None:
        _write_file(data)


def apply(environ: Optional[MutableMapping[str, str]] = None) -> list[str]:
    """Fill unset key variables from the stores. Existing environment values always win."""
    environ = os.environ if environ is None else environ
    added = []
    for key in NAMES:
        if environ.get(key):
            continue
        value, _ = get(key)
        if value:
            environ[key] = value
            added.append(key)
    if environ is os.environ:
        _applied.update(added)
    return added


def describe() -> list[dict]:
    """Rows for the player. Never includes a key itself, only its last four characters."""
    rows = []
    for key, label, purpose in KEYS:
        value, where = get(key)
        outside = "" if key in _applied else os.environ.get(key, "")
        shown = outside or value
        rows.append(dict(key=key, label=label, purpose=purpose, use=USES[key], where=where, environment=bool(outside),
                         tail=shown[-4:] if len(shown) >= 8 else ""))
    return rows
