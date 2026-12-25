"""Keep API keys out of settings.json: in the system's credential store, else in a separate owner-only file.

The environment always wins, so CI, agents and existing setups keep working unchanged.
"""

import json
import os
import stat
from pathlib import Path
from threading import Lock
from typing import MutableMapping, Optional

from clipflow.core.files import write_json_atomic
from clipflow.core.project_folder import settings_file

SERVICE = "clipflow"
# variable, label, what it turns on
KEYS = (
    ("PIXABAY_API_KEY", "Pixabay", "Stock overlays, videos and images."),
    ("ELEVENLABS_API_KEY", "ElevenLabs", "Voice-over with ElevenLabs voices."),
    ("GEMINI_API_KEY", "Gemini", "Voice-over with Google's voices. Not the agent's own model."),
    ("FISH_API_KEY", "Fish Audio", "Voice-over with Fish Audio voices."),
    ("FREESOUND_API_KEY", "Freesound", "A huge library of sound effects. Check the licence before you publish."),
)
NAMES = {key: label for key, label, _ in KEYS}
# What the key is for, in a few words, so "Gemini" is not mistaken for the agent's own model.
USES = dict(PIXABAY_API_KEY="stock overlays, video, images", ELEVENLABS_API_KEY="voice-over (text to speech)",
            GEMINI_API_KEY="voice-over (text to speech)", FISH_API_KEY="voice-over (text to speech)",
            FREESOUND_API_KEY="sound effects library")
_applied: dict[str, str] = {}
_lock = Lock()


def file() -> Path:
    """The fallback file, beside settings.json so tests and portable setups move both."""
    return settings_file().parent / "secrets.json"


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
        if path.is_symlink():
            raise ValueError("The secrets file must be a regular file.")
        data = json.loads(path.read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Invalid secrets file.")
    return {k: v for k, v in data.items() if k in NAMES and isinstance(v, str) and v}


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
    value, source = _lookup(key)
    return value, source if value else ""


def _lookup(key: str) -> tuple[str, str]:
    """Distinguish a failed read from an empty store."""
    store = _keyring()
    state = "not_visible" if os.name == "nt" else "missing"
    if store is not None:
        try:
            value = store.get_password(SERVICE, key)
        except Exception:
            state = "unavailable"
        else:
            if value:
                return value, "keyring"
    try:
        value = _read_file().get(key, "")
    except (OSError, ValueError):
        return "", "unavailable"
    return value, "file" if value else state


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
    if environ is None or environ is os.environ:
        return _sync()[0]
    added = []
    for key in NAMES:
        if not environ.get(key) and (value := get(key)[0]):
            environ[key] = value
            added.append(key)
    return added


def outside(environ: dict[str, str]) -> dict[str, str]:
    """Leave out the keys this process filled from its stores, for a program that reads them itself."""
    return {k: v for k, v in environ.items() if v != _applied.get(k)}


def refresh() -> dict[str, dict[str, str]]:
    """Reload saved credentials and return only provider state and source."""
    return _sync()[1]


def _sync():
    added, services = [], {}
    with _lock:
        for key in NAMES:
            current = os.environ.get(key)
            if current and current != _applied.get(key):
                _applied.pop(key, None)
                value, source = current, "environment"
            else:
                value, source = _lookup(key)
                if value:
                    if value != current:
                        os.environ[key] = value
                        added.append(key)
                    _applied[key] = value
                elif _applied.pop(key, None) is not None:
                    os.environ.pop(key, None)
            services[key.removesuffix("_API_KEY").lower()] = (
                dict(state="configured", source=source) if value else dict(state=source)
            )
    return added, services


def describe() -> list[dict]:
    """Rows for the player. Never includes a key itself, only its last four characters."""
    rows = []
    for key, label, purpose in KEYS:
        value, where = get(key)
        outside = "" if os.environ.get(key) == _applied.get(key) else os.environ.get(key, "")
        shown = outside or value
        rows.append(dict(key=key, label=label, purpose=purpose, use=USES[key], where=where, environment=bool(outside),
                         tail=shown[-4:] if len(shown) >= 8 else ""))
    return rows
