"""Keep local paths in one user settings file; process and agent environments still take precedence."""

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional

from clipflow.core.files import write_json_atomic
from clipflow.core.paths import cache_root, data_root, model_directory
from clipflow.core.project_folder import KEY as PROJECT_DIR
from clipflow.core.project_folder import settings_file

RESOLUTIONS = {720: "720p", 1080: "Full HD", 1440: "2K", 2160: "4K"}
PREVIEW_HEIGHTS = ("1080", "720", "480")
AUTO_FPS = 60
MAX_CRF = 51


def resolution_box(height: int) -> tuple[int, int]:
    """Return the landscape bounds of a resolution preset before fitting the footage."""
    return round(height * 16 / 9), height


FULL_HD = resolution_box(1080)

# key, label, kind, purpose (why it exists), impact (what stops working without it)
FIELDS = (
    ("CLIPFLOW_DATA_DIR", "Global folder", "dir",
     "Choose a folder for shared media, models and cache.",
     "Not set. Each workspace keeps its own analysis and cache."),
    (PROJECT_DIR, "Project folder", "dir",
     "The agent looks here first for this project's media and saves new files here.",
     "Not set. Only the global folder is used."),
    ("CLIPFLOW_LIBRARY_DIR", "Media library", "dir",
     "Remembers analyzed videos, so nothing gets analyzed twice.",
     "All workspaces share one catalog."),
    ("CLIPFLOW_CACHE_DIR", "Cache folder", "dir",
     "Choose where ClipFlow stores temporary data to speed up repeat edits.",
     "Each workspace keeps its own cache."),
    ("CLIPFLOW_MODELS_DIR", "Models folder", "dir",
     "Choose where to save new model downloads.",
     "Each workspace looks for its own models."),
    ("CLIPFLOW_CLAP_DIR", "Sound search (CLAP)", "dir",
     "Finds sounds by description, like 'heavy punch' or 'sword clash'.",
     "The agent can't find sounds by description."),
    ("CLIPFLOW_SAM_DIR", "Cut-out masks (SAM 2)", "dir",
     "Cuts people out of the background, for glow or text behind them.",
     "No cut-outs or effects behind people."),
    ("CLIPFLOW_BANDIT_DIR", "Audio split (Bandit)", "dir",
     "Splits sound into voice, music and effects.",
     "The agent can't pull the voice out of the original music."),
    ("CLIPFLOW_VFI_DIR", "Smooth slow motion", "dir",
     "Adds in-between frames, so slow motion stays smooth.",
     "Slow motion will look choppy."),
    ("CLIPFLOW_BLENDER_EXE", "Blender", "file",
     "Create 3D titles, camera moves and physics simulations.",
     "No 3D scenes."),
    ("CLIPFLOW_NODE_EXE", "Node.js", "file",
     "Runs on Node.js.",
     "No HyperFrames graphics."),
    ("CLIPFLOW_HYPERFRAMES_CLI", "HyperFrames", "file",
     "Animated titles, logos and motion graphics. You can change the text later.",
     "No HyperFrames graphics."),
    ("CLIPFLOW_SAM_CACHE", "Reuse masks", "flag",
     "Reuses finished masks, so re-renders are faster.",
     ""),
    ("CLIPFLOW_MEMORY", "Agent Memory", "flag",
     "Open the file to edit rules for every project. Chat instructions take priority.",
     ""),
    ("CLIPFLOW_RESOLUTION", "Default resolution", "choice",
     f"New edits keep the original shape. Auto uses up to {FULL_HD[1]}p.", ""),
    ("CLIPFLOW_FPS", "Default frame rate", "choice",
     f"Choose frames per second for new edits. Auto follows the footage up to {AUTO_FPS} fps.", ""),
    ("CLIPFLOW_PREVIEW_QUALITY", "Preview quality", "choice",
     "Lower the playback resolution for smoother viewing. Exports stay full quality.", ""),
    ("CLIPFLOW_EXPORT_DIR", "Export folder", "dir",
     "Choose where Ctrl+S starts when you save a video.", "Live uses your Videos folder."),
    ("CLIPFLOW_VIDEO_CRF", "Export quality", "choice",
     "Lower numbers give more detail and larger files.", ""),
    ("CLIPFLOW_OPEN_LIVE", "Live on new edits", "choice",
     "Ask in chat lets the agent offer to open Live once per edit.",
     "Manual keeps Live closed until you open it. Versions are saved in every mode."),
)
KEYS = {f[0]: f for f in FIELDS}
# Suggested values of each "choice" setting and their labels; "" keeps the built-in default.
CHOICES = {
    "CLIPFLOW_RESOLUTION": (("", "Auto"), *((str(h), "4K" if h == 2160 else f"{h}p") for h in RESOLUTIONS)),
    "CLIPFLOW_FPS": (("", "Auto"), *((str(fps), f"{fps} fps") for fps in (24, 30, AUTO_FPS))),
    "CLIPFLOW_PREVIEW_QUALITY": (("", "Auto"), *((h, f"Up to {h}p") for h in PREVIEW_HEIGHTS)),
    "CLIPFLOW_VIDEO_CRF": (("", "14, highest"), ("17", "17, high, smaller file"), ("21", "21, good, smallest file")),
    "CLIPFLOW_OPEN_LIVE": (("", "Ask in chat"), ("0", "Manual"), ("1", "Automatic")),
}
# Settings that also take a typed value, with the hint their field shows.
TYPED = {
    "CLIPFLOW_VIDEO_CRF": f"Pick one or type a number from 0 to {MAX_CRF}.",
}
# Plain settings shown in each section of Live.
SECTIONS = dict(
    general=("CLIPFLOW_DATA_DIR", PROJECT_DIR, "CLIPFLOW_OPEN_LIVE"),
    editing=("CLIPFLOW_RESOLUTION", "CLIPFLOW_FPS", "CLIPFLOW_VIDEO_CRF", "CLIPFLOW_PREVIEW_QUALITY",
             "CLIPFLOW_EXPORT_DIR"),
)


def _choice(key: str, value: str) -> str:
    """Return the stored form of a suggested or typed value.

    Raises:
        ValueError: The value is not allowed; the message is for the user.
    """
    value = value.strip()
    if value in dict(CHOICES[key]):
        return value
    if key not in TYPED:
        raise ValueError(f"Choose one of {', '.join(name for name, _ in CHOICES[key] if name)}.")
    if not re.fullmatch("[0-9]{1,3}", value) or int(value) > MAX_CRF:
        raise ValueError(f"Type a whole number from 0 to {MAX_CRF}.")
    return str(int(value))


def chosen(key: str, value: str) -> str:
    """Return the usable form of a stored choice. A typo in the file counts as nothing chosen."""
    try:
        return _choice(key, value)
    except ValueError:
        return ""


def _choice_label(key: str, value: str) -> str:
    return dict(CHOICES[key]).get(value) or value


# Setting of each model folder and its name in the model store.
MODEL_FOLDERS = {
    "CLIPFLOW_BANDIT_DIR": "bandit",
    "CLIPFLOW_CLAP_DIR": "clap",
    "CLIPFLOW_SAM_DIR": "segmentation",
    "CLIPFLOW_VFI_DIR": "interpolation",
    "CLIPFLOW_ENHANCEMENT_DIR": "enhancement",
}


def model_folder(key: str, env: Optional[Mapping[str, str]] = None, base: Path = Path()) -> Path:
    """Return the folder a model setting points at, or its place in the model store.

    Args:
        key: Name of the setting, one of `MODEL_FOLDERS`.
        env: Variables to read, this process's by default.
        base: Folder that holds the store when no shared one is set.
    """
    env = os.environ if env is None else env
    return model_directory(env.get(key) or None, base / ".clipflow-models" / MODEL_FOLDERS[key], env)


_applied: set[str] = set()


def load() -> dict[str, str]:
    """Read known string values only. A broken file behaves like an empty one."""
    file = settings_file()
    try:
        if file.is_symlink() or not file.is_file():
            return {}
        data = json.loads(file.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in KEYS and isinstance(v, str) and v}


def apply() -> None:
    """Fill unset variables from the file. Existing environment values always win."""
    _applied.update(_fill(os.environ, load()))


def _fill(environ: MutableMapping[str, str], saved: Mapping[str, str]) -> list[str]:
    """Copy saved values into unset variables of `environ` and return the names of those it filled."""
    added = []
    for key, value in saved.items():
        if not environ.get(key):
            environ[key] = value
            added.append(key)
    return added


def validate(key: str, value: str) -> str:
    """Return a cleaned value for one setting.

    Raises:
        ValueError: The setting is unknown or the value unusable; the message is for the user.
    """
    if key not in KEYS:
        raise ValueError("Unknown setting.")
    value = value.strip().strip('"')
    kind = KEYS[key][2]
    if not value:
        return ""
    if kind == "flag":
        if value not in ("0", "1"):
            raise ValueError("Use 1 or 0.")
        return value
    if kind == "choice":
        return _choice(key, value)
    target = Path(value).expanduser()
    if not target.is_absolute():
        example = "C:\\ClipFlow" if os.name == "nt" else str(Path.home() / "ClipFlow")
        raise ValueError(f"Use a full path such as {example}.")
    if kind == "file" and not target.is_file():
        raise ValueError("This file does not exist.")
    if kind == "dir" and target.exists() and not target.is_dir():
        raise ValueError("This is a file, not a folder.")
    if key in (PROJECT_DIR, "CLIPFLOW_EXPORT_DIR") and not target.is_dir():
        raise ValueError("This folder does not exist. Create it first.")
    return str(target)


def save(key: str, value: str) -> None:
    """Store or clear one value. Running agents keep their values until restarted.

    Args:
        key: Name of the setting.
        value: New value, or an empty string to clear it.

    Raises:
        ValueError: The value is unusable or the settings file is a link.
    """
    value = validate(key, value)
    file = settings_file()
    if file.is_symlink():
        raise ValueError("Settings must be a regular file.")
    data = load()
    if value:
        data[key] = value
    else:
        data.pop(key, None)
    write_json_atomic(file, dict(sorted(data.items())))
    refresh()


def refresh() -> None:
    """Re-read the file into this process, replacing values it filled earlier; outside values still win."""
    for key in _applied:
        os.environ.pop(key, None)
    _applied.clear()
    apply()


def same_path(a: str, b: str) -> bool:
    """Compare paths using the system's separator and case rules."""
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def outside() -> dict[str, str]:
    """Return this process's variables without the ones filled from the file.

    A program that reads the file itself gets these.
    """
    return {k: v for k, v in os.environ.items() if k not in _applied}


def current(key: str) -> str:
    """Return the value a new ClipFlow command would use now, including edits saved in this process."""
    return outside().get(key) or load().get(key, "")


def _resolve(key: str, env: Mapping[str, str], base: Path) -> Optional[Path]:
    """Return the configured or default path for this setting, if any."""
    value = env.get(key) or None
    if key in MODEL_FOLDERS:
        return model_folder(key, env, base)
    if key == "CLIPFLOW_LIBRARY_DIR":
        root = data_root(env)
        return Path(value) if value else root / "library" if root else None
    if key == "CLIPFLOW_CACHE_DIR":
        return cache_root(env)
    return Path(value) if value else None


def _state(key: str, kind: str, env: Mapping[str, str], base: Path) -> tuple[str, str]:
    """Return the state of one setting and the value or path behind it.

    Returns:
        `ready`, `missing`, `off` (not configured, feature unavailable) or `builtin` (works without
        setup), and the text to show.
    """
    if kind == "flag":
        return ("off", "off") if env.get(key) == "0" else ("ready", "on")
    if kind == "choice":
        return "ready", _choice_label(key, chosen(key, env.get(key, "")))
    try:
        where = _resolve(key, env, base)
    except (OSError, ValueError):
        return "missing", "invalid path"
    if where is None:
        return ("builtin", "") if key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR",
                                          "CLIPFLOW_MODELS_DIR", "CLIPFLOW_EXPORT_DIR", PROJECT_DIR) else ("off", "")
    if kind == "file":
        found = where.is_file()
    else:
        found = where.is_dir() and (key not in MODEL_FOLDERS or any(where.iterdir()))
    return ("ready" if found else "missing"), str(where)


def _source(key: str, row: dict, env: Mapping[str, str]) -> str:
    """Return where the value ClipFlow uses comes from, in plain words."""
    if row["environment"]:
        return "set in the environment"
    if row["value"]:
        return "saved here"
    if row["state"] == "builtin":
        return "built-in default"
    if key in MODEL_FOLDERS:
        if env.get("CLIPFLOW_MODELS_DIR"):
            return "follows the models folder"
        return "follows the global folder" if env.get("CLIPFLOW_DATA_DIR") else "default folder"
    if key in ("CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR") and env.get("CLIPFLOW_DATA_DIR"):
        return "follows the global folder"
    if row["kind"] in ("flag", "choice"):
        return "default"
    return ""


def _health(row: dict) -> None:
    """Add `health` (ready, attention or optional), the path in use as `used` and a short `note` to a row."""
    flag = row["kind"] == "flag"
    row["used"] = row["where"] if row["state"] in ("ready", "missing") else ""
    if row["state"] in ("ready", "builtin"):
        row["health"] = "ready"
        row["note"] = "On." if flag else row["impact"] if row["state"] == "builtin" else ""
        return
    if row["state"] == "missing":
        row["health"] = "attention"
        row["note"] = f"Not found in {row['where']}. {row['impact']}".strip()
        return
    row["health"] = "optional"
    row["note"] = "Off." if flag else (row["impact"] or "Not set.")


def describe(base: Optional[Path] = None) -> list[dict]:
    """Return one row per setting for the player.

    Args:
        base: Folder of the project, the current one by default.

    Returns:
        Dicts with the saved `value`, the real `state`, `health` and `source`, and the overriding
        `environment` value.
    """
    base = Path(base or Path.cwd())
    saved = load()
    env = outside()
    _fill(env, saved)
    rows = []
    for key, label, kind, purpose, impact in FIELDS:
        state, where = _state(key, kind, env, base)
        row: dict[str, Any] = dict(key=key, label=label, kind=kind, purpose=purpose, impact=impact,
                                   value=saved.get(key, ""), state=state, where=where,
                                   environment="" if key in _applied else os.environ.get(key, ""))
        if kind == "choice":
            row["options"] = CHOICES[key]
            row["chosen"] = chosen(key, env.get(key, ""))
            row["hint"] = TYPED.get(key, "")
        row["source"] = _source(key, row, env)
        _health(row)
        rows.append(row)
    return rows
