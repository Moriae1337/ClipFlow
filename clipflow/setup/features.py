"""What a person turns on in Settings: models, graphics tools and online sources, each with its next step."""

import importlib.util
from typing import Optional

from clipflow.setup import models
from clipflow.setup.onnx_models import PROFILES, exported

# Built from the rows of `settings.describe`: id, label, one line, settings, Python modules,
# the extra that installs them and the model profile that Download fetches.
FEATURES = (
    ("sound_search", "CLAP", "find sound effects by description", ("CLIPFLOW_CLAP_DIR",),
     ("torch", "transformers"), "clap", "clap"),
    ("masks", "SAM", "cut out people and objects", ("CLIPFLOW_SAM_DIR",), ("torch", "sam2"), None, "sam"),
    ("dialogue", "BANDIT", "separate voice from music", ("CLIPFLOW_BANDIT_DIR",), ("torch", "librosa"), "bandit", "bandit"),
    ("slow_motion", "RIFE", "smooth slow motion", ("CLIPFLOW_VFI_DIR",), ("torch",),
     "interpolation", "rife"),
    ("titles", "HyperFrames", "motion graphics from HTML", ("CLIPFLOW_HYPERFRAMES_CLI", "CLIPFLOW_NODE_EXE"),
     (), None, None),
    ("scenes", "Blender", "3D scenes, depth and physics", ("CLIPFLOW_BLENDER_EXE",), (), None, None),
)
# Super-resolution models the agent may use at export; it compares them on the shot and picks one.
UPSCALE_MODELS = (
    ("anime", "AnimeVideo v3", "upscale drawn footage",
     "Makes anime and drawings bigger with clean lines. Fast, but can simplify faces."),
    ("general", "Real-ESRGAN", "upscale live action and CGI",
     "Makes live action, games and CGI bigger and sharper. Can smooth skin or shimmer."),
    ("realbasicvsr", "RealBasicVSR", "restore compressed footage",
     "Cleans up badly compressed video. The slowest one, and may make up texture."),
)
# Card order in the player: sound, picture, graphics, then search and online sources.
ORDER = ("whisper", "sound_search", "dialogue", "demucs", "masks", "slow_motion", "film", "upscale_anime",
         "upscale_general", "upscale_realbasicvsr", "titles", "scenes", "semantic", "openverse")


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _modules(profile: Optional[str], modules: tuple) -> tuple:
    """Return the Python modules a feature needs.

    That is ONNX Runtime, unless the model already runs on an installed PyTorch.
    """
    if profile not in PROFILES or not exported(profile) and all(_installed(module) for module in modules):
        return modules
    return ("onnxruntime",)


def _missing_modules(profile: Optional[str], modules: tuple) -> list[str]:
    return [module for module in _modules(profile, modules) if not _installed(module)]


def _install_note(missing: list[str], extra: Optional[str]) -> str:
    needs = f"Needs {', '.join(missing)} in ClipFlow's Python"
    return f"{needs}: uv sync --extra {extra}" if extra else f"{needs}."


def _feature(name: str, title: str, line: str, state: str, note: str, purpose: str = "", *, keys: tuple = (),
             group: str = "local", profile: Optional[str] = None) -> dict:
    """Build a Live feature card with download and removal actions for its current state."""
    return dict(id=name, label=title, line=line, keys=list(keys), state=state,
                note=note, profile=profile if state == "download" else None, model=profile,
                removal=models.removal_plan(profile) if profile and state == "ready" else None,
                group=group, purpose=purpose)


def describe(rows: list[dict]) -> list[dict]:
    """Return one card per feature with a single state and its next step.

    Args:
        rows: Rows of `settings.describe`.

    Returns:
        Dicts with `id`, `label`, `line`, `keys`, `state` (ready, download, install, attention or
        setup), `note`, `profile` to download, `model` and, for a downloaded one, its `removal` plan.
    """
    by_key = {row["key"]: row for row in rows}
    found = []
    for name, title, line, keys, modules, extra, profile in FEATURES:
        parts = [by_key[key] for key in keys]
        missing = _missing_modules(profile, modules)
        ready = all(part["health"] == "ready" for part in parts)
        needs_file = not missing and profile is not None and _file_missing(profile, modules)
        if missing:
            state = "install"
            note = _install_note(missing, extra)
        elif ready and not needs_file:
            state = "ready"
            note = ""
        elif profile and (needs_file or any(part["state"] == "missing" for part in parts)):
            state = "download"
            note = f"Not downloaded yet. It goes to {parts[0]['where']}."
        elif any(part["health"] == "attention" for part in parts):
            state = "attention"
            note = next(part["note"] for part in parts if part["health"] == "attention")
        else:
            state = "setup"
            note = next((part["impact"] for part in parts if part["health"] != "ready"), "")
        found.append(_feature(name, title, line, state, note, keys=keys, profile=profile,
                              group="local" if profile else "tool"))
    return sorted(found + _keyless_features(), key=lambda f: ORDER.index(f["id"]) if f["id"] in ORDER else 99)


def _file_missing(profile: str, modules: tuple) -> bool:
    """Return whether a model file is absent although its folder exists, as when RIFE's holds only FILM."""
    if exported(profile):
        return False
    if not all(_installed(module) for module in modules):
        return True  # PyTorch weights alone cannot run.
    if profile == "rife":
        from clipflow.picture.rendering.enhance.interpolation import weights_file

        return not weights_file("rife").is_file()
    if profile not in ("sam", "bandit"):
        return False
    from clipflow.setup.pytorch_models import prepare_file

    return prepare_file(profile, fetch=False)["status"] != "present"


def _keyless_features() -> list[dict]:
    """Return the features without a setting: models in shared caches and free online sources."""
    def model(name, title, line, purpose, modules, extra):
        missing = _missing_modules(name, modules)
        if missing:
            return _feature(name, title, line, "install", _install_note(missing, extra), purpose)
        # PyTorch weights alone cannot run.
        usable = all(_installed(module) for module in modules) or bool(exported(name))
        present = usable and models.model_report(name).get("status") == "present"
        return _feature(name, title, line, "ready" if present else "download",
                        "" if present else "Not downloaded yet.", purpose, profile=name)

    whisper = model("whisper", "Whisper", "speech to timed text",
                    "Turns speech into text, for finding lines. Works offline.", ("faster_whisper", "ctranslate2"), "whisper")
    demucs = model("demucs", "Demucs", "clean voice for single phrases",
                   "Cleans music and noise off the lines you keep, so you hear them over the song.", ("torch", "demucs"), "demucs")
    film = model("film", "FILM", "slow motion for large movement",
                 "Like RIFE, but slower and often cleaner on big, fast moves.", ("torch",), "interpolation")
    search = model("semantic", "MiniLM", "find visual effects by description",
                   "Ranks effects and overlays by the meaning of an English search, like 'soft golden glow'. Works offline.",
                   ("transformers", "sentence_transformers"), "semantic")
    upscale = [model(f"upscale_{key}", title, line, purpose, ("torch",), "enhancement")
               for key, title, line, purpose in UPSCALE_MODELS]
    openverse = _feature("openverse", "Openverse", "free sound effects (CC0)", "ready", "No key needed.",
                         "Free sound effects from the web. Check the licence before you publish.", group="online")
    return [whisper, demucs, film, *upscale, search, openverse]
