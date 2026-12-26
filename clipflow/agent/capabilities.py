"""Inspect local prerequisites without opening model weights."""

import os
import shutil
from importlib.util import find_spec
from pathlib import Path

from clipflow.core.contracts.sound.speech import DEFAULT_ASR_MODEL
from clipflow.core.files import StagingDirectory
from clipflow.core.paths import model_directory


def _file(path: Path) -> str:
    if not path.is_file():
        return "missing"
    return "present" if path.stat().st_size else "empty"


def _clap(ws) -> str:
    from clipflow.sound.sfx.sound_search import model_directory as clap_directory

    folder = clap_directory(ws)
    if not folder.is_dir():
        return "missing"
    entries = list(folder.iterdir())
    for path in entries:
        if not path.resolve().is_relative_to(folder):
            return "invalid_path"
    return (
        "present"
        if any(_file(path) == "present" for path in entries if path.suffix in {".bin", ".safetensors"})
        else "missing"
    )


def _whisper() -> str:
    from faster_whisper.utils import download_model
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        folder = Path(download_model(DEFAULT_ASR_MODEL, local_files_only=True))
    except LocalEntryNotFoundError:
        return "missing"
    return _file(folder / "model.bin")


def _cuda(backend: str) -> dict:
    if backend == "torch":
        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return {"device_count": count, "devices": [torch.cuda.get_device_name(i) for i in range(count)]}
    import ctranslate2

    return {"device_count": ctranslate2.get_cuda_device_count()}


def _inspect(check):
    try:
        return check()
    except Exception as exc:
        # Native library errors can include local paths. Isolate each probe.
        return {"error": type(exc).__name__}


def _blender_status(all_projects_trusted: bool) -> dict:
    """Check local Blender configuration without invoking the renderer."""
    from clipflow.picture.blender.executable import blender_path

    try:
        blender_path()
    except (OSError, ValueError):
        configured = False
    else:
        configured = True
    return {
        "configured": configured,
        "configuration": "CLIPFLOW_BLENDER_EXE",
        "runtime_verified": False,
        "mcp_render_available": configured and all(shutil.which(cmd) for cmd in ("ffmpeg", "ffprobe")),
        "preview_available": configured,
        "operations": ["inspect_blender_scene", "edit_blender_scene", "preview_graphics", "render_graphics",
                       "rerender_graphics", "open_blender_session", "blender_session_step", "close_blender_session"],
        "live_session": {"idle_seconds": 600, "draft_sample_limit": 360,
                         "requires_confirmation": not all_projects_trusted,
                         "draft_available": configured and all(shutil.which(cmd) for cmd in ("ffmpeg", "ffprobe"))},
        "scene_object_page_limit": 32,
        "saved_revision_preview": True,
        "session_cache": {"opt_in": True, "max_entries": 32},
        "asset_kinds": ["model", "environment", "texture"],
        "entrypoint": "scene.py",
        "profiles": ["lossless"],
        "all_projects_trusted": all_projects_trusted,
        "requires_confirmation": not all_projects_trusted,
        "native_scene_requires_confirmation": not all_projects_trusted,
        "sandboxed": False,
        "preview_frame_limit": 16,
        "first_frame": 1,
    }


def _hyperframes_status() -> dict:
    """Report graphics configuration without executing scripts."""
    from clipflow.core.paths import hyperframes_paths

    try:
        node, cli = hyperframes_paths()
    except (ValueError, OSError) as error:
        return {
            "configured": False,
            "reason": type(error).__name__ if getattr(error, "filename", None) else str(error),
            "runtime_verified": False,
        }
    gsap = cli.parents[2] / "gsap/dist/gsap.min.js" if len(cli.parents) > 2 else None
    return {
        "configured": True,
        "runtime_verified": False,
        # Agents run catalog, add, check and snapshot themselves: none of them has a ClipFlow action.
        "command": [str(node), str(cli)],
        **({"gsap": str(gsap)} if gsap and gsap.is_file() else {}),
    }


def health_report(ws, warning=None):
    """Probe actual output access and installed models without downloading weights."""

    from clipflow.setup.models import model_report

    try:
        folder = ws.contained(ws.root / "output" / "mcp")
        folder.mkdir(parents=True, exist_ok=True)
        with StagingDirectory(dir=folder) as tmp:
            probe = Path(tmp) / "probe"
            probe.write_bytes(b"ok")
            probe.replace(probe.with_suffix(".done"))
        writable = True
    except (OSError, ValueError):
        writable = False
    info = get_capabilities(ws, probe_runtime=True)
    models = {key: model_report(key, workspace=ws) for key in (
        "whisper", "semantic", "clap", "sam", "bandit", "demucs", "rife", "film"
    )}
    missing = {k: v["missing_modules"] for k, v in info["features"].items() if v.get("missing_modules")}
    return dict(writable=writable, executables=info["executables"], cuda=info["cuda"],
                warning=warning, models=models, missing_modules=missing, inference_tested=False)


def get_capabilities(ws, probe_runtime: bool = False) -> dict:
    """Report module discovery and local weight files separately from runtime probes."""
    from clipflow.core import graphics_trust
    from clipflow.core.workspace import SHARED_SFX, shared_sfx_root
    from clipflow.picture.rendering.enhance.interpolation import weights_file
    from clipflow.picture.segmentation.sam2_backend import MODELS
    from clipflow.setup.exported import exported
    from clipflow.sound.bandit import BanditEffectsSeparator

    def sam(filename):
        root = model_directory(os.environ.get("CLIPFLOW_SAM_DIR"), Path(".clipflow-models/segmentation"))
        return _file(root / filename)

    def feature(modules, profile=None, **files):
        found = exported(profile, ws) if profile else []
        if found:  # An exported model runs without PyTorch.
            modules, files = ("onnxruntime",), {path.name: lambda p=path: _file(p) for path in found}
        elif profile and any(find_spec(name) is None for name in modules):
            modules, files = ("onnxruntime",), {f"{profile} (ONNX)": lambda: "missing"}
        return {
            "missing_modules": [name for name in modules if find_spec(name) is None],
            "weights": {name: _inspect(check) for name, check in files.items()},
        }

    whisper = feature(("faster_whisper", "ctranslate2", "onnxruntime"))
    if probe_runtime and not whisper["missing_modules"]:
        whisper["weights"][DEFAULT_ASR_MODEL] = _inspect(_whisper)
    whisper["weights_checked"] = bool(whisper["weights"])
    hyperframes = _hyperframes_status()
    all_projects_trusted = getattr(ws, "root", None) is not None and graphics_trust.allowed(ws.root)
    return {
        "shared_sfx_folder": _inspect(lambda: SHARED_SFX if shared_sfx_root() else None),
        "inference_tested": False,
        "executables": {name: shutil.which(name) is not None for name in ("ffmpeg", "ffprobe")},
        "features": {
            "blender": _blender_status(all_projects_trusted),
            "hyperframes": {
                **hyperframes,
                "operation": "rerender_graphics",
                "operations": ["render_graphics", "rerender_graphics"],
                "profiles": ["lossless", "prores"],
                "all_projects_trusted": all_projects_trusted,
                "requires_confirmation": not all_projects_trusted,
                "sandboxed": False,
                "supports_parameters": True,
                "mcp_render_available": hyperframes["configured"],
            },
            "whisper": whisper,
            "demucs": {
                **feature(("torch", "demucs"), "demucs"),
                "weights_checked": False,
            },
            "bandit": feature(("torch",), "bandit", bandit=lambda: _file(BanditEffectsSeparator().weights)),
            "clap": feature(("torch", "transformers"), "clap", clap=lambda: _clap(ws)),
            "interpolation": feature(
                ("torch",),
                next((name for name in ("rife", "film") if exported(name)), None),
                **{name: lambda n=name: _file(weights_file(n)) for name in ("rife", "film")},
            ),
            "segmentation": feature(
                ("torch", "torchvision", "sam2"),
                "sam",
                **{name: lambda f=filename: sam(f) for name, (_, filename) in MODELS.items()},
            ),
        },
        "cuda": {name: _inspect(lambda n=name: _cuda(n)) for name in ("torch", "ctranslate2")}
        if probe_runtime
        else None,
    }
