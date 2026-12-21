"""Inspect local prerequisites without opening model weights."""

import os
import shutil
from importlib.util import find_spec
from pathlib import Path

from clipflow.dialogue.constants import DEFAULT_ASR_MODEL
from clipflow.infrastructure.model_paths import model_directory


def _file(path: Path) -> str:
    if not path.is_file():
        return "missing"
    return "present" if path.stat().st_size else "empty"


def _clap(ws) -> str:
    from clipflow.application.editing.sound_search import model_directory as clap_directory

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


def _blender_status() -> dict:
    """Check local Blender configuration without invoking the renderer."""
    from clipflow.infrastructure.blender_path import blender_path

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
                         "draft_available": configured and all(shutil.which(cmd) for cmd in ("ffmpeg", "ffprobe"))},
        "scene_object_page_limit": 32,
        "saved_revision_preview": True,
        "session_cache": {"opt_in": True, "max_entries": 32},
        "asset_kinds": ["model", "environment", "texture"],
        "entrypoint": "scene.py",
        "profiles": ["lossless"],
        "requires_confirmation": True,
        "sandboxed": False,
        "preview_frame_limit": 16,
        "first_frame": 1,
    }


def _hyperframes_status() -> dict:
    """Report graphics configuration without executing scripts."""
    from clipflow.infrastructure.graphics_paths import hyperframes_paths

    try:
        hyperframes_paths()
    except (ValueError, OSError) as error:
        return {
            "configured": False,
            "reason": type(error).__name__ if getattr(error, "filename", None) else str(error),
            "runtime_verified": False,
        }
    return {"configured": True, "runtime_verified": False}


def health_report(ws, warning=None):
    """Probe actual output access and installed models without downloading weights."""
    import tempfile

    from clipflow.application.model_setup import model_report

    try:
        folder = ws.contained(ws.root / "output" / "mcp")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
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
    from clipflow.application.mcp.workspace import SHARED_SFX, shared_sfx_root
    from clipflow.bootstrap import create_effects_separator
    from clipflow.rendering.interpolation import _weights
    from clipflow.segmentation.sam2_backend import MODELS

    def sam(filename):
        root = model_directory(os.environ.get("CLIPFLOW_SAM_DIR"), Path(".clipflow-models/segmentation"))
        return _file(root / filename)

    def feature(modules, **files):
        return {
            "missing_modules": [name for name in modules if find_spec(name) is None],
            "weights": {name: _inspect(check) for name, check in files.items()},
        }

    whisper = feature(("faster_whisper", "ctranslate2", "onnxruntime"))
    if probe_runtime and not whisper["missing_modules"]:
        whisper["weights"][DEFAULT_ASR_MODEL] = _inspect(_whisper)
    whisper["weights_checked"] = bool(whisper["weights"])
    hyperframes = _hyperframes_status()
    return {
        "shared_sfx_folder": _inspect(lambda: SHARED_SFX if shared_sfx_root() else None),
        "inference_tested": False,
        "executables": {name: shutil.which(name) is not None for name in ("ffmpeg", "ffprobe")},
        "features": {
            "blender": _blender_status(),
            "hyperframes": {
                **hyperframes,
                "operation": "rerender_graphics",
                "operations": ["render_graphics", "rerender_graphics"],
                "profiles": ["lossless", "prores"],
                "requires_confirmation": True,
                "supports_parameters": True,
                "mcp_render_available": hyperframes["configured"],
            },
            "graphics_sources": {
                "operation": "inspect_graphics_source",
                "nested_layers": True,
                "schema": "clipflow.graphics/1",
                "metadata_suffix": ".graphics.json",
                "media_hash_verified": True,
                "dependency_checks": "existence",
                "executes_scripts": False,
                "render_supported": False,
            },
            "editable_sources": {
                "operation": "replace_layer_source",
                "nested_layers": True,
                "preserves_layer_controls": True,
                "pins_mask_versions": True,
                "new_revision": True,
                "renders_media": False,
                "archives_media": False,
                "alpha_loss_checked": True,
                "alpha_sampling": {
                    "video_max_frames": 8,
                    "png_frames": 1,
                    "mode": "sampled",
                    "override": "allow_alpha_loss",
                    "override_default": False,
                },
            },
            "project_layers": {
                "operation": "render_project", "validation": "sources_and_masks",
                "implicit_base": "base", "render_supported": True,
                "placement": "after adjustments, before ASS and typography",
                "color": "8-bit SDR BT.709", "audio": "project mix only",
            },
            "overlay_providers": {
                "available": ["local"], "network": False,
                "operations": ["search_overlays", "inspect_overlay", "import_overlay"],
                "import": "metadata only, existing workspace path", "license_verified": False,
            },
            "online_overlay_search": {
                "operation": "search_overlays",
                "provider": "pixabay",
                "network": True,
                "pixabay": {"configured": bool(os.getenv("PIXABAY_API_KEY", "").strip()),
                            "cache_hours": 24,
                            "preview": True, "import": True, "max_bytes": 1024**3,
                            "operations": ["inspect_overlay", "import_overlay"],
                },
            },
            "overlay_inspection": {
                **feature(("PIL", "av")),
                "ass_requires": "ffmpeg with libass",
                "screen_preview_only": True,
            },
            "overlay_layers": {
                **feature(("PIL", "numpy", "cv2")),
                "sources": ["png", "video"], "requires": ["ffmpeg", "ffprobe"],
                "base": "CFR SDR", "audio": "first base stream", "editable": True,
                "animation": {
                    "progress": "local_frame / duration_frames", "motion_blur": True,
                },
                "cutout_transform": {"kind": "motion_tile", "mode": "transparent"},
                "groups": "isolated, absolute child clocks", "adjustments": "canvas",
                "color_grade": {
                    "operation": "add_adjustment", "revise": "update_layer",
                    "controls": ["exposure", "contrast", "saturation", "curves"],
                    "mask": "optional composition-clock mask, invert for background",
                },
                "export_composition": {
                    "preflight": True, "native_verified": False, "auto_bake": False,
                },
                "pin_masks_on_render": True,
                "mask_operations": ["key_mask", "segment_mask", "correct_mask", "list_masks",
                                    "activate_mask", "inspect_mask",
                                    "refine_mask", "combine_masks"],
                "mask_review": {
                    "overview": "inspect_mask",
                    "detail": "inspect_mask",
                    "max_frames": 8,
                    "compare": "compare_to",
                    "undo": "activate_mask",
                },
                "sam_cache": {"enabled": os.environ.get("CLIPFLOW_SAM_CACHE") != "0",
                              "capacity": 1, "state": "fresh per request"},
                "sam_importable": find_spec("sam2") is not None and find_spec("torch") is not None,
                "mask_registry": "masks/registry.json",
                "unsupported": ["external_displacement_maps", "source_masks_on_stills", "group_retiming"],
            },
            "whisper": whisper,
            "demucs": {
                **feature(("torch", "demucs")),
                "weights_checked": False,
            },
            "bandit": feature(("torch",), bandit=lambda: _file(create_effects_separator().weights)),
            "clap": feature(("torch", "transformers"), clap=lambda: _clap(ws)),
            "interpolation": feature(
                ("torch",), **{name: lambda n=name: _file(_weights(n)) for name in ("rife", "film")}
            ),
            "segmentation": feature(
                ("torch", "torchvision", "sam2"),
                **{name: lambda f=filename: sam(f) for name, (_, filename) in MODELS.items()},
            ),
        },
        "cuda": {name: _inspect(lambda n=name: _cuda(n)) for name in ("torch", "ctranslate2")}
        if probe_runtime
        else None,
    }
