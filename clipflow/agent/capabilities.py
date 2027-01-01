"""Inspect local prerequisites without opening model weights."""

import shutil
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from clipflow.core.files import StagingDirectory
from clipflow.core.workspace import Workspace
from clipflow.setup import features, settings


def _executables() -> dict:
    return {name: shutil.which(name) is not None for name in ("ffmpeg", "ffprobe")}


def _cuda(backend: str) -> dict:
    if backend == "torch":
        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return {"device_count": count, "devices": [torch.cuda.get_device_name(i) for i in range(count)]}
    import ctranslate2

    return {"device_count": ctranslate2.get_cuda_device_count()}


def _inspect(check: Callable[[], Any]) -> Any:
    try:
        return check()
    except Exception as exc:
        # Native library errors can include local paths. Isolate each probe.
        return {"error": type(exc).__name__}


def _blender_status() -> dict:
    """Check local Blender configuration without invoking the renderer."""
    from clipflow.picture.graphics.tools import blender_command, blender_path

    try:
        command = blender_command(blender_path())
    except (OSError, ValueError):
        command = []
    return {
        "configured": bool(command),
        **({"command": command} if command else {}),
    }


def _hyperframes_status() -> dict:
    """Report graphics configuration without executing scripts."""
    from clipflow.picture.graphics.tools import hyperframes_paths, installed_gsap

    try:
        node, cli = hyperframes_paths()
        gsap = installed_gsap()
    except (ValueError, OSError) as error:
        return {
            "configured": False,
            "reason": type(error).__name__ if getattr(error, "filename", None) else str(error),
        }
    return {
        "configured": True,
        # Agents run catalog, add, check and snapshot themselves: none of them has a ClipFlow action.
        "command": [str(node), str(cli)],
        **({"gsap": str(gsap)} if gsap else {}),
    }


def _model_status(ws: Workspace) -> dict:
    """Read each model's state and next step from the list that Live shows in Settings."""
    return {row["id"]: {"state": row["state"], **({"note": row["note"]} if row["note"] else {})}
            for row in features.describe(settings.describe(ws.root)) if row["model"]}


def get_capabilities(ws: Workspace) -> dict:
    """Report configured programs and local models without running them."""
    from clipflow.core.workspace import SHARED_SFX, shared_sfx_root

    return {
        "shared_sfx_folder": _inspect(lambda: SHARED_SFX if shared_sfx_root() else None),
        "executables": _executables(),
        "features": {"blender": _blender_status(), "hyperframes": _hyperframes_status(), **_model_status(ws)},
    }


def health_report(ws: Workspace) -> dict:
    """Also probe output access, graphics cards and model files, without downloading weights."""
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
    return dict(
        get_capabilities(ws), writable=writable,
        cuda={name: _inspect(partial(_cuda, name)) for name in ("torch", "ctranslate2")},
        models={key: model_report(key, workspace=ws) for key in (
            "whisper", "semantic", "clap", "sam", "bandit", "demucs", "rife", "film")},
    )
