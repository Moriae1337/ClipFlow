"""Locate Blender without running a workspace executable."""

import os
from pathlib import Path


def blender_path() -> Path:
    """Prefer explicit server configuration over the Windows Steam install."""
    configured = os.environ.get("CLIPFLOW_BLENDER_EXE")
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            raise ValueError("CLIPFLOW_BLENDER_EXE must be an absolute path")
    elif os.name == "nt" and os.environ.get("ProgramFiles(x86)"):
        path = Path(os.environ["ProgramFiles(x86)"]) / "Steam/steamapps/common/Blender/blender.exe"
    else:
        raise ValueError("Set CLIPFLOW_BLENDER_EXE to the Blender executable")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError("Blender unavailable. Check CLIPFLOW_BLENDER_EXE")
    return path.resolve(strict=True)
