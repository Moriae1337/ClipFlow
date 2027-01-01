"""Locate Blender, HyperFrames and the GSAP script beside it."""

import os
import shutil
import sys
from pathlib import Path
from typing import Optional


def _installed() -> list[Path]:
    """List where Blender's own installer and Steam put it on this system, then the one on PATH."""
    home = Path.home()
    steam = "steamapps/common/Blender"
    if sys.platform == "win32":
        root = os.environ.get("ProgramFiles(x86)")
        found = [Path(root) / "Steam" / steam / "blender.exe"] if root else []
    elif sys.platform == "darwin":
        app = "Blender.app/Contents/MacOS/Blender"
        found = [home / "Applications" / app, Path("/Applications") / app,
                 home / "Library/Application Support/Steam" / steam / app]
    else:
        found = [home / ".local/share/Steam" / steam / "blender", home / ".steam/steam" / steam / "blender"]
    if on_path := shutil.which("blender"):
        found.append(Path(on_path))
    return [path for path in found if path.is_file()]


def blender_path() -> Path:
    """Prefer explicit server configuration over an installed Blender."""
    configured = os.environ.get("CLIPFLOW_BLENDER_EXE")
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            raise ValueError("CLIPFLOW_BLENDER_EXE must be an absolute path")
    elif installed := _installed():
        path = installed[0]
    else:
        raise ValueError("Set CLIPFLOW_BLENDER_EXE to the Blender executable")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError("Blender unavailable. Check CLIPFLOW_BLENDER_EXE")
    return path.resolve(strict=True)


def blender_command(executable: Path) -> list[str]:
    """Build a background Blender command."""
    return [str(executable), "--background", "--factory-startup", "--disable-autoexec", "--offline-mode",
            "--python-exit-code", "1"]


def _configured_file(name: str) -> Path:
    """Resolve an absolute local file configured by the server."""
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Missing configuration: {name}")

    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    if not path.is_file():
        raise FileNotFoundError(f"Configured file not found: {name}")

    return path.resolve(strict=True)


def hyperframes_paths() -> tuple[Path, Path]:
    """Resolve the configured Node.js and HyperFrames CLI files."""
    node = _configured_file("CLIPFLOW_NODE_EXE")
    cli = _configured_file("CLIPFLOW_HYPERFRAMES_CLI")
    if cli.suffix.lower() not in {".js", ".mjs", ".cjs"}:
        raise ValueError("Expected a HyperFrames CLI script")
    return node, cli


def installed_gsap() -> Optional[Path]:
    """Find the GSAP script that is installed beside HyperFrames."""
    try:
        _, cli = hyperframes_paths()
    except (ValueError, OSError):
        return None
    script = cli.parents[2] / "gsap/dist/gsap.min.js" if len(cli.parents) > 2 else None
    return script if script and script.is_file() else None
