"""PyInstaller runtime hook executed before any ClipFlow entry point starts."""

import os
import sys
from pathlib import Path


def _configure_bundled_tools() -> None:
    """Prepend bundled executable directories to PATH so FFmpeg and FFprobe resolve."""
    if not getattr(sys, "frozen", False):
        return
    exe_dir = Path(sys.executable).resolve().parent
    internal_dir = Path(getattr(sys, "_MEIPASS", exe_dir))
    candidates = [exe_dir / "bin", internal_dir / "bin"]
    existing = [str(path) for path in candidates if path.is_dir()]
    current = os.environ.get("PATH", "")
    parts = existing + ([current] if current else [])
    if sys.platform == "darwin":
        # Finder launches do not inherit the shell's Homebrew paths.
        parts.extend(path for path in ("/opt/homebrew/bin", "/usr/local/bin") if Path(path).is_dir())
    if parts:
        os.environ["PATH"] = os.pathsep.join(parts)
    os.environ.setdefault("CLIPFLOW_FROZEN", "1")


_configure_bundled_tools()
