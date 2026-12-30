"""Check what the player needs before its window opens."""

import shutil

REINSTALL = "Reinstall ClipFlow in this environment: uv sync --locked"


def requirements(*, probe_only: bool = False) -> list[dict]:
    """Report player dependencies, optionally checking video modules without loading them."""
    import importlib
    import importlib.util

    rows = []
    try:
        import PySide6
        from PySide6 import QtMultimedia  # noqa: F401

        rows.append(dict(name="PySide6", required=True, ok=True, detail=PySide6.__version__, fix=""))
    except Exception as exc:
        rows.append(dict(name="PySide6", required=True, ok=False, detail=str(exc)[:160],
                         fix="uv sync --locked"))
    for module, name in (("av", "PyAV"), ("cv2", "OpenCV"), ("numpy", "NumPy")):
        try:
            if probe_only:
                if importlib.util.find_spec(module) is None:
                    raise ModuleNotFoundError(f"No module named '{module}'")
                version = "installed"
            else:
                version = getattr(importlib.import_module(module), "__version__", "installed")
            rows.append(dict(name=name, required=True, ok=True, detail=str(version), fix=""))
        except Exception as exc:
            rows.append(dict(name=name, required=True, ok=False, detail=str(exc)[:160], fix=REINSTALL))
    ffmpeg = shutil.which("ffmpeg")
    rows.append(dict(name="FFmpeg", required=False, ok=bool(ffmpeg), detail=ffmpeg or "not on PATH",
                     fix="Install FFmpeg and add it to PATH to open MKV, MOV, WebM, AVI and non-H.264 video."))
    return rows


def describe(rows: list[dict]) -> str:
    """Format requirement rows for a console."""
    lines = []
    for row in rows:
        mark = "ok" if row["ok"] else ("MISSING" if row["required"] else "optional, missing")
        lines.append(f"  {row['name']:<18} {mark:<18} {row['detail']}")
        if not row["ok"]:
            lines.append(f"  {'':<18} -> {row['fix']}")
    return "\n".join(lines)
