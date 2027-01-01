"""Offer, open and run the Live player."""

import argparse
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from clipflow.core import processes
from clipflow.live import presence
from clipflow.live.edits.projects import open_video
from clipflow.live.requirements import describe, requirements
from clipflow.setup import api_keys, settings

_opened: dict[Path, subprocess.Popen] = {}  # A player can take a few seconds to register.
_offered: set[Path] = set()  # Folders whose player was opened or already open; one the user closed stays closed.


def _screen(env: dict[str, str]) -> dict[str, str]:
    """Return the variables a Linux window needs to find the user's screen, or an empty dict without one.

    An agent may start its MCP servers without them, so look for the usual sockets of the desktop session.
    """
    if env.get("WAYLAND_DISPLAY") or env.get("DISPLAY"):
        return env
    runtime = env.get("XDG_RUNTIME_DIR") or f"/run/user/{getattr(os, 'getuid', lambda: 0)()}"
    if Path(runtime, "wayland-0").exists():
        return {**env, "XDG_RUNTIME_DIR": runtime, "WAYLAND_DISPLAY": "wayland-0"}
    return {**env, "DISPLAY": ":0"} if Path("/tmp/.X11-unix/X0").exists() else {}


def open_for_render(folder: Path, base: Path) -> bool:
    """Open the player for the first finished video of an edit that was never announced; see `open_for_edit`."""
    return folder not in _offered and open_for_edit(folder, base)


def can_offer_live(folder: Path) -> bool:
    """Offer a choice only when Live is available and no player is open or starting."""
    try:
        if settings.current("CLIPFLOW_OPEN_LIVE") or find_spec("PySide6") is None:
            return False
        if presence.player_open() or presence.watched(folder):
            return False
        if folder in _opened and _opened[folder].poll() is None:
            return False
        return not sys.platform.startswith("linux") or bool(_screen(os.environ.copy()))
    except (OSError, ValueError):
        return False


def open_for_edit(folder: Path, base: Path, *, requested: bool = False) -> bool:
    """Launch Live on request, or automatically when explicitly enabled.

    An edit never depends on the window: a missing player or screen or a failed start is ignored.

    Returns:
        Whether a launch or activation request was sent.
    """
    if not requested and settings.current("CLIPFLOW_OPEN_LIVE") != "1":
        return False
    try:
        if find_spec("PySide6") is None:
            return False
        if not requested and (presence.player_open() or presence.watched(folder)):
            _offered.add(folder)
            return False
        if folder in _opened and _opened[folder].poll() is None and not (requested and presence.player_open()):
            return False
        _offered.discard(folder)
        if getattr(sys, "frozen", False):
            suffix = ".exe" if sys.platform == "win32" else ""
            exe_dir = Path(sys.executable).resolve().parent
            gui_name = "ClipFlowLive" if sys.platform in ("win32", "darwin") else "ClipFlow"
            gui = exe_dir / f"{gui_name}{suffix}"
            target = gui if gui.is_file() else exe_dir / f"clipflow{suffix}"
            command = [str(target), "live", "--folder", str(folder)]
        else:
            command = processes.isolated_python(
                "from clipflow.cli import main; sys.exit(main())", "live", "--folder", str(folder)
            )
        env = api_keys.outside(settings.outside())
        if sys.platform.startswith("linux"):
            env = _screen(env)
            if not env:
                return False
        if requested:
            env.pop("CLIPFLOW_LIVE_BACKGROUND", None)
        else:
            # Another launcher can win the race while this process imports Qt.
            env["CLIPFLOW_LIVE_BACKGROUND"] = "1"
        options: dict[str, Any] = dict(cwd=base, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.name != "nt":
            _opened[folder] = processes.popen(command, start_new_session=True, **options)
        else:
            try:
                # The window should outlive the agent, which may stop its servers as one job.
                flags = processes.HIDDEN | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
                _opened[folder] = processes.popen(command, creationflags=flags, **options)
            except PermissionError:
                _opened[folder] = processes.popen(command, creationflags=processes.HIDDEN, **options)
        _offered.add(folder)
        return True
    except (OSError, ValueError):
        return False


def _project_folder(args: argparse.Namespace) -> Path:
    """Find the Live folder of `--project`."""
    if args.folder != Path("output/live"):
        raise ValueError("Use --project or --folder, not both.")
    root = args.project
    if not root.is_dir() and (Path("output") / root).is_dir():
        root = Path("output") / root
    if not root.is_dir() and not args.video:
        raise ValueError("Choose an existing project directory or start with a video.")
    return root / "output/live"


def _missing_requirements(rows: list[dict]) -> bool:
    """Tell whether the player lacks something it cannot start without."""
    return any(row["required"] and not row["ok"] for row in rows)


def _open_player(folder: Path | None) -> int:
    """Run the player window until it closes and return the exit code."""
    plugin_path = "QT_QPA_PLATFORM_PLUGIN_PATH"
    prior = os.environ.get(plugin_path)
    # Importing the Linux OpenCV wheel can redirect PySide6 to OpenCV's Qt 5 plugins.
    rows = requirements(probe_only=sys.platform != "linux")
    if sys.platform == "linux" and "cv2/qt/plugins" in os.environ.get(plugin_path, ""):
        if prior and "cv2/qt/plugins" not in prior:
            os.environ[plugin_path] = prior
        else:
            os.environ.pop(plugin_path, None)
    if _missing_requirements(rows):
        print("ClipFlow cannot open the player:\n" + describe(rows), file=sys.stderr)
        return 1
    from clipflow.live.window import main as live_qt

    return live_qt.run(folder, base=Path.cwd())


def _run(args: argparse.Namespace) -> int:
    """Publish the given video, if any, then open the player on the chosen folder."""
    explicit = any(arg is not None for arg in (args.folder, args.project, args.video))
    args.folder = args.folder or Path("output/live")
    if args.project is not None:
        args.folder = _project_folder(args)
    if args.video:
        print(open_video(args.video, args.folder))
    return _open_player(args.folder if explicit else None)


def handle_live(args: argparse.Namespace) -> int:
    """Open the Live player, or report what it needs."""
    if args.check:
        rows = requirements()
        print("ClipFlow player requirements\n" + describe(rows))
        return 1 if _missing_requirements(rows) else 0
    try:
        return _run(args)
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, OverflowError) as exc:
        print(f"ClipFlow failed: {exc}", file=sys.stderr)
        return 1
