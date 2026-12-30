"""Exercise installed launchers without the checkout, shell profile or Python environment."""

import json
import os
import plistlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from build import bundle_executables_dir

from clipflow.live.presence import watched


def verify_live(player_path: Path, workspace: Path, env: dict[str, str]) -> None:
    """Wait for the actual player to register its workspace, including deferred startup."""
    folder = workspace / "output/live"
    # Finder can start an application at the filesystem root.
    cwd = workspace if sys.platform == "win32" else Path("/")
    with subprocess.Popen([player_path], cwd=cwd, env=env) as player:
        try:
            deadline = time.monotonic() + 60
            while not watched(folder):
                if player.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Live failed to open its workspace (exit {player.poll()}).")
                time.sleep(0.1)
            time.sleep(2)
            if player.poll() is not None or not watched(folder):
                raise RuntimeError("Live closed during startup.")
        finally:
            if player.poll() is None:
                player.terminate()


def verify_mcp(server: Path, workspace: Path, env: dict[str, str]) -> None:
    """Check initialization and installation of the bundled skills."""
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "installer-test", "version": "1"},
        },
    }
    result = subprocess.run(
        [server, "--workspace", workspace],
        cwd=workspace,
        env=env,
        input=json.dumps(request) + "\n",
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=90,
    )
    if "result" not in json.loads(result.stdout):
        raise RuntimeError("MCP initialization failed.")
    for resource in (
        "AGENTS.md",
        "INDEX.md",
        ".agents/skills/clipflow-editing/SKILL.md",
        ".agents/skills/clipflow-editing/references/python.md",
        ".agents/skills/clipflow-performance/references/python-rendering.md",
        ".agents/skills/clipflow-performance/references/effect-performance.md",
    ):
        if not (workspace / resource).is_file():
            raise RuntimeError(f"MCP did not install {resource}.")


def verify_media(tools: Path, suffix: str, workspace: Path, env: dict[str, str]) -> None:
    """Check both relocated executables with a real H.264 round trip."""
    video = workspace / "one frame.mp4"
    subprocess.run(
        [
            tools / f"ffmpeg{suffix}",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=64x64",
            "-frames:v",
            "1",
            "-c:v",
            "libx264",
            video,
        ],
        env=env,
        cwd=workspace,
        check=True,
        timeout=30,
    )
    codec = subprocess.check_output(
        [
            tools / f"ffprobe{suffix}",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
            video,
        ],
        env=env,
        cwd=workspace,
        text=True,
        timeout=30,
    )
    if codec.strip() != "h264":
        raise RuntimeError(f"Unexpected video codec: {codec!r}")


def verify(bundle: Path) -> None:
    """Test the desktop workspace, media tools and agent with a fresh user profile."""
    executables = bundle_executables_dir(bundle)
    suffix = ".exe" if sys.platform == "win32" else ""
    with tempfile.TemporaryDirectory(prefix="ClipFlow test ") as tmp:
        home = Path(tmp).resolve()
        env = dict(
            PATH="/usr/bin:/bin",
            HOME=str(home),
            TMPDIR=tmp,
            CLIPFLOW_SETTINGS=str(home / ".clipflow/settings.json"),
            CLIPFLOW_SKILLS="1",
            CLIPFLOW_OPEN_LIVE="0",
        )
        if sys.platform == "win32":
            env.update({key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "COMSPEC")})
            env.update(
                PATH=str(Path(env["SYSTEMROOT"]) / "System32"),
                TEMP=tmp,
                TMP=tmp,
                USERPROFILE=tmp,
                APPDATA=tmp,
                LOCALAPPDATA=tmp,
                QT_QPA_PLATFORM="offscreen",
            )
            workspace = home / "Workspace"
            workspace.mkdir()
            tools = executables / "_internal/bin"
            player = executables / "ClipFlowLive.exe"
        elif sys.platform == "darwin":
            info = plistlib.loads((bundle / "Contents/Info.plist").read_bytes())
            if info["CFBundleExecutable"] != "ClipFlowLive" or info.get("LSBackgroundOnly"):
                raise RuntimeError("Finder must open Live in the foreground.")
            player = executables / info["CFBundleExecutable"]
            workspace = home / "Library/Application Support/ClipFlow/Workspace"
            tools = bundle / "Contents/Frameworks/bin"
        else:
            env.update(DISPLAY=os.environ["DISPLAY"], QT_QPA_PLATFORM="xcb", XDG_DATA_HOME=str(home / "data"))
            if "XAUTHORITY" in os.environ:
                env["XAUTHORITY"] = os.environ["XAUTHORITY"]
            player = executables / "ClipFlow"
            workspace = home / "data/clipflow/workspace"
            tools = Path("/usr/bin")
        report = subprocess.check_output(
            [executables / f"clipflow{suffix}", "live", "--check"], cwd=home, env=env, encoding="utf-8", timeout=60
        )
        print(report)
        if os.path.normcase(tools / f"ffmpeg{suffix}") not in os.path.normcase(report):
            raise RuntimeError("Live did not find the expected FFmpeg.")
        with patch.dict(os.environ, CLIPFLOW_SETTINGS=env["CLIPFLOW_SETTINGS"]):
            verify_live(player, workspace, env)
        verify_media(tools, suffix, workspace, env)
        verify_mcp(executables / f"clipflow-mcp{suffix}", workspace, env)
        print("Installed CLI, Live and MCP passed the clean-profile checks.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
