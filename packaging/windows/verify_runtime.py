"""Exercise installed Windows launchers with a fresh profile and only System32 on PATH."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from clipflow.live.activity import watched


def verify_live(bundle: Path, workspace: Path, env: dict[str, str]) -> None:
    """Wait for the actual player to register its workspace, including deferred startup."""
    folder = workspace / "output/live"
    with subprocess.Popen([bundle / "ClipFlowLive.exe"], cwd=workspace, env=env) as player:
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
            # The offscreen Qt window cannot receive a user close event.
            if player.poll() is None:
                player.terminate()


def verify_mcp(bundle: Path, workspace: Path, env: dict[str, str]) -> None:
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
        [bundle / "clipflow-mcp.exe", "--workspace", workspace],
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
    if not (workspace / ".agents/skills/clipflow-editing/SKILL.md").is_file():
        raise RuntimeError("MCP did not install the editing skill.")


def verify(bundle: Path) -> None:
    """Test an empty workspace without inheriting the development environment."""
    with tempfile.TemporaryDirectory(prefix="ClipFlow test ") as tmp:
        home = Path(tmp)
        workspace = home / "Workspace"
        workspace.mkdir()
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "COMSPEC")}
        env.update(
            PATH=str(Path(env["SYSTEMROOT"]) / "System32"),
            TEMP=tmp,
            TMP=tmp,
            USERPROFILE=tmp,
            APPDATA=tmp,
            LOCALAPPDATA=tmp,
            QT_QPA_PLATFORM="offscreen",
            CLIPFLOW_SKILLS="1",
            CLIPFLOW_OPEN_LIVE="0",
        )
        subprocess.run(
            [bundle / "clipflow.exe", "live", "--check"], cwd=workspace, env=env, check=True, timeout=60
        )
        verify_live(bundle, workspace, env)
        verify_mcp(bundle, workspace, env)
        print("Installed CLI, Live and MCP passed the clean-profile checks.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
