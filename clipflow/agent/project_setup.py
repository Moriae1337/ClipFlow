"""Prepare a folder of footage and connect one agent to it for `clipflow setup`."""

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

from clipflow.agent.edit import Edit
from clipflow.core import processes
from clipflow.core.files import StagingDirectory
from clipflow.picture.effects import basic
from clipflow.setup import settings
from clipflow.setup.agents import SOURCE, codex_config
from clipflow.setup.installer import add_server

# The instructions each agent reads in a project, and its own list of servers there.
INSTRUCTIONS = dict(claude="CLAUDE.md", codex="AGENTS.md", gemini="GEMINI.md", antigravity="GEMINI.md")
PROJECT_SERVERS = dict(claude=".mcp.json", gemini=".gemini/settings.json", antigravity=".agents/mcp_config.json")
PYTHON_NOTE = "Run ClipFlow scripts from this folder with "


def check_folder(folder: Path) -> Path:
    """Return the full path of a video folder that can be set up.

    Raises:
        ValueError: The folder or this installation is unsuitable; the message says what to do.
    """
    if getattr(sys, "frozen", False):
        raise ValueError("The desktop app has no Python for edit scripts. Follow AGENT_SETUP.md to install from source.")
    root = folder.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"{root} is not a folder. Create it first.")
    if root.is_relative_to(SOURCE):
        raise ValueError("Choose a folder outside ClipFlow.")
    return root


def shared_folder(chosen: Path | None) -> Path | None:
    """Save one folder for models and the Library, so a download works in every video folder.

    Folders the user already chose stay, unless `chosen` replaces them.

    Returns:
        The shared folder, or None when only a separate models folder is set.
    """
    current = settings.current("CLIPFLOW_DATA_DIR")
    if chosen is None and (current or settings.current("CLIPFLOW_MODELS_DIR")):
        return Path(current) if current else None
    target = (chosen or Path.home() / "ClipFlowData").expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    settings.save("CLIPFLOW_DATA_DIR", str(target))
    return target


def remember_python(root: Path, agent: str) -> Path:
    """Tell later sessions of this agent which Python has `clipflow`, and return the changed file."""
    path = root / INSTRUCTIONS[agent]
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    kept = [line for line in text.splitlines() if not line.startswith(PYTHON_NOTE)]
    note = f"{PYTHON_NOTE}`{sys.executable}`. Other Python installations do not have `clipflow`."
    path.write_text("\n".join([*kept, *([""] if kept and kept[-1] else []), note, ""]), encoding="utf-8")
    return path


def connect(root: Path, agent: str) -> str:
    """Add ClipFlow's MCP server to one agent and return where it was added.

    Codex has one list for all projects, so its `clipflow` entry moves to this folder. Other agents keep an
    entry they already have for the folder.

    Raises:
        OSError: The agent or its configuration could not be used.
        ValueError: The configuration is malformed.
    """
    python = Path(sys.executable)
    server = python.with_name("clipflow-mcp" + python.suffix)
    if not server.is_file():
        raise FileNotFoundError(f"{server} is missing. Run `uv sync --locked` again.")
    program = shutil.which(agent) if agent in ("claude", "codex") else None
    if program:
        command = [program, "mcp", "add", "clipflow", "--", str(server), "--workspace", str(root)]
        done = processes.run(command, cwd=root, stdin=subprocess.DEVNULL, capture_output=True,
                             encoding="utf-8", errors="replace", timeout=60)
        if done.returncode and "already exists" not in done.stdout + done.stderr:
            raise OSError((done.stderr or done.stdout).strip()[-300:])
        return f"{agent} mcp"
    path = codex_config() if agent == "codex" else root / PROJECT_SERVERS[agent]
    if not add_server(path, server, root) and agent == "codex":
        entry = tomllib.loads(path.read_text(encoding="utf-8-sig"))["mcp_servers"].get("clipflow", {})
        if str(root) not in entry.get("args", []):
            raise ValueError(f"{path} connects ClipFlow to another folder. Set its --workspace to {root}.")
    return str(path)


def _draw(n: int) -> np.ndarray:
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[130:230, 40 + n * 18:140 + n * 18] = (120, 230, 140)
    return basic.glow(frame)


def render_check(root: Path) -> None:
    """Render one second of video in a scratch folder of the project. A failed render raises."""
    output = root / "output"
    output.mkdir(exist_ok=True)
    with StagingDirectory(output, ".tmp-") as scratch:
        Edit(scratch, fps=24).render(_draw, frames=24, output="check.mp4", workers=1)
