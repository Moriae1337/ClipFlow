"""Child processes must never read or wait on the MCP protocol input."""

import ast
import json
import subprocess
import sys
import textwrap
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "clipflow"
# The preview base command is run by renderer.py with stdin=subprocess.DEVNULL.
RUN_WITH_DEVNULL = {"picture/rendering/commands.py"}


def _reads_stdin(items: list) -> bool:
    """Return whether FFmpeg takes an input from its own stdin pipe, which disables interaction."""
    return any(a == "-i" and b in ("-", "pipe:", "pipe:0") for a, b in zip(items, items[1:]))


def test_every_literal_ffmpeg_command_disables_stdin_interaction():
    unguarded = []
    for path in sorted(PACKAGE.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if '"ffmpeg"' not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, (ast.List, ast.Tuple)) or len(node.elts) <= 2:
                continue
            items = [item.value if isinstance(item, ast.Constant) else None for item in node.elts]
            if items[0] != "ffmpeg" or "-nostdin" in items or _reads_stdin(items):
                continue
            location = path.relative_to(PACKAGE).as_posix()
            if location not in RUN_WITH_DEVNULL:
                unguarded.append(f"{location}:{node.lineno}")
    assert unguarded == []


def test_child_programs_start_only_through_the_shared_launcher():
    launchers = {"run", "Popen", "check_output", "call", "check_call"}
    direct = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path == PACKAGE / "core" / "processes.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"
                    and node.func.attr in launchers):
                direct.append(f"{path.relative_to(PACKAGE).as_posix()}:{node.lineno}")
    assert direct == []


def test_launcher_isolates_stdin_unless_the_caller_gives_input(monkeypatch, tmp_path):
    from clipflow.core import processes

    profile = tmp_path / "profile.jsonl"
    monkeypatch.setenv("CLIPFLOW_PROFILE", str(profile))
    read = [sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"]
    assert processes.run(read, capture_output=True, text=True).stdout.strip() == "''"
    assert processes.run(read, input="given", capture_output=True, text=True).stdout.strip() == "'given'"
    assert processes.check_output(read, text=True).strip() == "''"
    with processes.popen(read, stdout=subprocess.PIPE, text=True) as child:
        assert child.communicate(timeout=20)[0].strip() == "''"
    timings = [json.loads(line) for line in profile.read_text(encoding="utf-8").splitlines()]
    expected = "process." + Path(sys.executable).stem.lower()
    assert [(item["operation"], item["returncode"]) for item in timings] == [(expected, 0)] * 3


def test_program_name_labels_commands():
    from clipflow.core.processes import program_name

    assert program_name(["C:/tools/FFmpeg.EXE", "-i", "x"]) == "ffmpeg"
    assert program_name("ffprobe -v error x") == "ffprobe"
    assert program_name([Path("/usr/bin/blender")]) == "blender"
    assert program_name([]) == "unknown"


def test_isolated_server_input_is_not_inherited_by_children():
    script = textwrap.dedent(
        """
        import subprocess, sys
        from clipflow.agent.mcp_server import isolate_stdin, restore_stdin

        protocol = isolate_stdin()
        child = subprocess.run([sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"],
                               capture_output=True, text=True, timeout=20)
        print("child", child.stdout.strip())
        print("protocol", repr(protocol.readline()))
        restore_stdin(protocol)
        """
    )
    done = subprocess.run([sys.executable, "-c", script], input="client message\n", capture_output=True,
                          text=True, timeout=60, cwd=PACKAGE.parent)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["child ''", "protocol 'client message\\n'"]
