import ast
import json
import subprocess
import sys
from pathlib import Path

from tests.helpers.paths import PACKAGE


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
