"""CLI command ownership preserves parsing and offline operation."""

import argparse
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

from tests.helpers.paths import FIXTURES


def parser_contract(parser):
    items = []
    for action in parser._actions:
        item = {
            name: getattr(action, name)
            for name in ("dest", "option_strings", "required", "nargs", "help", "const")
        }
        item["default"] = (
            str(action.default).replace("\\", "/")
            if isinstance(action.default, Path)
            else (action.default.replace("\\", "/") if isinstance(action.default, str) else action.default)
        )
        item["type"] = action.type.__module__ + "." + action.type.__qualname__ if action.type else None
        item["choices"] = (
            {name: parser_contract(child) for name, child in action.choices.items()}
            if isinstance(action, argparse._SubParsersAction)
            else action.choices
        )
        items.append(item)
    return {
        "prog": parser.prog,
        "description": parser.description,
        "allow_abbrev": parser.allow_abbrev,
        "actions": items,
    }


def test_offline_cli_parser_and_entry_signature():
    from clipflow.interfaces.cli import main
    from clipflow.interfaces.parser import build_parser

    expected = json.loads(
        (FIXTURES / "cli_refactor_contract.json")
        .read_text(encoding="utf-8")
        .replace("\\\\", "/")
    )
    actual = parser_contract(build_parser())
    assert actual == expected["parser"]
    # Compare the callable contract, not Python-version-dependent annotation repr.
    assert inspect.signature(main) == inspect.Signature(
        [
            inspect.Parameter(
                "argv", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None, annotation=Optional[list[str]]
            )
        ],
        return_annotation=int,
    )


def test_cli_help_does_not_load_command_backends():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from clipflow.interfaces.cli import main
assert main([]) == 0
assert not any(name in sys.modules for name in (
    'cv2', 'librosa', 'clipflow.application.generate', 'clipflow.application.mcp.bridge',
))
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_cli_excludes_autonomous_generation_and_cloud_options():
    from clipflow.interfaces.parser import build_parser

    commands = next(a for a in build_parser()._actions if a.dest == "command").choices
    assert "generate" not in commands
    retired = {"--api-key", "--model", "--director-provider", "--request-timeout",
               "--verify-visual", "--ai-fusion", "--ai-audit", "--refresh-descriptions"}
    for command in commands.values():
        assert retired.isdisjoint(command._option_string_actions)


@pytest.mark.parametrize(
    "command,arguments,family,handler",
    [
        ("index-source", ["--video", "v"], "sources", "handle_index_source"),
        ("describe-source", ["--video", "v"], "sources", "handle_source_descriptions"),
        ("review-source", ["--video", "v"], "sources", "handle_source_descriptions"),
        (
            "search-source",
            ["--video", "v", "--query", "portrait", "--output", "o"],
            "search",
            "handle_source_search",
        ),
        ("cache", ["info"], "cache", "handle_cache"),
        ("inspect-plan", ["--plan", "i"], "reviews", "handle_inspect_plan"),
        ("describe-scenes", ["--video", "v", "--output-dir", "o"], "reviews", "handle_describe_scenes"),
    ],
)
def test_cli_dispatches_to_the_selected_command_family(monkeypatch, command, arguments, family, handler):
    from clipflow.interfaces import cli

    modules, calls = [], []

    def load(name):
        modules.append(name)
        return SimpleNamespace(**{handler: lambda args: calls.append(args.command) or 17})

    monkeypatch.setattr(cli, "import_module", load)
    assert cli.main([command, *arguments]) == 17
    assert modules == ["clipflow.interfaces.commands." + family]
    assert calls == [command]
