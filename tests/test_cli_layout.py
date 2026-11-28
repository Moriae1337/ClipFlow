"""CLI command ownership preserves parsing and conditional provider construction."""

import argparse
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest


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


def test_original_cli_parser_and_entry_signature_are_unchanged():
    from clipflow.interfaces.cli import main
    from clipflow.interfaces.parser import build_parser

    expected = json.loads(
        (Path(__file__).parent / "fixtures" / "cli_refactor_contract.json")
        .read_text(encoding="utf-8")
        .replace("\\\\", "/")
    )
    actual = parser_contract(build_parser())
    # New feature commands are additive; retain the frozen contract of existing commands.
    next(a for a in actual["actions"] if a["dest"] == "command")["choices"].pop("attribute-speakers")
    next(a for a in actual["actions"] if a["dest"] == "command")["choices"].pop("import-videos")
    next(a for a in actual["actions"] if a["dest"] == "command")["choices"].pop("index-library")
    next(a for a in actual["actions"] if a["dest"] == "command")["choices"].pop("library-status")
    next(a for a in actual["actions"] if a["dest"] == "command")["choices"].pop("generate-library")
    next(a for a in actual["actions"] if a["dest"] == "command")["choices"].pop("audit-library-cut")
    next(a for a in actual["actions"] if a["dest"] == "command")["choices"].pop("step")
    generation = next(a for a in actual["actions"] if a["dest"] == "command")["choices"]["generate"]
    additions = {"dialogue_retrieval", "voice_budget", "dialogue_keywords"}
    fields = {a["dest"]: a for a in generation["actions"] if a["dest"] in additions}
    assert set(fields) == additions
    assert fields["dialogue_retrieval"]["default"] is False
    assert fields["voice_budget"]["type"] == "builtins.float"
    assert all(not field["required"] for field in fields.values())
    generation["actions"] = [a for a in generation["actions"] if a["dest"] not in additions]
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
    'cv2', 'librosa', 'clipflow.application.generate', 'clipflow.planning.adapters.factory',
))
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_provider_setup_rejects_invalid_timeout_before_factory(monkeypatch, timeout):
    from clipflow.interfaces.commands import providers

    monkeypatch.setattr(
        providers, "create_director_provider", lambda *a, **k: pytest.fail("Provider constructed")
    )
    with pytest.raises(ValueError, match="Request timeout must be positive and finite"):
        providers.create_provider(SimpleNamespace(request_timeout=timeout))


@pytest.mark.parametrize("timeout", [None, 17])
def test_provider_setup_preserves_factory_arguments_and_timeout(monkeypatch, timeout):
    from clipflow.interfaces.commands import providers

    calls = []
    provider = SimpleNamespace(timeout_seconds=120)
    monkeypatch.setattr(
        providers, "create_director_provider", lambda *a, **k: calls.append((a, k)) or provider
    )
    args = SimpleNamespace(
        request_timeout=timeout, director_provider="openai", api_key="offline", model="test"
    )
    assert providers.create_provider(args) is provider
    assert calls == [(("openai",), {"api_key": "offline", "model": "test"})]
    assert provider.timeout_seconds == (120 if timeout is None else timeout)


@pytest.mark.parametrize(
    "command,arguments,family,handler",
    [
        ("generate", ["--video", "v", "--audio", "a", "--output", "o"], "generation", "handle_generate"),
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
