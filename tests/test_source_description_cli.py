"""Description commands preserve explicit opt-in and provider-free review."""

import json
from pathlib import Path
from types import SimpleNamespace

from clipflow.interfaces import cli
from clipflow.interfaces.commands import providers as command_providers
from clipflow.interfaces.commands import sources as source_commands


def test_prepare_command_routes_without_requesting_generation(tmp_path, monkeypatch, capsys):
    provider = SimpleNamespace(name="test", model="one")
    monkeypatch.setattr(command_providers, "create_director_provider", lambda *args, **kwargs: provider)
    seen = []
    monkeypatch.setattr(source_commands, "describe_source", lambda *args, **kwargs: seen.append((args, kwargs)) or
        {"ready": 0, "pending": 5, "review": tmp_path / "review.html"})
    result = cli.main(["describe-source", "--video", "source.mp4", "--catalog", "library.sqlite3",
                       "--prepare-only", "--limit", "5", "--batch-size", "2"])
    assert result == 0
    assert seen[0][0] == (Path("source.mp4"), Path("library.sqlite3"), provider)
    assert seen[0][1]["prepare_only"] is True and seen[0][1]["batch_size"] == 2
    assert json.loads(capsys.readouterr().out)["pending"] == 5


def test_review_command_never_constructs_provider(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Review cannot construct a model provider")

    monkeypatch.setattr(command_providers, "create_director_provider", forbidden)
    monkeypatch.setattr(source_commands, "review_source", lambda *args, **kwargs: tmp_path / "review.html")
    assert cli.main(["review-source", "--video", "source.mp4"]) == 0
    assert json.loads(capsys.readouterr().out)["review"].endswith("review.html")
