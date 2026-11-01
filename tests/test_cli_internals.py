"""Frontend parsing and command families retain their observable contracts."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.interfaces.commands import cache as cache_commands
from clipflow.interfaces.commands import reviews as review_commands


def test_parser_import_does_not_load_media_or_providers():
    result = subprocess.run([sys.executable, "-c", """
import sys
from clipflow.interfaces.parser import build_parser
parser = build_parser()
assert parser.parse_args(['cache','info']).action == 'info'
assert not any(name in sys.modules for name in ('cv2','librosa','faster_whisper','demucs'))
"""], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_cache_command_dispatch_and_result(tmp_path, capsys):
    from clipflow.interfaces.commands.cache import handle_cache
    from clipflow.interfaces.parser import build_parser

    args = build_parser().parse_args(["cache", "info", "--cache-dir", str(tmp_path)])
    assert handle_cache(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "cache_dir": str(tmp_path.resolve()), "entries": 0, "size_bytes": 0,
        "limit_bytes": 1024 * 1024 * 1024,
    }


def test_cache_dispatch_uses_canonical_cache_and_directory_dependencies(monkeypatch, tmp_path, capsys):
    from clipflow.interfaces import cli

    calls = []

    def cache_factory(directory):
        calls.append(directory)
        return SimpleNamespace(directory=directory, max_bytes=123, entry_count=lambda: 7, size_bytes=lambda: 42)

    monkeypatch.setattr(cache_commands, "default_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(cache_commands, "VideoAnalysisCache", cache_factory)
    assert cli.main(["cache", "info"]) == 0
    assert calls == [tmp_path.resolve()]
    assert json.loads(capsys.readouterr().out)["limit_bytes"] == 123


def test_scene_description_dispatch_uses_canonical_provider_and_export_dependencies(monkeypatch, tmp_path, capsys):
    from clipflow.interfaces import cli

    provider = object()
    cache = object()
    seen = []
    monkeypatch.setattr(review_commands, "create_director_provider", lambda *args, **kwargs: provider)
    monkeypatch.setattr(review_commands, "VideoAnalysisCache", lambda directory: cache)

    def export(video, output, supplied_cache, **kwargs):
        seen.append((video, supplied_cache, kwargs["provider"]))
        return output / "index.html"

    monkeypatch.setattr(review_commands, "export_scene_description_review", export)
    assert cli.main(["describe-scenes", "--video", "unused.mp4", "--output-dir", str(tmp_path)]) == 0
    assert seen == [(Path("unused.mp4"), cache, provider)]
    assert json.loads(capsys.readouterr().out)["api_requested"] is True


def test_plan_review_dispatch_uses_canonical_export_dependency(monkeypatch, tmp_path, capsys):
    from clipflow.interfaces import cli

    plan = tmp_path / "edit.json"
    plan.write_text('{"music_path":"music.mp3","music_end":2}', encoding="utf-8")
    seen = []
    cache = object()
    monkeypatch.setattr(review_commands, "VideoAnalysisCache", lambda directory: cache)

    def export(edit_plan, directory, supplied_cache):
        seen.append((edit_plan.music_end, supplied_cache))
        return directory / "index.html"

    monkeypatch.setattr(review_commands, "export_selected_clip_review", export)
    assert cli.main(["inspect-plan", "--plan", str(plan)]) == 0
    assert seen == [(2, cache)]
    assert json.loads(capsys.readouterr().out)["num_clips"] == 0
