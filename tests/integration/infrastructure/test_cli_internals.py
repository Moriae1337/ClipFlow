"""Frontend parsing and command families retain their observable contracts."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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


def test_asset_override_and_reset(tmp_path, monkeypatch, capsys):
    import pytest

    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.cli import main

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    original = tmp_path / "data" / "overlays"
    custom = tmp_path / "custom pack"
    project = tmp_path / "project"
    for folder in (original, custom, project):
        folder.mkdir(parents=True)
        (folder / "title.png").touch()
    ws = Workspace(project)
    ref = "shared:overlays/title.png"
    assert ws.overlay(ref) == original / "title.png"
    assert main(["assets", "set", "overlays", str(custom)]) == 0
    assert ws.overlay(ref) == custom / "title.png"
    assert ws.overlay("title.png") == project / "title.png"
    for path in ("shared:overlays/../title.png", str(custom / "title.png")):
        with pytest.raises(ValueError):
            ws.overlay(path)
    custom.rename(tmp_path / "offline")
    with pytest.raises(ValueError, match="unavailable"):
        ws.overlay(ref)
    capsys.readouterr()
    assert main(["assets", "list"]) == 0
    assert not json.loads(capsys.readouterr().out)["overlays"]["available"]
    assert main(["assets", "reset", "overlays"]) == 0
    assert ws.overlay(ref) == original / "title.png"
    assert (tmp_path / "offline" / "title.png").is_file()


def test_model_fetch_is_explicit_and_reuses_complete_cache(tmp_path, monkeypatch, capsys):
    from clipflow.application import model_setup
    from clipflow.interfaces.cli import main

    calls = []

    def snapshot(profile, local_only):
        calls.append(local_only)
        if not local_only:
            (tmp_path / "model.bin").write_bytes(b"weights")
        return tmp_path

    for name in ("config.json", "tokenizer.json", "preprocessor_config.json", "vocabulary.json"):
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(model_setup, "_snapshot", snapshot)
    assert main(["models", "check", "whisper"]) == 1
    assert json.loads(capsys.readouterr().out)["missing_files"] == ["model.bin"]
    assert main(["models", "fetch", "whisper"]) == 0
    assert main(["models", "fetch", "whisper"]) == 0
    assert calls == [True, True, False, True]


def test_clap_fetch_publishes_only_verified_files(tmp_path, monkeypatch):
    import hashlib

    from clipflow.application import clap_setup
    from clipflow.application.model_setup import prepare_model

    target = tmp_path / "clap"
    monkeypatch.setenv("CLIPFLOW_CLAP_DIR", str(target))
    name = "pytorch_model.bin"
    monkeypatch.setattr(clap_setup, "SHA256", {name: hashlib.sha256(b"ok").hexdigest()})
    payloads = iter([b"bad", b"ok"])

    def download(folder):
        folder.mkdir()
        (folder / name).write_bytes(next(payloads))
        (folder / ".cache").mkdir()

    monkeypatch.setattr(clap_setup, "_download", download)
    assert prepare_model("clap")["status"] == "missing"
    assert prepare_model("clap", fetch=True)["invalid_files"] == [name]
    assert not target.exists()
    assert prepare_model("clap", fetch=True)["cache_hit"] is False
    assert list(target.iterdir()) == [target / name]
    assert prepare_model("clap", fetch=True)["cache_hit"] is True
    (target / name).write_bytes(b"custom")
    assert prepare_model("clap", fetch=True)["existing_target_preserved"]
    assert (target / name).read_bytes() == b"custom"


def test_rife_fetch_requires_the_exact_range_and_digest(tmp_path, monkeypatch):
    import hashlib
    import io
    import zlib

    from clipflow.application import rife_setup
    from clipflow.application.model_setup import prepare_model

    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    target = tmp_path / "rife46.bin"
    payload = zlib.compress(b"weights")[2:-4]
    monkeypatch.setattr(rife_setup, "_FIRST", 10)
    monkeypatch.setattr(rife_setup, "_LAST", 9 + len(payload))
    monkeypatch.setattr(rife_setup, "_ARCHIVE_SIZE", 100)
    monkeypatch.setattr(rife_setup, "_SIZE", 7)
    replies = iter([200, 206, 206])

    def respond(request, timeout):
        assert request.get_header("Range") == f"bytes=10-{9 + len(payload)}"
        response = io.BytesIO(payload)
        response.status = next(replies)
        response.headers = {"Content-Range": f"bytes 10-{9 + len(payload)}/100"}
        return response

    monkeypatch.setattr(rife_setup, "urlopen", respond)
    assert prepare_model("rife")["status"] == "missing"
    assert prepare_model("rife", fetch=True)["error"] == "range_unavailable"
    assert prepare_model("rife", fetch=True)["error"] == "checksum_mismatch"
    assert not target.exists()
    monkeypatch.setattr(rife_setup, "_SHA256", hashlib.sha256(b"weights").hexdigest())
    assert prepare_model("rife", fetch=True)["cache_hit"] is False
    assert prepare_model("rife", fetch=True)["cache_hit"] is True
    target.write_bytes(b"custom")
    assert prepare_model("rife", fetch=True)["status"] == "invalid"
    assert target.read_bytes() == b"custom"


def test_film_verifies_both_sides_of_conversion(tmp_path, monkeypatch):
    import hashlib
    import io
    import tarfile

    import numpy as np

    from clipflow.application import film_setup
    from clipflow.application.model_setup import prepare_model

    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    kernel = np.array([1, 2], dtype="<f4").reshape(1, 1, 2, 1)
    bias = np.array([3], dtype="<f4")
    expected = io.BytesIO()
    np.savez(expected, **{"0": kernel, "1": bias})
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as bundle:
        member = tarfile.TarInfo("variables/variables.data-00000-of-00001")
        raw = kernel.tobytes() + bias.tobytes() + b"metadata"
        member.size = len(raw)
        bundle.addfile(member, io.BytesIO(raw))
    payload = data.getvalue()
    monkeypatch.setattr(film_setup, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    monkeypatch.setattr(film_setup, "_LAYERS", [(1, 2, 1)])
    monkeypatch.setattr(film_setup, "_ARCHIVE_SIZE", len(payload))
    monkeypatch.setattr(film_setup, "_NPZ_SIZE", len(expected.getvalue()))
    assert prepare_model("film", fetch=True)["error"] == "archive_checksum_mismatch"
    monkeypatch.setattr(film_setup, "_ARCHIVE_SHA", hashlib.sha256(payload).hexdigest())
    assert prepare_model("film", fetch=True)["error"] == "npz_checksum_mismatch"
    assert not (tmp_path / "film.npz").exists()
    monkeypatch.setattr(film_setup, "_NPZ_SHA", hashlib.sha256(expected.getvalue()).hexdigest())
    assert prepare_model("film", fetch=True)["cache_hit"] is False
    assert prepare_model("film")["cache_hit"] is True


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


def test_scene_description_dispatch_uses_offline_export(monkeypatch, tmp_path, capsys):
    from clipflow.interfaces import cli

    cache = object()
    seen = []
    monkeypatch.setattr(review_commands, "VideoAnalysisCache", lambda directory: cache)

    def export(video, output, supplied_cache, **kwargs):
        seen.append((video, supplied_cache, kwargs["provider"]))
        return output / "index.html"

    monkeypatch.setattr(review_commands, "export_scene_description_review", export)
    assert cli.main(["describe-scenes", "--video", "unused.mp4", "--output-dir", str(tmp_path)]) == 0
    assert seen == [(Path("unused.mp4"), cache, None)]
    assert json.loads(capsys.readouterr().out)["api_requested"] is False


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
