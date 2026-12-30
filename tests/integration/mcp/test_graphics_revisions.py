"""Check graphics publication using a simulated renderer and real workspace storage."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from clipflow.core.workspace import Workspace
from clipflow.picture.graphics import graphics_revisions


@pytest.fixture
def request_data(tmp_path, monkeypatch):
    scene = tmp_path / "input"
    scene.mkdir()
    (scene / "index.html").write_text("original", encoding="utf-8")
    (scene / "lib").mkdir()
    (scene / "lib/gsap.js").touch()
    (scene / "unrelated.txt").touch()
    cli = tmp_path / "bin/hyperframes.mjs"
    cli.parent.mkdir()
    cli.touch()
    (tmp_path / "package.json").write_text('{"name":"hyperframes","version":"0.10.41"}', encoding="utf-8")

    def render(*, scene, parameters, output_root, **kwargs):
        assert not (scene / "unrelated.txt").exists()
        assert (scene / "lib/gsap.js").is_file()
        assert json.loads(parameters.read_bytes())["title"] == "SIGNAL"
        (scene / "cache").touch()
        movie = output_root / "result.mov"
        movie.write_bytes(b"render")
        return movie

    monkeypatch.setattr(graphics_revisions, "render_hyperframes", render)
    return dict(
        ws=Workspace(tmp_path),
        node=Path("node"),
        cli=cli,
        scene="input",
        assets=("lib/gsap.js",),
        parameters={"title": "SIGNAL"},
        source_id="orbit",
        revision=1,
        width=960,
        height=540,
        fps=Fraction(30),
        duration_frames=90,
        trusted=True,
    )


def test_trusted_render_rechecks_staged_files(request_data, monkeypatch):
    from clipflow.picture.graphics.graphics_revisions import scene_grant

    ws = request_data["ws"]
    files = graphics_revisions.scene_hashes(ws, "input", request_data["assets"], "index.html")
    grant = scene_grant("index.html", files, {"title": "First"}, {"title": "text"})
    fingerprint, allowed = graphics_revisions.graphics_approval(
        ws, "input", request_data["assets"], request_data["parameters"], "index.html", (grant,),
    )
    assert allowed
    (ws.root / "input/lib/gsap.js").write_bytes(b"changed after check")
    monkeypatch.setattr(graphics_revisions, "render_hyperframes", lambda **kw: pytest.fail("Unexpected execution"))
    with pytest.raises(ValueError, match="inputs changed"):
        graphics_revisions.render_graphics_revision(**request_data, approved_fingerprint=fingerprint)


def test_locked_browser_cleanup_preserves_publication(request_data, monkeypatch, caplog):
    from unittest.mock import Mock

    error = PermissionError("Directory in use")
    error.winerror = 32
    cleanup = Mock(side_effect=error)
    monkeypatch.setattr(graphics_revisions.StagingDirectory, "cleanup", cleanup)
    monkeypatch.setattr(graphics_revisions.time, "sleep", lambda delay: None)
    monkeypatch.setattr(graphics_revisions, "validate_graphics_render", lambda *a, **kw: {})
    result = graphics_revisions.render_graphics_revision(**request_data)
    assert (request_data["ws"].root / result["media"]).is_file()
    assert cleanup.call_count == 4
    assert "still in use" in caplog.text


def test_reject_untrusted_or_incomplete_revision(request_data, monkeypatch):
    with pytest.raises(PermissionError):
        graphics_revisions.render_graphics_revision(**{**request_data, "trusted": False})
    for asset in ("../package.json", "missing.js"):
        with pytest.raises(ValueError):
            graphics_revisions.render_graphics_revision(**{**request_data, "assets": (asset,)})

    def reject(*args, **kwargs):
        raise ValueError("Unexpected timing")

    monkeypatch.setattr(graphics_revisions, "validate_graphics_render", reject)
    with pytest.raises(ValueError, match="Unexpected timing"):
        graphics_revisions.render_graphics_revision(**request_data)
    assert not list(request_data["ws"].root.rglob("v001"))


def test_a_full_frame_picture_stays_opaque_in_later_revisions(request_data, monkeypatch):
    asked = []
    monkeypatch.setattr(graphics_revisions, "validate_graphics_render",
                        lambda *a, **kw: asked.append(kw["require_transparency"]) or {"timing_verified": True})
    result = graphics_revisions.render_graphics_revision(**request_data, require_transparency=False)
    again = graphics_revisions.prepare_graphics_rerender(
        request_data["ws"], media=result["media"], parameters={"title": "VECTOR"},
    )
    assert asked == [False] and again["require_transparency"] is False


@pytest.fixture
def saved_title(request_data, monkeypatch):
    ws = request_data["ws"]
    request_data["parameters"].update(ink="#ffac56", delay=0.4)
    request_data["fps"] = Fraction(30000, 1001)
    monkeypatch.setattr(graphics_revisions, "validate_graphics_render", lambda *a, **kw: {"timing_verified": True})
    result = graphics_revisions.render_graphics_revision(**request_data)
    monkeypatch.setattr(graphics_revisions, "render_hyperframes", lambda **kw: pytest.fail("Unexpected render"))
    assert (ws.root / result["metadata"]).is_file()
    return ws, result["media"]


def test_prepare_rejects_invalid_changes_and_modified_media(saved_title):
    ws, media = saved_title
    with pytest.raises(ValueError, match="Unknown graphics parameters.*titel"):
        graphics_revisions.prepare_graphics_rerender(ws, media=media, parameters={"titel": "VECTOR"})
    with pytest.raises(ValueError, match="No graphics parameters changed"):
        graphics_revisions.prepare_graphics_rerender(ws, media=media, parameters={"title": "SIGNAL"})
    (ws.root / media).write_bytes(b"modified render")
    with pytest.raises(ValueError, match="SHA-256"):
        graphics_revisions.prepare_graphics_rerender(ws, media=media, parameters={"title": "VECTOR"})
