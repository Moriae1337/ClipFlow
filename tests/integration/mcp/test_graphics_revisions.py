"""Check graphics publication using a simulated renderer and real workspace storage."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from clipflow.application.mcp import graphics_revisions as revisions
from clipflow.application.mcp.graphics_sources import load_graphics_source
from clipflow.application.mcp.workspace import Workspace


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

    monkeypatch.setattr(revisions, "render_hyperframes", render)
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
    from clipflow.application.mcp.scene_trust import scene_grant

    ws = request_data["ws"]
    files = revisions.scene_hashes(ws, "input", request_data["assets"], "index.html")
    grant = scene_grant("index.html", files, {"title": "First"}, {"title": "text"})
    fingerprint, allowed = revisions.graphics_approval(
        ws, "input", request_data["assets"], request_data["parameters"], "index.html", (grant,),
    )
    assert allowed
    (ws.root / "input/lib/gsap.js").write_bytes(b"changed after check")
    monkeypatch.setattr(revisions, "render_hyperframes", lambda **kw: pytest.fail("Unexpected execution"))
    with pytest.raises(ValueError, match="inputs changed"):
        revisions.render_graphics_revision(**request_data, approved_fingerprint=fingerprint)


@pytest.mark.parametrize("failures", [1, 4])
def test_locked_browser_cleanup_preserves_publication(request_data, monkeypatch, failures, caplog):
    from unittest.mock import Mock

    error = PermissionError("Directory in use")
    error.winerror = 32
    cleanup = Mock(side_effect=[error] * failures + [None])
    monkeypatch.setattr(revisions.TemporaryDirectory, "cleanup", cleanup)
    monkeypatch.setattr(revisions.time, "sleep", lambda delay: None)
    monkeypatch.setattr(revisions, "validate_graphics_render", lambda *a, **kw: {})
    result = revisions.render_graphics_revision(**request_data)
    assert (request_data["ws"].root / result["media"]).is_file()
    assert cleanup.call_count == min(failures + 1, 4)
    assert ("still in use" in caplog.text) == (failures == 4)


def test_publish_independent_revision(request_data, monkeypatch):
    monkeypatch.setattr(revisions, "validate_graphics_render", lambda *a, **kw: {"timing_verified": True})
    result = revisions.render_graphics_revision(**request_data)
    ws = request_data["ws"]
    folder = (ws.root / result["media"]).parent
    (ws.root / "input/index.html").write_text("changed", encoding="utf-8")
    source = load_graphics_source(ws, result["media"])
    assert (folder / source.entrypoint).read_text(encoding="utf-8") == "original"
    assert source.parameters == request_data["parameters"]
    assert source.assets == ("scene/lib/gsap.js", "params.json")
    assert source.engine_version == "0.10.41"
    assert not (folder / "scene/cache").exists()
    assert (ws.root / result["metadata"]).is_file()
    assert result["validation"]["timing_verified"]


def test_reject_untrusted_or_incomplete_revision(request_data, monkeypatch):
    with pytest.raises(PermissionError):
        revisions.render_graphics_revision(**{**request_data, "trusted": False})
    for asset in ("../package.json", "missing.js"):
        with pytest.raises(ValueError):
            revisions.render_graphics_revision(**{**request_data, "assets": (asset,)})

    def reject(*args, **kwargs):
        raise ValueError("Unexpected timing")

    monkeypatch.setattr(revisions, "validate_graphics_render", reject)
    with pytest.raises(ValueError, match="Unexpected timing"):
        revisions.render_graphics_revision(**request_data)
    assert not list(request_data["ws"].root.rglob("v001"))


@pytest.fixture
def saved_title(request_data, monkeypatch):
    ws = request_data["ws"]
    request_data["parameters"].update(ink="#ffac56", delay=0.4)
    request_data["fps"] = Fraction(30000, 1001)
    monkeypatch.setattr(revisions, "validate_graphics_render", lambda *a, **kw: {"timing_verified": True})
    result = revisions.render_graphics_revision(**request_data)
    monkeypatch.setattr(revisions, "render_hyperframes", lambda **kw: pytest.fail("Unexpected render"))
    return ws, result["media"], ws.root / result["metadata"]


def test_prepare_graphics_rerender_preserves_unedited_values(saved_title):
    ws, media, metadata = saved_title
    before = metadata.read_bytes()
    prepared = revisions.prepare_graphics_rerender(ws, media=media, parameters={"title": "VECTOR"})
    assert prepared["parameters"] == {"title": "VECTOR", "ink": "#ffac56", "delay": 0.4}
    assert prepared["revision"] == 2 and prepared["source_id"] == "orbit"
    assert prepared["fps"] == Fraction(30000, 1001)
    assert (prepared["width"], prepared["height"], prepared["duration_frames"]) == (960, 540, 90)
    assert ws.root / prepared["scene"] == metadata.parent / "scene"
    assert prepared["assets"] == ("lib/gsap.js",)
    changed = revisions.prepare_graphics_rerender(
        ws, media=media, parameters={"ink": "#48ecd3", "delay": 0.9}
    )
    assert changed["parameters"] == {"title": "SIGNAL", "ink": "#48ecd3", "delay": 0.9}
    assert metadata.read_bytes() == before


def test_prepare_rejects_invalid_changes_and_modified_media(saved_title):
    ws, media, _ = saved_title
    with pytest.raises(ValueError, match="Unknown graphics parameters.*titel"):
        revisions.prepare_graphics_rerender(ws, media=media, parameters={"titel": "VECTOR"})
    with pytest.raises(ValueError, match="No graphics parameters changed"):
        revisions.prepare_graphics_rerender(ws, media=media, parameters={"title": "SIGNAL"})
    (ws.root / media).write_bytes(b"modified render")
    with pytest.raises(ValueError, match="SHA-256"):
        revisions.prepare_graphics_rerender(ws, media=media, parameters={"title": "VECTOR"})


def test_prepare_rejects_another_engine(saved_title):
    ws, media, metadata = saved_title
    source = json.loads(metadata.read_bytes())
    source["engine"] = "blender"
    metadata.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a Blender scene/scene.py entrypoint"):
        revisions.prepare_graphics_rerender(ws, media=media, parameters={"title": "VECTOR"})


def test_mcp_rerender_requires_matching_approval(saved_title, monkeypatch):
    pytest.importorskip("mcp")
    import asyncio
    from types import SimpleNamespace

    from mcp.server.fastmcp import Context
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.interfaces.mcp.tools import create_server

    ws, media, metadata = saved_title
    node = ws.root / "node.exe"
    node.touch()
    monkeypatch.setenv("CLIPFLOW_NODE_EXE", str(node))
    monkeypatch.setenv("CLIPFLOW_HYPERFRAMES_CLI", str(ws.root / "bin/hyperframes.mjs"))
    actions = iter(["deny", "unavailable", "change", "accept"])
    asset = metadata.parent / "scene/lib/gsap.js"
    messages = []

    async def confirm(self, message, schema):
        messages.append(message)
        action = next(actions)
        if action == "unavailable":
            raise RuntimeError("No client confirmation")
        if action == "change":
            asset.write_text("changed", encoding="utf-8")
        return SimpleNamespace(action="accept", data=schema(approve=action != "deny"))

    monkeypatch.setattr(Context, "elicit", confirm)

    async def check():
        server = create_server(SimpleNamespace(workspace=ws))

        async def run(**parameters):
            args = {"media": media, "parameters": parameters}
            reply = await server.call_tool("rerender_graphics", args)
            return reply[1] if isinstance(reply, tuple) else json.loads(reply[0].text)

        before = set((ws.root / "output/mcp").iterdir())
        with pytest.raises(ToolError, match="Unknown graphics parameters"):
            await run(titel="VECTOR")
        assert not messages
        assert await run(title="VECTOR") == {"status": "cancelled", "reason": "confirmation_declined"}
        assert await run(title="VECTOR") == {"status": "cancelled", "reason": "confirmation_unavailable"}
        assert set((ws.root / "output/mcp").iterdir()) == before
        with pytest.raises(ToolError, match="inputs changed"):
            await run(title="VECTOR")
        assert not list(ws.root.rglob("v002"))
        asset.write_bytes(b"")

        def render(*, parameters, output_root, **kwargs):
            assert json.loads(parameters.read_bytes()) == {"title": "VECTOR", "ink": "#48ecd3", "delay": 0.4}
            movie = output_root / "result.mov"
            movie.write_bytes(b"second render")
            return movie

        monkeypatch.setattr(revisions, "render_hyperframes", render)
        result = await run(title="VECTOR", ink="#48ecd3")
        assert len(messages) == 4 and messages[0] != messages[-1]
        assert "JavaScript" in messages[-1] and "revision 2" in messages[-1]
        assert result["status"] == "rendered" and result["revision"] == 2
        assert load_graphics_source(ws, result["media"]).parameters["title"] == "VECTOR"
        assert load_graphics_source(ws, media).parameters["title"] == "SIGNAL"

    asyncio.run(check())


def test_mcp_first_render_validates_before_approval(request_data, monkeypatch):
    pytest.importorskip("mcp")
    import asyncio
    from types import SimpleNamespace

    from mcp.server.fastmcp import Context
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.interfaces.mcp.tools import create_server

    ws = request_data["ws"]
    node = ws.root / "node.exe"
    node.touch()
    monkeypatch.setenv("CLIPFLOW_NODE_EXE", str(node))
    monkeypatch.setenv("CLIPFLOW_HYPERFRAMES_CLI", str(request_data["cli"]))
    monkeypatch.setattr(revisions, "validate_graphics_render", lambda *a, **kw: {"timing_verified": True})
    messages = []

    async def confirm(self, message, schema):
        messages.append(message)
        return SimpleNamespace(action="accept", data=schema(approve=len(messages) == 2))

    monkeypatch.setattr(Context, "elicit", confirm)

    async def check():
        server = create_server(SimpleNamespace(workspace=ws))
        args = dict(
            scene="input", source_id="orbit", assets=["lib/gsap.js"], parameters={"title": "SIGNAL"},
            width=960, height=540, duration_frames=90, fps_num=30000, fps_den=1001,
        )

        async def run(**change):
            reply = await server.call_tool("render_graphics", {**args, **change})
            return reply[1] if isinstance(reply, tuple) else json.loads(reply[0].text)

        for change in ({"fps_den": 0}, {"duration_frames": 0}, {"assets": ["absent.js"]}):
            with pytest.raises(ToolError):
                await run(**change)
        assert not messages
        assert await run() == {"status": "cancelled", "reason": "confirmation_declined"}
        assert not (ws.root / "output").exists()
        result = await run()
        assert result["status"] == "rendered" and result["revision"] == 1
        saved = load_graphics_source(ws, result["media"])
        assert saved.id == "orbit" and saved.parameters == args["parameters"]
        assert (saved.fps_num, saved.fps_den) == (30000, 1001)
        assert "revision 1" in messages[-1]

    asyncio.run(check())
