"""Exercise registry discovery, sheet generation and real-video comparison through compact MCP."""

import asyncio
import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.application.editing import vfx_catalog as ranking
from clipflow.application.mcp.vfx import catalog
from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.compact import create_compact_server

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


@pytest.fixture
def editor(tmp_path):
    return create_compact_server(SimpleNamespace(workspace=Workspace(tmp_path)))


def call(editor, action, **options):
    reply = asyncio.run(editor.call_tool("compose_layers", dict(action=action, options=options)))
    return json.loads(reply[0].text), [base64.b64decode(p.data) for p in reply if p.type == "image"]


def test_hybrid_exact_used_and_unavailable(monkeypatch):
    cards = [ranking.Card(k, "stack", "stack", k) for k in ("glow", "bloom", "rgb_split")]
    monkeypatch.setattr(ranking, "semantic", lambda *_: [1, 2])
    monkeypatch.setattr(ranking, "lexical", lambda *_: [0, 1])
    assert ranking.rank(cards, "halo") == ([cards[1], cards[0], cards[2]], "hybrid")
    assert ranking.rank(cards, "rgb_split", used=["rgb_split"])[0][0] == cards[2]
    assert ranking.rank(cards, "halo", used=["glow"])[0][-1] == cards[0]

    def missing(*args):
        raise OSError("No weights")

    monkeypatch.setattr(ranking, "semantic", missing)
    assert ranking.rank(cards, "halo") == ([cards[0], cards[1]], "bm25")


def test_discovery(editor, monkeypatch):
    monkeypatch.setattr(ranking, "semantic", lambda *_: [])
    result, images = call(editor, "catalog", intent="echo", limit=2)
    assert result["items"][0]["id"] == "echo" and images[0].startswith(b"\xff\xd8")
    alias, _ = call(editor, "catalog", query="echo", limit=2, images=False)
    assert alias["items"] == result["items"]
    with pytest.raises(ToolError, match="one of intent or query"):
        call(editor, "catalog", intent="echo", query="trails")
    result, images = call(editor, "catalog", category="transition", images=False, page=2, limit=4)
    assert result["total"] == 54 and result["next_page"] == 3 and not images
    with pytest.raises(ToolError):
        call(editor, "catalog", limit=9)
    with pytest.raises(ToolError):
        call(editor, "catalog", category="missing")


def test_all_cards_render(tmp_path):
    ids = []
    for page in range(1, 18):
        data = catalog(Workspace(tmp_path), page=page, limit=8)
        assert data["sheets"][0].startswith(b"\xff\xd8")
        ids.extend(row["id"] for row in data["items"])
    assert len(ids) == len(set(ids)) == 129
    assert data["next_page"] is None


def video(tmp_path):
    av = pytest.importorskip("av")
    with av.open(str(tmp_path / "cut.mp4"), "w") as f:
        track = f.add_stream("libx264", rate=30)
        track.width, track.height = 160, 90
        for i in range(40):
            frame = np.zeros((90, 160, 3), np.uint8)
            frame[12:70, i * 3 : i * 3 + 30, 0 if i < 20 else 2] = 240
            f.mux(track.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        f.mux(track.encode())


def test_real_cut_and_replay(editor, tmp_path):
    import av

    video(tmp_path)
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12)
    original = (tmp_path / "cut.mp4").read_bytes()
    stack = dict(effects=[dict(kind="zoom_blur", amount=0.23), dict(kind="edge_glow")])
    data, images = call(
        editor,
        "audition",
        **args,
        cut_frame=20,
        candidates=["transition:whip_pan", "echo", stack],
        movie=True,
    )
    assert images and data["items"][0]["preview_handles"] == "hold"
    assert data["items"][0]["required_at_cut"] == dict(left_tail=6, right_head=6)
    assert all(r["max_rgb_delta"] > 0 for r in data["items"])
    assert data["sample_frames"][0] == 14 and data["sample_frames"][-1] == 25
    with av.open(str(tmp_path / data["comparison"])) as stream:
        assert not stream.streams.audio and stream.streams.video[0].height == 360
        assert len(list(stream.decode(video=0))) == 12
    settings = data["items"][2]["settings"]
    assert settings == stack
    applied, _ = call(editor, "adjust", **args, effects=settings, layer_id="punch")
    assert applied
    assert (tmp_path / "cut.mp4").read_bytes() == original


def test_asymmetric_window_preserves_cut(editor, tmp_path):
    video(tmp_path)
    data, _ = call(
        editor,
        "audition",
        video="cut.mp4",
        start_frame=16,
        duration_frames=10,
        cut_frame=20,
        candidates=["transition:impact", "echo"],
        images=False,
    )
    impact, echo = data["items"]
    assert impact["settings"]["frames"] == impact["fitted_to_frames"] == 9
    assert impact["start_frame"] == 16 and echo["frames"] == 10
    assert data["sample_frames"][-1] == 25


def test_saved_and_invalid(editor, tmp_path):
    video(tmp_path)
    saved, _ = call(
        editor, "save_recipe", name="warm fade", fps=30, frames=8, stack={"effects": [{"kind": "bloom"}]}
    )
    result, _ = call(editor, "catalog", category="custom")
    assert result["items"][0]["id"] == saved["id"]
    args = dict(video="cut.mp4", start_frame=14, duration_frames=12)
    result, _ = call(editor, "audition", **args, candidates=[saved["id"]], cut_frame=20)
    assert result["items"][0]["frames"] == 8 and result["items"][0]["start_frame"] == 16
    for change in [
        dict(candidates=[]),
        dict(candidates=["missing"]),
        dict(candidates=["transition:impact"]),
        dict(start_frame=36),
        dict(video="../outside.mp4"),
        dict(cut_frame=1),
        dict(duration_frames=61),
    ]:
        with pytest.raises(ToolError):
            call(editor, "audition", **{**args, "candidates": ["echo"], **change})
