"""Check sampled ASS geometry using independent, font-free vector fixtures."""

import json

import pytest

from clipflow.rendering.measure_overlay import measure_overlay

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 320
PlayResY: 180
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def rectangle(tags):
    """Draw a black 40 by 20 rectangle to distinguish alpha from brightness."""
    return (
        r"Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,{\an7\bord0\shad0\1c&H000000&\p1"
        + tags
        + "}m 0 0 l 40 0 40 20 0 20\n"
    )


@pytest.fixture
def asset(tmp_path):
    path = tmp_path / "actor's [test].ass"
    path.write_text(HEADER + rectangle(r"\move(260,40,380,40,0,1000)"), encoding="utf-8-sig")
    return path


def test_sample_motion_and_overflow_preserving_order_and_input(asset):
    original = asset.read_bytes()
    times = [0.2502, 0, 0.75, 1, 0.2502]
    result = measure_overlay(asset, times, 320, 180)
    rows = result["samples"]
    assert [r["time"] for r in rows] == times
    assert [r["sampled_ms"] for r in rows] == [250, 0, 750, 1000, 250]
    assert rows[0] == rows[-1]
    assert rows[0]["bounds"] == dict(left=290, top=40, right=330, bottom=60)
    assert rows[0]["visible_bounds"] == dict(left=290, top=40, right=320, bottom=60)
    assert rows[0]["clipped"] and rows[0]["overflow_right"] == 10
    assert rows[1]["clipped"] is False and rows[1]["overflow_right"] == 0
    assert rows[2]["visible_bounds"] is None and rows[2]["overflow_right"] == 70
    assert rows[3]["status"] == "empty" and rows[3]["clipped"] is None
    assert asset.read_bytes() == original and list(asset.parent.iterdir()) == [asset]


def test_combined_layers_and_invisible_drawing_at_double_resolution(asset):
    asset.write_text(
        HEADER
        + rectangle(r"\pos(-10,-5)")
        + rectangle(r"\pos(280,170)")
        + rectangle(r"\pos(310,10)\alpha&HFF&"),
        encoding="utf-8",
    )
    sample = measure_overlay(asset, [0], 640, 360)["samples"][0]
    assert sample["bounds"] == dict(left=-20, top=-10, right=640, bottom=380)
    assert sample["visible_bounds"] == dict(left=0, top=0, right=640, bottom=360)
    assert [sample["overflow_" + edge] for edge in ("left", "top", "right", "bottom")] == [20, 10, 0, 20]


def test_explicit_clip_at_frame_edge_is_not_overflow(asset):
    asset.write_text(HEADER + rectangle(r"\pos(300,40)\clip(0,0,320,180)"), encoding="utf-8")
    sample = measure_overlay(asset, [0], 320, 180)["samples"][0]
    assert sample["bounds"]["right"] == 320 and sample["clipped"] is False


def test_transform_fade_and_blur_are_sampled_without_video(asset):
    asset.write_text(
        HEADER + rectangle(r"\pos(10,40)\fad(100,100)\t(0,500,\fscx200)\t(500,800,\blur4)"),
        encoding="utf-8",
    )
    hidden, scaled, blurred = measure_overlay(asset, [0, 0.5, 0.8], 320, 180)["samples"]
    assert hidden["visible_bounds"] is None
    assert scaled["bounds"] == dict(left=10, top=40, right=90, bottom=60)
    assert blurred["bounds"]["right"] > 90 and blurred["bounds"]["top"] < 40


def test_ass_parse_failure_preserves_source(asset):
    asset.write_text("invalid", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ASS measurement"):
        measure_overlay(asset, [0], 320, 180)
    assert asset.read_text(encoding="utf-8") == "invalid"


def test_padding_limit_does_not_claim_exact_overflow(asset):
    asset.write_text(HEADER + rectangle(r"\pos(450,40)"), encoding="utf-8")
    sample = measure_overlay(asset, [0], 320, 180)["samples"][0]
    assert sample["status"] == "padding_limit" and sample["clipped"]
    assert sample["bounds"] is None and sample["overflow_right"] is None


def test_unsupported_vector_clip_keeps_visible_evidence(asset):
    asset.write_text(HEADER + rectangle(r"\pos(10,10)\clip(m 0 0 l 100 0 100 100 0 100)"), encoding="utf-8")
    sample = measure_overlay(asset, [0], 320, 180)["samples"][0]
    assert sample["visible_bounds"] == dict(left=10, top=10, right=50, bottom=30)
    assert sample["status"] == "visible_only" and sample["clipped"] is None


def test_discard_unverified_expansion(asset, monkeypatch):
    monkeypatch.setattr(
        "clipflow.rendering.measure_overlay._expanded", lambda s: HEADER + rectangle(r"\pos(1,1)")
    )
    sample = measure_overlay(asset, [0], 320, 180)["samples"][0]
    assert sample["status"] == "layout_mismatch" and sample["visible_bounds"]["right"] == 300
    assert sample["bounds"] is None and sample["clipped"] is None


@pytest.mark.parametrize("times", [[], [0] * 17, [-0.001], [float("inf")], [float("nan")]])
def test_bad_times(asset, times):
    with pytest.raises(ValueError, match="timestamps"):
        measure_overlay(asset, times, 320, 180)


@pytest.mark.parametrize("size", [(0, 180), (320, -2), (5000, 5000), (9999, 2)])
def test_bad_canvas(asset, size):
    with pytest.raises(ValueError, match="dimensions"):
        measure_overlay(asset, [0], *size)


def test_mcp_measures_workspace_ass_only(asset):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    async def check():
        jobs = EditJobs(Workspace(asset.parent))
        try:
            with pytest.raises(ValueError, match="inside"):
                jobs.measure_overlay("../other.ass", [0], 320, 180)
            asset.with_suffix(".png").touch()
            with pytest.raises(ValueError, match="ASS"):
                jobs.measure_overlay(asset.with_suffix(".png").name, [0], 320, 180)
            result = await create_server(jobs).call_tool(
                "measure_overlay",
                {
                    "overlay": asset.name,
                    "timestamps": [0.25],
                    "width": 320,
                    "height": 180,
                },
            )
            assert json.loads(result[0].text)["samples"][0]["overflow_right"] == 10
            assert not (asset.parent / "output").exists()
        finally:
            jobs.close()

    anyio.run(check)
