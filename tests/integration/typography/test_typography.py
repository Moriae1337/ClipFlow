"""Exercise editable typography through the same masks and workspace as the MCP tools."""

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.application.mcp.typography import exact_rate, typography
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.typography import Title, TypographyPlan
from clipflow.rendering.fonts import installed_font_file
from clipflow.rendering.layer_compatibility import LayerMedia
from clipflow.rendering.typography import analyze, prepare_title


def title(**changes):
    return Title(**{**dict(text="TEST", font="test.ttf", size=22, x=80, y=54, start=0, end=6), **changes})


@pytest.fixture
def font():
    for name in ("arial.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        found = installed_font_file(name)
        if found:
            return found
    pytest.skip("No matching static TTF installed")


@pytest.mark.parametrize(
    "args",
    [
        {"start": 6},
        {"end": 12.5},
        {"text": " "},
        {"letter_delay": 2},
        {"from_weight": 200},
        {"samples": 0},
        {"from_dx": 9},
        {"typo": 1},
    ],
)
def test_invalid_title(args):
    with pytest.raises(ValueError):
        title(**args)


def test_clock():
    def media(pts):
        return LayerMedia(Path("v.mp4"), (160, 90), "h264", "yuv420p", True, Fraction(1, 1000), pts, 300)

    assert exact_rate(media((0, 100, 200))) == 10
    for shifted in [(0, 101, 200), (1, 100, 200)]:
        with pytest.raises(ValueError):
            exact_rate(media(shifted))


def test_evidence(font):
    def inspect(*items):
        return analyze(TypographyPlan(titles=list(items)), [font] * len(items), (160, 90), 12, Fraction(10))

    result = inspect(title(), title(), title(start=6, end=12), title(x=-500))
    assert result["overlaps"] == [{"titles": [0, 1], "first_frame": 0, "frames": 6}]
    assert result["titles"][3]["cropped_frames"] == result["titles"][3]["invisible_frames"] == 6
    a, b = [inspect(title(letter_delay=d, entry_frames=1, from_dy=8))["titles"][0] for d in (0, 1)]
    assert (a["hold_frames"], b["hold_frames"]) == (5, 2)
    assert not a["short"] and b["short"]
    with pytest.raises(ValueError):
        inspect(title(end=13))


def test_shutter_and_letters(font):
    def frames(samples):
        out = []
        item = title(entry_frames=4, from_dx=-50, samples=samples)
        analyze(TypographyPlan(titles=[item]), [font], (160, 90), 6, Fraction(10), out.append)
        return out

    a, b = frames(1), frames(9)
    assert a[2] != b[2] and a[4:] == b[4:]
    _, sampler = prepare_title(title(letter_delay=1), font)
    assert sampler(0)[2].width < sampler(3)[2].width
    with pytest.raises(ValueError, match="weight"):
        prepare_title(title(weight=600), font)


def test_variable():
    path = installed_font_file("Oswald-VariableFont_wght.ttf")
    if not path:
        pytest.skip("Requires Oswald variable")
    _, mask = prepare_title(title(from_weight=200, weight=700, entry_frames=4), path)
    assert sum(mask(0)[2].tobytes()) < sum(mask(4)[2].tobytes())
    with pytest.raises(ValueError, match="unsupported weight"):
        prepare_title(title(weight=900), path)


def test_workspace(tmp_path, font):
    ws = Workspace(tmp_path)
    shutil.copyfile(font, tmp_path / "test.ttf")
    video = tmp_path / "base.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=160x90:r=10:d=1",
            "-c:v",
            "libx264",
            str(video),
        ],
        check=True,
    )
    plan = TypographyPlan(titles=[title()])
    with pytest.raises(ValueError, match="workspace"):
        typography(ws, video.name, TypographyPlan(titles=[title(font="../outside.ttf")]), False)
    evidence = typography(ws, video.name, plan, False)
    assert not (tmp_path / "output").exists()
    result = typography(ws, video.name, plan, True)
    assert all(result[k] == v for k, v in evidence.items())
    assert (tmp_path / result["output"]).is_file()
    assert json.loads((tmp_path / result["plan_path"]).read_text())["plan"] == plan.model_dump(mode="json")
    assert typography(ws, video.name, plan, True)["output"] != result["output"]


def test_mcp_entry(monkeypatch):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    calls = []

    def capture(workspace, video, plan, export):
        calls.append((workspace, video, plan, export))
        return {"ok": True}

    monkeypatch.setattr("clipflow.application.mcp.typography.typography", capture)

    async def run():
        ws = SimpleNamespace(root=Path.cwd())
        server = create_server(SimpleNamespace(workspace=ws))
        tools = {tool.name: tool for tool in await server.list_tools()}
        plan = TypographyPlan(titles=[title()])
        for name, export in (("text_preflight", False), ("render_typography", True)):
            assert tools[name].annotations.readOnlyHint is not export
            await server.call_tool(name, {"video": "a.mp4", "plan": plan.model_dump(mode="json")})
            assert calls[-1] == (ws, "a.mp4", plan, export)

    anyio.run(run)
