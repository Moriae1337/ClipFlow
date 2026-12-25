"""Test optional enhancement without network access or installed model weights."""

import asyncio
import hashlib
import io
import json
import subprocess
from types import SimpleNamespace

import av
import numpy as np
import pytest

from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.picture.rendering.enhance import enhancement as sr
from clipflow.picture.rendering.enhance import enhancement_models as registry
from clipflow.picture.rendering.renderer import render_preview


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "input.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=200x140:rate=24000/1001",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=d=0.5",
            "-t",
            "0.5",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    return path


def audio(path):
    with av.open(str(path)) as c:
        return [bytes(p) for p in c.demux(audio=0) if p.size]


def test_export_and_comparison(video, tmp_path):
    before = video.read_bytes()
    output = tmp_path / "scaled.mp4"
    report = sr.enhance_video(video, output, dict(model="lanczos"))
    assert report["frames"] == 12 and report["fps"] == "24000/1001"
    assert (report["width"], report["height"]) == (400, 280)
    assert audio(video) == audio(output)
    comparison = sr.compare_enhancement(video, tmp_path / "test.mp4", x=1, y=0, strength=0, duration=0.25)
    assert comparison["crop"] == [8, 0, 192, 128] and comparison["frames"] == 6
    assert (tmp_path / "test.png").is_file()
    assert video.read_bytes() == before


def test_optional_render(video, tmp_path):
    path = tmp_path / "render.mp4"
    plan = EditPlan(
        music_path=str(video),
        music_start=0,
        music_end=0.4,
        clips=[
            TimelineClip(
                asset_path=str(video), source_start=0, source_end=0.4, timeline_start=0, timeline_end=0.4
            )
        ],
    )
    render_preview(plan, str(path), 160, 90, 10, enhancement=dict(model="lanczos", scale=3))
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        assert (v.width, v.height, v.frames) == (480, 270, 4)
        assert c.streams.audio


def test_failure_preserves_destination(video, tmp_path):
    output = tmp_path / "scaled.mp4"
    output.write_bytes(b"existing")

    def stop(current, total):
        if current:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        sr.enhance_video(video, output, dict(model="lanczos"), stop)
    assert output.read_bytes() == b"existing"
    with pytest.raises(ValueError):
        sr.enhance_video(video, video, dict(model="lanczos"))
    with pytest.raises(ValueError):
        sr.Enhancement(model="general", strength=1.2)
    with pytest.raises(ValueError):
        sr.Enhancement(model="general", scale=8)


def test_weight_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_ENHANCEMENT_DIR", str(tmp_path))
    monkeypatch.setitem(
        registry.WEIGHTS, "general", ("https://example.org", 3, hashlib.sha256(b"abc").hexdigest())
    )
    with pytest.raises(FileNotFoundError):
        registry.verified_weights("general")
    monkeypatch.setattr(registry, "urlopen", lambda *a, **kw: io.BytesIO(b"bad"))
    with pytest.raises(ValueError):
        registry.verified_weights("general", True)
    assert not (tmp_path / "general.pth").exists()
    monkeypatch.setattr(registry, "urlopen", lambda *a, **kw: io.BytesIO(b"abc"))
    assert registry.verified_weights("general", True) == registry.verified_weights("general") == b"abc"


def test_tile_context_and_blend():
    a = np.random.default_rng(10).integers(0, 256, (173, 325, 3), dtype=np.uint8)

    def up(x):
        return x.repeat(4, 1).repeat(4, 2)

    opt = sr.Enhancement(model="realbasicvsr", strength=1, scale=4)
    assert np.array_equal(sr._scale([a], opt, up)[0], up(a[None])[0])
    gray = np.zeros_like(a)
    assert np.all(sr._scale([gray], opt.model_copy(update={"strength": 0.5}), lambda x: up(x) + 100)[0] == 50)
    assert [len(g) for g in sr._batches([gray] * 7 + [gray + 255], True)] == [6, 1, 1]


def test_compact_tools(video, tmp_path):
    pytest.importorskip("mcp")
    from clipflow.agent.mcp.render_review import rendered_video
    from clipflow.agent.mcp.routes import RoutedActions
    from clipflow.core.workspace import Workspace

    actions = RoutedActions(SimpleNamespace(workspace=Workspace(tmp_path)))

    def call(group, action, options):
        reply = asyncio.run(actions.call(group, action, options))
        return reply if isinstance(reply, dict) else json.loads(reply[0].text)

    assert len(call("compose_layers", "enhancement_models", {})["models"]) == 4
    test = call("compose_layers", "compare_enhancement", dict(video=video.name, models=["lanczos"]))
    assert (tmp_path / test["still"]).exists()
    report = call("export_edit", "enhance", dict(video=video.name, enhancement=dict(model="lanczos")))
    assert (tmp_path / rendered_video("export_edit.enhance", report)).exists()


@pytest.mark.parametrize("gain", [1.0, 1e5])
def test_half_precision_matches_full_precision_and_survives_overflow(gain):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs an NVIDIA card")
    from clipflow.picture.rendering.enhance.sr_network import network

    torch.manual_seed(3)
    # The second gain passes the largest half-precision number between the two layers.
    params = {"body.0.weight": torch.randn(8, 3, 3, 3) * 0.2 * gain, "body.0.bias": torch.zeros(8),
              "body.1.weight": torch.full((8,), 0.2),
              "body.2.weight": torch.randn(48, 8, 3, 3) * 0.02 / gain, "body.2.bias": torch.zeros(48)}
    data = io.BytesIO()
    torch.save(dict(params=params), data)
    block = np.random.default_rng(3).integers(0, 256, (1, 40, 56, 3), dtype=np.uint8)
    full = network("anime", data.getvalue(), "cpu")(block)
    fast = network("anime", data.getvalue(), "cuda")(block)
    assert full.shape == (1, 160, 224, 3) and full.std() > 10
    assert np.abs(full.astype(int) - fast).max() <= 2
