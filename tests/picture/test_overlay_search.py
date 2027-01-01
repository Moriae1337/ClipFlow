import asyncio
import json
import re
import subprocess
import sys

import av
import numpy as np
import pytest

from clipflow import Edit
from clipflow.agent.mcp.routes import ACTIONS, contract
from clipflow.picture.overlays import catalog as ranking
from clipflow.setup.agents import SOURCE
from tests.helpers.compact import client


@pytest.fixture(autouse=True)
def isolated_visual_library(tmp_path, monkeypatch):
    """Keep counts independent of the user's saved media, and of a model an earlier test still loads."""
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "library"))
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(ranking, "_warming", None)


def call(root, **options):
    reply = asyncio.run(client(root).call_tool("edit_visuals", dict(action="catalog", options=options)))
    return json.loads(reply[0].text)


def test_documented_calls_are_valid(tmp_path):
    guide = (SOURCE / ".agents/skills/clipflow-picture/SKILL.md").read_text(encoding="utf8")
    examples = re.findall(r"```json\n(.*?)\n```", guide, re.DOTALL)
    assert examples
    for example in examples:
        contract(ACTIONS["edit_visuals"]["prepare_video"]).arg_model.model_validate_json(example)
    index = (SOURCE / "clipflow/setup/INDEX.md").read_text(encoding="utf8")
    scopes = re.findall(r'`scope="(\w+)"`', index)
    assert scopes and all("items" in call(tmp_path, scope=scope, images=False, fast=True) for scope in scopes)


def test_documented_script_renders(tmp_path):
    guide = (SOURCE / ".agents/skills/clipflow-picture/SKILL.md").read_text(encoding="utf8")
    script, = re.findall(r"```python\n(.*?)\n```", guide, re.DOTALL)
    folder = tmp_path / "output/work/night"
    folder.mkdir(parents=True)
    (folder / "edit.py").write_text(script, encoding="utf8")
    for name in ("first", "second"):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=24:d=3",
                        str(tmp_path / f"{name}.mp4")], check=True)
    run = subprocess.run([sys.executable, "output/work/night/edit.py"], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    with av.open(str(folder / "cut.mp4")) as film:
        assert sum(1 for _ in film.decode(video=0)) == 48


def _pulse(path, peak, *, alpha=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("png", rate=30)
        stream.width, stream.height, stream.pix_fmt = 160, 90, "rgba"
        for i in range(30):
            frame = np.zeros((90, 160, 4), np.uint8)
            frame[..., 3] = 255 if not alpha or i == peak else 0
            frame[..., 0] = 255 if alpha or i == peak else 0
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgba")))
        container.mux(stream.encode())


def test_overlay_puts_its_accent_on_the_requested_frame(tmp_path):
    _pulse(tmp_path / "data/overlays/pulse.mov", 18)
    ref = "shared:overlays/pulse.mov"
    edit = Edit(tmp_path, fps=30)
    base = np.zeros((90, 160, 3), np.uint8)
    with edit.overlay(ref, 5, 9, peak_frame=8) as draw:
        assert draw(base, 4) is base
        pixels = [draw(base, f) for f in range(5, 14)]
        assert draw.source_start_seconds == pytest.approx(15 / 30)
        assert draw(base, 14) is base
        with pytest.raises(ValueError, match="increasing"):
            draw(base, 13)
    assert pixels[3][0, 0].tolist() == [0, 0, 128]
    assert not any(p.any() for i, p in enumerate(pixels) if i != 3)
    assert not base.any()
    with pytest.raises(RuntimeError, match="context"):
        draw(base, 7)
    with edit.overlay(ref, 5, 9, source_start_seconds=0) as manual:
        manual(base, 5)
        assert manual.source_start_seconds == 0
    for options, message in ((dict(peak_frame=14), "peak_frame"), (dict(opacity=2), "Opacity"),
                             (dict(blend_mode="glow"), "blend_mode"), (dict(source_start_seconds=-1), "source start")):
        with pytest.raises(ValueError, match=message), edit.overlay(ref, 5, 9, **options) as bad:
            bad(base, 5)
