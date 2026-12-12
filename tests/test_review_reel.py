"""Review real proxy seams, clock conversion, invalidation and reuse."""

import json
import os
import shutil
import subprocess
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.application.editing.review_reel import ReviewRange, review_reel
from clipflow.application.mcp.workspace import Workspace


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Needs FFmpeg")
def test_review_reel(tmp_path):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    root = Workspace(tmp_path)
    for index, color in enumerate(["black", "white"]):
        audio = ["-f", "lavfi", "-i", "sine=f=440:d=2"] if not index else []
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={color}:s=160x90:r=24:d=2",
                *audio,
                "-c:v",
                "libx264",
                str(tmp_path / f"{index}.mp4"),
            ],
            check=True,
            timeout=20,
        )
    spans = [ReviewRange(video=f"{i}.mp4", start=0.25, end=1.25, label=str(i)) for i in range(2)]

    def timed(reuse):
        start = perf_counter()
        report = review_reel(root, spans, 90, reuse=reuse)
        return report, perf_counter() - start

    warm, _ = timed(True)
    assert not warm["cached"]
    cached = []
    uncached = []
    for _ in range(3):
        fresh, t = timed(False)
        uncached.append(t)
        current, t = timed(True)
        cached.append(t)
        assert not fresh["cached"] and current["cached"]
        assert current["signature"] == warm["signature"]
        assert current["ranges"][1]["preview_start"] == 1
        assert current["ranges"][1]["first"] == 24
        assert not current["ranges"][1]["has_audio"]
    print("bypass", uncached, "reuse", cached, "medians", median(uncached), median(cached))
    file = tmp_path / current["output"]

    def decode(*args):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(file), *args, "-"], timeout=20)

    frames = np.frombuffer(decode("-an", "-pix_fmt", "gray", "-f", "rawvideo"), np.uint8).reshape(-1, 90, 160)
    assert len(frames) == 48 and frames[:24].max() < 8 and frames[24:].min() > 248
    samples = np.frombuffer(decode("-vn", "-ac", "1", "-ar", "48000", "-f", "f32le"), "<f4")
    assert np.std(samples[:45000]) > 0.01 and np.std(samples[49000:]) < 0.001

    async def check():
        server = create_server(SimpleNamespace(workspace=root))
        result = await server.call_tool(
            "review_reel", {"height": 90, "ranges": [r.model_dump() for r in spans]}
        )
        data = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
        assert data["cached"]

    anyio.run(check)
    file.write_bytes(b"corrupt")
    assert not timed(True)[0]["cached"]
    os.utime(tmp_path / "0.mp4", (1000000000, 1000000000))
    assert not timed(True)[0]["cached"]
    with pytest.raises(ValueError, match="fit"):
        review_reel(root, [ReviewRange(video="0.mp4", start=0, end=3)])
    with pytest.raises(ValueError, match="inside"):
        review_reel(root, [ReviewRange(video="../escape.mp4", start=0, end=1)])
