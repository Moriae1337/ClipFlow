"""Isolate timestamp preservation from encoder logging on repeated images."""

import shutil
import subprocess

import pytest

from clipflow.contracts.plan import EditPlan
from clipflow.rendering.commands import build_preview_command
from clipflow.rendering.project_trace import trace_block
from clipflow.rendering.source_clock import SourceVideoClock


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
@pytest.mark.parametrize("rate,origin", [("24", 0), ("24000/1001", 3)])
def test_provenance(tmp_path, rate, origin):
    av = pytest.importorskip("av")
    source = tmp_path / "source.mp4"
    music = tmp_path / "silence.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=black:r={rate}:s=160x90:d=2",
            "-output_ts_offset",
            str(origin),
            "-c:v",
            "libx264",
            str(source),
        ],
        check=True,
    )
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=d=1", str(music)], check=True)
    name = str(source)
    clock = SourceVideoClock.from_source(name)
    assert float(clock.start_timestamp) == pytest.approx(origin)
    with av.open(name) as media:
        expected = next(f.time - origin for f in media.decode(video=0) if f.time - origin >= 0.127)
    cut = EditPlan(
        music_path=str(music),
        music_end=0.5,
        clips=[
            dict(asset_path=name, source_start=0.127, source_end=0.627, timeline_start=0, timeline_end=0.5)
        ],
    )
    frames = []
    for mode in ("reference", "trace"):
        out = tmp_path / (mode + ".mp4")
        if mode == "trace":
            row = trace_block(cut, out, 160, 90, 24)
            print(rate, origin, expected, row)
            if row["status"] == "unavailable":
                pytest.skip("Encoder input stats unavailable")
            assert row["source_pts"] == pytest.approx(expected, abs=1e-8)
        else:
            cmd = build_preview_command(cut, str(out), {name: clock}, 160, 90, 24)
            subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
        with av.open(str(out)) as video:
            frames.append([(f.time, f.to_ndarray().tobytes()) for f in video.decode(video=0)])
    assert len(frames[0]) == 12 and frames[0] == frames[1]
