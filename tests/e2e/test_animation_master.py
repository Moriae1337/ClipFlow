import json
import shutil
import subprocess

import numpy as np
import pytest

from clipflow.core.contracts.animation import Animation
from clipflow.picture.rendering import animation_video
from clipflow.picture.rendering.animation_video import render_video


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Requires FFmpeg")
def test_untouched_frames_skip_the_effect_path_without_changing_the_file(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=24:d=1", str(source)], check=True)
    plan = Animation.model_validate(dict(video=source.name, frames=24, rate={"numerator": 24}, effects=[
        dict(id="punch", kind="transform", start=8, end=12, params={"scale": 1.2})]))
    seen = []
    real = animation_video.apply_animation
    monkeypatch.setattr(animation_video, "apply_animation", lambda image, p, frame: seen.append(frame) or real(image, p, frame))

    def md5(path):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "md5", "-"])

    render_video(source, tmp_path / "fast.mp4", plan)
    assert seen == [8, 9, 10, 11]
    monkeypatch.setattr(animation_video, "animates", lambda p, frame: True)
    render_video(source, tmp_path / "full.mp4", plan)
    assert len(seen) == 28 and md5(tmp_path / "fast.mp4") == md5(tmp_path / "full.mp4")


def test_parallel_frames_keep_order_and_report_the_earliest_failure():
    from threading import Barrier

    met = Barrier(3, timeout=20)

    def work(item):
        if item < 3:
            met.wait()
        if item in (4, 5):
            raise ValueError(f"frame {item}")
        return item * 10

    assert list(animation_video.in_order(iter(range(3)), work, 3)) == [0, 10, 20]
    done = []
    with pytest.raises(ValueError, match="frame 4"):
        for value in animation_video.in_order(iter(range(3, 9)), work, 3):
            done.append(value)
    assert done == [30]


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Requires FFmpeg")
def test_adjustment_layers_composite_several_frames_at_once(tmp_path, monkeypatch):
    from clipflow.core.contracts.composition import Composition
    from clipflow.picture.rendering import overlay_sources

    source = tmp_path / "base.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=24:d=1", str(source)], check=True)
    data = dict(id="cut", width=128, height=72, fps_num=24, duration_frames=24, layers=[
        dict(id="base", source_id="base.mp4", duration_frames=24),
        dict(id="look", source_id="@adjustment", duration_frames=24, adjustment=True, grade={"saturation": 1.2}),
        dict(id="punch", source_id="@adjustment", start_frame=6, duration_frames=9, adjustment=True, effects={
            "effects": [{"kind": "transform", "scale": {"keys": [{"at": 0, "value": 1}, {"at": 1, "value": 1.3}]}}]}),
    ])
    plan = Composition.model_validate(data)
    monkeypatch.setattr(overlay_sources, "available_memory", lambda: 8 << 30)
    monkeypatch.setattr(overlay_sources.os, "cpu_count", lambda: 16)
    assert overlay_sources.frame_workers(plan) == 3
    masked = json.loads(json.dumps(data))
    masked["layers"][2]["mask"] = {"mask_id": "subject"}
    masked = Composition.model_validate(masked)
    assert overlay_sources.frame_workers(masked) == 3

    def coverage(ref, frame):
        return np.full((72, 128), frame / 24, np.float32)

    def render(name, workers, plan=plan, read_mask=None):
        monkeypatch.setattr(overlay_sources, "frame_workers", lambda _: workers)
        overlay_sources.preview_layers(plan, {"base": source}, 0, 24, tmp_path / name, read_mask=read_mask)
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / name), "-f", "md5", "-"])

    assert render("three.mp4", 3) == render("one.mp4", 1)
    assert render("masked3.mp4", 3, masked, coverage) == render("masked1.mp4", 1, masked, coverage)
