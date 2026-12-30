import shutil
import subprocess

import pytest

from clipflow.core.contracts.animation import Animation, Effect
from clipflow.picture.rendering import animation_video
from clipflow.picture.rendering.animation_video import render_video


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Requires FFmpeg")
def test_untouched_frames_skip_the_effect_path_without_changing_the_file(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=24:d=1", str(source)], check=True)
    plan = Animation.model_validate(dict(video=source.name, frames=24, rate={"numerator": 24}, effects=[
        dict(id="punch", kind="transform", start=8, end=12, params={"scale": 1.2})]))
    seen, sampled = [], []
    apply = animation_video.apply_timed_effect
    sample = Effect.sample

    def track_sample(self, frame, frames):
        sampled.append(frame)
        return sample(self, frame, frames)

    def track_apply(image, effect, row, frame):
        seen.append(frame)
        return apply(image, effect, row, frame)

    monkeypatch.setattr(Effect, "sample", track_sample)
    monkeypatch.setattr(animation_video, "apply_timed_effect", track_apply)

    def md5(path):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "md5", "-"])

    render_video(source, tmp_path / "fast.mp4", plan)
    assert seen == [8, 9, 10, 11]
    assert sampled == list(range(24))
    # A neutral operation forces every frame through the float conversion.
    identity = Effect(id="identity", kind="opacity", params={"value": 1.0})
    full = plan.model_copy(update={"effects": (*plan.effects, identity)})
    render_video(source, tmp_path / "full.mp4", full)
    assert len(seen) == 32 and md5(tmp_path / "fast.mp4") == md5(tmp_path / "full.mp4")
