import json
import shutil
import subprocess

import numpy as np
import pytest

from clipflow.animation.model import Animation
from clipflow.rendering.animation_video import frame_count, render_video


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Requires FFmpeg")
def test_ramp_precision(tmp_path):
    gradient = np.linspace(0, 65535, 1024).round().astype("<u2")
    pixels = np.broadcast_to(gradient[None, None, :, None], (4, 32, 1024, 3))
    source = tmp_path / "ramp.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", "1024x32",
                    "-r", "24", "-i", "pipe:0", "-f", "lavfi", "-i", "sine=duration=0.166667",
                    "-c:v", "ffv1", "-pix_fmt", "gbrp16le", "-c:a", "pcm_s16le", str(source)],
                   input=pixels.tobytes(), check=True)
    plan = Animation(video=source.name, frames=4, rate={"numerator": 24})
    for profile, suffix, fmt in [("preview", ".mp4", "yuv420p"), ("prores", ".mov", "yuv422p10le"),
                                 ("ffv1", ".mkv", "gbrp16le")]:
        dest = tmp_path / (profile + suffix)
        render_video(source, dest, plan, profile)
        streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json",
                                                     str(dest)]))["streams"]
        assert streams[0]["pix_fmt"] == fmt
        assert streams[1]["codec_type"] == "audio" and frame_count(dest) == 4
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(dest), "-f", "rawvideo", "-pix_fmt",
                                       "rgb48le", "pipe:1"])
        decoded = np.frombuffer(raw, "<u2").reshape(pixels.shape)
        unique = len(np.unique(decoded[0, 0, :, 1]))
        print(profile, unique, np.max(abs(decoded.astype(int) - pixels)))
        if profile == "ffv1":
            np.testing.assert_array_equal(decoded, pixels)
        if profile == "prores":
            assert unique > 256
    quantized = np.rint(pixels / 257) * 257
    assert len(np.unique(quantized)) == 256
