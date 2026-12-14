"""Check Blender video assembly with real FFmpeg output."""

import shutil
import subprocess
from fractions import Fraction

import pytest
from PIL import Image

from clipflow.rendering.blender import assemble_blender_video
from clipflow.rendering.layer_compatibility import probe_layer_media


pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="Needs FFmpeg and FFprobe",
)


@pytest.fixture
def frames(tmp_path):
    directory = tmp_path / "frames"
    directory.mkdir()

    for index in range(1, 5):
        image = Image.new("RGBA", (64, 36), (255, 180, 0, 128))
        image.save(directory / f"frame_{index:06d}.png")

    return tmp_path


@pytest.mark.parametrize(
    "fps",
    [Fraction(24), Fraction(30), Fraction(30000, 1001)],
)
def test_blender_video(frames, fps):
    movie = assemble_blender_video(
        frames,
        width=64,
        height=36,
        fps=fps,
        duration_frames=4,
        require_transparency=True,
    )

    media = probe_layer_media(movie)

    assert media.codec == "qtrle"
    assert media.pixel_format == "argb"
    assert len(media.pts) == 4
    assert not media.has_audio
    assert media.end * media.tick == 4 / fps


def test_blender_preserves_alpha(frames):
    movie = assemble_blender_video(
        frames,
        width=64,
        height=36,
        fps=Fraction(24),
        duration_frames=4,
        require_transparency=True,
    )

    result = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin",
            "-i", str(movie),
            "-frames:v", "1",
            "-f", "rawvideo",
            "-pix_fmt", "rgba",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )

    assert result.stdout == bytes([255, 180, 0, 128]) * (64 * 36)


def test_blender_video_no_overwrite(frames):
    args = dict(
        width=64,
        height=36,
        fps=Fraction(24),
        duration_frames=4,
    )

    movie = assemble_blender_video(frames, **args)
    original = movie.read_bytes()

    with pytest.raises(FileExistsError):
        assemble_blender_video(frames, **args)

    assert movie.read_bytes() == original
