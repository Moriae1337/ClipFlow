import subprocess

import av
import pytest

from clipflow.picture.rendering.enhance import enhancement as sr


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


def test_failure_preserves_destination(video, tmp_path, monkeypatch):
    output = tmp_path / "scaled.mp4"
    output.write_bytes(b"existing")

    # Simulate a completed encode that silently dropped the audio stream.
    encode = sr._encode
    monkeypatch.setattr(sr, "_encode", lambda path, frames, size, rate, source: encode(path, frames, size, rate))
    with pytest.raises(RuntimeError, match="Audio stream count mismatch"):
        sr.enhance_video(video, output, dict(model="lanczos"))
    assert output.read_bytes() == b"existing"
    with pytest.raises(ValueError):
        sr.enhance_video(video, video, dict(model="lanczos"))
    with pytest.raises(ValueError):
        sr.Enhancement(model="general", strength=1.2)
    with pytest.raises(ValueError):
        sr.Enhancement(model="general", scale=8)
