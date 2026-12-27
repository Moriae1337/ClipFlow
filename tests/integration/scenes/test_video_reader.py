"""Check presentation order, rotation and seeks independently of OpenCV video I/O."""

import av
import numpy as np
import pytest

from clipflow.core import processes
from clipflow.source.scenes.repeated_frames import inspect_repeated_frames
from clipflow.source.scenes.video_reader import VideoReader


def _encode(path, *filters):
    processes.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=30:duration=4",
            *filters,
            "-c:v",
            "libx264",
            "-g",
            "45",
            "-bf",
            "3",
            "-threads",
            "2",
            str(path),
        ],
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("variable", [False, True])
def test_long_gop_seeks_match_sequential_decode(tmp_path, variable):
    path = tmp_path / "source.mp4"
    if variable:
        _encode(path, "-vf", r"select=if(lt(t\,2)\,not(mod(n\,3))\,1)", "-fps_mode", "vfr")
        times = [n / 10 for n in range(20)] + [n / 30 for n in range(60, 120)]
    else:
        _encode(path, "-output_ts_offset", "2")
        times = [n / 30 for n in range(120)]
    with av.open(str(path)) as source:
        frames = [frame.to_ndarray(format="bgr24") for frame in source.decode(video=0)]
    reader = VideoReader(str(path), threads=2)
    try:
        assert reader.opened and reader.frame_count == len(times) == len(frames)
        for index in (40, 12, 70, 0, 5, len(times) - 1):
            assert reader.seek_frame(index)
            ok, pixels = reader.read()
            assert ok and np.array_equal(pixels, frames[index])
            assert reader.timestamp == pytest.approx(times[index])
        assert reader.read() == (False, None)
        assert reader.complete
        assert reader.seek_time(1.2)
        assert np.array_equal(reader.read()[1], frames[12 if variable else 36])
        assert reader.timestamp == pytest.approx(1.2)
    finally:
        reader.release()
    assert not reader.opened
    assert inspect_repeated_frames(str(path), 3.5, 4.0)["frames_checked"] == 15


def test_rotation_is_applied_to_display_pixels(tmp_path):
    path = tmp_path / "source.mp4"
    rotated = tmp_path / "portrait.mp4"
    _encode(path)
    processes.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-display_rotation",
            "90",
            "-i",
            str(path),
            "-c",
            "copy",
            str(rotated),
        ],
        check=True,
        timeout=30,
    )
    with av.open(str(path)) as source:
        expected = np.rot90(next(source.decode(video=0)).to_ndarray(format="bgr24"))
    reader = VideoReader(str(rotated))
    try:
        ok, pixels = reader.read()
        assert ok and pixels.flags.c_contiguous and np.array_equal(pixels, expected)
    finally:
        reader.release()


def test_unreadable_video_does_not_leave_an_open_handle(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"invalid video")
    reader = VideoReader(str(path))
    assert not reader.opened
    assert not reader.seek_frame(0)
    reader.release()
    path.unlink()
