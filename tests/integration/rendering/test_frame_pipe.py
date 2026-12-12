import errno
import json
import os
import subprocess
from contextlib import closing
from fractions import Fraction
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from tests.integration.rendering import test_frame_decoder

from clipflow.contracts.time_map import TimeKeyframe, TimeMap, select_frame
from clipflow.rendering.frame_decoder import DecodedFrame
from clipflow.rendering.frame_pipe import raw_video_input, write_frames
from clipflow.rendering.frame_selector import select_mapped_frames

source = test_frame_decoder.source


def test_ffmpeg_receives_exact_frames_and_output_grid(source, tmp_path):
    path, clock, times, reference = source
    mapping = TimeMap((TimeKeyframe(0, 0.25), TimeKeyframe(2, 1.25)))
    expected = b"".join(reference[select_frame(times, t).left][1] for t in mapping.sample_frames(60))
    output = str(tmp_path / "copy.nut")
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        *raw_video_input(160, 90, 30),
        "-c:v",
        "copy",
        output,
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        with process.stdin, closing(select_mapped_frames(path, mapping, 60, clock)) as frames:
            assert write_frames(process.stdin, frames, 160, 90) == 60
        assert process.wait(timeout=15) == 0

    received = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", output, "-c:v", "copy", "-f", "rawvideo", "pipe:1"],
        timeout=15,
    )
    assert len(received) == len(expected) == 60 * 160 * 90 * 3 // 2
    assert received == expected
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=time_base,r_frame_rate:frame=pts,duration",
                "-of",
                "json",
                output,
            ],
            timeout=15,
        )
    )
    stream = probe["streams"][0]
    assert Fraction(stream["r_frame_rate"]) == 30
    tick = Fraction(stream["time_base"])
    frames = probe["frames"]
    assert len(frames) == 60
    for index, frame in enumerate(frames):
        assert abs(frame["pts"] * tick - Fraction(index, 30)) <= Fraction(1, 1_000_000)
    assert abs((frames[-1]["pts"] + frames[-1]["duration"]) * tick - 2) <= Fraction(1, 1_000_000)


def test_padded_rows_are_packed_without_stride_bytes():
    av = pytest.importorskip("av")
    frame = av.VideoFrame(18, 10, "yuv420p")
    assert frame.planes[0].line_size > 18
    for value, plane in enumerate(frame.planes, 1):
        plane.update(bytes([value]) * plane.buffer_size)
    stream = BytesIO()
    assert write_frames(stream, [DecodedFrame(0, frame)], 18, 10) == 1
    assert stream.getvalue() == bytes([1]) * 180 + bytes([2]) * 45 + bytes([3]) * 45


@pytest.mark.parametrize("params", [(0, 2, 30), (2, -2, 30), (3, 2, 30), (2, 3, 30), (2, 2, 0)])
def test_invalid_input_parameters(params):
    with pytest.raises(ValueError, match="Invalid YUV420P"):
        raw_video_input(*params)


@pytest.fixture
def item():
    frame = SimpleNamespace(width=2, height=2, to_ndarray=lambda format: np.zeros((3, 2), dtype=np.uint8))
    return DecodedFrame(0, frame)


def test_resolution_change_stops_before_bad_frame(item):
    stream = BytesIO()
    other = DecodedFrame(1, SimpleNamespace(width=4, height=2))
    with pytest.raises(ValueError, match="dimensions"):
        write_frames(stream, [item, other], 2, 2)
    assert len(stream.getvalue()) == 6


def test_short_write_fails(item):
    writer = SimpleNamespace(write=lambda data: len(data) - 1)
    with pytest.raises(RuntimeError, match="Incomplete"):
        write_frames(writer, [item], 2, 2)


def test_closed_reader_propagates_write_failure(item):
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "wb", buffering=0) as stream, pytest.raises(OSError) as caught:
        write_frames(stream, [item], 2, 2)
    # Windows can report EINVAL for an unbuffered write after the reader closes.
    assert caught.value.errno == errno.EPIPE or (os.name == "nt" and caught.value.errno == errno.EINVAL)
