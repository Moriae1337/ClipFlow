"""Check sequential assembly across block boundaries."""

import subprocess

import numpy as np
import pytest

from clipflow.editing.project.project_join import input_args, project_inputs, tagged_bt709

av = pytest.importorskip("av")


def test_many_blocks_keep_decoded_pixels_and_constant_clock(tmp_path):
    pieces = []
    for index in range(2):
        path = tmp_path / f"block {index}.mp4"
        with av.open(str(path), "w") as media:
            track = media.add_stream("libx264", rate=24)
            track.width, track.height = 64, 48
            if index:
                track.codec_context.colorspace = 1
                track.codec_context.color_range = 1
                track.codec_context.color_primaries = 1
                track.codec_context.color_trc = 1
            for k in range(5):
                pixels = np.full((48, 64, 3), 90 * index + 10 * k, dtype=np.uint8)
                media.mux(track.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
            media.mux(track.encode())
        pieces.append(path)
    assert tagged_bt709([pieces[1]])
    assert not tagged_bt709(pieces)
    assert not tagged_bt709([])
    with project_inputs(tmp_path, pieces) as inputs:
        assert inputs is pieces
    expected = []
    for piece in pieces:
        with av.open(str(piece)) as media:
            expected.extend(frame.to_ndarray().tobytes() for frame in media.decode(video=0))
    with project_inputs(tmp_path, pieces * 5) as inputs:
        assert len(inputs) == 1
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", *input_args(inputs[0]), "-vf", "settb=1/24,setpts=N", "-r", "24",
             "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        assert raw == b"".join(expected * 5)
    assert not inputs[0].exists()
    with pytest.raises(FileNotFoundError):
        with project_inputs(tmp_path, pieces * 4 + [tmp_path / "missing.mp4"]):
            pytest.fail("A failed input should prevent delivery")
    assert set(tmp_path.iterdir()) == set(pieces)
