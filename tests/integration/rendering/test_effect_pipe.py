"""Exercise FFmpeg pipe boundaries without invoking external processes."""

from io import BytesIO

import numpy as np
import pytest

from clipflow.contracts.plan import EditPlan
from clipflow.rendering.effect_pipe import write_effect_frames


def make(**extra):
    clips = [
        dict(asset_path="s.mp4", source_start=0, source_end=1, timeline_start=i, timeline_end=i + 1)
        for i in range(2)
    ]
    return EditPlan(**dict({"music_path": "song.wav", "music_end": 2, "clips": clips}, **extra))


def pic(y):
    return np.array([[y, y], [y, y], [128, 128]], dtype=np.uint8)


def test_handles_and_ordered_blend():
    plan = make(
        transition_fps=2,
        transitions=[
            dict(
                after_clip=0,
                duration_frames=2,
                mode="over",
                left_tail=1,
                right_head=1,
                incoming={"effects": [{"kind": "opacity", "value": 0.25}]},
            )
        ],
    )
    calls = []

    def read(i, f):
        calls.append((i, f))
        return pic(100 + 40 * i)

    stream = BytesIO()
    assert write_effect_frames(stream, plan, 2, 2, 2, read) == 4
    assert calls == [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (1, 3)]
    assert stream.getvalue() == b"".join(pic(y).tobytes() for y in [100, 110, 110, 140])


def test_clip_opacity_and_gap_use_limited_black():
    clip = make().clips[1].model_dump()
    clip["effect_stack"] = {"effects": [{"kind": "opacity", "value": 0.5}]}
    stream = BytesIO()
    write_effect_frames(stream, make(clips=[clip]), 2, 2, 1, lambda i, f: pic(100))
    assert stream.getvalue() == pic(16).tobytes() + pic(58).tobytes()


@pytest.mark.parametrize("bad", [None, np.zeros((3, 2)), np.zeros((4, 2), dtype="u1")])
def test_missing_or_wrong_picture(bad):
    with pytest.raises(ValueError, match="YUV420P"):
        write_effect_frames(BytesIO(), make(), 2, 2, 2, lambda i, f: bad)


def test_fps_mismatch_before_read():
    plan = make(transition_fps=2, transitions=[dict(after_clip=0, duration_frames=2)])
    with pytest.raises(ValueError, match="transition_fps"):
        write_effect_frames(BytesIO(), plan, 2, 2, 3, lambda i, f: pytest.fail())


def test_short_write():
    class Broken(BytesIO):
        def write(self, data):
            return len(data) - 1

    with pytest.raises(RuntimeError, match="Incomplete"):
        write_effect_frames(Broken(), make(), 2, 2, 2, lambda i, f: pic(90))
