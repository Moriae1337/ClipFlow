"""Exercise FFmpeg pipe boundaries without invoking external processes."""

from io import BytesIO

import cv2
import numpy as np
import pytest

from clipflow.core.contracts.plan import EditPlan
from clipflow.picture.rendering.effect_preview import _layer, _pack, write_effect_frames


def make(**extra):
    clips = [
        dict(asset_path="s.mp4", source_start=0, source_end=1, timeline_start=i, timeline_end=i + 1)
        for i in range(2)
    ]
    return EditPlan(**dict({"music_path": "song.wav", "music_end": 2, "clips": clips}, **extra))


def pic(y):
    return np.array([[y, y], [y, y], [128, 128]], dtype=np.uint8)


def test_clip_opacity_and_gap_use_limited_black():
    clip = make().clips[1].model_dump()
    clip["effect_stack"] = {"effects": [{"kind": "opacity", "value": 0.5}]}
    stream = BytesIO()
    write_effect_frames(stream, make(clips=[clip]), 2, 2, 1, lambda i, f: pic(100))
    assert stream.getvalue() == pic(16).tobytes() + pic(58).tobytes()


@pytest.mark.parametrize("bad", [None, np.zeros((3, 2)), np.zeros((2, 2), np.uint8)])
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


@pytest.mark.parametrize("opaque", [False, True])
def test_pack_matches_the_reference_formula(opaque):
    h, w = 270, 482
    rng = np.random.default_rng(3)
    # Values a few float steps off the rounding ties expose a change in chroma averaging order.
    image = rng.integers(-160, 2240, (h, w, 4)) / 8 * (1 + rng.integers(-2, 3, (h, w, 4)) * 2.0**-23)
    image = image.astype(np.float32)
    image[..., 3] = 1 if opaque else rng.random((h, w), np.float32)
    before = image.copy()
    yuv = image[:, :, :3] + (1 - image[:, :, 3:]) * np.array([16, 128, 128], np.float32)
    uv = cv2.resize(yuv[:, :, 1:], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    expected = np.vstack((yuv[:, :, 0], uv.transpose(2, 0, 1).reshape(-1, w)))
    np.testing.assert_array_equal(_pack(image), expected.round().clip(0, 255).astype(np.uint8))
    np.testing.assert_array_equal(image, before)


def test_empty_stack_passes_the_source_picture_through():
    clip = make().clips[0].model_dump()
    clip["effect_stack"] = {"effects": []}
    raw = np.random.default_rng(4).integers(0, 256, (12, 16), np.uint8)
    np.testing.assert_array_equal(_pack(_layer(raw, 16, 8)), raw)
    stream = BytesIO()
    write_effect_frames(stream, make(clips=[clip], music_end=1), 16, 8, 1, lambda i, f: raw)
    assert stream.getvalue() == raw.tobytes()
