"""Check tracked object effects against the output frame grid."""

from fractions import Fraction
from unittest.mock import Mock

import numpy as np
import pytest

from clipflow.animation.interchange import lut_option, preflight
from clipflow.animation.model import Animation, Effect
from clipflow.application.editing.masked_effects import masks_at_frame, prepare_mask_tracks
from clipflow.rendering.animation import apply_animation
from clipflow.segmentation.revisions import MaskRevision
from clipflow.segmentation.storage import MaskStorage


@pytest.mark.parametrize("length", [1, 2])
def test_inverted_track_clips_before_inversion(tmp_path, length):
    storage = MaskStorage(tmp_path)
    fps = Fraction(30000, 1001)
    masks = (np.array([[0, 255]], np.uint8), np.array([[255, 0]], np.uint8))[:length]
    track = storage.save(MaskRevision(masks), source_id="v", start_frame=1, fps=fps)
    tracks = {"wheel": track, "copy": track}
    plan = Animation(
        video="v",
        frames=4,
        rate={"numerator": 30000, "denominator": 1001},
        effects=[Effect(id="color", kind="invert", mask_ref={"track_id": "wheel", "invert": True})],
    )
    reader = Mock(wraps=storage)
    args = dict(source_id="v", width=2, height=1, fps=plan.rate.fps, total_frames=plan.frames)
    with pytest.raises(ValueError, match="frame rate"):
        prepare_mask_tracks(reader, tracks, **{**args, "fps": Fraction(30)})
    reader.load.assert_not_called()
    prepared = prepare_mask_tracks(reader, tracks, **args)
    reader.load.assert_called_once_with(track)
    image = np.zeros((1, 2, 3), np.float32)
    for frame in range(plan.frames):
        current = masks_at_frame(tracks, prepared, frame)
        result = apply_animation(image, plan, frame, tracked_masks=current)
        expected = 1 - masks[frame - 1] / 255 if 1 <= frame <= length else np.zeros((1, 2))
        np.testing.assert_array_equal(result[..., 0], expected)


def test_no_silent_global_export():
    plan = Animation(video="v", frames=1, effects=[Effect(id="a", kind="grade", mask_ref={"track_id": "x"})])
    for host in ("after_effects", "fusion", "capcut"):
        report = preflight(plan, host)
        assert not report["supported"]
        assert "mask_ref" in report["effects"][0]["lost_controls"]
    assert not lut_option(plan)["supported"]
