import subprocess
from fractions import Fraction
from unittest.mock import Mock

import numpy as np
import pytest

from clipflow.core.contracts.mask import MaskTrack
from clipflow.core.workspace import Workspace
from clipflow.picture.segmentation import sam2_backend as sam2_video
from clipflow.picture.segmentation.mask_store import MaskStore


@pytest.fixture
def workspace(tmp_path):
    for name, color, count in [("base", "blue", 8), ("top", "red", 4)]:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={color}:s=64x36:r=30000/1001",
                "-frames:v",
                str(count),
                str(tmp_path / f"{name}.mp4"),
            ],
            check=True,
        )
    return Workspace(tmp_path)


def test_sparse_frames_match_linear_decode_with_nonzero_origin(tmp_path):
    import av

    from clipflow.picture.segmentation.layer_masks import _frames

    video = tmp_path / "offset.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=30000/1001",
            "-frames:v", "45", "-g", "10", "-output_ts_offset", "2", str(video),
        ],
        check=True,
    )
    indices = [23, 27, 44]
    with av.open(str(video)) as media:
        assert media.streams.video[0].start_time > 0
        expected = [f.to_ndarray(format="bgr24") for i, f in enumerate(media.decode(video=0)) if i in indices]
    np.testing.assert_array_equal(list(_frames(video, indices)), expected)
    with pytest.raises(ValueError, match="Incomplete"):
        list(_frames(video, [44, 45]))


def test_segmentation_saves_each_prediction_before_tracker_reuses_buffer(workspace, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from clipflow.picture.segmentation import layer_masks

    def track(folder, seed, *, start_frame):
        assert start_frame == 1
        buffer = np.empty_like(seed)
        for index in range(3):
            buffer.fill(255 - index)
            yield index, buffer

    predictors = Mock()
    predictors.image.segment.return_value = np.full((36, 64), 255, np.uint8)
    predictors.tracker.return_value.track = track
    monkeypatch.setattr(layer_masks, "_session", lambda model: nullcontext(predictors))
    result = layer_masks.segment(workspace, "top.mp4", "m", 1, 3, 2, (0, 0, 12, 12), [(2, 3)], [(7, 9)], "fast")
    assert predictors.image.segment.call_args.kwargs == {"positive": ((2, 3),), "negative": ((7, 9),)}
    predictors.image.reset.assert_called_once_with()
    store = MaskStore(workspace.root)
    assert set(result) == {"mask_id", "track", "generator", "recipe"}
    assert result["mask_id"] == "m" and result["recipe"]["seed_frame"] == 2
    assert result["track"] == store.resolve("m").model_dump(mode="json")
    assert [int(mask[0, 0]) for mask in store.iter_frames(store.resolve("m"))] == [255, 254, 253]


def test_inspect_mask_on_absolute_grid(workspace):
    from clipflow.picture.segmentation.layer_masks import inspect_sequence

    store = MaskStore(workspace.root)
    original = np.zeros((36, 64), np.uint8)
    original[:, :24] = 255
    changed = original.copy()
    changed[4:6, 12:14] = 0
    store.save(
        "subject", (original, changed, original), "manual", {},
        frame_count=3, source_id="base.mp4", start_frame=1, fps=Fraction(30000, 1001),
    )
    info, data = inspect_sequence(workspace, "subject", frames=[3, 2], video="base.mp4")
    with pytest.raises(ValueError, match="different video"):
        inspect_sequence(workspace, "subject", frames=[3], video="top.mp4")
    assert data.startswith(bytes.fromhex("ffd8"))
    assert set(info) == {"mask_id", "selection", "frames"}
    assert [x["frame"] for x in info["frames"]] == [2, 3]
    assert info["frames"][0]["enclosed_gaps"] == {"count": 1, "min_px": 4, "max_px": 4}
    assert info["frames"][1] == {"frame": 3, "coverage": 0.375}
    with pytest.raises(ValueError, match="outside mask interval"):
        inspect_sequence(workspace, "subject", frames=[0])


def save_named(store, name, value):
    return store.save(
        name,
        [np.array([[value]], np.uint8)],
        "sam2",
        {"positive": [(0, 0)]},
        frame_count=1,
        source_id="shot",
        start_frame=10,
        fps=Fraction(24),
    )


def test_duplicate_id_preserves_first_result_without_saving_another_archive(tmp_path):
    store = MaskStore(tmp_path)
    first = save_named(store, "bird", 15)
    with pytest.raises(ValueError, match="Duplicate mask ID"):
        save_named(store, "bird", 42)
    assert store.resolve("bird") == first.track
    assert list((tmp_path / "masks").glob("*.zip")) == [tmp_path / first.track.asset_path]


class Scores(np.ndarray):
    """Stand in for the tensor conversion at the predictor boundary."""

    def byte(self):
        return self.astype(np.uint8)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


@pytest.fixture
def tracker(monkeypatch):
    build = Mock()
    monkeypatch.setattr(sam2_video, "build_video_predictor", build)
    predictor = build.return_value
    predictor.init_state.side_effect = lambda **kwargs: dict(video_height=1, video_width=2, num_frames=2)
    return sam2_video.SamVideoTracker(), predictor, build


def outputs(indices):
    for i in indices:
        yield i, [1], np.array([[[[-1, 1]]]]).view(Scores)


def test_forward_masks_and_reuse_after_early_close(tracker):
    video, predictor, build = tracker
    predictor.propagate_in_video.side_effect = lambda state, **kwargs: outputs(range(state["num_frames"]))
    seed = np.array([[255, 0]], dtype=np.uint8)
    first = video.track("first", seed)
    next(first)
    first.close()
    predictor.reset_state.assert_called_once()
    second = list(video.track("second", seed))
    assert [i for i, _ in second] == [0, 1]
    assert all(m.dtype == np.uint8 for _, m in second)
    np.testing.assert_array_equal(second[0][1], seed)
    np.testing.assert_array_equal(second[1][1], [[0, 255]])
    np.testing.assert_array_equal(predictor.add_new_mask.call_args.kwargs["mask"], [[True, False]])
    build.assert_called_once_with("balanced")
    a, b = predictor.reset_state.call_args_list
    assert a.args[0] is not b.args[0]


@pytest.mark.parametrize(
    ("count", "start", "directions"),
    [(4, 2, [True, False]), (4, 3, [True])],
)
def test_chronological_output_preserves_only_selected_seed(tracker, count, start, directions):
    video, predictor, _ = tracker
    predictor.init_state.side_effect = lambda **kwargs: dict(video_height=1, video_width=4, num_frames=count)

    def propagate(state, *, start_frame_idx, reverse):
        assert start_frame_idx == start
        order = range(start, -1, -1) if reverse else range(start, count)
        for i in order:
            yield i, [1], np.eye(4)[i].reshape(1, 1, 1, 4).view(Scores)

    predictor.propagate_in_video.side_effect = propagate
    result = list(video.track("shot", np.ones((1, 4), bool), start_frame=start))
    assert [i for i, _ in result] == list(range(count))
    expected = np.eye(count, 4, dtype=np.uint8) * 255
    expected[start] = 255
    np.testing.assert_array_equal(np.vstack([m for _, m in result]), expected)
    assert predictor.add_new_mask.call_args.kwargs["frame_idx"] == start
    assert [c.kwargs["reverse"] for c in predictor.propagate_in_video.call_args_list] == directions


def save(store, masks, **params):
    with store._stage(masks, frame_count=len(masks), **params) as (track, staged):
        store._publish(track, staged)
    return track


@pytest.fixture
def shot(tmp_path):
    store = MaskStore(tmp_path)
    masks = (np.array([[0, 127]], np.uint8), np.array([[255, 1]], np.uint8))
    params = dict(source_id="preview", start_frame=514, fps=Fraction(30000, 1001))
    return store, masks, params


def test_reopen_and_save_distinct_tracks_without_overwriting(shot, tmp_path):
    store, masks, params = shot
    track = save(store, masks, **params)
    assert save(store, masks, **params) == track
    assert list((tmp_path / "masks").iterdir()) == [tmp_path / track.asset_path]
    restored = MaskTrack.model_validate_json(track.model_dump_json())
    assert (restored.start_frame, restored.fps_num, restored.fps_den) == (514, 30000, 1001)
    assert restored.channel == "luma"
    edited = (masks[0], masks[0])
    other = save(store, edited, **params)
    assert other.id != restored.id
    reader = MaskStore(tmp_path)
    np.testing.assert_array_equal(list(reader.iter_frames(restored)), masks)
    np.testing.assert_array_equal(list(reader.iter_frames(other)), edited)
    for frame in (514, 515):
        np.testing.assert_array_equal(next(reader.iter_frames(restored, [frame])), masks[frame - 514])
    for frame in (513, 516, 514.0):
        with pytest.raises(ValueError):
            next(reader.iter_frames(restored, [frame]))
