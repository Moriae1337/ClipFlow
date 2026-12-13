"""Check shot-local tracking in both directions without loading SAM or torch."""

from unittest.mock import Mock

import numpy as np
import pytest

from clipflow.segmentation import sam2_video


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


def test_bad_seed_and_resolution_release(tracker):
    video, predictor, _ = tracker
    for seed in (np.zeros((1, 2), bool), np.ones((1, 2, 1), np.uint8), np.ones((1, 2), float)):
        with pytest.raises(ValueError, match="foreground mask"):
            list(video.track("shot", seed))
    predictor.init_state.assert_not_called()
    with pytest.raises(ValueError, match="resolution"):
        list(video.track("shot", np.ones((2, 1), bool)))
    predictor.add_new_mask.assert_not_called()
    predictor.reset_state.assert_called_once()


@pytest.mark.parametrize("indices", [[0], [1, 0], [0, 0], [0, 1, 2]])
def test_incomplete_or_disordered_tracking_fails_and_releases(tracker, indices):
    video, predictor, _ = tracker
    predictor.propagate_in_video.return_value = outputs(indices)
    with pytest.raises(RuntimeError, match="SAM"):
        list(video.track("shot", np.ones((1, 2), bool)))
    predictor.reset_state.assert_called_once()


def test_wrong_output_size_rejected(tracker):
    video, predictor, _ = tracker
    predictor.propagate_in_video.return_value = [(0, [1], np.zeros((1, 1, 2, 1)))]
    with pytest.raises(RuntimeError, match="dimensions"):
        list(video.track("shot", np.ones((1, 2), bool)))
    predictor.reset_state.assert_called_once()


@pytest.mark.parametrize(
    ("count", "start", "directions"),
    [(1, 0, [False]), (4, 0, [False]), (4, 2, [True, False]), (4, 3, [True])],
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


def test_invalid_start_rejected_before_prompt(tracker):
    video, predictor, _ = tracker
    seed = np.ones((1, 2), bool)
    for start in (-1, True, 0.5):
        with pytest.raises(ValueError, match="start_frame"):
            list(video.track("shot", seed, start_frame=start))
    predictor.init_state.assert_not_called()
    with pytest.raises(ValueError, match="start_frame"):
        list(video.track("shot", seed, start_frame=2))
    predictor.add_new_mask.assert_not_called()
    predictor.reset_state.assert_called_once()


def test_truncated_reverse_pass_never_publishes_partial_sequence(tracker):
    video, predictor, _ = tracker
    predictor.propagate_in_video.return_value = outputs([1])
    with pytest.raises(RuntimeError, match="1 of 2"):
        next(video.track("shot", np.ones((1, 2), bool), start_frame=1))
    predictor.reset_state.assert_called_once()


@pytest.mark.parametrize("start", [0, 1, 2])
def test_forward_only_keeps_shot_indices_and_seed(tracker, start):
    video, predictor, _ = tracker
    predictor.init_state.side_effect = lambda **kw: dict(video_height=1, video_width=2, num_frames=3)
    predictor.propagate_in_video.return_value = outputs(range(start, 3))
    seed = np.array([[255, 0]], np.uint8)
    result = list(video.track_forward("shot", seed, start_frame=start))
    assert [i for i, _ in result] == list(range(start, 3))
    np.testing.assert_array_equal(result[0][1], seed)
    predictor.propagate_in_video.assert_called_once_with(
        predictor.reset_state.call_args.args[0], start_frame_idx=start, reverse=False
    )
