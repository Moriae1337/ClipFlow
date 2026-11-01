"""Neighboring-shot evidence is required for scene-edge cleanup."""

import numpy as np
import pytest

from clipflow.scenes.refinement.edge_cleanup import SceneEdgeRefiner


def color(bgr):
    return np.full((36, 64, 3), bgr, dtype=np.uint8)


def refine(head, tail, before=None, after=None):
    return SceneEdgeRefiner().refine(
        1, 3, 30, 30, 90,
        before or [], head, tail, after or [],
    )


def test_neighbor_frames_are_removed_at_both_edges():
    previous, current, following = color((255, 0, 0)), color((0, 0, 255)), color((0, 255, 0))
    result = refine([previous] * 2 + [current] * 7,
                    [current] * 7 + [following] * 2,
                    [previous] * 6, [following] * 6)
    assert result == pytest.approx((1 + 2/30, 3 - 2/30))


def test_clean_edges_are_unchanged():
    previous, current = color((255, 0, 0)), color((0, 0, 255))
    assert refine([current]*9, [current]*9, [previous]*6, [previous]*6) == (1, 3)


def test_flash_without_neighbor_match_is_not_removed():
    previous, current, flash = color((255, 0, 0)), color((0, 0, 255)), color((255, 255, 255))
    assert refine([flash]+[current]*8, [current]*9, [previous]*6) == (1, 3)


def test_missing_context_does_not_trim():
    current = color((0, 0, 255))
    assert refine([current]*9, [current]*9) == (1, 3)


def test_short_scene_is_retained():
    previous, current = color((255, 0, 0)), color((0, 0, 255))
    assert refine([previous]*2+[current]*3, [current]*5, [previous]*6) == (1, 3)
