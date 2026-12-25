"""Exercise project mask selection across revisions and render sessions."""

from fractions import Fraction

import numpy as np
import pytest

from clipflow.picture.segmentation.mask_registry import MaskRegistryStore
from clipflow.picture.segmentation.mask_tools import MaskEdges, MatteCleanup
from clipflow.picture.segmentation.storage import MaskRevision


def test_refine_pinned_version_preserves_placement_and_undo(tmp_path):
    store = MaskRegistryStore(tmp_path)
    placement = dict(source_id="clip", start_frame=17, fps=Fraction(30000, 1001))
    pixels = np.zeros((5, 5), np.uint8)
    pixels[2, 2] = 255
    first = store.storage.save(MaskRevision((pixels, 255 - pixels)), **placement)
    store.register("star", first, "manual", {})
    store.refine_edges("star", MaskEdges(expansion_px=-1))
    third = store.refine_edges("star", MaskEdges(expansion_px=1), version=1)
    reopened = MaskRegistryStore(tmp_path)
    assert reopened.resolve("star") == third.track
    assert third.recipe == {"source_version": 1, "expansion_px": 1, "feather_px": 0.0, "smooth_px": 0}
    third.track.validate_compatibility(
        source_id="clip", width=5, height=5, fps=placement["fps"], total_frames=19
    )
    assert third.track.start_frame == 17 and third.track.frame_count == 2
    assert np.count_nonzero(reopened.storage.read_frame(third.track, 17)) == 5
    with pytest.raises(ValueError, match="Unknown mask version"):
        reopened.refine_edges("star", MaskEdges(), version=99)
    assert reopened.resolve("star") == third.track
    assert reopened.activate("star", 1) == first
    np.testing.assert_array_equal(store.storage.load(store.resolve("star")).masks, (pixels, 255 - pixels))


def test_cleanup_from_pinned_version_reloads_and_rolls_back(tmp_path):
    store = MaskRegistryStore(tmp_path)
    mask = np.full((7, 7), 10, np.uint8)
    mask[2:5, 2:5] = 240
    mask[3, 3] = 10
    first = store.storage.save(
        MaskRevision((mask,)), source_id="plate", start_frame=8, fps=Fraction(24000, 1001)
    )
    store.register("subject", first, "chroma", {})
    store.combine("subject", "subject", operation="invert")
    settings = MatteCleanup(clip_black=0.05, clip_white=0.92, fill_holes_px=1)
    result = store.clean_matte("subject", settings, version=1)
    reopened = MaskRegistryStore(tmp_path)
    assert result.recipe == {"source_version": 1, **settings.model_dump()}
    assert reopened.resolve("subject") == result.track
    result.track.validate_compatibility(
        source_id="plate", width=7, height=7, fps=Fraction(24000, 1001), total_frames=9
    )
    expected = np.zeros_like(mask)
    expected[2:5, 2:5] = 255
    np.testing.assert_array_equal(reopened.storage.read_frame(result.track, 8), expected)
    reopened.activate("subject", 1)
    np.testing.assert_array_equal(store.storage.read_frame(store.resolve("subject"), 8), mask)


def test_combination_pins_one_snapshot_and_can_be_undone(tmp_path):
    store = MaskRegistryStore(tmp_path)
    options = dict(source_id="v", start_frame=12, fps=Fraction(30000, 1001))
    a = np.array([[0, 128]], np.uint8)
    b = np.array([[255, 128]], np.uint8)
    track = store.storage.save(MaskRevision((a, b)), **options)
    store.register("a", track, "manual", {})
    store.register("b", store.storage.save(MaskRevision((b, a)), **options), "manual", {})
    store.combine("a", "a", operation="invert")
    result = store.combine("mix", "a", "b", operation="multiply", left_version=1)
    store.combine("b", "b", operation="invert")
    reopened = MaskRegistryStore(tmp_path)
    assert reopened.list_masks()[-1].versions[0].recipe == {
        "operation": "multiply",
        "left_id": "a",
        "left_version": 1,
        "right_id": "b",
        "right_version": 1,
    }
    assert reopened.resolve("mix") == result.track
    assert reopened.storage.read_frame(result.track, 13).tolist() == [[0, 64]]
    assert Fraction(result.track.fps_num, result.track.fps_den) == options["fps"]
    next_version = reopened.combine("mix", "mix", "b", operation="union", right_version=1)
    assert next_version.version == 2
    assert reopened.storage.read_frame(next_version.track, 12).tolist() == [[255, 128]]
    assert store.activate("mix", 1) == result.track


def test_incompatible_combinations_do_not_publish(tmp_path):
    store = MaskRegistryStore(tmp_path)
    opts = dict(source_id="v", start_frame=2, fps=Fraction(30))
    one = MaskRevision((np.zeros((1, 2), np.uint8),))
    source = store.storage.save(one, **opts)
    store.register("a", source, "manual", {})
    for change in (dict(source_id="other"), dict(start_frame=1), dict(fps=Fraction(24))):
        store.register("b", store.storage.save(one, **(opts | change)), "manual", {})
        with pytest.raises(ValueError):
            store.combine("a", "a", "b", operation="subtract")
    for frames in (one.masks * 2, (one.masks[0].T,)):
        store.register("b", store.storage.save(MaskRevision(frames), **opts), "manual", {})
        with pytest.raises(ValueError):
            store.combine("a", "a", "b", operation="subtract")
    with pytest.raises(ValueError):
        store.combine("a", "a", operation="invert", right_version=1)
    assert store.resolve("a") == source
    assert len(store.list_masks()[0].versions) == 1
