"""Exercise project mask selection across revisions and render sessions."""

from fractions import Fraction

import numpy as np
import pytest

from clipflow.animation.model import Animation
from clipflow.application.editing.mask_registry import MaskRegistryStore
from clipflow.application.editing.masked_effects import (
    masks_at_frame,
    prepare_mask_tracks,
    resolve_mask_tracks,
)
from clipflow.contracts.mask_registry import MaskRegistry, ProjectMask
from clipflow.rendering.animation import apply_animation
from clipflow.segmentation.cleanup import MatteCleanup
from clipflow.segmentation.edges import MaskEdges
from clipflow.segmentation.revisions import MaskRevision


def test_shared_selection_and_pinned_render_after_undo(tmp_path):
    store = MaskRegistryStore(tmp_path)
    placement = dict(source_id="demo", start_frame=1, fps=Fraction(30000, 1001))
    raw = np.array([[255, 0]], np.uint8)
    first = store.storage.save(MaskRevision((raw,)), **placement)
    store.register("sign", first, "manual", {"point": (0, 0)})
    assert store.list_masks()[0].versions[0].recipe == {"point": [0, 0]}
    plan = Animation(
        video="demo",
        frames=2,
        rate={"numerator": 30000, "denominator": 1001},
        effects=[
            dict(id="a", kind="invert", mask_ref={"track_id": "sign"}),
            dict(id="b", kind="opacity", params={"value": 0.5}, mask_ref={"track_id": "sign"}),
        ],
    )
    names = [e.mask_ref.track_id for e in plan.effects]

    def render(tracks):
        prepared = prepare_mask_tracks(
            store.storage,
            tracks,
            source_id="demo",
            width=2,
            height=1,
            fps=plan.rate.fps,
            total_frames=plan.frames,
        )
        output = apply_animation(
            np.zeros((1, 2, 3), np.float32), plan, 1, tracked_masks=masks_at_frame(tracks, prepared, 1)
        )
        return output[0, :, 0]

    before = resolve_mask_tracks(store, names)
    np.testing.assert_array_equal(render(before), [0.5, 0])
    frame = np.array([[[0, 0, 0], [255, 255, 255]]], np.uint8)
    second = store.register_key("sign", [frame], kind="luma", **placement)
    reopened = MaskRegistryStore(tmp_path)
    assert reopened.list_masks()[0].versions[1] == second
    assert second.recipe["high"] == 0.3
    assert reopened.resolve("sign", 1) == first
    np.testing.assert_array_equal(render(resolve_mask_tracks(reopened, names)), [0, 0.5])
    np.testing.assert_array_equal(render(before), [0.5, 0])
    reopened.activate("sign", 1)
    np.testing.assert_array_equal(render(resolve_mask_tracks(store, names)), render({"sign": first}))
    assert store.register("sign", first, "manual", {}).version == 3
    assert store.resolve("sign", 2) == second.track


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


def test_invalid_registry_and_failed_updates_preserve_selection(tmp_path):
    store = MaskRegistryStore(tmp_path)
    frame = np.array([[[0, 0, 0, 128]]], np.uint8)
    options = dict(source_id="v", start_frame=0, fps=Fraction(30))
    one = store.register_key("a", [frame], kind="alpha", **options)
    mask = store.list_masks()[0]
    with pytest.raises(ValueError, match="Duplicate"):
        MaskRegistry(masks=(mask, mask))
    with pytest.raises(ValueError, match="Duplicate"):
        ProjectMask(id="a", active_version=1, versions=(one, one))
    with pytest.raises(ValueError, match="active"):
        ProjectMask(id="a", active_version=2, versions=(one,))
    with pytest.raises(ValueError, match="Unknown"):
        resolve_mask_tracks(store, ["missing"])
    with pytest.raises(ValueError, match="Unknown"):
        store.activate("a", 2)
    with pytest.raises(ValueError):
        store.register_key("a", [frame, frame[:, :, :3]], kind="alpha", **options)
    assert store.list_masks() == (mask,)
    store.path.write_text("{", encoding="utf8")
    with pytest.raises(ValueError):
        store.register("a", one.track, "alpha", {})
    assert store.path.read_text(encoding="utf8") == "{"
