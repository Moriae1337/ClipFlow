"""Check lossless project storage independently of SAM."""

from fractions import Fraction
from zipfile import ZipFile

import numpy as np
import pytest

from clipflow.contracts.mask_track import MaskTrack
from clipflow.segmentation.revisions import MaskRevision
from clipflow.segmentation.storage import MaskStorage


@pytest.fixture
def shot(tmp_path):
    store = MaskStorage(tmp_path)
    revision = MaskRevision((np.array([[0, 127]], np.uint8), np.array([[255, 1]], np.uint8)))
    params = dict(source_id="preview", start_frame=514, fps=Fraction(30000, 1001))
    return store, revision, params


def test_reopen_and_revise_without_overwriting(shot, tmp_path):
    store, revision, params = shot
    track = store.save(revision, **params)
    assert store.save(revision, **params) == track
    assert list((tmp_path / "masks").iterdir()) == [tmp_path / track.asset_path]
    restored = MaskTrack.model_validate_json(track.model_dump_json())
    restored.validate_compatibility(
        source_id="preview", width=2, height=1, fps=Fraction(30000, 1001), total_frames=516
    )
    assert restored.channel == "luma"
    edited = revision.replace_tail(1, [(1, revision.masks[0])])
    other = store.save(edited, **params)
    assert other.id != restored.id
    reader = MaskStorage(tmp_path)
    np.testing.assert_array_equal(reader.load(restored).masks, revision.masks)
    np.testing.assert_array_equal(reader.load(other).masks, edited.masks)
    for frame in (514, 515):
        np.testing.assert_array_equal(reader.read_frame(restored, frame), revision.masks[frame - 514])
    for frame in (513, 516, 514.0):
        with pytest.raises(ValueError):
            reader.read_frame(restored, frame)


def test_one_frame_and_bound_metadata(shot):
    store, revision, params = shot
    single = MaskRevision(revision.masks[:1])
    track = store.save(single, **params)
    np.testing.assert_array_equal(store.read_frame(track, 514), single.masks[0])
    for change in ({"source_id": "another"}, {"start_frame": 0}, {"fps": Fraction(24)}):
        assert store.save(single, **(params | change)).id != track.id
    for change in ({"width": 3}, {"fps_den": 1002}, {"asset_path": "../wrong.zip"}):
        with pytest.raises(ValueError):
            store.load(track.model_copy(update=change))


def test_random_access_skips_damaged_neighbor_but_full_load_fails(shot, tmp_path):
    store, revision, params = shot
    track = store.save(revision, **params)
    path = tmp_path / track.asset_path
    with ZipFile(path) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    # A valid PNG with a valid ZIP CRC still belongs to the wrong frame.
    entries["000001.png"] = entries["000000.png"]
    with ZipFile(path, "w") as target:
        for name, data in entries.items():
            target.writestr(name, data)
    np.testing.assert_array_equal(store.read_frame(track, 514), revision.masks[0])
    with pytest.raises(ValueError, match="pixels"):
        store.load(track)
    with pytest.raises(ValueError, match="pixels"):
        store.save(revision, **params)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="archive"):
        store.read_frame(track, 514)
