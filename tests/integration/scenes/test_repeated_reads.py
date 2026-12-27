"""Repeated looks at one clip decode it once, until the file changes."""

import cv2
import numpy as np
import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.source.scenes import cards


def _video(path, first, second):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 36))
    for color in [first] * 10 + [second] * 10:
        writer.write(np.full((36, 64, 3), color, np.uint8))
    writer.release()


def test_unchanged_clips_are_not_decoded_again_and_a_new_file_is(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    _video(path, (255, 0, 0), (0, 0, 255))
    clip = [CandidateSegment(asset_id="cut", file_path=str(path), source_start=0, source_end=2)]
    card, cuts = cards.create_scene_cards(clip), cards.find_inner_cuts(str(path), 0, 2)
    assert cuts == [1.0]
    cuts.append(5.0)  # a caller's edit must not reach the next caller

    reads = []
    read = cards._read_frame
    monkeypatch.setattr(cards, "_read_frame", lambda *args: reads.append(args) or read(*args))
    assert cards.create_scene_cards(clip) == card and not reads
    assert cards.create_scene_cards(clip, middle_only=True) != card and len(reads) == 1
    hits = cards._inner_cuts.cache_info().hits
    assert cards.find_inner_cuts(str(path), 0, 2) == [1.0]
    assert cards._inner_cuts.cache_info().hits == hits + 1

    _video(path, (0, 255, 0), (0, 255, 0))
    assert cards.create_scene_cards(clip) != card
    assert cards.find_inner_cuts(str(path), 0, 2) == []
    path.unlink()
    with pytest.raises(ValueError, match="Could not open"):
        cards.find_inner_cuts(str(path), 0, 2)
