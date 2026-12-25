"""Block maps: fixed time blocks, spread keyframe shots and one cached summary per block."""

import json

import cv2
import numpy as np
import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION


@pytest.fixture
def indexed(tmp_path):
    source, database = tmp_path / "source.mp4", tmp_path / "catalog.sqlite3"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 4, (64, 48))
    for frame in range(4 * 72):
        writer.write(np.full((48, 64, 3), frame % 250, np.uint8))
    writer.release()
    candidates = [CandidateSegment(asset_id="s", file_path=str(source), source_start=i * 5,
                                   source_end=i * 5 + 5) for i in range(14)]
    with SourceCatalog(database) as catalog:
        catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
    return source, database


ANSWER = json.dumps(dict(summary="A grey screen fades", visible_events=["Brightness changes"],
                         uncertainty="Only sampled shots were seen"))


def test_frame_cards_take_one_middle_frame_per_shot(indexed):
    from clipflow.source.scenes.cards import create_frame_cards

    source, _ = indexed
    shots = [CandidateSegment(asset_id="s", file_path=str(source), source_start=s, source_end=s + 5)
             for s in (10, 0)]
    cards = create_frame_cards(shots)
    assert [c.candidate_index for c in cards] == [0, 1]
    images = [cv2.imdecode(np.frombuffer(c.image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE) for c in cards]
    assert all(image.shape == (216, 384) for image in images)
    # Frame n has brightness n; the middle of 10-15 s at 4 fps is about frame 50, of 0-5 s about 10.
    assert [abs(int(image[108, 192]) - level) <= 6 for image, level in zip(images, (50, 10))] == [True, True]


def test_batch_sheet_layout_follows_card_shape():
    from clipflow.core.contracts.media import SceneCard
    from clipflow.source.scenes.cards import SHEET_HEADER_HEIGHT, compose_batch_sheet

    def sheet(width, height, count):
        card = cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))[1].tobytes()
        data = compose_batch_sheet([SceneCard(i, card, "image/jpeg") for i in range(count)])
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2]

    assert sheet(384, 216, 24) == (6 * (SHEET_HEADER_HEIGHT + 162 + 8), 4 * 296)
    assert sheet(768, 256, 4) == (2 * (SHEET_HEADER_HEIGHT + 192 + 8), 2 * 584)
