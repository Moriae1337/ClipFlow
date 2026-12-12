"""Block maps: fixed time blocks, spread keyframe shots and one cached summary per block."""

import json

import cv2
import numpy as np
import pytest

from clipflow.application.editing.block_map import (
    BlockSummary,
    TimeBlock,
    keyframe_shots,
    map_source_blocks,
    plan_time_blocks,
    prepare_block_summary_request,
)
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog
from clipflow.contracts.media import CandidateSegment


def test_shots_group_by_start_into_ordered_blocks_without_empty_ones():
    shots = [("c", 65.0, 70.0), ("a", 0.0, 29.5), ("b", 29.9, 31.0), ("d", 31.0, 33.0)]
    blocks = plan_time_blocks(shots, 30)
    assert [(b.index, b.start, b.end, b.shot_ids) for b in blocks] == [
        (0, 0, 30, ("a", "b")), (1, 30, 60, ("d",)), (2, 60, 90, ("c",))]
    with pytest.raises(ValueError):
        plan_time_blocks(shots, 0)


def test_keyframes_take_the_longest_shot_of_each_slice():
    shots = [(f"s{i}", i, i + (2 if i % 3 == 1 else 1)) for i in range(9)]
    assert keyframe_shots(shots, 3) == ["s1", "s4", "s7"]
    assert keyframe_shots(shots[:2], 3) == ["s0", "s1"]


def test_request_carries_block_identity_and_cards():
    request = prepare_block_summary_request(TimeBlock(4, 120, 150, ("a", "b")), ["card"])
    assert request.storyboard["block_index"] == 4 and request.storyboard["sampled_shots"] == 1
    assert request.response_schema is BlockSummary


class FakeProvider:
    name, model = "fake", "fake-model"

    def __init__(self, answer):
        self.answer, self.requests = answer, []

    def generate(self, request):
        self.requests.append(request)
        return self.answer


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


def test_map_summarizes_selected_blocks_and_reuses_the_cache(indexed, tmp_path):
    source, database = indexed
    provider = FakeProvider(ANSWER)
    first = map_source_blocks(source, database, provider=provider, output_path=tmp_path / "a.json",
                              block_indexes=[2, 0])
    assert first == dict(output=str(tmp_path / "a.json"), blocks=2, blocks_total=3, model_dispatches=2)
    report = json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    assert [b["index"] for b in report["blocks"]] == [0, 2]
    assert report["blocks"][0]["shot_count"] == 6 and len(report["blocks"][0]["sampled_shot_ids"]) == 6
    assert report["blocks"][0]["summary"] == "A grey screen fades"
    assert all(len(r.scene_cards) == r.storyboard["sampled_shots"] for r in provider.requests)

    again = map_source_blocks(source, database, provider=FakeProvider("never used"),
                              output_path=tmp_path / "b.json", block_indexes=[0, 2])
    assert again["model_dispatches"] == 0


class ConcurrentProvider(FakeProvider):
    """Answers each block after the others have started, so workers really overlap."""

    supports_concurrent_requests = True

    def __init__(self, answer, parties):
        import threading

        super().__init__(answer)
        self.barrier, self.threads = threading.Barrier(parties, timeout=10), set()

    def generate(self, request):
        import threading

        self.threads.add(threading.get_ident())
        self.barrier.wait()
        return super().generate(request)


def test_workers_summarize_blocks_at_once_and_keep_index_order(indexed, tmp_path):
    source, database = indexed
    provider = ConcurrentProvider(ANSWER, parties=3)
    result = map_source_blocks(source, database, provider=provider, output_path=tmp_path / "w.json", workers=3)
    report = json.loads((tmp_path / "w.json").read_text(encoding="utf-8"))
    assert result["model_dispatches"] == 3 and len(provider.threads) == 3
    assert [b["index"] for b in report["blocks"]] == [0, 1, 2]
    import threading

    serial, threads = FakeProvider(ANSWER), set()
    serial.model = "serial-model"  # a fresh cache identity, so every block is dispatched again
    serial.generate = lambda request: threads.add(threading.get_ident()) or FakeProvider.generate(serial, request)
    map_source_blocks(source, database, provider=serial, output_path=tmp_path / "s.json", workers=4)
    # Without supports_concurrent_requests the map stays on one worker.
    assert len(serial.requests) == 3 and len(threads) == 1


@pytest.mark.parametrize("workers", [0, 9, 2.0])
def test_invalid_worker_counts_fail_before_dispatch(indexed, tmp_path, workers):
    source, database = indexed
    provider = FakeProvider(ANSWER)
    with pytest.raises(ValueError, match="workers"):
        map_source_blocks(source, database, provider=provider, output_path=tmp_path / "m.json", workers=workers)
    assert provider.requests == []


@pytest.mark.parametrize("indexes", [[3], [0, 0], [-1]])
def test_invalid_block_subsets_fail_before_dispatch(indexed, tmp_path, indexes):
    source, database = indexed
    provider = FakeProvider(ANSWER)
    with pytest.raises(ValueError, match="Block indexes"):
        map_source_blocks(source, database, provider=provider, output_path=tmp_path / "m.json",
                          block_indexes=indexes)
    assert provider.requests == []


def test_empty_summary_is_rejected(indexed, tmp_path):
    source, database = indexed
    bad = json.dumps(dict(summary="", visible_events=["x"], uncertainty="y"))
    with pytest.raises(ValueError):
        map_source_blocks(source, database, provider=FakeProvider(bad), output_path=tmp_path / "m.json",
                          block_indexes=[1])
    assert not (tmp_path / "m.json").exists()


def test_speech_lines_overlap_the_block_within_a_budget():
    from clipflow.application.editing.block_map import block_speech

    block = TimeBlock(0, 30, 60, ("a",))
    segments = [(2, 50, 70, "late"), (0, 10, 30, "before"), (1, 29, 31, " edge "), (3, 40, 41, " "),
                (4, 55, 56, "x" * 20)]
    lines, omitted = block_speech(segments, block, max_chars=10)
    assert [line["text"] for line in lines] == ["edge", "late"] and omitted == 1


def test_visual_only_request_is_unchanged_and_speech_adds_its_rules():
    from clipflow.application.editing.block_map import BLOCK_SUMMARY_PROMPT, SPEECH_CONTEXT_PROMPT

    block = TimeBlock(0, 0, 30, ("a",))
    plain = prepare_block_summary_request(block, ["card"])
    assert plain.system_prompt == BLOCK_SUMMARY_PROMPT and "speech" not in plain.storyboard
    spoken = prepare_block_summary_request(block, ["card"], [dict(text="hi")], 2)
    assert spoken.system_prompt.endswith(SPEECH_CONTEXT_PROMPT)
    assert spoken.storyboard["speech"] == [dict(text="hi")] and spoken.storyboard["omitted_speech_lines"] == 2


def test_map_adds_latest_transcript_lines_only_when_asked(indexed, tmp_path):
    from clipflow.catalog import fingerprint_source
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
    from clipflow.dialogue import save_transcript

    source, database = indexed
    provider = FakeProvider(ANSWER)
    missing = map_source_blocks(source, database, provider=provider, output_path=tmp_path / "none.json",
                                block_indexes=[0], speech=True)
    assert json.loads((tmp_path / "none.json").read_text(encoding="utf-8"))["transcript_id"] is None
    assert missing["model_dispatches"] == 1 and "speech" not in provider.requests[0].storyboard

    analysis = SpeechAnalysis(file_path=str(source), duration=72, segments=[
        SpeechSegment(text="first line", start=3, end=5), SpeechSegment(text="later line", start=40, end=42)])
    with SourceCatalog(database) as catalog:
        transcript_id = save_transcript(catalog.connection, fingerprint_source(source), analysis)
    map_source_blocks(source, database, provider=provider, output_path=tmp_path / "speech.json",
                      block_indexes=[0, 1], speech=True)
    report = json.loads((tmp_path / "speech.json").read_text(encoding="utf-8"))
    assert report["transcript_id"] == transcript_id
    assert [b["speech_lines"] for b in report["blocks"]] == [1, 1]
    assert [r.storyboard["speech"][0]["text"] for r in provider.requests[1:]] == ["first line", "later line"]


def test_frame_cards_take_one_middle_frame_per_shot(indexed):
    from clipflow.scenes import create_frame_cards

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
    from clipflow.scenes.adapters.cards import SHEET_HEADER_HEIGHT, compose_batch_sheet
    from clipflow.scenes.models import SceneCard

    def sheet(width, height, count):
        card = cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))[1].tobytes()
        data = compose_batch_sheet([SceneCard(i, card, "image/jpeg") for i in range(count)])
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2]

    assert sheet(384, 216, 24) == (6 * (SHEET_HEADER_HEIGHT + 162 + 8), 4 * 296)
    assert sheet(768, 256, 4) == (2 * (SHEET_HEADER_HEIGHT + 192 + 8), 2 * 584)


def test_map_requests_carry_single_frame_cards_for_the_v2_recipe(indexed, tmp_path):
    source, database = indexed
    provider = FakeProvider(ANSWER)
    map_source_blocks(source, database, provider=provider, output_path=tmp_path / "m.json", block_indexes=[0])
    request = provider.requests[0]
    assert request.storyboard["recipe"] == "block-sheet-v2" and "on-screen text" in request.system_prompt
    image = cv2.imdecode(np.frombuffer(request.scene_cards[0].image_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[:2] == (216, 384) and len(request.scene_cards) <= 24
