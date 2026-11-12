"""Freeze cache identity, feature-owned codecs, and legacy callback behavior."""

import json
import zipfile

import pytest

from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.infrastructure import cache
from clipflow.scenes.models import SceneCard


def candidate(path, asset_id="asset", start=1, end=2):
    return CandidateSegment(asset_id=asset_id, file_path=str(path), source_start=start, source_end=end)


def test_candidate_warm_entry_identity_and_peek_order(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    calls = []
    monkeypatch.setattr(cache, "_source_signature", lambda path: "fixture-source")
    monkeypatch.setattr(cache, "_extract_windowed_candidates", lambda path, **kw: calls.append((path, kw)) or
                        [candidate(path, kw["asset_id"], 2, 3), candidate(path, kw["asset_id"], 0, 1)])
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    touches = []
    monkeypatch.setattr(store, "_touch", lambda entry: touches.append(entry.name))
    expected_key = cache._digest({"format": 1, "source": "fixture-source", "analyzer": 3,
                                  "target_segment_dur": 3.0})
    expected_name = f"cf-candidates-{expected_key}.json"
    first = store.candidates_for(source, "first", 3.0)
    assert calls == [(str(source.resolve()), {"asset_id": "first", "target_segment_dur": 3.0,
                                              "proxy_dir": store.directory / "proxies"})]
    assert [item.source_start for item in first] == [2, 0]
    assert not touches
    payload = json.loads((store.directory / expected_name).read_text())
    assert all("asset_id" not in item and "file_path" not in item for item in payload["candidates"])
    peek = store.peek_candidates_for(source, "peek", 3.0)
    assert [item.asset_id for item in peek] == ["peek", "peek"]
    assert not touches
    warm = store.candidates_for(source, "warm", 3.0)
    assert [item.source_start for item in warm] == [2, 0]
    assert all(item.file_path == str(source.resolve()) for item in warm)
    assert touches == [expected_name]
    assert len(calls) == 1
    assert store.entry_count() == 1


def test_cards_warm_archive_keeps_sampling_and_global_order(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_source_signature", lambda path: path.name)
    calls = []

    def create(items, **settings):
        calls.append(([item.source_start for item in items], settings))
        return [SceneCard(index, f"jpeg-{item.source_start}".encode(), "image/jpeg")
                for index, item in enumerate(items)]

    monkeypatch.setattr(cache, "create_scene_cards", create)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    items = [candidate(tmp_path / "a.mp4", start=2, end=3),
             candidate(tmp_path / "b.mp4", "second", 4, 5),
             candidate(tmp_path / "a.mp4", start=0, end=1)]
    first = store.cards_for(items)
    assert [card.candidate_index for card in first] == [0, 1, 2]
    assert [card.image_bytes for card in first] == [b"jpeg-2.0", b"jpeg-4.0", b"jpeg-0.0"]
    assert [order for order, _ in calls] == [[2, 0], [4]]
    assert all(settings == {"width": cache.SCENE_CARD_WIDTH, "height": cache.SCENE_CARD_HEIGHT,
                            "jpeg_quality": cache.SCENE_CARD_JPEG_QUALITY} for _, settings in calls)
    for entry in store.directory.glob("cf-cards-*.zip"):
        with zipfile.ZipFile(entry) as archive:
            assert archive.namelist() == [f"{index:06d}.jpg" for index in range(len(archive.namelist()))]
            assert all(item.compress_type == zipfile.ZIP_STORED for item in archive.infolist())
    assert store.cards_for(items) == first
    assert len(calls) == 2
    assert store.entry_count() == 2


def test_speech_warm_entry_schema_key_and_durable_path(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_source_signature", lambda path: "fixture-source")
    source = tmp_path / "source.mp4"
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    calls = []
    analysis = SpeechAnalysis(file_path="temporary.wav", duration=4,
                              segments=[SpeechSegment(text="hello", start=1, end=2)])
    settings = {"language": "en", "model": "fake"}
    transcribe = lambda: calls.append("transcribe") or analysis
    first = store.speech_for(source, settings, transcribe)
    assert first is analysis
    assert first.file_path == str(source.resolve())
    key = cache._digest({"format": 1, "source": "fixture-source", "settings": settings,
                         "schema": SpeechAnalysis.model_json_schema()})
    entry = store.directory / f"cf-speech-{key}.json"
    assert entry.read_bytes() == analysis.model_dump_json().encode("utf-8")
    warm = cache.VideoAnalysisCache(store.directory).speech_for(source, settings, transcribe)
    assert warm.model_dump() == first.model_dump()
    assert calls == ["transcribe"]


@pytest.mark.parametrize("failure", [None, OSError("unreadable"), KeyboardInterrupt()])
def test_speech_absence_and_cancellation_are_not_cached(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(cache, "_source_signature", lambda path: "fixture-source")
    store = cache.VideoAnalysisCache(tmp_path / "cache")

    def transcribe():
        if failure is not None:
            raise failure
        return None

    if failure is None:
        assert store.speech_for(tmp_path / "source.mp4", {}, transcribe) is None
    else:
        with pytest.raises(type(failure)):
            store.speech_for(tmp_path / "source.mp4", {}, transcribe)
    assert store.entry_count() == 0


def test_scene_cache_owns_candidate_codec(monkeypatch, tmp_path):
    from clipflow.scenes import cache as scene_cache

    calls = []
    monkeypatch.setattr(scene_cache, "read_candidates", lambda *args: calls.append(args) or [])
    store = cache.VideoAnalysisCache(tmp_path)
    assert store._read_candidates(tmp_path / "entry.json", tmp_path / "source.mp4", "current") == []
    assert calls == [(tmp_path / "entry.json", tmp_path / "source.mp4", "current")]


def test_preexisting_candidate_payload_and_corruption_boundary(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_source_signature", lambda path: "fixture-source")
    store = cache.VideoAnalysisCache(tmp_path)
    source = tmp_path / "source.mp4"
    entry = store._candidate_entry(source.resolve(), None)
    entry.write_text('{"candidates":[{"source_start":2,"source_end":3,"motion_score":0.2,'
                     '"quality_score":0.8,"peak_motion_time":2.5}]}', encoding="utf-8")
    calls = []
    monkeypatch.setattr(cache, "_extract_windowed_candidates", lambda path, **kw: calls.append(path) or [])
    warm = store.candidates_for(source, "current")
    assert warm[0].model_dump() == {"asset_id": "current", "file_path": str(source.resolve()),
                                    "source_start": 2, "source_end": 3, "motion_score": 0.2,
                                    "quality_score": 0.8, "peak_motion_time": 2.5}
    assert not calls
    entry.write_text('{"candidates":[{}]}', encoding="utf-8")
    assert store.peek_candidates_for(source, "current") is None
    assert not calls
    assert store.candidates_for(source, "current") == []
    assert calls == [str(source.resolve())]
    assert entry.read_bytes() == b'{"candidates": []}'
    assert store.candidates_for(source, "current") == []
    assert len(calls) == 1


def test_description_payload_encoding_and_corrupt_misses(tmp_path):
    store = cache.VideoAnalysisCache(tmp_path)
    store.write_description("fixture", {"description": "Привіт"})
    entry = tmp_path / "cf-descriptions-fixture.json"
    assert entry.read_bytes() == '{"description": "Привіт"}'.encode("utf-8")
    assert store.read_description("fixture") == {"description": "Привіт"}
    for content in (b"[]", b"broken", b"\xff"):
        entry.write_bytes(content)
        assert store.read_description("fixture") is None


def test_write_failures_keep_extracted_results_and_trace_order(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_source_signature", lambda path: "fixture-source")
    store = cache.VideoAnalysisCache(tmp_path)
    events = []
    monkeypatch.setattr(cache, "annotate_trace", lambda **values: events.append(("trace", values)))
    items = [candidate(tmp_path / "source.mp4")]
    monkeypatch.setattr(cache, "_extract_windowed_candidates", lambda *args, **kw: events.append(("extract",)) or items)

    def fail_write(entry, content):
        events.append(("write", entry.name))
        raise OSError("disk unavailable")

    monkeypatch.setattr(store, "_write_atomic", fail_write)
    assert store.candidates_for(tmp_path / "source.mp4", "asset") is items
    assert [event[0] for event in events] == ["trace", "extract", "write", "trace"]
    assert events[0][1] == {"source": "source.mp4", "cache_hit": False}
    assert events[-1][1] == {"candidate_count": 1}
    assert store.entry_count() == 0


def test_preexisting_card_archive_and_corrupt_entry_regeneration(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_source_signature", lambda path: "fixture-source")
    store = cache.VideoAnalysisCache(tmp_path)
    items = [candidate(tmp_path / "source.mp4", start=2, end=3),
             candidate(tmp_path / "source.mp4", start=0, end=1)]
    key = cache._digest({"format": 1, "source": "fixture-source", "cards": 1,
                         "width": cache.SCENE_CARD_WIDTH, "height": cache.SCENE_CARD_HEIGHT,
                         "jpeg_quality": cache.SCENE_CARD_JPEG_QUALITY,
                         "samples": [(2.0, 3.0, None), (0.0, 1.0, None)]})
    entry = tmp_path / f"cf-cards-{key}.zip"
    with zipfile.ZipFile(entry, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("000000.jpg", b"old-first")
        archive.writestr("000001.jpg", b"old-second")
    calls = []
    monkeypatch.setattr(cache, "create_scene_cards", lambda *args, **kw: calls.append(args) or
                        [SceneCard(0, b"fresh-first", "image/jpeg"), SceneCard(1, b"fresh-second", "image/jpeg")])
    assert [card.image_bytes for card in store.cards_for(items)] == [b"old-first", b"old-second"]
    assert not calls
    entry.write_bytes(b"broken zip")
    assert [card.image_bytes for card in store.cards_for(items)] == [b"fresh-first", b"fresh-second"]
    assert len(calls) == 1
    assert store.entry_count() == 1
