"""One library catalog serves the same video from any folder and reuses earlier per-workspace analyses."""

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.core.contracts.sound.speech import SpeechAnalysis, SpeechSegment
from clipflow.source import preparation
from clipflow.source.catalog.catalog_store import LEGACY_ANALYSIS_VERSION, SourceCatalog
from clipflow.source.dialogue.transcript_store import (
    SpeechCache,
    get_transcript,
    latest_transcript_id,
    save_transcript,
)


def _index(catalog, video):
    shots = [CandidateSegment(asset_id="x", file_path=str(video), source_start=a, source_end=a + 2, scene_id=i)
             for i, a in enumerate((0.0, 2.0))]
    with SourceCatalog(catalog) as database:
        source_id = database.import_source(video, shots, analysis_version=LEGACY_ANALYSIS_VERSION)
        return database.get_analysis(source_id)


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "a" / "episode.mp4"
    path.parent.mkdir()
    path.write_bytes(b"episode")
    return path


def test_earlier_workspace_analysis_is_reused_without_changing_it(tmp_path, video, monkeypatch):
    earlier = tmp_path / "library/workspaces/old/catalog.sqlite3"
    first = _index(earlier, video)
    speech = SpeechAnalysis(file_path=str(video), duration=4, segments=[SpeechSegment(text="hello", start=1, end=2)])
    with SourceCatalog(earlier) as database:
        save_transcript(database.connection, first["source_id"], speech)
    cache = earlier.parent / "speech-cache"
    cache.mkdir()
    (cache / "cf-speech-1.json").write_text("{}", encoding="utf-8")
    (tmp_path / "library/workspaces/broken").mkdir()
    (tmp_path / "library/workspaces/broken/catalog.sqlite3").write_bytes(b"not a database")
    before = hashlib.sha256(earlier.read_bytes()).hexdigest()
    monkeypatch.setattr(preparation, "_recognize_early", lambda *_: None)
    monkeypatch.setattr(preparation, "analyze_source_any_rate", lambda *args: pytest.fail("analysed again"))
    shared = tmp_path / "library/catalog.sqlite3"

    assert preparation._prepare_shots(video.resolve(), shared) == (2, None)
    with SourceCatalog(shared) as database:
        found = database.get_analysis(first["source_id"])

    assert [s["shot_id"] for s in found["shots"]] == [s["shot_id"] for s in first["shots"]]
    assert (shared.parent / "speech-cache/cf-speech-1.json").is_file()
    assert hashlib.sha256(earlier.read_bytes()).hexdigest() == before
    with SourceCatalog(shared) as database:
        transcript = latest_transcript_id(database.connection, first["source_id"])
        assert [s.text for s in get_transcript(database.connection, transcript).segments] == ["hello"]


def test_a_cut_uses_the_file_it_was_given_not_the_last_indexed_copy(tmp_path, video, monkeypatch):
    from clipflow.editing.cut import cut_notes
    from clipflow.editing.review import source_look

    catalog = tmp_path / "catalog.sqlite3"
    _index(catalog, video)
    copy = tmp_path / "b" / "same.mp4"
    copy.parent.mkdir()
    shutil.copy2(video, copy)
    shot = _index(catalog, copy)["shots"][0]["shot_id"]
    copy.unlink()
    seen = []
    monkeypatch.setattr(cut_notes, "frame_sheets", lambda spans: seen.extend(spans) or [])
    monkeypatch.setattr(source_look, "cut_sheets", lambda spans: seen.extend(spans) or [])
    monkeypatch.setattr(source_look, "muted_spans", lambda path: [])
    cut_notes.picked_sheets(video, [shot], catalog)
    source_look.look_source(video, 0, 4, catalog=catalog)
    assert {span[0] for span in seen} == {str(video)} and len(seen) == 3


def test_a_moved_video_keeps_its_transcript(tmp_path, video):
    cache = SpeechCache(tmp_path / "speech")
    speech = SpeechAnalysis(file_path="x.wav", duration=4, segments=[])
    cache.speech_for(video, {}, lambda: speech)
    moved = tmp_path / "moved.mp4"
    moved.write_bytes(video.read_bytes())
    video.unlink()
    assert cache.speech_for(moved, {}, lambda: pytest.fail("Whisper ran again")).file_path == str(moved)
    moved.write_bytes(b"another episode")
    assert cache.speech_for(moved, {}, lambda: None) is None


def test_speech_cache_reads_earlier_entries_and_prunes_only_transcripts(tmp_path, video):
    from clipflow.core.files import digest_json, source_signature

    speech = SpeechAnalysis(file_path=str(video), duration=4, segments=[])
    key = digest_json(dict(format=1, source=source_signature(video), settings={}, schema=SpeechAnalysis.model_json_schema()))
    earlier = tmp_path / f"cf-speech-{key}.json"
    earlier.write_text(speech.model_dump_json(), encoding="utf-8")
    cache = SpeechCache(tmp_path, max_bytes=1)
    assert cache.speech_for(video, {}, lambda: pytest.fail("Whisper ran again")) == speech
    other = tmp_path / "cf-descriptions-old.json"
    other.write_bytes(b"keep")
    assert cache.speech_for(video, {"language": "en"}, lambda: speech) == speech
    assert not list(tmp_path.glob("cf-speech-*.json"))
    assert other.read_bytes() == b"keep"


def test_several_agents_can_add_videos_to_one_catalog(tmp_path):
    catalog = tmp_path / "library/catalog.sqlite3"
    videos = [tmp_path / f"{i}.mp4" for i in range(8)]
    for i, path in enumerate(videos):
        path.write_bytes(json.dumps(i).encode())
    with ThreadPoolExecutor(8) as pool:
        assert len({r["source_id"] for r in pool.map(lambda v: _index(catalog, v), videos)}) == 8
    with SourceCatalog(catalog) as database:
        assert database.connection.execute("SELECT count(*) FROM shots").fetchone() == (16,)
