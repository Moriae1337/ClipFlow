"""One library catalog serves the same video from any folder."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.dialogue.transcript_store import (
    SpeechCache,
)
from clipflow.source.scenes.shot_windows import window_version


def _index(catalog, video):
    shots = [CandidateSegment(asset_id="x", file_path=str(video), source_start=a, source_end=a + 2, scene_id=i)
             for i, a in enumerate((0.0, 2.0))]
    with SourceCatalog(catalog) as database:
        source_id = database.import_source(video, shots, analysis_version=window_version())
        return database.get_analysis(source_id)


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "a" / "episode.mp4"
    path.parent.mkdir()
    path.write_bytes(b"episode")
    return path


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


def test_speech_cache_prunes_only_transcripts(tmp_path, video):
    speech = SpeechAnalysis(file_path=str(video), duration=4, segments=[])
    cache = SpeechCache(tmp_path, max_bytes=1)
    (tmp_path / "cf-speech-expired.json").write_bytes(b"{}")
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
