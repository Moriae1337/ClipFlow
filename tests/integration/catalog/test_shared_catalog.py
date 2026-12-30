"""Check eviction boundaries for cached speech."""

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.source.dialogue.transcript_store import SpeechCache


def test_speech_cache_prunes_only_transcripts(tmp_path):
    video = tmp_path / "a" / "episode.mp4"
    video.parent.mkdir()
    video.write_bytes(b"episode")
    speech = SpeechAnalysis(file_path=str(video), duration=4, segments=[])
    cache = SpeechCache(tmp_path, max_bytes=1)
    (tmp_path / "cf-speech-expired.json").write_bytes(b"{}")
    other = tmp_path / "cf-descriptions-old.json"
    other.write_bytes(b"keep")
    assert cache.speech_for(video, {"language": "en"}, lambda: speech) == speech
    assert not list(tmp_path.glob("cf-speech-*.json"))
    assert other.read_bytes() == b"keep"
