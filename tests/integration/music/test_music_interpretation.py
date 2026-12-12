"""Offline contracts for audio interpretation and its independent cache."""

import json
import wave

import pytest

from clipflow.music.interpretation import interpret_music, unknown_music_interpretation
from clipflow.music.models import AudioInterpretationResponse


def audio_file(tmp_path, seconds=85):
    path = tmp_path / "music.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        output.writeframes(b"\x00\x00" * 8000 * seconds)
    return path


def description(request):
    return AudioInterpretationResponse(payload={
        "character": "Melancholy, with an assertive middle section",
        "uncertainty": ["Words partly obscured"],
        "passages": [{"start": request.excerpt_start, "end": request.excerpt_end,
                      "character": "Quiet vocal opening", "uncertainty": []}],
        "lyrics": [{"start": request.excerpt_start + 1, "end": request.excerpt_start + 2,
                    "text": None, "intelligibility": "unintelligible", "uncertainty": "masked"}],
    }, usage={"input_tokens": 17, "audio_tokens": 10})


def test_recording_provider_and_exact_cache_input(tmp_path, monkeypatch):
    from clipflow.music import load_music_observation

    audio = audio_file(tmp_path)
    cache = tmp_path / "cache"
    for provider in ("gemini", "local-test"):
        result = interpret_music(audio, 0, 15, provider=provider, model="same", dispatch=description, cache_dir=cache)
        assert result.provenance.provider == provider and not result.provenance.cache_hit
    neutral = interpret_music(audio, 0, 15, model="same", dispatch=description, cache_dir=cache)
    assert neutral.provenance.provider == "unspecified"
    entries = list(cache.glob("*.json"))
    assert len(entries) == 3

    import subprocess

    run = subprocess.run

    def probe_only(args, **kwargs):
        assert args[0] == "ffprobe"
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", probe_only)
    for path in entries:
        saved = json.loads(path.read_text(encoding="utf-8"))
        loaded = load_music_observation(audio, saved)
        assert loaded.provenance.cache_hit and loaded.provenance.identity == path.stem
        saved["response_sha256"] = "changed"
        assert load_music_observation(audio, saved) is None


def test_cache_preserves_source_clock_and_records_audio_manifest(tmp_path):
    audio = audio_file(tmp_path)
    requests = []

    def dispatch(request):
        requests.append(request)
        return description(request)

    first = interpret_music(audio, 10.25, 70.25, model="gemini-test", dispatch=dispatch,
                            cache_dir=tmp_path / "cache", recording_dir=tmp_path / "record")
    second = interpret_music(audio, 10.25, 70.25, model="gemini-test", dispatch=dispatch,
                             cache_dir=tmp_path / "cache")
    assert first.status == "observed"
    assert first.provenance.source == "audio_model"
    assert first.passages[0].start == 5.25
    assert first.passages[0].end == 75.25
    assert first.lyrics[0].text is None
    assert len(requests) == 1
    assert second.provenance.cache_hit
    assert first.provenance.usage["audio_tokens"] == 10
    assert first.provenance.latency_seconds >= 0
    record = json.loads(next((tmp_path / "record").glob("*.json")).read_text())
    assert record["request"]["audio_sha256"]
    assert record["request"]["excerpt_start"] == 5.25
    assert record["usage"]["input_tokens"] == 17
    assert record["response"]["character"].startswith("Melancholy")


def test_cache_invalidates_audio_excerpt_and_model_and_allows_long_excerpt(tmp_path):
    audio = audio_file(tmp_path, 190)
    requests = []

    def dispatch(request):
        requests.append(request)
        return description(request)

    kwargs = dict(cache_dir=tmp_path / "cache", dispatch=dispatch)
    interpret_music(audio, 0, 180, model="gemini-a", **kwargs)
    interpret_music(audio, 0, 180, model="gemini-b", **kwargs)
    interpret_music(audio, 1, 180, model="gemini-b", **kwargs)
    with audio.open("r+b") as output:
        output.seek(50)
        output.write(b"\x01\x00")
    interpret_music(audio, 1, 180, model="gemini-b", **kwargs)
    assert len(requests) == 4
    assert requests[0].excerpt_end == 185


def test_failed_audio_is_unknown_recorded_and_never_cached(tmp_path):
    audio = audio_file(tmp_path)
    calls = []

    def fail(request):
        calls.append(request)
        raise TimeoutError("secret must never appear in recordings")

    for _ in range(2):
        result = interpret_music(audio, 0, 15, model="gemini-test", dispatch=fail,
                                 cache_dir=tmp_path / "cache", recording_dir=tmp_path / "record")
        assert result.status == "unknown"
        assert result.provenance.failure == "TimeoutError"
        assert result.provenance.source == "unknown"
        assert result.passages == []
    assert len(calls) == 2
    assert not list((tmp_path / "cache").glob("*.json"))
    assert "secret" not in next((tmp_path / "record").glob("*.json")).read_text()
    brief = unknown_music_interpretation(0, 15, description="Tender")
    assert brief.status == "user_description"
    assert brief.character == "Tender"
    assert brief.provenance.source == "user_brief"


def test_invalid_passage_bounds_reject_response_without_retry(tmp_path):
    audio = audio_file(tmp_path)
    calls = []

    def dispatch(request):
        calls.append(request)
        response = description(request)
        response.payload["passages"][0]["end"] = 500
        return response

    result = interpret_music(audio, 10, 20, model="gemini-test", dispatch=dispatch)
    assert result.status == "unknown"
    assert len(calls) == 1


@pytest.mark.parametrize("overshoot,expected", [(0.0005, "observed"), (0.002, "unknown")])
def test_millisecond_response_rounding_is_clamped_without_accepting_real_overflow(tmp_path, overshoot, expected):
    def dispatch(request):
        response = description(request)
        response.payload["passages"][0].update(
            start=request.excerpt_start - overshoot, end=request.excerpt_end + overshoot)
        return response

    result = interpret_music(audio_file(tmp_path), 10.808435, 50.808435,
                             model="gemini-test", dispatch=dispatch)
    assert result.status == expected
    if expected == "observed":
        assert result.passages[0].start == result.provenance.excerpt_start
        assert result.passages[0].end == result.provenance.excerpt_end


def test_prompt_and_preprocessing_changes_invalidate_brief_independent_cache(tmp_path, monkeypatch):
    import clipflow.music.interpretation as music

    requests = []
    audio = audio_file(tmp_path)

    def dispatch(request):
        requests.append(request)
        return description(request)

    for _creative_brief in ("quiet hold", "urgent action"):
        result = interpret_music(audio, 0, 15, model="gemini-test", dispatch=dispatch,
                                 cache_dir=tmp_path / "cache")
        assert result.status == "observed"
    assert len(requests) == 1
    monkeypatch.setattr(music, "SYSTEM_PROMPT", music.SYSTEM_PROMPT + "\nNew version.")
    interpret_music(audio, 0, 15, model="gemini-test", dispatch=dispatch, cache_dir=tmp_path / "cache")
    monkeypatch.setattr(music, "PREPROCESSING", "changed-preprocessing")
    interpret_music(audio, 0, 15, model="gemini-test", dispatch=dispatch, cache_dir=tmp_path / "cache")
    class RevisedDescription(music.MusicDescription):
        texture: str = "unknown"

    monkeypatch.setattr(music, "MusicDescription", RevisedDescription)
    interpret_music(audio, 0, 15, model="gemini-test", dispatch=dispatch, cache_dir=tmp_path / "cache")
    assert len(requests) == 4
    assert requests[-1].system_prompt.endswith("New version.")
    assert "texture" in requests[-1].response_schema.model_json_schema()["properties"]


@pytest.mark.parametrize("bounds", [(-1, 10), (10, 10), (0, float("inf")), (0, 100)])
def test_invalid_source_bounds_fail_before_dispatch(tmp_path, bounds):
    def dispatch(request):
        pytest.fail("Invalid source bounds reached provider")

    with pytest.raises(ValueError):
        interpret_music(audio_file(tmp_path), *bounds, model="gemini-test", dispatch=dispatch)


def test_resampled_duration_tolerance_keeps_exact_requested_window(tmp_path):
    audio = audio_file(tmp_path, seconds=15)
    result = interpret_music(audio, 0, 15.000027210884354, model="gemini-test", dispatch=description)
    assert result.status == "observed"
    assert result.provenance.requested_end == 15.000027210884354
    assert result.provenance.excerpt_end == 15
    with pytest.raises(ValueError, match="readable audio duration"):
        interpret_music(audio, 0, 15.002, model="gemini-test", dispatch=description)


def test_malformed_raw_json_preserves_usage_in_failure_record(tmp_path):
    def dispatch(request):
        return AudioInterpretationResponse(payload="not json", usage={"input_tokens": 19})

    result = interpret_music(audio_file(tmp_path), 0, 15, model="gemini-test", dispatch=dispatch,
                             recording_dir=tmp_path / "record")
    assert result.status == "unknown"
    assert result.provenance.usage == {"input_tokens": 19}
    saved = json.loads(next((tmp_path / "record").glob("*.json")).read_text())
    assert saved["response"] == "not json"


def test_cache_hit_does_not_report_new_provider_usage(tmp_path):
    audio = audio_file(tmp_path)
    interpret_music(audio, 0, 15, model="gemini-test", dispatch=description,
                    cache_dir=tmp_path / "cache")
    cached = interpret_music(audio, 0, 15, model="gemini-test", dispatch=description,
                             cache_dir=tmp_path / "cache")
    assert cached.provenance.cache_hit
    assert cached.provenance.usage == {}
    assert cached.provenance.latency_seconds == 0
