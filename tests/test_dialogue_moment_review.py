"""Moment reviews preserve raw model evidence and cumulative dispatch limits."""

import json
from pathlib import Path

import pytest
from tests.test_dialogue_moments import proposal, transcript


def test_audition_uses_decoded_sample_clock_across_packet_timestamp_gap(tmp_path):
    import shutil
    import subprocess
    import wave

    from clipflow.dialogue.reviews import export_moment_audio

    if shutil.which("ffmpeg") is None:
        pytest.skip("Requires FFmpeg")
    source, destination = tmp_path / "gap.mka", tmp_path / "audition.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-af",
            r"asetpts=PTS+gte(T\,0.5)*0.033333/TB",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
        capture_output=True,
    )
    export_moment_audio(source, 0, 1.5, destination)
    with wave.open(str(destination)) as audio:
        assert audio.getnframes() == 66150


class Provider:
    name, model = "fake", "moment-review"

    def __init__(self, response=None):
        self.calls = 0
        self.response = response or json.dumps(dict(status="ready", moments=[proposal()]))

    def generate(self, request, repair_hint=None):
        self.calls += 1
        assert request.response_schema.__name__ == "DialogueMomentSelection"
        return self.response


def run(tmp_path, provider, **kwargs):
    from clipflow.application.dialogue_reviews import build_dialogue_review

    video = tmp_path / "source.mp4"
    if not video.exists():
        video.write_bytes(b"source identity")
    return build_dialogue_review(
        video,
        transcript(video),
        tmp_path / "review",
        provider=provider,
        cache_root=tmp_path / "cache",
        export_audio=False,
        **kwargs,
    )


def test_review_is_source_backed_and_resumes_without_another_call(tmp_path):
    provider = Provider()
    result = run(tmp_path, provider, max_model_requests=1)
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["moments"][0]["option"]["text"] == "I thought... I could not fight again."
    assert report["moments"][0]["audio_status"] == "not_requested"
    assert "I thought" in Path(result["review"]).read_text(encoding="utf-8")
    again = run(tmp_path, provider, max_model_requests=0)
    assert again["status"] == "review_ready" and provider.calls == 1


def test_zero_budget_never_calls_provider_and_can_resume(tmp_path):
    provider = Provider()
    result = run(tmp_path, provider, max_model_requests=0)
    assert result["status"] == "budget_exhausted" and provider.calls == 0
    assert run(tmp_path, provider, max_model_requests=1)["status"] == "review_ready"


def test_invalid_response_is_saved_before_source_validation(tmp_path):
    provider = Provider(json.dumps(dict(status="ready", moments=[proposal((0, 2))])))
    with pytest.raises(ValueError):
        run(tmp_path, provider, max_model_requests=1)
    records = list((tmp_path / "cache" / "dialogue-moments").glob("*.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text())["response"] == provider.response
    with pytest.raises(ValueError):
        run(tmp_path, provider, max_model_requests=0)
    assert provider.calls == 1


def test_source_or_owned_outputs_cannot_change_on_resume(tmp_path):
    provider = Provider()
    result = run(tmp_path, provider, max_model_requests=1)
    Path(result["report"]).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        run(tmp_path, provider, max_model_requests=0)


def test_html_escapes_transcript_and_model_explanations(tmp_path):
    choice = proposal()
    choice["meaning"] = "<script>alert(1)</script>"
    result = run(tmp_path, Provider(json.dumps(dict(status="ready", moments=[choice]))), max_model_requests=1)
    html = Path(result["review"]).read_text(encoding="utf-8")
    assert "&lt;script&gt;" in html and "<script>" not in html


def test_source_mutation_during_model_answer_prevents_publication(tmp_path):
    class MutatingProvider(Provider):
        def generate(self, request, repair_hint=None):
            (tmp_path / "source.mp4").write_bytes(b"changed source")
            return super().generate(request, repair_hint)

    with pytest.raises(ValueError, match="source changed"):
        run(tmp_path, MutatingProvider(), max_model_requests=1)
    assert not (tmp_path / "review" / "moments.json").exists()


def test_review_shows_all_referenced_context_and_full_transcript(tmp_path):
    choice = proposal((3,))
    choice.update(context_status="requires_context", context_segment_indexes=[0, 1, 2])
    result = run(tmp_path, Provider(json.dumps(dict(status="ready", moments=[choice]))), max_model_requests=1)
    html = Path(result["review"]).read_text(encoding="utf-8")
    assert "Referenced context: I thought... I could not fight again." in html
    assert "Full source transcript" in html


def test_empty_result_is_explicitly_no_moments(tmp_path):
    result = run(tmp_path, Provider('{"status":"insufficient_context","moments":[]}'), max_model_requests=1)
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["outcome"] == "no_moments" and report["semantic_approval"] is False
