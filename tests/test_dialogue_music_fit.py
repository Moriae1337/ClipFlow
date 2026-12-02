"""Music fit uses explicit audio provenance and preserves whole source proposals."""

import json
import wave
from pathlib import Path

import pytest
from tests.test_editing_dialogue_story import moments, selection


def source():
    rows = moments()
    return dict(moments=rows, stories=[dict(proposal=selection(rows)["proposals"][0])], brief="Find resolve")


def evidence(description="restrained"):
    return {
        m["option"]["cue_id"]: dict(
            source="user_brief", description=description, intelligibility="clear", uncertainty=[]
        )
        for m in moments()
    }


def request(delivery=None, music_known=True):
    from clipflow.dialogue.story.music_fit import prepare_music_fit_request
    from clipflow.music import unknown_music_interpretation

    music = unknown_music_interpretation(
        10, 30, description="Measured, tense buildup" if music_known else None
    )
    return prepare_music_fit_request(source(), music.model_dump(mode="json"), delivery or {}, 10, 30)


def answer(verdict="needs_audition", selected=None):
    return dict(
        selected_proposal=selected,
        assessments=[
            dict(
                proposal_index=0,
                verdict=verdict,
                relation="reinforce",
                reason="A quiet admission could work before the rise; audition the actual delivery.",
                region_start=12,
                region_end=20,
            )
        ],
    )


def validate(raw, prepared=None):
    from clipflow.dialogue.models import DialogueMusicFit
    from clipflow.dialogue.story.music_fit import validate_music_fit

    return validate_music_fit(DialogueMusicFit.model_validate(raw), prepared or request())


def test_unknown_audio_is_audition_only_and_text_cannot_mark_it_observed():
    assert validate(answer()) == "needs_audition"
    with pytest.raises(ValueError, match="unknown|observ"):
        validate(answer("fit", 0))
    raw = answer()
    raw["observed"] = True
    with pytest.raises(ValueError):
        validate(raw)


def test_same_words_with_different_supplied_delivery_change_request():
    quiet, forceful = request(evidence()), request(evidence("forceful and breathless"))
    assert quiet.storyboard != forceful.storyboard
    assert "forceful and breathless" in json.dumps(forceful.storyboard)
    assert validate(answer("fit", 0), quiet) == "fit_hypothesis"


def test_intentional_contrast_is_allowed_with_known_evidence():
    raw = answer("fit", 0)
    raw["assessments"][0].update(
        relation="contrast", reason="Restrained speech deliberately contrasts with the described rise."
    )
    assert validate(raw, request(evidence())) == "fit_hypothesis"


@pytest.mark.parametrize("case", ["outside", "short", "unknown_id", "duplicate", "unknown_music"])
def test_invalid_window_proposals_and_unknown_music_fail(case):
    raw = answer("fit", 0)
    row = raw["assessments"][0]
    prepared = request(evidence(), music_known=case != "unknown_music")
    if case == "outside":
        row["region_start"] = 0
    elif case == "short":
        row["region_end"] = 12.1
    elif case == "unknown_id":
        row["proposal_index"] = 9
    elif case == "duplicate":
        raw["assessments"].append(row.copy())
    with pytest.raises(ValueError):
        validate(raw, prepared)


def wav(path, seconds=1, rate=44100):
    with wave.open(str(path), "wb") as output:
        output.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(b"\0" * (round(seconds * rate) * 4))


def story_review(tmp_path, monkeypatch, include_second=False, source_bytes=b"unchanged source"):
    from tests.test_dialogue_moment_review import Provider as MomentProvider
    from tests.test_dialogue_moments import proposal, transcript
    from tests.test_editing_dialogue_story import Provider

    from clipflow.application.dialogue_reviews import build_dialogue_review
    from clipflow.application.dialogue_story_reviews import build_dialogue_story_review

    video = tmp_path / "source.mp4"
    video.write_bytes(source_bytes)
    monkeypatch.setattr(
        "clipflow.application.dialogue_reviews.export_moment_audio",
        lambda src, start, end, target: wav(target, end - start),
    )
    first = build_dialogue_review(
        video,
        transcript(video),
        tmp_path / "moments",
        provider=MomentProvider(json.dumps(dict(status="ready", moments=[proposal(), proposal((3,))])))
        if include_second
        else MomentProvider(),
        cache_root=tmp_path / "cache",
        max_model_requests=1,
    )
    rows = json.loads(Path(first["report"]).read_text(encoding="utf-8"))["moments"]
    return build_dialogue_story_review(
        first["report"],
        "Find resolve",
        tmp_path / "stories",
        provider=Provider(selection(rows)),
        cache_root=tmp_path / "cache",
        max_model_requests=1,
    )


class Provider:
    name, model = "fixture", "music-fit"

    def __init__(self, response=None):
        self.calls, self.response = 0, response or answer()
        self.response["assessments"][0].update(region_start=1, region_end=6)

    def generate(self, prepared, repair_hint=None):
        self.calls += 1
        return json.dumps(self.response)


def run(tmp_path, monkeypatch, provider=None, **kwargs):
    from clipflow.application.dialogue_music_reviews import build_dialogue_music_review

    stories = story_review(tmp_path, monkeypatch)
    audio = tmp_path / "music.wav"
    if not audio.exists():
        wav(audio, 8)
    return build_dialogue_music_review(
        stories["report"],
        audio,
        0,
        8,
        tmp_path / "fit",
        provider=provider or Provider(),
        cache_root=tmp_path / "cache",
        music_description="A restrained build",
        **kwargs,
    )


def test_review_exports_music_and_whole_voice_mix_without_claiming_listening(tmp_path, monkeypatch):
    result = run(tmp_path, monkeypatch, max_model_requests=1)
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert result["outcome"] == "needs_audition"
    assert all(d["source"] == "unknown" for d in report["delivery"].values())
    with wave.open(str(Path(result["review"]).parent / "mix-1.wav")) as audio:
        assert audio.getnframes() / audio.getframerate() == 8
    assert report["semantic_approval"] is False


def test_zero_budget_precedes_audio_dispatch_and_survives_resume(tmp_path, monkeypatch):
    class AudioProvider:
        name, model = "fixture-audio", "explicit-audio"
        calls = 0

        def generate(self, prepared, repair_hint=None):
            self.calls += 1
            return json.dumps(dict(description="restrained", intelligibility="clear", uncertainty=[]))

    observer = AudioProvider()
    options = dict(audio_model="explicit-audio", delivery_factory=lambda path, model: observer)
    assert run(tmp_path, monkeypatch, max_model_requests=0, **options)["status"] == "budget_exhausted"
    assert observer.calls == 0
    assert run(tmp_path, monkeypatch, max_model_requests=2, **options)["status"] == "review_ready"
    assert observer.calls == 1
    assert run(tmp_path, monkeypatch, max_model_requests=0, **options)["status"] == "review_ready"
    assert observer.calls == 1


@pytest.mark.parametrize("case", ["hash", "window"])
def test_cached_music_mismatch_never_starts_inference(tmp_path, case):
    from clipflow.application.dialogue_music_reviews import music_fit_evidence
    from clipflow.catalog.cache import fingerprint_source

    audio = tmp_path / "music.wav"
    wav(audio, 8)
    cache = tmp_path / "interpretation.json"
    cache.write_text(
        json.dumps(
            dict(
                identity=dict(
                    content_sha256="wrong" if case == "hash" else fingerprint_source(audio),
                    requested_start=0,
                    requested_end=2,
                )
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="audio|window"):
        music_fit_evidence(audio, 0, 8, cache, None)


def test_trial_mix_has_correct_offset_duration_and_unchanged_voice_source(tmp_path):
    import hashlib

    import numpy as np
    import soundfile as sf

    from clipflow.dialogue.music_reviews import mix_story_audition

    rate = 44100
    t = np.arange(rate * 6) / rate
    music = 0.2 * np.sin(2 * np.pi * 220 * t)
    voice = 0.4 * np.sin(2 * np.pi * 440 * t[:rate])
    a, b, out = tmp_path / "music.wav", tmp_path / "voice.wav", tmp_path / "mix.wav"
    sf.write(a, np.column_stack((music, music)), rate, subtype="PCM_16")
    sf.write(b, np.column_stack((voice, voice)), rate, subtype="PCM_16")
    digest = hashlib.sha256(b.read_bytes()).hexdigest()
    mix_story_audition(a, b, 2, out)
    result, output_rate = sf.read(out, always_2d=True)
    expected = 0.2 * music
    expected[rate * 2 : rate * 3] += 0.75 * voice
    assert output_rate == rate and len(result) == rate * 6
    assert np.max(np.abs(result[:, 0] - expected)) < 2e-4
    assert hashlib.sha256(b.read_bytes()).hexdigest() == digest
    with pytest.raises(ValueError, match="complete voice"):
        mix_story_audition(a, b, 5.5, tmp_path / "truncated.wav")


def test_gemini_delivery_adapter_sends_actual_wav_bytes_and_disables_retries(tmp_path, monkeypatch):
    import hashlib
    import sys
    from types import ModuleType, SimpleNamespace

    from clipflow.contracts.inference import ModelRequest
    from clipflow.dialogue.adapters.delivery import GeminiDeliveryModel
    from clipflow.dialogue.models import VocalDeliveryObservation

    audio = tmp_path / "voice.wav"
    wav(audio)
    calls = {}

    class Client:
        def __init__(self, **kwargs):
            calls["client"] = kwargs
            self.models = self

        def generate_content(self, **kwargs):
            calls["request"] = kwargs
            return SimpleNamespace(
                text='{"description":"restrained","intelligibility":"clear","uncertainty":[]}'
            )

        def close(self):
            calls["closed"] = True

    module = ModuleType("google.genai")
    module.Client = Client
    module.types = SimpleNamespace(
        HttpOptions=lambda **kw: kw,
        HttpRetryOptions=lambda **kw: kw,
        GenerateContentConfig=lambda **kw: kw,
        Part=SimpleNamespace(from_bytes=lambda **kw: kw),
    )
    parent = ModuleType("google")
    parent.genai = module
    monkeypatch.setitem(sys.modules, "google", parent)
    monkeypatch.setitem(sys.modules, "google.genai", module)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-not-a-real-key")
    request = ModelRequest(
        "Listen to these bytes",
        dict(audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest()),
        [],
        VocalDeliveryObservation,
    )
    raw = GeminiDeliveryModel(audio, "gemini-offline-fixture").generate(request)
    assert json.loads(raw)["description"] == "restrained"
    assert calls["request"]["contents"][1]["data"] == audio.read_bytes()
    assert calls["client"]["http_options"]["retry_options"]["attempts"] == 1
    assert calls["closed"]


def test_music_mutation_after_model_answer_prevents_publication(tmp_path, monkeypatch):
    class MutatingProvider(Provider):
        def generate(self, prepared, repair_hint=None):
            (tmp_path / "music.wav").write_bytes(b"changed music")
            return super().generate(prepared, repair_hint)

    with pytest.raises(ValueError, match="changed"):
        run(tmp_path, monkeypatch, provider=MutatingProvider(), max_model_requests=1)
    assert not (tmp_path / "fit" / "music-fit.json").exists()
    assert len(list((tmp_path / "cache" / "dialogue-music-fit").glob("*.json"))) == 1


def test_nonzero_music_window_converts_preferred_region_to_trial_offset(tmp_path, monkeypatch):
    from clipflow.application.dialogue_music_reviews import build_dialogue_music_review
    from clipflow.dialogue.music_reviews import mix_story_audition

    stories = story_review(tmp_path, monkeypatch)
    music = tmp_path / "music.wav"
    wav(music, 20)
    provider = Provider()
    provider.response["assessments"][0].update(region_start=11, region_end=16)
    offsets = []

    def mixing(a, b, offset, destination):
        offsets.append(offset)
        mix_story_audition(a, b, offset, destination)

    monkeypatch.setattr("clipflow.application.dialogue_music_reviews.mix_story_audition", mixing)
    result = build_dialogue_music_review(
        stories["report"], music, 10, 18, tmp_path / "fit", provider=provider, cache_root=tmp_path / "cache"
    )
    assert result["status"] == "review_ready" and offsets == [1]


def test_cancellation_during_first_audio_call_prevents_remaining_paid_dispatches(tmp_path, monkeypatch):
    from clipflow.application.dialogue_music_reviews import build_dialogue_music_review

    stories = story_review(tmp_path, monkeypatch, include_second=True)
    music = tmp_path / "music.wav"
    wav(music, 8)
    state = dict(cancelled=False, audio_calls=0)

    class Observer:
        name, model = "fixture-audio", "explicit-audio"

        def generate(self, prepared, repair_hint=None):
            state["audio_calls"] += 1
            state["cancelled"] = True
            return json.dumps(dict(description="restrained", intelligibility="clear", uncertainty=[]))

    def check_cancelled():
        if state["cancelled"]:
            raise RuntimeError("cancelled")

    provider = Provider()
    provider.response["assessments"][0]["region_end"] = 8
    with pytest.raises(RuntimeError, match="cancelled"):
        build_dialogue_music_review(
            stories["report"],
            music,
            0,
            8,
            tmp_path / "fit",
            provider=provider,
            cache_root=tmp_path / "cache",
            audio_model="explicit-audio",
            delivery_factory=lambda path, model: Observer(),
            max_model_requests=3,
            check_cancelled=check_cancelled,
        )
    assert state["audio_calls"] == 1 and provider.calls == 0


def test_every_story_rejected_twice_gets_a_code_fit_for_audition(tmp_path, monkeypatch):
    """Live 8ddc51f9: every story was rejected, so the edit had no voice and stopped."""
    provider = Provider(answer("reject"))
    provider.response["assessments"][0].update(region_start=None, region_end=None)
    result = run(tmp_path, monkeypatch, provider=provider, max_model_requests=2)
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert provider.calls == 2 and report["repair"]["fallback"] == "code_fit"
    assessment = report["fit"]["assessments"][0]
    assert assessment["verdict"] == "needs_audition" and assessment["region_start"] == 0
    assert result["outcome"] == "needs_audition"


def test_code_fit_leaves_no_region_when_no_voice_fits_the_window():
    from clipflow.dialogue.story.music_fit import code_fit

    prepared = request()
    prepared.storyboard["proposals"][0]["duration"] = 100
    fit, outcome = code_fit(prepared)
    assert fit.assessments[0].region_start is None and outcome == "needs_audition"
