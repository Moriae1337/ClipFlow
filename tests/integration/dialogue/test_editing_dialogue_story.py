"""Ordered voice proposals preserve selected source speech and heard context."""

import json
import wave
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import pytest
from tests.unit.dialogue.test_dialogue_moments import proposal, resolve


def moments():
    first, second = proposal(), proposal((3,))
    second.update(context_status="requires_context", context_segment_indexes=[0, 1, 2])
    return [asdict(m) for m in resolve(dict(status="ready", moments=[first, second]))]


def selection(rows, ids=None):
    ids = ids or [m["option"]["cue_id"] for m in rows]
    beats = [
        dict(
            cue_id=cue,
            meaning="The original words support this thought.",
            context_cue_ids=[ids[index - 1]] if index else [cue],
            context_unit_ids=[],
            context_explanation="This follows the selected earlier words."
            if index
            else "Self-contained words.",
            unresolved_context=[],
        )
        for index, cue in enumerate(ids)
    ]
    return dict(
        status="ready",
        explanation="An admission followed by a reason to act.",
        proposals=[dict(audience_takeaway="A person finds a reason to continue.", beats=beats)],
    )


def validate(raw, rows=None):
    from clipflow.dialogue.models import DialogueSequenceSelection
    from clipflow.dialogue.story.sequences import validate_sequence_selection

    rows = rows or moments()
    parsed = DialogueSequenceSelection.model_validate(raw)
    validate_sequence_selection(parsed, rows)
    return parsed


def test_coherent_sequence_and_single_standalone_moment_are_allowed():
    rows = moments()
    assert len(validate(selection(rows), rows).proposals[0].beats) == 2
    assert len(validate(selection(rows[:1]), rows).proposals[0].beats) == 1


@pytest.mark.parametrize(
    "case",
    ["missing_setup", "late_setup", "unknown", "repeat", "unselected", "visual", "unresolved", "self_only"],
)
def test_missing_heard_context_and_invalid_cues_fail(case):
    rows = moments()
    ids = [m["option"]["cue_id"] for m in rows]
    raw = selection(rows)
    beats = raw["proposals"][0]["beats"]
    if case == "missing_setup":
        raw = selection(rows[1:])
    elif case == "late_setup":
        raw = selection(rows, list(reversed(ids)))
    elif case == "unknown":
        beats[0]["cue_id"] = "invented"
    elif case == "repeat":
        beats.append(beats[0].copy())
    elif case == "unselected":
        beats[1]["context_cue_ids"] = ["omitted"]
    elif case == "visual":
        beats[1]["context_unit_ids"] = ["imaginary shot"]
    elif case == "unresolved":
        beats[1]["unresolved_context"] = ["This claims a conversation the source does not establish."]
    else:
        beats[1]["context_cue_ids"] = [ids[1]]
    with pytest.raises(ValueError):
        validate(raw, rows)


def test_overlapping_source_alternatives_cannot_repeat_speech():
    rows = [asdict(m) for m in resolve(dict(status="ready", moments=[proposal(), proposal((1, 2))]))]
    with pytest.raises(ValueError, match="overlap"):
        validate(selection(rows), rows)


def test_no_story_and_status_mismatch_are_explicit():
    assert (
        validate(dict(status="insufficient_context", explanation="Missing setup.", proposals=[])).proposals
        == []
    )
    with pytest.raises(ValueError):
        validate(dict(status="ready", explanation="No usable selection.", proposals=[]))


def test_request_uses_brief_source_context_and_excludes_private_paths():
    from tests.unit.dialogue.test_dialogue_moments import transcript

    from clipflow.dialogue.story.sequences import prepare_sequence_request

    request = prepare_sequence_request(
        dict(moments=moments(), transcript=transcript().model_dump()), "Find resolve"
    )
    assert request.storyboard["brief"] == "Find resolve"
    assert request.storyboard["transcript"][0]["text"] == "I thought..."
    assert "source_video_path" not in json.dumps(request.storyboard)
    assert "file_path" not in json.dumps(request.storyboard)
    assert not request.scene_cards


@pytest.fixture
def scene_story_inputs():
    from tests.unit.dialogue.test_dialogue_moments import transcript

    report = dict(source_id="source", moments=moments(), transcript=transcript().model_dump())
    context = dict(
        source_id="source",
        analysis_id="analysis-1",
        capacity=dict(ready_shots=1, ready_raw_seconds=4.0),
        scenes=[
            dict(
                shot_id="shot-1",
                source_start=0.0,
                source_end=4.0,
                description=dict(summary="A person walks away."),
            )
        ],
        local_catalog_path="private/catalog.sqlite3",
    )
    return report, context


def test_scene_context_is_included_without_changing_original_inputs(scene_story_inputs):
    from clipflow.dialogue.story.sequences import prepare_sequence_request

    report, context = scene_story_inputs
    original_report, original_context = deepcopy(report), deepcopy(context)
    request = prepare_sequence_request(report, "Find resolve", scene_context=context)
    supplied = request.storyboard["scene_context"]
    assert request.storyboard["version"] == 3
    assert supplied["source_id"] == "source"
    assert supplied["analysis_id"] == "analysis-1"
    assert supplied["scenes"][0]["shot_id"] == "shot-1"
    assert supplied["capacity"] == dict(ready_shots=1, ready_raw_seconds=4.0)
    assert "local_catalog_path" not in supplied
    assert not request.scene_cards
    assert "no visual evidence has been supplied" not in request.system_prompt
    assert "scene descriptions cannot replace required audible context" in request.system_prompt
    assert report == original_report and context == original_context
    context["scenes"][0]["description"]["summary"] = "Changed after preparation."
    context["capacity"]["ready_shots"] = 99
    assert supplied["scenes"][0]["description"]["summary"] == "A person walks away."
    assert supplied["capacity"]["ready_shots"] == 1


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("source_id", "other-source", "different source"), ("analysis_id", "", "analysis identity")],
)
def test_scene_context_rejects_incompatible_identity(scene_story_inputs, field, value, message):
    from clipflow.dialogue.story.sequences import prepare_sequence_request

    report, context = scene_story_inputs
    context[field] = value
    with pytest.raises(ValueError, match=message):
        prepare_sequence_request(report, "Find resolve", scene_context=context)


@pytest.mark.parametrize("count", [0, 101])
def test_scene_context_rejects_unsupported_scene_counts(scene_story_inputs, count):
    from clipflow.dialogue.story.sequences import prepare_sequence_request

    report, context = scene_story_inputs
    context["scenes"] *= count
    with pytest.raises(ValueError, match="1-100"):
        prepare_sequence_request(report, "Find resolve", scene_context=context)


def test_scene_context_accepts_upper_scene_count_boundary(scene_story_inputs):
    from clipflow.dialogue.story.sequences import prepare_sequence_request

    report, context = scene_story_inputs
    context["scenes"] = [dict(context["scenes"][0], shot_id=f"shot-{i}") for i in range(100)]
    request = prepare_sequence_request(report, "Find resolve", scene_context=context)
    assert len(request.storyboard["scene_context"]["scenes"]) == 100


def test_scene_context_is_counted_in_total_request_budget(scene_story_inputs):
    from clipflow.dialogue.story.sequences import prepare_sequence_request

    report, context = scene_story_inputs
    context["scenes"][0]["description"]["summary"] = "x" * 120000
    with pytest.raises(ValueError, match="budget"):
        prepare_sequence_request(report, "Find resolve", scene_context=context)


def test_absent_scene_context_preserves_text_only_request(scene_story_inputs):
    from clipflow.dialogue.story.sequences import SEQUENCE_PROMPT, prepare_sequence_request

    report, _ = scene_story_inputs
    implicit = prepare_sequence_request(report, "Find resolve")
    explicit = prepare_sequence_request(report, "Find resolve", scene_context=None)
    assert implicit.storyboard == explicit.storyboard
    assert implicit.storyboard["version"] == 1
    assert "scene_context" not in implicit.storyboard
    assert implicit.system_prompt == explicit.system_prompt == SEQUENCE_PROMPT
    assert not implicit.scene_cards and not explicit.scene_cards


class Provider:
    name, model = "fixture", "sequence-review"

    def __init__(self, response):
        self.response, self.calls = response, 0

    def generate(self, request, repair_hint=None):
        self.calls += 1
        return json.dumps(self.response)


def build(tmp_path, provider, **kwargs):
    from tests.integration.dialogue.test_dialogue_moment_review import Provider as MomentProvider
    from tests.integration.dialogue.test_dialogue_moment_review import run

    from clipflow.application.dialogue_story_reviews import build_dialogue_story_review

    input_review = run(tmp_path, MomentProvider(), max_model_requests=1)
    real_id = json.loads(Path(input_review["report"]).read_text(encoding="utf-8"))["moments"][0]["option"][
        "cue_id"
    ]
    provider.response = json.loads(json.dumps(provider.response).replace("moment_v1_source_0_2", real_id))
    return build_dialogue_story_review(
        Path(input_review["report"]),
        "Find resolve",
        tmp_path / "story",
        provider=provider,
        cache_root=tmp_path / "cache",
        export_audio=False,
        **kwargs,
    )


def test_story_review_has_ordered_original_text_and_resumes_without_model(tmp_path):
    provider = Provider(selection(moments()[:1]))
    result = build(tmp_path, provider, max_model_requests=1)
    data = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert data["semantic_approval"] is False and len(data["stories"]) == 1
    assert (Path(result["review"]).parent / data["stories"][0]["text"]).read_text(
        encoding="utf-8"
    ) == "I thought... I could not fight again."
    assert "I thought... I could not fight again." in Path(result["review"]).read_text(encoding="utf-8")
    assert build(tmp_path, provider, max_model_requests=0)["status"] == "review_ready"
    assert provider.calls == 1


@pytest.fixture
def scene_story_review(tmp_path, scene_story_inputs):
    from tests.integration.dialogue.test_dialogue_moment_review import Provider as MomentProvider
    from tests.integration.dialogue.test_dialogue_moment_review import run

    result = run(tmp_path, MomentProvider(), max_model_requests=1)
    report_path = Path(result["report"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    _, context = scene_story_inputs
    context["source_id"] = report["source_id"]

    class RecordingProvider(Provider):
        def generate(self, request, repair_hint=None):
            self.request = request
            return super().generate(request, repair_hint)

    provider = RecordingProvider(selection(report["moments"][:1]))
    return dict(
        moments_report=report_path,
        brief="Find resolve",
        directory=tmp_path / "story",
        provider=provider,
        cache_root=tmp_path / "cache",
        max_model_requests=1,
        export_audio=False,
        scene_context=context,
    )


def test_story_service_dispatches_and_records_scene_context_and_resumes(scene_story_review):
    from clipflow.application.dialogue_story_reviews import build_dialogue_story_review

    arguments = scene_story_review
    result = build_dialogue_story_review(**arguments)
    provider = arguments["provider"]
    data = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert result["status"] == "review_ready"
    assert provider.request.storyboard["scene_context"]["scenes"][0]["shot_id"] == "shot-1"
    assert data["scene_context"] == provider.request.storyboard["scene_context"]
    assert "local_catalog_path" not in data["scene_context"]
    assert provider.calls == 1
    resumed = build_dialogue_story_review(**dict(arguments, max_model_requests=0))
    assert resumed["status"] == "review_ready"
    assert provider.calls == 1
    replay = build_dialogue_story_review(
        **dict(arguments, directory=arguments["directory"].with_name("replay"))
    )
    assert replay["status"] == "review_ready"
    assert provider.calls == 1


@pytest.mark.parametrize("change", ["description", "analysis"])
def test_changed_scene_evidence_rejects_resume_and_cannot_reuse_old_answer(scene_story_review, change):
    from clipflow.application.dialogue_story_reviews import build_dialogue_story_review

    arguments = scene_story_review
    build_dialogue_story_review(**arguments)
    context = arguments["scene_context"]
    if change == "description":
        context["scenes"][0]["description"]["summary"] = "A person remains seated."
    else:
        context["analysis_id"] = "analysis-2"
    with pytest.raises(ValueError, match="input or configuration changed"):
        build_dialogue_story_review(**arguments)
    assert arguments["provider"].calls == 1
    result = build_dialogue_story_review(
        **dict(arguments, directory=arguments["directory"].with_name("updated-story"))
    )
    assert result["status"] == "review_ready"
    assert arguments["provider"].calls == 2
    data = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert data["scene_context"]["analysis_id"] == context["analysis_id"]
    assert data["scene_context"]["scenes"] == context["scenes"]


def test_zero_budget_and_invalid_raw_are_durable(tmp_path):
    provider = Provider(selection(moments()[:1]))
    assert build(tmp_path, provider, max_model_requests=0)["status"] == "budget_exhausted"
    assert provider.calls == 0
    provider.response["proposals"][0]["beats"][0]["cue_id"] = "unknown"
    # An only-invalid story with no budget left for a re-ask becomes a named code-made story, not a crash.
    rejected = build(tmp_path, provider, max_model_requests=1)
    data = json.loads(Path(rejected["report"]).read_text(encoding="utf-8"))
    assert rejected["outcome"] == "proposals_ready" and data["repair"]["fallback"] == "code_story"
    assert data["stories"][0]["proposal"]["audience_takeaway"].startswith("Code-made story")
    assert data["rejected_proposals"] == []
    assert len(list((tmp_path / "cache" / "dialogue-sequences").glob("*.json"))) == 1
    assert build(tmp_path, provider, max_model_requests=0)["outcome"] == "proposals_ready"
    assert provider.calls == 1


def test_ordered_audio_retains_samples_and_adds_only_inter_phrase_silence(tmp_path):
    from clipflow.dialogue.reviews import export_story_audio

    paths = []
    for index, value in enumerate((100, 200)):
        path = tmp_path / f"{index}.wav"
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            output.writeframes(value.to_bytes(2, "little", signed=True) * 8000)
        paths.append(path)
    destination = tmp_path / "story.wav"
    export_story_audio(list(reversed(paths)), destination)
    with wave.open(str(destination), "rb") as output:
        assert output.getnframes() == 18000
        assert output.readframes(8000) == (200).to_bytes(2, "little", signed=True) * 8000
        assert output.readframes(2000) == b"\0" * 4000
        assert output.readframes(8000) == (100).to_bytes(2, "little", signed=True) * 8000


def test_no_model_story_is_re_asked_then_built_by_code_and_named(tmp_path):
    provider = Provider(
        dict(status="insufficient_context", explanation="Missing an audible antecedent.", proposals=[])
    )
    provider.hints = []
    generate = provider.generate
    provider.generate = lambda request, repair_hint=None: provider.hints.append(repair_hint) or generate(request)
    result = build(tmp_path, provider, max_model_requests=2)
    data = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert provider.calls == 2 and provider.hints[1].startswith("Problems: No story was proposed")
    assert result["outcome"] == "proposals_ready" and data["repair"]["fallback"] == "code_story"
    assert [a["usable"] for a in data["repair"]["attempts"]] == [False, False]


def test_report_mutation_during_answer_is_rejected_after_raw_is_cached(tmp_path):
    class MutatingProvider(Provider):
        def generate(self, request, repair_hint=None):
            (tmp_path / "review" / "moments.json").write_text("changed", encoding="utf-8")
            return super().generate(request, repair_hint)

    with pytest.raises(ValueError, match="changed"):
        build(tmp_path, MutatingProvider(selection(moments()[:1])), max_model_requests=1)
    assert len(list((tmp_path / "cache" / "dialogue-sequences").glob("*.json"))) == 1
    assert not (tmp_path / "story" / "stories.json").exists()


def test_owned_story_output_is_verified_on_resume(tmp_path):
    provider = Provider(selection(moments()[:1]))
    result = build(tmp_path, provider, max_model_requests=1)
    Path(result["review"]).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        build(tmp_path, provider, max_model_requests=0)
    assert provider.calls == 1


def test_empty_moment_catalog_does_not_invoke_model(tmp_path):
    from tests.integration.dialogue.test_dialogue_moment_review import Provider as MomentProvider
    from tests.integration.dialogue.test_dialogue_moment_review import run

    from clipflow.application.dialogue_story_reviews import build_dialogue_story_review

    source = run(
        tmp_path, MomentProvider('{"status":"insufficient_context","moments":[]}'), max_model_requests=1
    )
    provider = Provider({})
    result = build_dialogue_story_review(
        source["report"],
        "Find resolve",
        tmp_path / "story",
        provider=provider,
        cache_root=tmp_path / "cache",
        max_model_requests=0,
    )
    assert result["outcome"] == "no_story" and provider.calls == 0


def test_story_html_escapes_brief_and_takeaway(tmp_path):
    raw = selection(moments()[:1])
    raw["proposals"][0]["audience_takeaway"] = "<script>alert(1)</script>"
    result = build(tmp_path, Provider(raw), max_model_requests=1)
    text = Path(result["review"]).read_text(encoding="utf-8")
    assert "&lt;script&gt;" in text and "<script>" not in text


def test_oversized_story_evidence_is_rejected_without_silent_candidate_loss():
    from tests.unit.dialogue.test_dialogue_moments import transcript

    from clipflow.dialogue.story.sequences import prepare_sequence_request

    with pytest.raises(ValueError, match="budget"):
        prepare_sequence_request(
            dict(moments=moments()[:1] * 97, transcript=transcript().model_dump()), "Find resolve"
        )


def test_invalid_proposal_is_rejected_without_discarding_valid_ones():
    from clipflow.dialogue.models import DialogueSequenceSelection
    from clipflow.dialogue.story.sequences import split_valid_proposals

    rows = moments()
    good = selection(rows[:1])["proposals"][0]
    missing_setup = selection(rows[1:])["proposals"][0]
    raw = dict(status="ready", explanation="Three single-line options.", proposals=[missing_setup, good])
    valid, rejected = split_valid_proposals(DialogueSequenceSelection.model_validate(raw), rows)
    assert [p.beats[0].cue_id for p in valid] == [rows[0]["option"]["cue_id"]]
    assert rejected == [dict(proposal_index=0, reason="Story omits required earlier source context")]
    only_bad = DialogueSequenceSelection.model_validate(dict(raw, proposals=[missing_setup]))
    assert split_valid_proposals(only_bad, rows) == ([], rejected)
    with pytest.raises(ValueError, match="disagree"):
        split_valid_proposals(DialogueSequenceSelection.model_validate(dict(raw, proposals=[])), rows)


def test_story_review_keeps_valid_proposals_and_records_rejections(tmp_path):
    good = selection(moments()[:1])
    bad = deepcopy(good["proposals"][0])
    bad["beats"][0]["cue_id"] = "invented"
    provider = Provider(dict(good, proposals=[bad, good["proposals"][0]]))
    result = build(tmp_path, provider, max_model_requests=1)
    data = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert result["status"] == "review_ready" and data["outcome"] == "proposals_ready"
    assert len(data["stories"]) == 1
    assert data["rejected_proposals"] == [dict(proposal_index=0, reason="Story needs known, unique cues")]


def test_following_segments_are_continuation_not_required_context():
    rows = moments()
    first, second = rows
    assert max(first["option"]["segment_indexes"]) < min(second["option"]["segment_indexes"])
    # The model marked the next line as "required"; a listener cannot need later words first.
    first.update(context_status="requires_context", context_segment_indexes=list(second["option"]["segment_indexes"]))
    assert len(validate(selection(rows[:1]), rows).proposals) == 1
    with pytest.raises(ValueError, match="earlier source context"):
        validate(selection(rows[1:]), rows)


def test_all_rejected_stories_are_asked_once_more_with_the_missing_context(tmp_path):
    """Live 8ddc51f9: all three stories missed a line's earlier context and the edit stopped."""
    good = selection(moments()[:1])
    bad = deepcopy(good)
    bad["proposals"][0]["beats"][0]["cue_id"] = "unknown"

    class SecondTime(Provider):
        def generate(self, request, repair_hint=None):
            self.hint = repair_hint
            real = request.storyboard["moments"][0]["cue_id"]
            answer = bad if self.calls == 0 else good
            self.response = json.loads(json.dumps(answer).replace("moment_v1_source_0_2", real))
            return super().generate(request, repair_hint)

    provider = SecondTime(bad)
    result = build(tmp_path, provider, max_model_requests=2)
    data = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert data["outcome"] == "proposals_ready" and len(data["stories"]) == 1
    assert provider.calls == 2 and "Proposal 0 was rejected" in provider.hint
    # The re-ask is cached too: the same story in a new job asks the model nothing.
    from clipflow.application.dialogue_story_reviews import build_dialogue_story_review

    origin = json.loads((tmp_path / "story" / "state.json").read_text(encoding="utf-8"))["identity"]["input_path"]
    again = build_dialogue_story_review(
        Path(origin), "Find resolve", tmp_path / "story-again", provider=provider,
        cache_root=tmp_path / "cache", export_audio=False, max_model_requests=2,
    )
    assert provider.calls == 2
    assert json.loads(Path(again["report"]).read_text(encoding="utf-8"))["outcome"] == "proposals_ready"


def test_the_repair_hint_names_who_covers_a_line_s_earlier_context():
    from clipflow.dialogue.story.sequences import story_repair_hint

    rows = moments()
    first, second = (m["option"]["cue_id"] for m in rows)
    hint = story_repair_hint([dict(proposal_index=0, reason="Story omits required earlier source context")], rows)
    assert f"{second} needs segments 0, 1, 2 heard earlier" in hint and first in hint
    alone = story_repair_hint([], rows[1:])
    assert f"{second} needs segments 0, 1, 2, but no candidate covers 0, 1, 2: do not use it." in alone


def test_the_repair_hint_names_context_a_candidate_covers_only_in_part():
    # Live a3b67f56: 156_157 held two of three needed segments, yet the hint sent the model to it.
    from clipflow.dialogue.story.sequences import story_repair_hint

    rows = moments()
    rows[0]["option"]["segment_indexes"] = [0, 1]
    hint = story_repair_hint([], rows)
    second = rows[1]["option"]["cue_id"]
    assert f"{second} needs segments 0, 1, 2, but no candidate covers 2: do not use it." in hint


def test_a_story_rejected_twice_keeps_its_valid_lines(tmp_path):
    # Live a3b67f56: both answers kept one line whose context no candidate held, and no story was left.
    raw = selection(moments()[:1])
    broken = deepcopy(raw["proposals"][0]["beats"][0])
    broken.update(cue_id="unknown", context_cue_ids=["unknown"])
    raw["proposals"][0]["beats"].append(broken)
    provider = Provider(raw)
    result = build(tmp_path, provider, max_model_requests=2)
    data = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert provider.calls == 2 and data["outcome"] == "proposals_ready"
    assert [b["cue_id"] for b in data["stories"][0]["proposal"]["beats"]] == [data["moments"][0]["option"]["cue_id"]]
    assert data["rejected_proposals"][0]["repaired_without"] == ["unknown"]


def test_a_story_missing_its_context_is_named_at_submit(tmp_path):
    good = selection(moments()[:1])
    bad = deepcopy(good)
    bad["proposals"][0]["beats"][0]["cue_id"] = "unknown"

    class Checking(Provider):
        def generate(self, request, repair_hint=None):
            real = request.storyboard["moments"][0]["cue_id"]
            fix = lambda answer: json.dumps(answer).replace("moment_v1_source_0_2", real)
            self.problems = [request.answer_check(fix(bad)), request.answer_check(fix(good))]
            self.response = json.loads(fix(good))
            return super().generate(request, repair_hint)

    provider = Checking(good)
    build(tmp_path, provider, max_model_requests=1)
    assert "Proposal 0 was rejected" in provider.problems[0][0] and provider.problems[1] == []


def test_a_repaired_story_gives_way_to_a_clean_second_answer(tmp_path):
    rows = moments()
    good = selection(rows[:1])
    bad = deepcopy(good)
    bad["proposals"][0]["beats"].insert(0, dict(bad["proposals"][0]["beats"][0], cue_id="unknown"))

    class SecondTime(Provider):
        def generate(self, request, repair_hint=None):
            real = request.storyboard["moments"][0]["cue_id"]
            answer = bad if self.calls == 0 else good
            self.response = json.loads(json.dumps(answer).replace("moment_v1_source_0_2", real))
            return super().generate(request, repair_hint)

    provider = SecondTime(bad)
    data = json.loads(Path(build(tmp_path, provider, max_model_requests=2)["report"]).read_text(encoding="utf-8"))
    assert provider.calls == 2 and data["repair"]["fallback"] is None
    assert [a["usable"] for a in data["repair"]["attempts"]] == [True, True]
    assert data["stories"][0]["proposal"]["audience_takeaway"] == good["proposals"][0]["audience_takeaway"]


def test_code_story_keeps_lines_whose_context_is_heard_first():
    from clipflow.dialogue.story.sequences import code_story, validate_sequence_selection
    from clipflow.dialogue.models import DialogueSequenceSelection

    rows = moments()
    first, second = rows
    second.update(context_status="requires_context",
                  context_segment_indexes=list(first["option"]["segment_indexes"]))
    made = code_story(list(reversed(rows)))
    assert [b.cue_id for b in made.beats] == [first["option"]["cue_id"], second["option"]["cue_id"]]
    assert made.beats[1].context_cue_ids == [first["option"]["cue_id"]]
    validate_sequence_selection(
        DialogueSequenceSelection(status="ready", explanation="Code.", proposals=[made]), rows)
    second["context_segment_indexes"] = [-5]  # Context no candidate holds: that line is left out.
    assert [b.cue_id for b in code_story(rows).beats] == [first["option"]["cue_id"]]
