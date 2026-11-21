"""Joint voice and visual placement preserves complete original speech obligations."""

from pathlib import Path

import pytest
from tests.catalog_fixtures import library as library

from clipflow.contracts.music import BeatPoint, MusicAnalysis


def music():
    return MusicAnalysis(
        file_path="music.wav",
        duration=30,
        bpm=120,
        best_start=10,
        best_end=18,
        beats=[BeatPoint(time=10 + i * 0.5) for i in range(17)],
    )


def voice(cue="long", start=1, end=7, **extra):
    return dict(
        cue_id=cue,
        source_id="source",
        source_start=start,
        source_end=end,
        text="The complete original thought.",
        duration=end - start,
        **extra,
    )


def joint(options=None, anchors=None, spans=None, region=(10, 18), **kwargs):
    from clipflow.dialogue.story.joint_timing import time_dialogue_sequence

    return time_dialogue_sequence(
        music(),
        spans or [[(i * 4, i * 4 + 4)] for i in range(3)],
        options or [voice()],
        anchors or [0],
        region=region,
        **kwargs,
    )


def test_whole_speech_crosses_three_cuts_on_original_music_clock():
    result = joint(region=(11, 18))
    cue = result["voices"][0]
    assert cue["timeline_start"] >= 11
    assert cue["timeline_end"] - cue["timeline_start"] == 6
    assert (
        result["placements"][0]["timeline_start"]
        <= cue["timeline_start"]
        < result["placements"][0]["timeline_end"]
    )
    assert cue["timeline_end"] > result["placements"][2]["timeline_start"]
    assert result["boundaries"][0] == 10 and result["boundaries"][-1] == 18


def test_voice_obligation_changes_visual_timing_instead_of_only_adding_overlay():
    from clipflow.planning.sequence_timing import time_ordered_sequence

    safe = [[(i * 5, i * 5 + 5)] for i in range(3)]
    plain = time_ordered_sequence(music(), safe, duration=8, fixed_start=10)
    result = joint(spans=safe, region=(14, 18), options=[voice(end=4)])
    assert plain["boundaries"][1] <= 14
    assert result["boundaries"][1] > result["voices"][0]["timeline_start"] >= 14


def test_separate_cues_keep_order_ending_and_minimum_pause():
    result = joint(options=[voice("setup", 1, 2), voice("ending", 5, 7)], anchors=[0, 1])
    assert [v["cue_id"] for v in result["voices"]] == ["setup", "ending"]
    assert result["voices"][1]["timeline_start"] >= result["voices"][0]["timeline_end"] + 0.25


def test_complete_phrase_can_extend_beyond_preferred_region():
    result = joint(region=(10, 12))
    cue = result["voices"][0]
    assert cue["timeline_end"] > 12
    assert 10 <= cue["timeline_start"] < cue["timeline_end"] <= 18
    assert cue["timeline_end"] - cue["timeline_start"] == 6


def test_complete_phrase_can_start_before_preferred_region():
    result = joint(region=(16, 18))
    cue = result["voices"][0]
    assert cue["timeline_start"] < 16
    assert cue["timeline_end"] <= 18
    assert cue["timeline_end"] - cue["timeline_start"] == 6


def test_late_visual_anchor_can_override_early_voice_preference():
    result = joint(
        options=[voice("setup", 1, 2), voice("ending", 5, 6)],
        anchors=[0, 2],
        region=(10, 12),
    )
    first, last = result["voices"]
    assert first["cue_id"] == "setup" and last["cue_id"] == "ending"
    assert last["timeline_start"] > 12
    assert last["timeline_start"] >= first["timeline_end"] + 0.25
    closing_shot = result["placements"][2]
    assert closing_shot["timeline_start"] <= last["timeline_start"] < closing_shot["timeline_end"]
    assert last["timeline_end"] <= 18


def test_feasible_preferred_region_has_priority_over_earliest_start():
    result = joint(
        options=[voice(end=2)],
        spans=[[(i * 5, i * 5 + 5)] for i in range(3)],
        region=(14, 15),
    )
    cue = result["voices"][0]
    assert cue["timeline_start"] == 14
    assert cue["timeline_end"] == 15


@pytest.mark.parametrize("case", ["source_overlap", "late_anchor", "unknown_anchor", "capacity", "too_long"])
def test_invalid_or_infeasible_obligations_fail_without_partial_voice(case):
    options, anchors, safe = [voice()], [0], None
    if case == "source_overlap":
        options, anchors = [voice("a", 1, 3), voice("b", 2, 4)], [0, 1]
    elif case == "late_anchor":
        options, anchors = [voice("a", 1, 2), voice("b", 3, 4)], [2, 0]
    elif case == "unknown_anchor":
        anchors = [9]
    elif case == "capacity":
        safe = [[(0, 1)], [(2, 3)], [(4, 5)]]
    else:
        options = [voice(end=11)]
    with pytest.raises(ValueError):
        joint(options=options, anchors=anchors, spans=safe)


def test_joint_search_limit_is_explicit():
    with pytest.raises(ValueError, match="budget|limit"):
        joint(max_nodes=1)


def test_opt_in_required_music_times_constrain_the_correct_shot():
    from clipflow.planning.sequence_timing import time_ordered_sequence

    result = time_ordered_sequence(
        music(),
        [[(i * 5, i * 5 + 5)] for i in range(3)],
        duration=8,
        fixed_start=10,
        required_times=[[14], [], []],
    )
    assert result["boundaries"][1] > 14
    with pytest.raises(ValueError):
        time_ordered_sequence(music(), [[(0, 5)]], duration=8, required_times=[[float("nan")]])


@pytest.fixture
def prepared(library, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tests.test_dialogue_music_fit import Provider, story_review, wav

    from clipflow.application.dialogue_music_reviews import build_dialogue_music_review
    from clipflow.contracts.media import SceneCard

    stories = story_review(tmp_path, monkeypatch, source_bytes=b"source")
    audio = tmp_path / "music.wav"
    wav(audio, 20)
    provider = Provider()
    provider.response["assessments"][0].update(region_start=10, region_end=14.5)
    fit = build_dialogue_music_review(
        stories["report"], audio, 10, 14.5, tmp_path / "fit", provider=provider, cache_root=tmp_path / "cache"
    )
    from clipflow.application.editing import dialogue_timing as module
    from clipflow.application.editing import planning, preflight

    def inspect(ids, shots, **kw):
        return {str(i): [(s.source_start, s.source_end)] for i, s in enumerate(shots)}

    monkeypatch.setattr(preflight, "inspect_visual_sources", inspect)
    monkeypatch.setattr(planning, "inspect_visual_sources", inspect)
    monkeypatch.setattr(
        module,
        "create_scene_cards",
        lambda shots, **kw: [
            SceneCard(i, f"trim-{s.source_start}-{s.source_end}".encode(), "image/jpeg")
            for i, s in enumerate(shots)
        ],
    )
    measured = music().model_copy(update=dict(best_end=14.5))
    monkeypatch.setattr(
        module, "analyze_music_with_activity", lambda *a, **kw: SimpleNamespace(music=measured)
    )
    monkeypatch.setattr(module, "render_preview", lambda plan, output: Path(output).write_bytes(b"preview"))
    return module, dict(
        fit_report=fit["report"],
        audio=audio,
        proposal_index=0,
        catalog_path=library[1],
        directory=tmp_path / "joint",
    )


class JointProvider:
    name, model = "fixture", "joint-voice"

    def __init__(self, reject_trims=False, drop_ending_on_replan=False):
        self.requests, self.reject_trims, self.drop = [], reject_trims, drop_ending_on_replan

    def generate(self, request, repair_hint=None):
        import json

        self.requests.append(request)
        kind, data = request.response_schema.__name__, request.storyboard
        if kind == "DialogueVisualOutline":
            return json.dumps(
                dict(
                    outline=dict(
                        status="ready",
                        summary="Supported portrait with complete voice",
                        chapters=[
                            dict(
                                purpose="Show the portrait",
                                duration_budget_seconds=4.5,
                                needs=[
                                    dict(
                                        purpose="Show the man",
                                        visual_query="Blond man raises hand",
                                        supporting_shot_ids=[s["shot_id"]],
                                    )
                                    for s in data["scenes"][:3]
                                ],
                            )
                        ],
                    ),
                    anchors=[]
                    if self.drop and data.get("feedback")
                    else [dict(cue_id=v["cue_id"], part_index=0) for v in data["voice_script"]],
                )
            )
        if kind == "SearchVerification":
            return json.dumps(
                dict(
                    decisions=[dict(p, verdict="confirmed", reason="Visible subject") for p in data["pairs"]]
                )
            )
        if kind == "AssemblyDecision":
            return json.dumps(
                dict(
                    status="ready",
                    proposal_index=0,
                    summary="Complete portrait",
                    reasons=[
                        dict(
                            part_index=i,
                            purpose="Show the man",
                            transition_reason="Continue the supported portrait",
                        )
                        for i in range(3)
                    ],
                )
            )
        if kind == "DialogueTrimAudit":
            return json.dumps(
                dict(
                    decisions=[
                        dict(
                            part_index=i,
                            verdict="uncertain" if self.reject_trims else "supported",
                            reason="Actual trim shows the needed context"
                            if not self.reject_trims
                            else "Required context is not established",
                        )
                        for i in range(len(data["parts"]))
                    ]
                )
            )
        raise AssertionError(kind)


def test_full_catalog_preview_retains_script_and_resumes_without_calls(prepared):
    import json
    from pathlib import Path

    from tests.test_semantic_catalog_search import Encoder

    module, options = prepared
    provider = JointProvider()
    result = module.build_dialogue_timing_review(
        **options, provider=provider, max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert len(report["voices"]) == 1 and len(report["shots"]) == 3
    assert report["voices"][0]["text"] == "I thought... I could not fight again."
    assert Path(result["preview"]).is_file()
    calls = len(provider.requests)
    again = module.build_dialogue_timing_review(
        **options, provider=provider, max_model_requests=0, encoder=Encoder()
    )
    assert again["new_model_dispatches"] == 0 and len(provider.requests) == calls


def test_missing_actual_visual_context_never_publishes_partial_success(prepared):
    from tests.test_semantic_catalog_search import Encoder

    module, options = prepared
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(reject_trims=True), max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "needs_more_evidence"
    assert not list(options["directory"].glob("preview-*.edit_plan.json"))




def test_replan_cannot_remove_required_voice_or_ending(prepared):
    from tests.test_semantic_catalog_search import Encoder

    module, options = prepared
    with pytest.raises(ValueError, match="cue|voice|anchor"):
        module.build_dialogue_timing_review(
            **options,
            provider=JointProvider(reject_trims=True, drop_ending_on_replan=True),
            max_model_requests=8,
            encoder=Encoder(),
        )


def test_previous_timing_policy_cannot_resume_as_soft_region(prepared):
    import json

    from tests.test_semantic_catalog_search import Encoder

    module, options = prepared
    provider = JointProvider()
    result = module.build_dialogue_timing_review(
        **options, provider=provider, max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    state_path = options["directory"] / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["identity"]["timing_policy"] == "joint-source-voice-v4-source-sync"
    state["identity"].pop("timing_policy")
    state_path.write_text(json.dumps(state), encoding="utf-8")
    calls = len(provider.requests)
    with pytest.raises(ValueError, match="input or catalog identity changed"):
        module.build_dialogue_timing_review(
            **options, provider=provider, max_model_requests=0, encoder=Encoder()
        )
    assert len(provider.requests) == calls


def test_voice_outline_request_advertises_visual_search_limits(prepared):
    from tests.test_semantic_catalog_search import Encoder

    module, options = prepared

    class InspectingProvider(JointProvider):
        def generate(self, request, repair_hint=None):
            if request.response_schema.__name__ == "DialogueVisualOutline":
                assert "at most 16 simple English search terms" in request.system_prompt
                assert "each at most 64 characters" in request.system_prompt
                assert "at most 512 characters in the full query" in request.system_prompt
                assert "preferred_region is a soft audition preference" in request.system_prompt
                assert "Choose voice anchors across the full supplied music window" in request.system_prompt
                assert "prefer low source_speech shots" in request.system_prompt
                scenes = request.storyboard["scenes"]
                assert scenes and all(0 <= s["source_speech"] <= 1 for s in scenes)
            return super().generate(request, repair_hint)

    provider = InspectingProvider()
    result = module.build_dialogue_timing_review(
        **options, provider=provider, max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    assert any(r.response_schema.__name__ == "DialogueVisualOutline" for r in provider.requests)


def test_words_move_cuts_under_voice_out_of_word_cores():
    plain = joint(region=(11, 18))
    cue = plain["voices"][0]
    shift = cue["timeline_start"] - cue["source_start"]
    under = [b for b in plain["boundaries"][1:-1] if cue["timeline_start"] < b < cue["timeline_end"]]
    assert under
    words = []
    for b in under:
        src = b - shift
        words += [(src - 0.3, src + 0.3, "word"), (src + 0.35, src + 0.6, "end.")]
    words.sort()
    result = joint(region=(11, 18), words_by_cue={cue["cue_id"]: words})
    cores = [(s + shift + 0.04, e + shift - 0.04) for s, e, _ in words]
    assert result["voices"] == plain["voices"]
    assert not any(a < b < c for b in result["boundaries"][1:-1] for a, c in cores)


def test_capacity_guidance_counts_one_shot_per_need(tmp_path):
    import json

    from clipflow.application.editing.preflight import capacity_guidance

    retrieval = tmp_path / "retrieved.json"
    parts = [dict(candidates=[dict(shot_id="a"), dict(shot_id="b")]), dict(candidates=[dict(shot_id="c")])]
    retrieval.write_text(json.dumps(dict(target_duration=10.0, parts=parts)), encoding="utf-8")
    capacity = dict(status="insufficient_capacity", capacities=dict(a=2.0, b=1.5, c=0.5))

    guidance = capacity_guidance(retrieval, capacity)
    # Two needs can show at most 2.0 + 0.5 s; one more 1.5 s shot needs 6 more needs for 10 s.
    assert guidance["best_shot_seconds_per_need"] == [2.0, 0.5]
    assert guidance["optimistic_total_seconds"] == 2.5 and guidance["missing_seconds"] == 7.5
    assert guidance["typical_shot_seconds"] == 2.0 and guidance["suggested_min_needs"] == 6
    assert guidance["retrieved_usable_seconds"] == 3.5


def test_failed_capacity_preflight_sends_guidance_to_the_next_outline(prepared, monkeypatch):
    import json
    from pathlib import Path

    from tests.test_semantic_catalog_search import Encoder

    module, options = prepared
    real = module._capacity_preflight
    calls = []

    def first_infeasible(retrieved, database, output, **kw):
        real(retrieved, database, output, **kw)
        calls.append(output)
        if len(calls) == 1:
            data = json.loads(Path(output).read_text(encoding="utf-8"))
            data.update(status="insufficient_capacity", proposals=[])
            Path(output).unlink()
            Path(output).write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setattr(module, "_capacity_preflight", first_infeasible)

    class SnapshotProvider(JointProvider):
        def generate(self, request, repair_hint=None):
            if request.response_schema.__name__ == "DialogueVisualOutline":
                # The live feedback list grows after dispatch; keep what this request saw.
                seen.append(json.loads(json.dumps(request.storyboard["feedback"])))
            return super().generate(request, repair_hint)

    seen: list = []
    module.build_dialogue_timing_review(
        **options, provider=SnapshotProvider(), max_model_requests=8, encoder=Encoder()
    )

    assert len(seen) == 2 and seen[0] == []
    (feedback,) = seen[1]
    assert feedback["stage"] == "capacity"
    assert feedback["guidance"]["rule"].startswith("Each visual need becomes exactly one distinct shot")
    assert feedback["guidance"]["need_count"] == 3


SYNC_WORDS = {"long": [(101.0, 101.8, "Run"), (101.8, 102.2, "now."), (102.6, 104.0, "Hide")]}


def test_line_opens_on_its_own_shot_at_the_voice_offset_then_cuts_away_on_a_beat():
    result = joint(
        options=[voice(start=101, end=104)],
        region=(12, 18),
        words_by_cue=SYNC_WORDS,
        source_shots={"before": (95.0, 100.8), "own": (100.8, 103.6)},
    )
    assert result["voices"][0]["timeline_start"] == 12
    assert [s["kind"] for s in result["slots"]] == ["part", "sync", "part", "part"]
    sync, clip = result["slots"][1], result["placements"][1]
    assert (sync["shot_id"], sync["phrase_rule"]) == ("own", "pause")
    # Cut-in on the beat at the voice start, cut-out on the first beat after "now." outside "Hide".
    assert (clip["timeline_start"], clip["timeline_end"]) == pytest.approx((12.0, 13.5))
    assert (clip["source_start"], clip["source_end"]) == pytest.approx((101.0, 102.5))
    assert result["boundaries"][0] == 10 and result["boundaries"][-1] == 18


def test_own_shot_too_short_for_a_sync_keeps_the_voice_over_plan():
    result = joint(
        options=[voice(start=101, end=104)],
        region=(12, 18),
        words_by_cue=SYNC_WORDS,
        source_shots={"own": (101.0, 101.3)},
    )
    assert [s["kind"] for s in result["slots"]] == ["part", "part", "part"]
