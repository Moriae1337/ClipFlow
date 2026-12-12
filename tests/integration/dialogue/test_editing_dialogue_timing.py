"""Joint voice and visual placement preserves complete original speech obligations."""

from pathlib import Path

import pytest
from tests.helpers.catalog_fixtures import library as library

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
    assert cue["timeline_start"] == result["placements"][0]["timeline_start"]
    assert cue["timeline_end"] - cue["timeline_start"] == 6
    assert (
        result["placements"][0]["timeline_start"]
        <= cue["timeline_start"]
        < result["placements"][0]["timeline_end"]
    )
    assert cue["timeline_end"] > result["placements"][2]["timeline_start"]
    assert result["boundaries"][0] == 10 and result["boundaries"][-1] == 18


def test_voice_starts_where_its_anchored_part_lands():
    safe = [[(i * 5, i * 5 + 5)] for i in range(3)]
    result = joint(spans=safe, anchors=[1], options=[voice(end=4)])
    part = result["placements"][1]
    assert part["timeline_start"] == result["voices"][0]["timeline_start"] < part["timeline_end"]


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


def test_anchored_part_has_priority_over_preferred_region():
    result = joint(
        options=[voice(end=2)],
        spans=[[(i * 5, i * 5 + 5)] for i in range(3)],
        region=(14, 15),
    )
    cue = result["voices"][0]
    assert cue["timeline_start"] == result["placements"][0]["timeline_start"] == 10
    assert cue["timeline_end"] == 11


def test_late_anchors_are_found_without_exhausting_the_search():
    # Live 1310a169: five lines anchored near the end; packing them early spent 512 failing leaves.
    late = MusicAnalysis(
        file_path="music.wav",
        duration=80,
        bpm=120,
        best_start=10,
        best_end=70,
        beats=[BeatPoint(time=10 + i * 0.5) for i in range(121)],
    )
    from clipflow.dialogue.story.joint_timing import time_dialogue_sequence

    result = time_dialogue_sequence(
        late,
        [[(i * 10, i * 10 + 3.5)] for i in range(24)],
        [voice("a", 1, 8), voice("b", 20, 22), voice("c", 30, 31.5), voice("d", 40, 43), voice("e", 50, 55)],
        [2, 15, 17, 19, 20],
        region=(10, 40),
        max_nodes=20,
    )
    for part, cue in zip([2, 15, 17, 19, 20], result["voices"]):
        placed = result["placements"][part]
        assert placed["timeline_start"] <= cue["timeline_start"] < placed["timeline_end"]


def test_a_line_whose_shots_cannot_hold_it_is_named_at_once():
    # Live c64e68e7: the last line opened on part 13 of 15, whose shots held 3.3 s for 6.7 s of voice.
    music = MusicAnalysis(
        file_path="music.wav", duration=40, bpm=120, best_start=0, best_end=30,
        beats=[BeatPoint(time=i * 0.5) for i in range(61)],
    )
    from clipflow.dialogue.story.joint_timing import time_dialogue_sequence

    spans = [[(i * 10, i * 10 + 3.5)] for i in range(13)] + [[(200, 201)], [(210, 212)]]
    with pytest.raises(ValueError, match=r"Cue b opens on part 13: the shots from there hold 3.0 s .* runs 6.0 s"):
        time_dialogue_sequence(music, spans, [voice("a", 1, 3), voice("b", 300, 306)], [1, 13], region=(0, 30))


def test_a_line_anchored_before_the_previous_line_can_end_is_named_at_once():
    # Live 26092e2e: a 10.4 s line on part 0, the next on part 2; parts 0-2 held 10.3 s.
    music = MusicAnalysis(
        file_path="music.wav", duration=40, bpm=120, best_start=0, best_end=30,
        beats=[BeatPoint(time=i * 0.5) for i in range(61)],
    )
    from clipflow.dialogue.story.joint_timing import time_dialogue_sequence

    spans = [[(i * 10, i * 10 + 3)] for i in range(10)]
    with pytest.raises(ValueError, match=r"Cue b opens on part 2, .* runs 10.2 s while parts 0-2 hold 9.0 s"):
        time_dialogue_sequence(music, spans, [voice("a", 1, 11), voice("b", 100, 101)], [0, 2], region=(0, 30))


def test_a_line_anchored_too_early_moves_to_the_first_part_that_holds_the_voice_before_it():
    # Live 2b3b ch0: parts 6-10 held 8.4 s for 8.5 s of voice; the fast edit had no second plan.
    music = MusicAnalysis(
        file_path="music.wav", duration=40, bpm=120, best_start=0, best_end=30,
        beats=[BeatPoint(time=i * 0.5) for i in range(61)],
    )
    from clipflow.dialogue.story.joint_timing import time_dialogue_sequence

    spans = [[(i * 10, i * 10 + 3)] for i in range(12)]
    lines = [voice("a", 1, 11), voice("b", 100, 101)]
    phrase = [dict(cue_id="b", offset=0.5, part_index=3)]
    result = time_dialogue_sequence(music, spans, lines, [0, 2], region=(0, 30), nudge_anchors=True,
                                    phrase_anchors=phrase)
    assert result["anchor_moves"] == [dict(cue_id="b", from_part=2, to_part=3)]
    part = result["placements"][3]
    assert part["timeline_start"] <= result["voices"][1]["timeline_start"] < part["timeline_end"]
    assert not result.get("phrase_anchors")  # its phrase part no longer follows the opening
    with pytest.raises(ValueError, match="Cue b opens on part 2"):
        time_dialogue_sequence(music, spans, lines, [0, 2], region=(0, 30))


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


def test_shots_too_tight_for_music_events_are_timed_with_a_few_off_beat_cuts():
    # Live ea8b05e2: the shots held 1.25 s spare and no on-beat timing existed, so every leaf failed.
    sparse = MusicAnalysis(
        file_path="music.wav", duration=30, bpm=30, best_start=10, best_end=18,
        beats=[BeatPoint(time=10 + i * 2) for i in range(5)],
    )
    from clipflow.dialogue.story.joint_timing import time_dialogue_sequence
    from clipflow.planning import time_ordered_sequence

    spans = [[(i * 10, i * 10 + 2.8)] for i in range(3)]
    with pytest.raises(ValueError):
        time_ordered_sequence(sparse, spans, duration=8, fixed_start=10)
    result = time_dialogue_sequence(sparse, spans, [voice(end=4)], [0], region=(10, 18))
    assert result["offbeat_fallback"] is True
    assert result["boundaries"][0] == 10 and result["boundaries"][-1] == 18
    assert all(p["timeline_end"] - p["timeline_start"] <= 2.8 for p in result["placements"])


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

    from tests.integration.dialogue.test_dialogue_music_fit import Provider, story_review, wav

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
    # Phrase anchors move parts in time; fixtures built on today's placements leave them out.
    show_phrases = False

    def __init__(self, reject_trims=False, drop_ending_on_replan=False, uncertain_trim=None, refuse_assembly=False):
        self.requests, self.reject_trims, self.drop = [], reject_trims, drop_ending_on_replan
        self.uncertain_trim, self.refuse_assembly = uncertain_trim, refuse_assembly

    def generate(self, request, repair_hint=None):
        import json

        self.requests.append(request)
        kind, data = request.response_schema.__name__, request.storyboard
        if kind == "VoiceOutline":
            # Opting into the synced opening, as the outline now decides per line.
            starts = [] if self.drop and data.get("feedback") else [
                dict(cue_id=v["cue_id"], sync_until_text=v["text"]) for v in data["voice_script"]
            ]
            return json.dumps(
                dict(
                    status="ready",
                    summary="Supported portrait with complete voice",
                    focus=["Blond man"],
                    chapters=[
                        dict(
                            purpose="Show the portrait",
                            duration_budget_seconds=4.5,
                            needs=[
                                dict(
                                    purpose="Show the man",
                                    visual_query="Blond man raises hand",
                                    supporting_shot_ids=[s["shot_id"]],
                                    voice_starts=starts if i == 0 else [],
                                    # Each later need shows the next phrase of every cue that has one.
                                    phrase_starts=[
                                        dict(cue_id=v["cue_id"], phrase_index=i)
                                        for v in data["voice_script"]
                                        if self.show_phrases and 0 < i < len(v.get("phrases") or [])
                                    ],
                                )
                                for i, s in enumerate(data["scenes"][:3])
                            ],
                        )
                    ],
                )
            )
        if kind == "SearchVerification":
            return json.dumps(
                dict(
                    decisions=[
                        dict(p, seen=f"Frames of scene {p['scene_id']}", verdict="confirmed",
                             reason=f"Visible subject in scene {p['scene_id']}")
                        for p in data["pairs"]
                    ]
                )
            )
        if kind == "AssemblyDecision" and self.refuse_assembly:
            return json.dumps(dict(status="insufficient_context", proposal_index=None, summary="No fit", reasons=[]))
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
                            verdict="rejected" if self.reject_trims
                            else "uncertain" if i == self.uncertain_trim else "supported",
                            reason="Required context is not established"
                            if self.reject_trims or i == self.uncertain_trim
                            else "Actual trim shows the needed context",
                        )
                        for i in range(len(data["parts"]))
                    ]
                )
            )
        raise AssertionError(kind)


def test_full_catalog_preview_retains_script_and_resumes_without_calls(prepared):
    import json
    from pathlib import Path

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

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


def test_a_voiced_chapter_outline_reads_the_chapter_theme_instead_of_the_story_brief(prepared):
    # Live 000d: the song brief stood in for the chapter, so user corrections never reached the outline.
    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    provider = JointProvider()
    theme = "Ichigo faces Byakuya.\nUser correction: more of the sword clash"
    module.build_dialogue_timing_review(
        **options, provider=provider, max_model_requests=8, encoder=Encoder(), chapter_theme=theme
    )
    outline = next(r for r in provider.requests if r.response_schema.__name__ == "VoiceOutline")
    assert outline.storyboard["theme"] == theme


def test_a_fast_voiced_chapter_asks_only_for_its_outline_and_the_mouth_audit(prepared):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    provider = JointProvider()
    result = module.build_dialogue_timing_review(
        **options, provider=provider, max_model_requests=8, encoder=Encoder(), trust_outline=True
    )
    assert result["status"] == "review_ready"
    # The trim audit stays: it is the one look at the cut shots that catches talking mouths.
    assert [r.response_schema.__name__ for r in provider.requests] == ["VoiceOutline", "DialogueTrimAudit"]
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert not report.get("draft") and len(report["shots"]) == 3 and len(report["voices"]) == 1


def test_a_fast_chapter_short_on_cited_shots_widens_its_needs_with_search_hits(prepared, monkeypatch):
    # Live 0c9d: one cited shot per need left 3 of 4 fast chapters 0.1-0.7 s short; all became drafts.
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    real, calls = module.assemble_outline, []

    def short_on_cited(retrieved, catalog, *, output_path, verdicts=("confirmed",), **kwargs):
        calls.append(tuple(verdicts))
        if tuple(verdicts) == ("confirmed",):
            Path(output_path).write_text(json.dumps(dict(status="insufficient_capacity", max_distinct_capacity=1.0)))
            return dict(status="insufficient_capacity")
        return real(retrieved, catalog, output_path=output_path, verdicts=verdicts, **kwargs)

    monkeypatch.setattr(module, "assemble_outline", short_on_cited)
    provider = JointProvider()
    result = module.build_dialogue_timing_review(
        **options, provider=provider, max_model_requests=8, encoder=Encoder(), trust_outline=True
    )
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert calls == [("confirmed",), ("confirmed", "not_checked")]
    assert [r.response_schema.__name__ for r in provider.requests] == ["VoiceOutline", "DialogueTrimAudit"]
    assert result["status"] == "review_ready" and not report.get("draft") and len(report["voices"]) == 1


def test_a_last_normal_plan_short_on_confirmed_shots_widens_before_the_line_draft(prepared, monkeypatch):
    # Live 0c9d: the line draft dropped the outline; its own scenes showed other people talking.
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    real, calls = module.assemble_outline, []

    def short_on_confirmed(retrieved, catalog, *, output_path, verdicts=("confirmed",), **kwargs):
        calls.append(tuple(verdicts))
        if tuple(verdicts) == ("confirmed",):
            Path(output_path).write_text(json.dumps(dict(status="insufficient_capacity", max_distinct_capacity=1.0)))
            return dict(status="insufficient_capacity")
        return real(retrieved, catalog, output_path=output_path, verdicts=verdicts, **kwargs)

    monkeypatch.setattr(module, "assemble_outline", short_on_confirmed)
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(), max_model_requests=12, encoder=Encoder(), plan_attempts=2
    )
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    # The first plan is replanned as before; only the last one widens, and rejected shots stay out.
    assert calls == [("confirmed",), ("confirmed",), ("confirmed", "uncertain", "not_checked")]
    assert result["status"] == "review_ready" and not report.get("draft")


def test_a_refused_assembly_hands_over_a_draft_over_the_lines_own_scene(prepared):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(refuse_assembly=True), max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["draft"]["reason"].startswith("Draft:")
    assert "assembly" in report["draft"]["failed_stages"]
    assert len(report["review_parts"]) == len(report["shots"]) >= 1
    assert report["voices"][0]["text"] == "I thought... I could not fight again."


def test_an_outline_that_calls_the_shots_insufficient_ends_in_a_draft(prepared, monkeypatch):
    # Live cd90a8b2, 8dcbb919: the model called the shots insufficient and the edit stopped.
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared

    class Refusing(JointProvider):
        def generate(self, request, repair_hint=None):
            if request.response_schema.__name__ == "VoiceOutline":
                self.requests.append(request)
                return json.dumps(dict(status="insufficient_context", summary="Not enough shots", chapters=[]))
            return super().generate(request, repair_hint)

    # No outline got as far as retrieval, so the fixture's shots were never inspected: use them whole.
    monkeypatch.setattr(module, "cached_safe_spans", lambda candidates, *a, **k: {
        str(i): [(c.source_start, c.source_end)] for i, c in enumerate(candidates)})
    provider = Refusing()
    result = module.build_dialogue_timing_review(**options, provider=provider, max_model_requests=8, encoder=Encoder())
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    outlines = [r for r in provider.requests if r.response_schema.__name__ == "VoiceOutline"]
    assert result["status"] == "review_ready" and report["draft"]["reason"].startswith("Draft:")
    assert len(outlines) == 3 and outlines[1].storyboard["feedback"][0]["stage"] == "outline"


def test_a_line_that_fits_no_footage_leaves_a_music_draft_that_names_it(prepared, monkeypatch):
    # Live e9bf737e, 11cc81fa: even the draft could not place every line and the user got nothing.
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared

    def never(*args, **kwargs):
        raise ValueError("No complete joint voice/visual timing is feasible")

    monkeypatch.setattr(module, "time_dialogue_sequence", never)
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(refuse_assembly=True), max_model_requests=8, encoder=Encoder()
    )
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert result["status"] == "review_ready" and report["voices"] == []
    assert report["plan"]["dialogue_overlays"] == [] and report["plan"]["clips"]
    assert [d["text"] for d in report["draft"]["dropped_lines"]] == ["I thought... I could not fight again."]
    assert "did not fit the footage: I thought..." in report["draft"]["reason"]


def test_draft_mutes_other_lines_shots_and_keeps_talking_ones_when_nothing_quiet_fits(prepared, monkeypatch):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    asked = []

    def nothing_quiet(spans, speech, min_hold):
        asked.append(spans)
        return []

    monkeypatch.setattr(module, "quiet_spans", nothing_quiet)
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(refuse_assembly=True), max_model_requests=8, encoder=Encoder()
    )
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert asked and report["draft"]["reason"].startswith("Draft:")


def test_draft_gives_back_whole_only_the_shots_without_a_quiet_piece(prepared, monkeypatch):
    # Live 0c9d ch2: when quiet pieces did not time, every shot came back whole and 5 showed speech.
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    turn, timed, real = [0], [], module.time_dialogue_sequence

    def every_other_quiet(spans, speech, min_hold):
        turn[0] += 1
        return [(a, a + 1.0) for a, b in spans if b - a > 1.0] if turn[0] % 2 else []

    def first_fails(music, spans, *args, **kwargs):
        timed.append([list(s) for s in spans])
        if len(timed) == 1:
            raise ValueError("quiet pieces do not time")
        return real(music, spans, *args, **kwargs)

    monkeypatch.setattr(module, "quiet_spans", every_other_quiet)
    monkeypatch.setattr(module, "time_dialogue_sequence", first_fails)
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(refuse_assembly=True), max_model_requests=8, encoder=Encoder()
    )
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    quiet, mixed = timed[0], timed[1]
    assert report["draft"]["reason"].startswith("Draft:")
    # The quiet pieces stay as they were; the shots that had none come back whole beside them.
    assert len(mixed) > len(quiet) and all(s in mixed for s in quiet)


def test_rejected_trims_keep_the_beat_cut_plan_marked_for_review(prepared):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    provider = JointProvider(reject_trims=True)
    result = module.build_dialogue_timing_review(**options, provider=provider, max_model_requests=8, encoder=Encoder())
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert "draft" not in report
    assert {p["reason"] for p in report["review_parts"]} == {"Required context is not established"}
    # Every alternative reuses the rejected shots, so each revision audits its trims only once.
    audits = [r for r in provider.requests if r.response_schema.__name__ == "DialogueTrimAudit"]
    assert len(audits) <= 3


def test_an_uncertain_trim_keeps_the_edit_and_is_marked_for_review(prepared):
    import json
    from pathlib import Path

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(uncertain_trim=1), max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["review_parts"] == [dict(part_index=1, reason="Required context is not established")]


class ExtraChapterOnce(JointProvider):
    """First returns one chapter too many, as live job ddfd5077 did; fixes it when told why."""

    def generate(self, request, repair_hint=None):
        import json

        answer = super().generate(request, repair_hint)
        if request.response_schema.__name__ != "VoiceOutline":
            return answer
        self.outline_hints = getattr(self, "outline_hints", []) + [repair_hint]
        data = json.loads(answer)
        if repair_hint is None:
            data["chapters"] *= 2
        return json.dumps(data)


def test_a_wrong_chapter_count_is_asked_once_more(prepared):
    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    provider = ExtraChapterOnce()
    result = module.build_dialogue_timing_review(
        **options, provider=provider, max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    assert provider.outline_hints[0] is None
    assert "Return exactly 1 chapters" in provider.outline_hints[1]


def test_replan_cannot_remove_required_voice_or_ending(prepared):
    from tests.integration.catalog.test_semantic_catalog_search import Encoder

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

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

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
    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared

    class InspectingProvider(JointProvider):
        def generate(self, request, repair_hint=None):
            if request.response_schema.__name__ == "VoiceOutline":
                assert "at most 16 simple English search terms" in request.system_prompt
                assert "each at most 64 characters" in request.system_prompt
                assert "at most 512 characters in the full query" in request.system_prompt
                assert "preferred_region is a soft audition preference" in request.system_prompt
                assert "hears them as one thought" in request.system_prompt
                assert "own_scene_of shots usually ground a line" in request.system_prompt
                assert "The story must not stop before the edit ends" in request.system_prompt
                assert "Prefer moving shots" in request.system_prompt
                # Live 96d7af19: the outline sees the same beat grid as a song chapter.
                assert request.storyboard["music"]["needs_for_cuts_on_beats"]
                scenes = request.storyboard["scenes"]
                assert scenes and all(0 <= s["source_speech"] <= 1 for s in scenes)
                assert all(isinstance(s["own_scene_of"], list) for s in scenes)
            return super().generate(request, repair_hint)

    provider = InspectingProvider()
    result = module.build_dialogue_timing_review(
        **options, provider=provider, max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    assert any(r.response_schema.__name__ == "VoiceOutline" for r in provider.requests)


def test_words_under_a_voice_do_not_pull_cuts_off_the_beat():
    # Live cf04: word gaps beat the music under every line; the picture may cut mid-word.
    plain = joint(region=(11, 18))
    cue = plain["voices"][0]
    shift = cue["timeline_start"] - cue["source_start"]
    words = sorted((b - shift - 0.3, b - shift + 0.3, "word") for b in plain["boundaries"][1:-1]
                   if cue["timeline_start"] < b < cue["timeline_end"])
    assert words
    result = joint(region=(11, 18), words_by_cue={cue["cue_id"]: words})
    assert result["voices"] == plain["voices"]
    assert result["boundaries"] == plain["boundaries"]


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


def test_a_chapter_whose_shots_cannot_fill_its_budget_is_named(tmp_path):
    import json

    from clipflow.application.editing.preflight import short_chapters, spare_chapters

    retrieval = tmp_path / "retrieved.json"
    chapters = [dict(purpose="talk", duration_budget_seconds=4.0), dict(purpose="fight", duration_budget_seconds=6.5)]
    parts = [dict(chapter_index=0, candidates=[dict(shot_id="a")]), dict(chapter_index=0, candidates=[dict(shot_id="b")]),
             dict(chapter_index=1, candidates=[dict(shot_id="b"), dict(shot_id="c")])]
    retrieval.write_text(json.dumps(dict(chapters=chapters, parts=parts)), encoding="utf-8")
    # Plenty in total (28 s for 10.5 s), but the fight need's longest shot holds only 3.2 s.
    capacity = dict(status="feasible", capacities=dict(a=25.0, b=3.0, c=3.2))

    (short,) = short_chapters(retrieval, capacity)
    assert short["chapter_index"] == 1 and short["longest_seconds_its_needs_hold"] == 3.2
    # Live 5a6bcc65: the fix names this chapter's own gap, counted in typical shots (3.2 s here).
    assert short["needs"] == 1 and short["missing_seconds"] == 3.3
    assert short["fix"].startswith("Add at least 2 needs to this chapter, or lower its budget to 3.2 s")
    assert spare_chapters(retrieval, capacity) == [dict(chapter_index=0, budget_seconds=4.0, spare_seconds=24.0)]


def test_moving_time_is_not_offered_when_other_chapters_lack_the_spare(tmp_path):
    """Live dbb56a49: 4.6 s short with 1.1 s spare; the model moved 17 s into a chapter and lost a revision."""
    import json

    from clipflow.application.editing.preflight import short_chapters, whole_edit_shortfall

    retrieval = tmp_path / "retrieved.json"
    chapters = [dict(purpose="talk", duration_budget_seconds=10.0), dict(purpose="fight", duration_budget_seconds=10.0)]
    parts = [dict(chapter_index=0, candidates=[dict(shot_id="a")]), dict(chapter_index=1, candidates=[dict(shot_id="b")])]
    retrieval.write_text(json.dumps(dict(chapters=chapters, parts=parts)), encoding="utf-8")
    capacity = dict(status="insufficient_capacity", capacities=dict(a=10.5, b=5.4), max_distinct_capacity=15.9)

    (short,) = short_chapters(retrieval, capacity)
    assert "lower its budget" not in short["fix"]
    assert short["fix"].endswith("other chapters have only 0.5 s spare, so moving time cannot close this gap.")
    gap = whole_edit_shortfall(retrieval, capacity)
    assert gap["budget_seconds"] == 20.0 and gap["held_seconds"] == 15.9
    assert gap["fix"].startswith("All chapters together hold 15.9 s of distinct footage for a 20.0 s edit")
    capacity["capacities"]["a"] = 30.0
    assert whole_edit_shortfall(retrieval, dict(capacity, max_distinct_capacity=35.4)) is None
    # Live 24666a35: needs sharing shots leave no distinct assignment (None), which crashed the job.
    shared = whole_edit_shortfall(retrieval, dict(capacity, max_distinct_capacity=None))
    assert shared["fix"].startswith("Several needs share the same candidate shots")
    assert whole_edit_shortfall(retrieval, dict(capacity, status="feasible", max_distinct_capacity=None)) is None


def test_failed_capacity_preflight_sends_guidance_to_the_next_outline(prepared, monkeypatch):
    import json
    from pathlib import Path

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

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
            if request.response_schema.__name__ == "VoiceOutline":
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


def test_a_short_chapter_sends_the_outline_back_before_verification(prepared, monkeypatch):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    short = [dict(chapter_index=0, purpose="fight", budget_seconds=6.5, longest_seconds_its_needs_hold=3.2)]
    calls = []
    monkeypatch.setattr(module, "short_chapters", lambda *a: (calls.append(1), short if len(calls) == 1 else [])[1])
    spare = [dict(chapter_index=1, budget_seconds=10.0, spare_seconds=13.78)]
    monkeypatch.setattr(module, "spare_chapters", lambda *a: spare)
    gap = dict(budget_seconds=40.0, held_seconds=28.7, fix="All chapters together hold 28.7 s ...")
    monkeypatch.setattr(module, "whole_edit_shortfall", lambda *a: gap)

    class SnapshotProvider(JointProvider):
        def generate(self, request, repair_hint=None):
            if request.response_schema.__name__ == "VoiceOutline":
                seen.append(json.loads(json.dumps(request.storyboard["feedback"])))
            return super().generate(request, repair_hint)

    seen: list = []
    module.build_dialogue_timing_review(
        **options, provider=SnapshotProvider(), max_model_requests=8, encoder=Encoder()
    )

    assert len(seen) == 2 and seen[0] == []
    (feedback,) = seen[1]
    assert feedback["stage"] == "capacity"
    assert feedback["details"] == dict(
        status="chapters_too_short", chapters=short, spare_chapters=spare, whole_edit=gap
    )
    # The outline-wide sums contradicted the short chapters (0 s missing), so they stay out.
    assert "guidance" not in feedback



def test_a_check_that_rejects_the_outline_picks_needs_no_third_outline(prepared, monkeypatch):
    """Live cf04: the outline's own picks stay when a check rejects them, so no outline is spent on it."""
    import json
    from pathlib import Path

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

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

    class RejectFirstChecks(JointProvider):
        checks = 0

        def generate(self, request, repair_hint=None):
            kind = request.response_schema.__name__
            if kind == "VoiceOutline":
                seen.append(json.loads(json.dumps(request.storyboard["feedback"])))
                if any(f["stage"] == "retrieval" for f in request.storyboard["feedback"]):
                    # A rewritten outline asks for the shots differently, so checks are not cached.
                    return super().generate(request, repair_hint).replace("raises hand", "lifts hand")
            if kind == "SearchVerification":
                self.checks += 1
                if self.checks == 1:
                    pairs = request.storyboard["pairs"]
                    return json.dumps(
                        dict(decisions=[dict(p, seen="Sampled frames", verdict="rejected", reason="Wrong subject") for p in pairs])
                    )
            return super().generate(request, repair_hint)

    seen: list = []
    result = module.build_dialogue_timing_review(
        **options, provider=RejectFirstChecks(), max_model_requests=12, encoder=Encoder()
    )

    assert result["status"] == "review_ready"
    # The first outline failed on capacity; the second keeps its picks despite the rejecting check.
    assert len(seen) == 2
    assert not any(f["stage"] == "retrieval" for f in seen[1])

SYNC_WORDS = {"long": [(101.0, 101.8, "Run"), (101.8, 102.2, "now."), (102.6, 104.0, "Hide")]}


def test_line_opens_on_its_own_shot_at_the_voice_offset_then_cuts_away_on_a_beat():
    result = joint(
        options=[voice(start=101, end=104)],
        region=(12, 18),
        words_by_cue=SYNC_WORDS,
        source_shots={"before": (95.0, 100.8), "own": (100.8, 103.6)},
    )
    assert result["voices"][0]["timeline_start"] == 11
    assert [s["kind"] for s in result["slots"]] == ["part", "sync", "part", "part"]
    sync, clip = result["slots"][1], result["placements"][1]
    assert (sync["shot_id"], sync["phrase_rule"]) == ("own", "pause")
    # Cut-in on the beat at the voice start, cut-out on the first beat after "now." outside "Hide".
    assert (clip["timeline_start"], clip["timeline_end"]) == pytest.approx((11.0, 12.5))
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


def test_dialogue_uses_the_song_shortest_cut(prepared, monkeypatch):
    from clipflow.planning import CUT_MIN_HOLD_SECONDS
    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    seen = {}
    real = module.assemble_outline
    monkeypatch.setattr(module, "assemble_outline", lambda *a, **kw: seen.update(kw) or real(*a, **kw))
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(), max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    assert seen["min_hold"] == CUT_MIN_HOLD_SECONDS == 0.5


def test_a_line_without_a_sync_mark_stays_voice_over():
    """The outline decides per line: no sync_until_text means no synced opening."""
    result = joint(
        options=[voice(start=101, end=104)],
        region=(12, 18),
        words_by_cue=SYNC_WORDS,
        source_shots={"before": (95.0, 100.8), "own": (100.8, 103.6)},
        sync_marks={},
    )
    assert [s["kind"] for s in result["slots"]] == ["part", "part", "part"]


def test_dialogue_search_ranks_talking_shots_lower_without_dropping_them(prepared, monkeypatch):
    from clipflow.application.editing import retrieval
    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    seen = []
    original = retrieval.hybrid_search

    def spy(*args, **kwargs):
        if kwargs["min_similarity"] >= 0:  # the outline's own picks are looked up without ranking
            seen.append(kwargs.get("demote"))
        return original(*args, **kwargs)

    monkeypatch.setattr(retrieval, "hybrid_search", spy)
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(), max_model_requests=8, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    # Other speech counts against a shot, a script line's own moment for it: shares run from -1 to 1.
    assert seen and all(d and all(-1 <= v <= 1 for v in d.values()) for d in seen)
    assert any(v < 0 for d in seen for v in d.values())


def test_draft_widens_each_line_scene_until_it_can_fill_the_edit():
    from clipflow.application.editing.dialogue_timing import draft_shots

    scenes = [dict(shot_id=str(i), source_start=i * 2.0, source_end=i * 2.0 + 2) for i in range(20)]
    script = [dict(source_start=20.5, source_end=21.0), dict(source_start=4.5, source_end=5.0)]
    ids, anchors = draft_shots(scenes, script, duration=10)
    # Line order wins over source order; each scene grows around its own speech.
    assert ids == ["8", "9", "10", "11", "12", "0", "1", "2", "3", "4"]
    assert anchors == [2, 7]


def test_draft_lines_of_one_scene_share_shots_and_keep_their_order():
    from clipflow.application.editing.dialogue_timing import draft_shots

    scenes = [dict(shot_id=str(i), source_start=i * 2.0, source_end=i * 2.0 + 2) for i in range(20)]
    script = [dict(source_start=4.5, source_end=5), dict(source_start=6.5, source_end=7), dict(source_start=1, source_end=2)]
    ids, anchors = draft_shots(scenes, script, duration=10)
    assert len(set(ids)) == len(ids) and anchors == sorted(anchors) and anchors[-1] < len(ids)


def test_quiet_spans_cut_speech_out_and_drop_pieces_too_short_for_a_cut():
    from clipflow.application.editing.dialogue_timing import quiet_spans

    assert quiet_spans([(0, 10)], [(2, 3), (3.2, 6), (9.8, 12)], 0.5) == [(0, 2), (6, 9.8)]
    assert quiet_spans([(0, 1)], [(0.2, 0.9)], 0.5) == []
    assert quiet_spans([(4, 5)], [(0, 1)], 0.5) == [(4, 5)]


def test_a_talking_shot_is_swapped_for_a_quiet_one_without_a_new_outline(prepared, monkeypatch):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    first = {}
    real_quiet = module.quiet_spans

    def talking(timing, speech):
        part = next(p for p, s in zip(timing["placements"], timing["slots"]) if s["kind"] == "part")
        first.setdefault("start", part["source_start"])
        return [0] if part["source_start"] == first["start"] else []

    def quiet(spans, speech, min_hold):
        # The first chosen shot is talking throughout; every other shot is quiet.
        return [] if any(a <= first["start"] < b for a, b in spans) else real_quiet(spans, [], min_hold)

    monkeypatch.setattr(module, "talking_under_voice", talking)
    monkeypatch.setattr(module, "quiet_spans", quiet)
    provider = JointProvider()
    result = module.build_dialogue_timing_review(**options, provider=provider, max_model_requests=8, encoder=Encoder())
    assert result["status"] == "review_ready"
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert not report.get("draft") and report["revision"] == 0
    assert report["timing"]["placements"][0]["source_start"] != first["start"]


def test_a_shot_talking_between_lines_is_swapped_for_a_quiet_one(prepared, monkeypatch):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    first = {}
    real_quiet = module.quiet_spans

    def talking(timing, speech):
        part = next(p for p, s in zip(timing["placements"], timing["slots"]) if s["kind"] == "part")
        first.setdefault("start", part["source_start"])
        return [0] if part["source_start"] == first["start"] else []

    def quiet(spans, speech, min_hold):
        return [] if any(a <= first["start"] < b for a, b in spans) else real_quiet(spans, [], min_hold)

    # Live 879b: the shot talks while no line plays; nothing under a voice talks.
    monkeypatch.setattr(module, "talking_under_voice", lambda timing, speech: [])
    monkeypatch.setattr(module, "talking_between_lines", talking)
    monkeypatch.setattr(module, "quiet_spans", quiet)
    result = module.build_dialogue_timing_review(**options, provider=JointProvider(), max_model_requests=8,
                                                 encoder=Encoder())
    assert result["status"] == "review_ready"
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["timing"]["placements"][0]["source_start"] != first["start"]


def test_a_face_talking_without_its_voice_is_rejected_unless_the_audit_saw_none():
    from clipflow.application.editing.dialogue_timing import mute_mouth_rejections

    decisions = [dict(part_index=i, verdict="supported", reason="Fits.", talking_mouth=m)
                 for i, m in enumerate(("yes", "unclear", "no", "yes"))]
    out = mute_mouth_rejections(decisions, suspects={0, 1, 2})
    # Live d167dbf2: a clear talking mouth is a fault even where the transcript has no words.
    assert [d["verdict"] for d in out] == ["rejected", "rejected", "supported", "rejected"]
    assert out[0]["reason"].startswith("A face talks on screen without its own voice.")
    assert decisions[0]["verdict"] == "supported"  # the cached audit is not changed
    # A part showing the very moment its playing voice comes from talks with its own voice.
    assert mute_mouth_rejections(decisions, suspects=set(), voiced={3})[3]["verdict"] == "supported"


def test_a_part_showing_the_source_moment_of_its_voice_is_its_own_moment():
    from clipflow.application.editing.dialogue_timing import own_moment_parts

    def part(t0, t1, s0):
        return dict(timeline_start=t0, timeline_end=t1, source_start=s0, source_end=s0 + t1 - t0)

    timing = dict(
        placements=[part(0, 2, 100), part(2, 4, 202)],
        slots=[dict(kind="part", part_index=i) for i in range(2)],
        voices=[dict(timeline_start=1, timeline_end=3, source_start=101, source_end=103)],
    )
    assert own_moment_parts(timing) == {0}


def test_a_talking_face_is_named_to_the_next_outline_and_its_shot_is_not_retried(prepared):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared

    class TalkingProvider(JointProvider):
        def generate(self, request, repair_hint=None):
            raw = super().generate(request, repair_hint)
            if request.response_schema.__name__ == "VoiceOutline":
                seen.append(json.loads(json.dumps(request.storyboard["feedback"])))
            if request.response_schema.__name__ != "DialogueTrimAudit":
                return raw
            data = json.loads(raw)
            data["decisions"][0]["talking_mouth"] = "yes"
            return json.dumps(data)

    seen: list = []
    provider = TalkingProvider()
    result = module.build_dialogue_timing_review(**options, provider=provider, max_model_requests=12, encoder=Encoder())
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    # Live d167dbf2: the feedback said "supported", so the same outline came back with the same shot.
    trims = [f for f in seen[1] if f["stage"] == "actual_trim"]
    assert trims and all(t["details"]["decisions"][0]["verdict"] == "rejected" for t in trims)
    assert "draft" not in report and report["review_parts"][0]["part_index"] == 0
    # A rejected shot never returns to its part, in this outline or the next ones.
    audits = [r for r in provider.requests if r.response_schema.__name__ == "DialogueTrimAudit"]
    first = [r.storyboard["parts"][0]["shot_id"] for r in audits]
    assert len(first) == len(set(first))


def test_speech_between_lines_is_found_and_speech_under_a_voice_is_not():
    from clipflow.application.editing.dialogue_timing import talking_between_lines

    def part(t0, t1, s0):
        return dict(timeline_start=t0, timeline_end=t1, source_start=s0, source_end=s0 + t1 - t0)

    timing = dict(
        placements=[part(0, 2, 100), part(2, 4, 200), part(4, 6, 300)],
        slots=[dict(kind="part", part_index=i) for i in range(3)],
        voices=[dict(timeline_start=2, timeline_end=4)],
    )
    speech = [(100, 102), (200, 202)]  # the first clip talks in silence, the second under the voice
    assert talking_between_lines(timing, speech) == [0]


def test_a_cue_stays_on_its_need_when_needs_are_added_before_it():
    # Live 26092e2e: after adding needs the model kept the old part numbers; code counts them now.
    import json

    from clipflow.application.editing.dialogue_timing import validate_dialogue_outline

    def need(shot, cues=()):
        return dict(purpose="Show it", visual_query="man raises hand", supporting_shot_ids=[shot],
                    voice_starts=[dict(cue_id=c) for c in cues])

    context = dict(source_id="s", analysis_id="a", theme="t", capacity={},
                   scenes=[dict(shot_id=f"shot{i}") for i in range(6)])
    script = [dict(cue_id="hello"), dict(cue_id="purple")]
    raw = json.dumps(dict(status="ready", summary="Talk, then fight", focus=["man"], chapters=[
        dict(purpose="talk", duration_budget_seconds=5, needs=[need("shot0", ["hello"]), need("shot1"), need("shot2")]),
        dict(purpose="fight", duration_budget_seconds=5, needs=[need("shot3"), need("shot4", ["purple"])]),
    ]))
    report = validate_dialogue_outline(raw, context, script, 10.0, 2)
    assert [(a["cue_id"], a["part_index"]) for a in report["voice_anchors"]] == [("hello", 0), ("purple", 4)]
    assert all("voice_starts" not in n for c in report["chapters"] for n in c["needs"])


def _phrase_outline(phrase_needs):
    import json

    def need(shot, cues=(), phrases=()):
        return dict(purpose="Show it", visual_query="man raises hand", supporting_shot_ids=[shot],
                    voice_starts=[dict(cue_id=c) for c in cues],
                    phrase_starts=[dict(cue_id="long", phrase_index=i) for i in phrases])

    needs = [need("shot0", ["long"], phrase_needs.get(0, ())), *(need(f"shot{i}", (), phrase_needs.get(i, ()))
                                                              for i in range(1, 4))]
    return json.dumps(dict(status="ready", summary="Talk", focus=["man"], chapters=[
        dict(purpose="talk", duration_budget_seconds=10, needs=needs)]))


PHRASE_CONTEXT = dict(source_id="s", analysis_id="a", theme="t", capacity={},
                      scenes=[dict(shot_id=f"shot{i}") for i in range(4)])
PHRASE_SCRIPT = [dict(cue_id="long", phrases=[dict(index=0, offset=0.0, text="That's right."),
                                              dict(index=1, offset=3.0, text="Behold my Bankai!"),
                                              dict(index=2, offset=5.0, text="Senbon Zakura.")])]


def test_a_later_phrase_anchors_the_need_on_screen_when_it_begins():
    # Live c00e ch1: a 28 s cue was anchored only at its start, so "Senbon Zakura" played over Ichigo.
    from clipflow.application.editing.dialogue_timing import unshown_phrases, validate_dialogue_outline

    report = validate_dialogue_outline(_phrase_outline({1: [1], 3: [2]}), PHRASE_CONTEXT, PHRASE_SCRIPT, 10.0, 1)
    assert [(a["phrase_index"], a["part_index"], a["offset"]) for a in report["phrase_anchors"]] == [(1, 1, 3.0), (2, 3, 5.0)]
    assert all("phrase_starts" not in n for c in report["chapters"] for n in c["needs"])
    assert unshown_phrases(PHRASE_SCRIPT, report["phrase_anchors"]) == []


@pytest.mark.parametrize("phrases", [{0: [1]}, {1: [5]}, {1: [2], 2: [1]}])
def test_a_phrase_off_its_cue_or_out_of_order_is_sent_back(phrases):
    from clipflow.application.editing.dialogue_timing import validate_dialogue_outline

    with pytest.raises(ValueError, match="listed phrase index"):
        validate_dialogue_outline(_phrase_outline(phrases), PHRASE_CONTEXT, PHRASE_SCRIPT, 10.0, 1)


def test_a_dropped_need_renumbers_phrase_anchors_and_drops_its_own():
    # A need without a shot is dropped; a phrase anchored on it goes, later ones follow their needs.
    from clipflow.application.editing.dialogue_timing import drop_unfilled_needs

    verified, outlined = fitted_needs([["a"], [], ["b"], ["c"]], [0, 0, 0, 1], anchors=[0])
    outlined["phrase_anchors"] = [dict(cue_id="line 0", phrase_index=1, part_index=1, offset=2.0),
                                  dict(cue_id="line 0", phrase_index=2, part_index=3, offset=5.0)]
    _, outline, dropped = drop_unfilled_needs(verified, outlined)
    assert dropped == [1]
    assert outline["phrase_anchors"] == [dict(cue_id="line 0", phrase_index=2, part_index=2, offset=5.0)]


def test_a_cue_with_phrases_but_no_phrase_starts_is_named_at_submit():
    from clipflow.application.editing.dialogue_timing import unshown_phrases, validate_dialogue_outline

    report = validate_dialogue_outline(_phrase_outline({}), PHRASE_CONTEXT, PHRASE_SCRIPT, 10.0, 1)
    (problem,) = unshown_phrases(PHRASE_SCRIPT, report["phrase_anchors"])
    assert problem.startswith("Cue long has 3 phrases but no phrase_starts")


def test_the_phrase_part_is_on_screen_when_the_phrase_begins():
    result = joint(phrase_anchors=[dict(cue_id="long", offset=4.5, part_index=2)])
    at = result["voices"][0]["timeline_start"] + 4.5
    part = result["placements"][2]
    assert part["timeline_start"] <= at < part["timeline_end"]
    assert result["phrase_anchors"] == [dict(cue_id="long", offset=4.5, part_index=2)]


def test_phrase_anchors_that_fit_no_timing_are_dropped_instead_of_the_plan():
    # Part 0 cannot be on screen 5.5 s into a cue that opens on it: its shot holds 4 s.
    result = joint(phrase_anchors=[dict(cue_id="long", offset=5.5, part_index=0)])
    assert result["voices"] and result["phrase_anchors"] == []


def test_a_phrase_with_no_room_is_dropped_alone_and_the_others_stay():
    # Live 0c9d ch1: 2 of 4 phrases had no room and all 4 were dropped.
    shown = dict(cue_id="long", offset=4.5, part_index=2)
    result = joint(phrase_anchors=[dict(cue_id="long", offset=5.5, part_index=0), shown])
    at = result["voices"][0]["timeline_start"] + 4.5
    part = result["placements"][2]
    assert result["phrase_anchors"] == [shown] and part["timeline_start"] <= at < part["timeline_end"]


def test_transcript_speech_under_a_line_goes_to_the_image_audit_instead_of_a_draft(prepared, monkeypatch):
    # Live 615da49d: transcript speech failed 8 of 20 fight shots and threw away the only timed plan.
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    monkeypatch.setattr(module, "talking_under_voice", lambda timing, speech: [0])
    monkeypatch.setattr(module, "quiet_spans", lambda spans, speech, min_hold: [])
    provider = JointProvider()
    result = module.build_dialogue_timing_review(**options, provider=provider, max_model_requests=12, encoder=Encoder())
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert not report.get("draft")
    assert any(r.response_schema.__name__ == "DialogueTrimAudit" for r in provider.requests)
    assert [p["part_index"] for p in report["review_parts"]] == [0]
    assert report["review_parts"][0]["reason"].startswith("A face talks on screen without its own voice.")


def test_assembly_times_shots_on_the_music_and_explains_when_none_fit(prepared, monkeypatch):
    # Live 615da49d: 40.7 s of shots for a 40 s edit passed assembly, then no beat cuts fit.
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    real, windows = module.assemble_outline, []

    def assemble(*args, **kwargs):
        windows.append(kwargs.get("music_window"))
        if len(windows) == 1:
            Path(kwargs["output_path"]).write_text(json.dumps(dict(status="timing_infeasible")), encoding="utf-8")
            return
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "assemble_outline", assemble)
    seen = []

    class SnapshotProvider(JointProvider):
        def generate(self, request, repair_hint=None):
            if request.response_schema.__name__ == "VoiceOutline":
                seen.append(json.loads(json.dumps(request.storyboard["feedback"])))
            return super().generate(request, repair_hint)

    result = module.build_dialogue_timing_review(
        **options, provider=SnapshotProvider(), max_model_requests=12, encoder=Encoder()
    )
    assert result["status"] == "review_ready"
    assert windows and all(w is not None for w in windows)
    (feedback,) = seen[1]
    assert feedback["stage"] == "assembly" and feedback["details"] == "timing_infeasible"
    assert feedback["guidance"].startswith("No confirmed shots time on the music beats")


def test_too_little_distinct_footage_names_the_seconds_in_the_next_outline_request(prepared, monkeypatch):
    # Live 4157 ch1: a bare "insufficient_capacity" came back as the same outline, word for word.
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    real, calls = module.assemble_outline, []

    def assemble(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            Path(kwargs["output_path"]).write_text(json.dumps(dict(
                status="insufficient_capacity", max_distinct_capacity=29.34, target_duration=29.66)), encoding="utf-8")
            return
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "assemble_outline", assemble)
    seen = []

    class SnapshotProvider(JointProvider):
        def generate(self, request, repair_hint=None):
            if request.response_schema.__name__ == "VoiceOutline":
                seen.append(json.loads(json.dumps(request.storyboard["feedback"])))
            return super().generate(request, repair_hint)

    module.build_dialogue_timing_review(**options, provider=SnapshotProvider(), max_model_requests=12, encoder=Encoder())
    (feedback,) = seen[1]
    assert feedback["details"] == "insufficient_capacity"
    assert feedback["guidance"].startswith("Confirmed shots, each used once, give 29.34 of 29.66 seconds.")


def test_a_draft_continues_a_lines_own_shot_after_its_synced_opening(prepared, monkeypatch):
    # Live 615da49d: the draft rewound each line's own shot right after its synced opening.
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    real, calls = module.join_own_shot_pieces, []

    def join(timing, spans, ids):
        calls.append(ids)
        repaired, _ = real(timing, spans, ids)
        return repaired, [dict(kind="own_shot_join", clip=0, seconds=1.0)]

    monkeypatch.setattr(module, "join_own_shot_pieces", join)
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(refuse_assembly=True), max_model_requests=8, encoder=Encoder()
    )
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["draft"] and calls
    assert report["timing"]["line_repairs"] == [dict(kind="own_shot_join", clip=0, seconds=1.0)]


def test_chapter_whose_cited_shots_cannot_fill_it_is_named():
    from clipflow.application.editing.preflight import chapter_supporting_shortfall

    scenes = [dict(shot_id=s, available_duration=d) for s, d in (("a", 2.0), ("b", 1.8), ("c", 0.5), ("d", 6.0))]
    # Live 2c57e3c5: one need for a 12 s chapter; a too-short shot and a shared shot add nothing.
    short = dict(duration_budget_seconds=12.0, needs=[dict(supporting_shot_ids=["a", "b", "c"])])
    shared = dict(duration_budget_seconds=3.5, needs=[dict(supporting_shot_ids=["a"]), dict(supporting_shot_ids=["a"])])
    covered = dict(duration_budget_seconds=7.5, needs=[dict(supporting_shot_ids=["a", "b"]), dict(supporting_shot_ids=["d"])])

    problems = chapter_supporting_shortfall([covered, short, shared], scenes)

    assert len(problems) == 2
    assert problems[0].startswith("Chapter 1 has a 12.0 s budget, but its 1 needs hold at most 2.0 s")
    assert problems[1].startswith("Chapter 2 has a 3.5 s budget")


def test_one_too_short_supporting_shot_does_not_zero_the_outline(tmp_path):
    import json

    from clipflow.application.editing.preflight import supporting_capacity

    snapshot = dict(shots=[dict(shot_id=s, candidate=dict(source_start=0.0, source_end=d))
                           for s, d in (("a", 2.0), ("b", 3.0), ("c", 0.75))])
    outline = tmp_path / "outline.json"

    def capacity(*cited):
        outline.write_text(json.dumps(dict(parts=[dict(supporting_shot_ids=[s]) for s in cited])), encoding="utf-8")
        return supporting_capacity(outline, snapshot)

    # Live 6616: a 0.75 s shot made the free check report 0 s and cost a blind outline retry.
    assert capacity("a", "b", "c") == pytest.approx(5.0 - 2 / 30)
    assert capacity("c") == 0.0


def test_outline_answer_check_sends_a_short_chapter_back_at_submit(prepared):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    checked = []

    class Checking(JointProvider):
        show_phrases = True

        def generate(self, request, repair_hint=None):
            raw = super().generate(request, repair_hint)
            if request.response_schema.__name__ == "VoiceOutline":
                short = json.loads(raw)
                del short["chapters"][0]["needs"][1:]
                checked.append((request.answer_check(raw), request.answer_check(json.dumps(short))))
            return raw

    module.build_dialogue_timing_review(**options, provider=Checking(), max_model_requests=8, encoder=Encoder())

    clean, rejected = checked[0]
    assert clean == []
    assert len(rejected) == 1 and "Chapter 0 has a 4.5 s budget, but its 1 needs hold at most" in rejected[0]


def test_a_talking_mouth_is_swapped_only_for_a_confirmed_shot_that_keeps_story_order():
    from clipflow.application.editing.dialogue_timing import mouth_parts, quiet_swap

    # Live b19e89d5: a screaming face played under another voice in the tunnel chapter.
    spans = [[(150.0, 152.0)], [(168.7, 173.8)], [(180.0, 184.0)]]
    assembled = dict(
        parts=[
            dict(chapter_index=2, allowed_shot_ids=["fall"]),
            dict(chapter_index=2, allowed_shot_ids=["scream", "shout"]),
            dict(chapter_index=2, allowed_shot_ids=["chest", "water", "tunnel"]),
        ],
        safe_spans=dict(
            fall=[(150.0, 152.0)], scream=[(168.7, 173.8)], shout=[(170.0, 172.0)],
            chest=[(180.0, 184.0)], water=[(74.3, 79.1)], tunnel=[(160.0, 163.0)],
        ),
    )
    ids, mouths = ["fall", "scream", "chest"], {"scream", "shout"}

    assert mouth_parts(ids, mouths) == [1]
    # "shout" also shows a mouth; "water" would jump back to the river; "tunnel" keeps the order.
    assert quiet_swap(1, ids, spans, assembled, [], mouths) == "tunnel"
    assembled["parts"][2]["allowed_shot_ids"] = ["chest", "water"]
    assert quiet_swap(1, ids, spans, assembled, [], mouths) is None


def test_a_later_outline_sees_the_shots_verified_with_a_talking_mouth(prepared):
    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared

    class Mouths(JointProvider):
        def generate(self, request, repair_hint=None):
            import json

            raw = super().generate(request, repair_hint)
            if request.response_schema.__name__ != "SearchVerification":
                return raw
            answer = json.loads(raw)
            for d in answer["decisions"]:
                d["talking_mouth"] = "yes" if d["scene_id"] == 0 else "no"
            return json.dumps(answer)

    provider = Mouths(reject_trims=True)
    module.build_dialogue_timing_review(**options, provider=provider, max_model_requests=12, encoder=Encoder())

    outlines = [r for r in provider.requests if r.response_schema.__name__ == "VoiceOutline"]
    checks = [r for r in provider.requests if r.response_schema.__name__ == "SearchVerification"]
    assert len(outlines) >= 2
    assert all("talking_mouth" not in s for s in outlines[0].storyboard["scenes"])
    marked = {s["shot_id"] for s in outlines[1].storyboard["scenes"] if s.get("talking_mouth") == "yes"}
    assert marked == {checks[0].storyboard["scenes"][0]["shot_id"]}


def test_a_need_that_rewinds_past_seen_moments_is_named():
    from clipflow.application.editing.preflight import outline_rewinds

    def outline(*starts):
        scenes = [dict(shot_id=str(t), source_start=t) for t in starts]
        needs = [dict(purpose=f"at {t}", supporting_shot_ids=[str(t)]) for t in starts]
        return [dict(needs=needs[:2]), dict(needs=needs[2:])], scenes

    # Live dce40701: water at 27.7 s after 45.9 s shows an unseen moment; 81.3 s after 108.1 s
    # rewinds past three shown moments.
    problems = outline_rewinds(*outline(0.0, 6.7, 45.9, 27.7, 84.7, 88.7, 96.1, 108.1, 81.3))
    assert len(problems) == 1
    assert problems[0].startswith("Need 8 ('at 81.3') goes back to 81.3 s, past 3 moments already shown "
                                  "(latest 96.1 s)")
    # Live b19e89d5: after the tunnel the edit went back to climbing out of the water.
    assert "goes back to 74.3 s" in outline_rewinds(*outline(150.0, 168.7, 179.7, 74.3))[0]


def test_outline_answer_check_sends_a_rewind_back_at_submit(prepared):
    import json

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    checked = []

    class Checking(JointProvider):
        def generate(self, request, repair_hint=None):
            raw = super().generate(request, repair_hint)
            if request.response_schema.__name__ == "VoiceOutline":
                start = {s["shot_id"]: s["source_start"] for s in request.storyboard["scenes"]}
                rewound = json.loads(raw)
                needs = rewound["chapters"][0]["needs"]
                needs.sort(key=lambda n: start[n["supporting_shot_ids"][0]])
                needs.append(needs.pop(0))
                checked.append(request.answer_check(json.dumps(rewound)))
            return raw

    module.build_dialogue_timing_review(**options, provider=Checking(), max_model_requests=8, encoder=Encoder())

    assert any("goes back to" in p for p in checked[0])


def test_a_draft_uses_faces_other_chapters_saw_talking_only_as_a_last_resort(prepared, monkeypatch):
    # Live b047597c: a song chapter's draft showed faces talking with no words in its transcript.
    import json
    import sqlite3

    from tests.integration.catalog.test_semantic_catalog_search import Encoder

    module, options = prepared
    with sqlite3.connect(options["catalog_path"]) as db:
        every = {row[0] for row in db.execute("select shot_id from shots")}
    asked, real = [], module.quiet_spans
    monkeypatch.setattr(module, "quiet_spans", lambda *a: asked.append(a) or real(*a))
    result = module.build_dialogue_timing_review(
        **options, provider=JointProvider(refuse_assembly=True), max_model_requests=8, encoder=Encoder(),
        known_talking=lambda: every,
    )
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    # No shot gets a quiet piece, so the draft falls back to the whole shots instead of failing.
    assert not asked and report["draft"]["reason"].startswith("Draft:")


def fitted_needs(shots, chapters, anchors):
    """A verified report and voice outline whose part i has ``shots[i]`` confirmed in chapter ``chapters[i]``."""
    needs = {}
    parts = []
    for i, (ids, c) in enumerate(zip(shots, chapters)):
        needs.setdefault(c, []).append(dict(purpose=f"need {i}"))
        parts.append(dict(part_index=i, chapter_index=c, need_index=len(needs[c]) - 1, verified_shot_ids=list(ids)))
    verified = dict(chapters=[dict(purpose=f"chapter {c}", needs=needs[c]) for c in sorted(needs)], parts=parts)
    outlined = dict(parts=[dict(purpose=f"need {i}") for i in range(len(parts))],
                    voice_anchors=[dict(cue_id=f"line {a}", part_index=a) for a in anchors])
    return verified, outlined


def test_a_need_without_a_shot_is_dropped_and_the_anchor_keeps_its_need():
    from clipflow.application.editing.dialogue_timing import drop_unfilled_needs

    verified, outlined = fitted_needs([["a"], [], ["b"], ["c"]], [0, 0, 0, 1], anchors=[2])
    report, outline, dropped = drop_unfilled_needs(verified, outlined)
    assert dropped == [1]
    assert [(p["part_index"], p["need_index"]) for p in report["parts"]] == [(0, 0), (1, 1), (2, 0)]
    assert [n["purpose"] for n in report["chapters"][0]["needs"]] == ["need 0", "need 2"]
    assert outline["voice_anchors"] == [dict(cue_id="line 2", part_index=1)]
    assert [p["purpose"] for p in outline["parts"]] == ["need 0", "need 2", "need 3"]


def test_two_needs_with_one_shared_shot_keep_the_anchor_s_need():
    from clipflow.application.editing.dialogue_timing import drop_unfilled_needs

    # Live e1131344: "the mentor's eyes widen" twice had one shot between them.
    verified, outlined = fitted_needs([["eyes"], ["x"], ["eyes"]], [0, 0, 1], anchors=[2])
    assert drop_unfilled_needs(verified, outlined)[2] == [0]


def test_an_empty_anchor_or_a_whole_chapter_is_never_dropped():
    from clipflow.application.editing.dialogue_timing import drop_unfilled_needs

    assert drop_unfilled_needs(*fitted_needs([["a"], []], [0, 0], anchors=[1])) is None
    assert drop_unfilled_needs(*fitted_needs([["a"], []], [0, 1], anchors=[0])) is None
    assert drop_unfilled_needs(*fitted_needs([["a"], ["b"]], [0, 1], anchors=[0])) is None

