"""Offline checks for brief-guided block selection, scoped search and dialogue paging."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Optional

import pytest

from clipflow.application.source_context import (
    ContextBudgetExceededError,
    OverviewValidationError,
    RunRequestLedger,
    expand_selection_scope,
    paginate_dialogue_windows,
    prepare_source_overview,
    resolve_scope_records,
    retrieve_scoped_dialogue,
    search_scoped_visuals,
    select_brief_blocks,
    validate_block_selection_response,
)
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog
from clipflow.catalog.cache import save_evidence_image
from clipflow.catalog.search import hybrid_search, search_descriptions, semantic_search
from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
from clipflow.dialogue import save_transcript


class _FakeEncoder:
    dimension = 3

    def __init__(self) -> None:
        self.identity = {"model": "fake-scoped", "revision": "1", "dimension": 3}
        self.calls: List[List[str]] = []

    def encode(self, texts: List[str]) -> List[List[float]]:
        self.calls.append(list(texts))
        vectors: List[List[float]] = []
        for text in texts:
            lower = text.lower()
            if "sword" in lower and "broken" in lower:
                vectors.append([0.6, 0.8, 0.0])
            elif "sword" in lower or "blade" in lower:
                vectors.append([1.0, 0.0, 0.0])
            elif "rain" in lower:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


class _FakeSelectionAndOverviewProvider:
    def __init__(self, *, name: str = "fake", model: str = "fake-v1") -> None:
        self.name = name
        self.model = model
        self.calls: List[str] = []
        self.requests: List[Any] = []

    def generate(self, request, repair_hint: Optional[str] = None) -> str:
        self.requests.append(request)
        stage = request.storyboard.get("stage")
        self.calls.append(str(stage or "dialogue_retrieval"))
        if stage == "source_overview_leaf":
            obs = request.storyboard["observations"]
            segs = request.storyboard["segments"]
            claims = []
            if obs:
                claims.append(
                    {
                        "claim": f"Saw {obs[0]['description']['action']}",
                        "shot_ids": [obs[0]["shot_id"]],
                        "description_keys": [obs[0]["description_key"]],
                        "segment_indexes": [],
                    }
                )
            if segs:
                claims.append(
                    {
                        "claim": f"Heard {segs[0]['text'][:80]}",
                        "shot_ids": [],
                        "description_keys": [],
                        "segment_indexes": [segs[0]["segment_index"]],
                    }
                )
            return json.dumps(
                {
                    "summary": f"Block {request.storyboard['block_index']} summary",
                    "uncertainty": "Partial coverage.",
                    "claims": claims,
                }
            )
        if stage == "source_block_selection":
            brief = request.storyboard["brief"].lower()
            blocks = request.storyboard["overview"]["blocks"]
            if "dragon" in brief:
                return json.dumps(
                    {
                        "status": "insufficient_context",
                        "rationale": "No dragon events appear in the overview.",
                        "selected_block_ids": [],
                        "local_search_queries": [],
                    }
                )
            if "ending" in brief:
                chosen = [blocks[-1]["block_id"]]
                queries = ["sword clash"]
            elif "middle" in brief:
                chosen = [blocks[1]["block_id"]]
                queries = ["rain street"]
            else:
                chosen = [blocks[0]["block_id"]]
                queries = ["sword clash"]
            return json.dumps(
                {
                    "status": "ready",
                    "rationale": "Selected matching block from compact overview.",
                    "selected_block_ids": chosen,
                    "local_search_queries": queries,
                }
            )
        subunits = request.storyboard.get("segment_subunits")
        if subunits:
            # Word-level page: return every pre-split subunit of the first split segment.
            entry = subunits[0]
            return json.dumps(
                {
                    "status": "ready",
                    "moments": [
                        {
                            "transcript_id": entry["transcript_id"],
                            "segment_indexes": [entry["segment_index"]],
                            "word_range": unit["word_range"],
                            "meaning": "Selected spoken sub-phrase.",
                            "context_status": "standalone",
                            "context_segment_indexes": [],
                            "context_explanation": "Complete sentence.",
                        }
                        for unit in entry["units"]
                    ],
                }
            )
        # Dialogue retrieval page response: pick first segment from first window.
        windows = request.storyboard["evidence"]["windows"]
        first_win = windows[0]
        seg = first_win["segments"][0]
        return json.dumps(
            {
                "status": "ready",
                "moments": [
                    {
                        "transcript_id": first_win["transcript_id"],
                        "segment_indexes": [seg["segment_index"]],
                        "meaning": "Selected spoken beat.",
                        "context_status": "standalone",
                        "context_segment_indexes": [],
                        "context_explanation": "Clear self-contained line.",
                    }
                ],
            }
        )


def _seed_three_block_source(tmp_path: Path):
    source = tmp_path / "long.mp4"
    db = tmp_path / "catalog.sqlite3"
    source.write_bytes(b"long source")

    # 8 shots in Block 0 [0,120), 2 shots in Block 1 [120,240), 2 shots in Block 2 [240,360]
    # Plus one boundary-crossing shot [115, 127] (midpoint 121 -> canonical Block 1, overlaps Block 0 & 1).
    intervals = [
        *((i * 10.0 + 1.0, i * 10.0 + 6.0) for i in range(8)),
        (115.0, 127.0),
        (150.0, 158.0),
        (260.0, 268.0),
        (280.0, 288.0),
    ]
    candidates = [
        CandidateSegment(asset_id="src", file_path=str(source), source_start=s, source_end=e)
        for s, e in intervals
    ]
    with SourceCatalog(db) as catalog:
        snapshot = catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
        for idx, shot in enumerate(snapshot["shots"]):
            s, e = intervals[idx]
            evidence = {
                **save_evidence_image(tmp_path, f"frame-{idx}".encode()),
                "sample_times": [s + 0.5],
                "source_range": [s, e],
                "mime_type": "image/jpeg",
            }
            if idx < 8:
                # Strong repeated lexical/semantic match in Block 0 to crowd out global top-6.
                desc = {
                    "subject": "Sword sword sword fighter",
                    "action": "Sword slash clash sword",
                    "final_visible_state": "Sword raised sword",
                    "action_completion": "visible",
                    "uncertainty": "",
                }
            elif idx == 8:
                desc = {
                    "subject": "Bridge runner",
                    "action": "Crosses border",
                    "final_visible_state": "Entering alley",
                    "action_completion": "visible",
                    "uncertainty": "",
                }
            elif idx == 9:
                desc = {
                    "subject": "Traveler in rain",
                    "action": "Walks down rain street",
                    "final_visible_state": "Standing in rain",
                    "action_completion": "visible",
                    "uncertainty": "",
                }
            elif idx == 10:
                desc = {
                    "subject": "Final duel sword",
                    "action": "Clash at dusk",
                    "final_visible_state": "Broken blade dusk",
                    "action_completion": "visible",
                    "uncertainty": "",
                }
            else:
                desc = {
                    "subject": "Quiet rooftop",
                    "action": "Wind blows",
                    "final_visible_state": "Empty roof",
                    "action_completion": "visible",
                    "uncertainty": "",
                }
            row = catalog.prepare_description(shot["shot_id"], {"model": "test"}, evidence)
            catalog.finish_description(row["key"], description=desc)

        speech = SpeechAnalysis(
            file_path=str(source),
            language="en",
            duration=340.0,
            segments=[
                SpeechSegment(text="Opening threat at the gate.", start=10.0, end=14.0),
                SpeechSegment(text="Middle warning across the border.", start=118.0, end=124.0),
                SpeechSegment(text="Ending promise in the duel.", start=270.0, end=274.0),
            ],
        )
        transcript_id = save_transcript(catalog.connection, snapshot["source_id"], speech)
    return db, snapshot, transcript_id


def test_different_briefs_pick_different_scopes_and_absent_case_returns_none(tmp_path):
    db, snapshot, transcript_id = _seed_three_block_source(tmp_path)
    provider = _FakeSelectionAndOverviewProvider()
    cache_dir = tmp_path / "cache"
    ledger_path = tmp_path / "ledger.json"

    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(ledger_path, identity={"job": "briefs"}, max_requests=20) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
                source_duration=340.0,
                transcript_id=transcript_id,
            )
            assert ov.status == "ready"
            assert ov.overview is not None
            dispatches_after_overview = ledger.total_dispatches

            open_scope, open_meta = select_brief_blocks(
                overview=ov.overview,
                brief="Focus on opening gate clash",
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            mid_scope, _ = select_brief_blocks(
                overview=ov.overview,
                brief="Focus on middle rain walk",
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            end_scope, _ = select_brief_blocks(
                overview=ov.overview,
                brief="Focus on ending duel",
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            absent_scope, absent_meta = select_brief_blocks(
                overview=ov.overview,
                brief="Show dragon flying",
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )

            assert open_meta["status"] == "ready"
            assert open_scope is not None and mid_scope is not None and end_scope is not None
            assert open_scope.initial_block_ids == (ov.overview.blocks[0].block.block_id,)
            assert mid_scope.initial_block_ids == (ov.overview.blocks[1].block.block_id,)
            assert end_scope.initial_block_ids == (ov.overview.blocks[2].block.block_id,)
            assert absent_scope is None
            assert absent_meta["status"] == "insufficient_context"

            # Re-selecting with the same brief hits cache; overview stayed untouched.
            repeat_scope, repeat_meta = select_brief_blocks(
                overview=ov.overview,
                brief="Focus on ending duel",
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            assert repeat_scope == end_scope
            assert repeat_meta["cache_hit"] is True
            assert ledger.total_dispatches == dispatches_after_overview + 4

            # Validation rejects invented block_id and bad query terms.
            with pytest.raises(OverviewValidationError, match="unknown block_id"):
                validate_block_selection_response(
                    json.dumps(
                        {
                            "status": "ready",
                            "rationale": "x",
                            "selected_block_ids": ["blk_invented"],
                            "local_search_queries": ["sword"],
                        }
                    ),
                    overview=ov.overview,
                )
            with pytest.raises(OverviewValidationError, match="must not return block IDs"):
                validate_block_selection_response(
                    json.dumps(
                        {
                            "status": "insufficient_context",
                            "rationale": "x",
                            "selected_block_ids": [ov.overview.blocks[0].block.block_id],
                            "local_search_queries": [],
                        }
                    ),
                    overview=ov.overview,
                )


def test_scoped_search_preserves_hits_crowded_out_by_global_top_k_and_chunks_over_900(tmp_path):
    db, snapshot, transcript_id = _seed_three_block_source(tmp_path)
    encoder = _FakeEncoder()
    provider = _FakeSelectionAndOverviewProvider()
    cache_dir = tmp_path / "cache"
    ledger_path = tmp_path / "ledger.json"

    with SourceCatalog(db) as catalog:
        # Prove global top-6 for "sword clash" is monopolized by Block 0 shots (0..7).
        global_lex = search_descriptions(catalog.connection, snapshot["analysis_id"], "sword clash", limit=6)
        assert len(global_lex) == 6
        assert all(hit["source_end"] < 120.0 for hit in global_lex)
        global_hybrid = hybrid_search(
            catalog.connection, snapshot["analysis_id"], "sword clash", encoder, limit=6
        )
        end_shot_id = snapshot["shots"][10]["shot_id"]
        assert end_shot_id not in [hit["shot_id"] for hit in global_hybrid]

        with RunRequestLedger.open(ledger_path, identity={"job": "scoped"}, max_requests=20) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
                source_duration=340.0,
                transcript_id=transcript_id,
            )
            assert ov.overview is not None
            end_scope, _ = select_brief_blocks(
                overview=ov.overview,
                brief="Focus on ending duel",
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            assert end_scope is not None

            scoped = search_scoped_visuals(
                catalog=catalog,
                analysis_id=snapshot["analysis_id"],
                manifest=ov.overview.manifest,
                scope=end_scope,
                query="sword clash",
                encoder=encoder,
                limit=6,
            )
            assert [hit["shot_id"] for hit in scoped.hits] == [end_shot_id]

            # Empty scope returns [] without calling encoder; >900 IDs chunk cleanly.
            assert (
                search_descriptions(catalog.connection, snapshot["analysis_id"], "sword", shot_ids=[]) == []
            )
            calls_before = len(encoder.calls)
            assert (
                semantic_search(catalog.connection, snapshot["analysis_id"], "sword", encoder, shot_ids=[])
                == []
            )
            assert len(encoder.calls) == calls_before

            big_scope = [end_shot_id] + [f"unused_{i}" for i in range(950)]
            chunked_lex = search_descriptions(
                catalog.connection, snapshot["analysis_id"], "sword clash", shot_ids=big_scope
            )
            chunked_sem = semantic_search(
                catalog.connection, snapshot["analysis_id"], "sword clash", encoder, shot_ids=big_scope
            )
            assert [h["shot_id"] for h in chunked_lex] == [end_shot_id]
            assert [h["shot_id"] for h in chunked_sem] == [end_shot_id]


def test_scope_expansion_preserves_initial_scope_and_boundary_crossing_records(tmp_path):
    db, snapshot, transcript_id = _seed_three_block_source(tmp_path)
    provider = _FakeSelectionAndOverviewProvider()
    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(
            tmp_path / "ledger.json", identity={"job": "exp"}, max_requests=20
        ) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=tmp_path / "cache",
                ledger=ledger,
                source_duration=340.0,
                transcript_id=transcript_id,
            )
            assert ov.overview is not None
            manifest = ov.overview.manifest
            open_scope, _ = select_brief_blocks(
                overview=ov.overview,
                brief="Focus on opening gate clash",
                provider=provider,
                cache_root=tmp_path / "cache",
                ledger=ledger,
            )
            assert open_scope is not None

            # Boundary-crossing shot 8 [115,127] and segment 1 [118,124] are included whole in Block 0 scope.
            shots_over, segs_over = resolve_scope_records(
                manifest, open_scope.active_block_ids, include_overlapping=True
            )
            shots_canon, segs_canon = resolve_scope_records(
                manifest, open_scope.active_block_ids, include_overlapping=False
            )
            assert snapshot["shots"][8]["shot_id"] in shots_over
            assert snapshot["shots"][8]["shot_id"] not in shots_canon
            assert segs_over == (0, 1)
            assert segs_canon == (0,)

            expanded = expand_selection_scope(open_scope, manifest, reason="Need neighbor evidence")
            assert expanded.initial_block_ids == open_scope.initial_block_ids
            assert expanded.expanded_block_ids == (manifest.blocks[1].block_id,)
            assert expanded.expansion_reason == "Need neighbor evidence"
            assert expanded.active_block_ids == (
                manifest.blocks[0].block_id,
                manifest.blocks[1].block_id,
            )
            with pytest.raises(ValueError, match="already used"):
                expand_selection_scope(expanded, manifest, reason="Second expansion disallowed")


def test_scoped_dialogue_pages_exceeding_pack_limit_and_verifies_source_integrity(tmp_path):
    source = tmp_path / "speech_long.mp4"
    db = tmp_path / "speech.sqlite3"
    source.write_bytes(b"speech source")
    candidates = [CandidateSegment(asset_id="src", file_path=str(source), source_start=0.0, source_end=100.0)]
    # 10 segments of ~3,000 chars each in Block 0: merged run exceeds 24,000 chars, so
    # paginate_dialogue_windows unpacks and packs into multiple ready pages without dropping anything.
    filler = "dialogue context " * 350
    segments = [
        SpeechSegment(text=f"Line {i}: {filler}", start=i * 8.0 + 1.0, end=i * 8.0 + 3.0) for i in range(10)
    ]
    with SourceCatalog(db) as catalog:
        snapshot = catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
        transcript_id = save_transcript(
            catalog.connection,
            snapshot["source_id"],
            SpeechAnalysis(file_path=str(source), language="en", duration=110.0, segments=segments),
        )
        shot0 = snapshot["shots"][0]
        ev = {
            **save_evidence_image(tmp_path, b"img0"),
            "sample_times": [1.0],
            "source_range": [0.0, 100.0],
            "mime_type": "image/jpeg",
        }
        row = catalog.prepare_description(shot0["shot_id"], {"model": "test"}, ev)
        catalog.finish_description(
            row["key"],
            description={
                "subject": "Speaker",
                "action": "Talking",
                "final_visible_state": "Talking",
                "action_completion": "visible",
                "uncertainty": "",
            },
        )

    provider = _FakeSelectionAndOverviewProvider()
    cache_dir = tmp_path / "cache"
    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(
            tmp_path / "ledger.json", identity={"job": "dlg-pages"}, max_requests=20
        ) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
                source_duration=110.0,
                transcript_id=transcript_id,
            )
            assert ov.overview is not None
            scope, _ = select_brief_blocks(
                overview=ov.overview,
                brief="Opening speech lines",
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            assert scope is not None

            dlg = retrieve_scoped_dialogue(
                catalog=catalog,
                source_id=snapshot["source_id"],
                transcript_id=transcript_id,
                manifest=ov.overview.manifest,
                scope=scope,
                brief="Opening speech lines",
                target_duration_seconds=30.0,
                voice_budget_seconds=10.0,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            assert dlg.status == "candidates_ready"
            assert dlg.page_count >= 2
            assert dlg.pages_dispatched == dlg.page_count
            # Exact duplicates across overlapping page windows are removed while keeping original indexes.
            seen_keys = [(p.transcript_id, tuple(p.segment_indexes)) for p, _ in dlg.excerpts]
            assert len(seen_keys) == len(set(seen_keys))
            assert all(span.indexes == tuple(prop.segment_indexes) for prop, span in dlg.excerpts)

            # Tampering with stored speech text fails source integrity before any provider dispatch.
            catalog.connection.execute(
                "UPDATE speech_segments SET text='Tampered!' WHERE transcript_id=? AND segment_index=0",
                (transcript_id,),
            )
            catalog.connection.commit()
            with pytest.raises(ValueError, match="differs from the original transcript"):
                retrieve_scoped_dialogue(
                    catalog=catalog,
                    source_id=snapshot["source_id"],
                    transcript_id=transcript_id,
                    manifest=ov.overview.manifest,
                    scope=scope,
                    brief="Opening speech lines",
                    target_duration_seconds=30.0,
                    voice_budget_seconds=10.0,
                    provider=provider,
                    cache_root=cache_dir,
                    ledger=ledger,
                )


def test_paginate_dialogue_windows_splits_over_8_windows_and_rejects_oversized():
    disjoint_windows = [
        {
            "transcript_id": "src:tr",
            "match_segment_indexes": [i * 10],
            "context_segment_indexes": [],
            "segments": [
                {"segment_index": i * 10, "start": float(i * 20), "end": float(i * 20 + 2), "text": f"w{i}"}
            ],
            "clipped_before": False,
            "clipped_after": False,
        }
        for i in range(10)
    ]
    pages = paginate_dialogue_windows(
        disjoint_windows,
        "brief",
        target_duration_seconds=20.0,
        voice_budget_seconds=8.0,
    )
    assert len(pages) == 2
    assert len(pages[0].storyboard["evidence"]["windows"]) == 8
    assert len(pages[1].storyboard["evidence"]["windows"]) == 2
    assert all(p.storyboard["evidence"]["omitted_windows"] == 0 for p in pages)

    oversized = {
        "transcript_id": "src:tr",
        "match_segment_indexes": [0],
        "context_segment_indexes": [],
        "segments": [{"segment_index": 0, "start": 0.0, "end": 5.0, "text": "x" * 50_000}],
        "clipped_before": False,
        "clipped_after": False,
    }
    with pytest.raises(ContextBudgetExceededError, match="exceeds retrieval evidence budget"):
        paginate_dialogue_windows(
            [oversized],
            "brief",
            target_duration_seconds=20.0,
            voice_budget_seconds=8.0,
        )


def _split_speech_analysis(file_path: str) -> SpeechAnalysis:
    return SpeechAnalysis(
        file_path=file_path,
        language="ja",
        duration=12.0,
        segments=[
            SpeechSegment(
                text="ごめんね。 約束守れなくて。",
                start=2.0,
                end=7.0,
                words=[
                    WordTimestamp(word="ごめんね。", start=2.1, end=2.9, probability=0.9),
                    WordTimestamp(word="約束", start=4.5, end=5.1, probability=0.95),
                    WordTimestamp(word="守れなくて。", start=5.1, end=6.5, probability=0.95),
                ],
            ),
        ],
    )


def test_paginate_dialogue_windows_adds_word_subunits_only_with_transcripts():
    analysis = _split_speech_analysis("source.mp4")
    seg = analysis.segments[0]
    window = {
        "transcript_id": "src:tr",
        "match_segment_indexes": [0],
        "context_segment_indexes": [],
        "segments": [{"segment_index": 0, "start": seg.start, "end": seg.end, "text": seg.text}],
        "clipped_before": False,
        "clipped_after": False,
    }
    args = dict(target_duration_seconds=20.0, voice_budget_seconds=8.0)
    (plain,) = paginate_dialogue_windows([window], "brief", **args)
    (split,) = paginate_dialogue_windows(
        [window], "brief", transcripts={"src:tr": ("src", analysis)}, **args
    )

    assert "segment_subunits" not in plain.storyboard
    units = split.storyboard["segment_subunits"][0]["units"]
    assert [unit["text"] for unit in units] == ["ごめんね。", "約束守れなくて。"]
    assert split.system_prompt != plain.system_prompt
    assert {k: v for k, v in split.storyboard.items() if k != "segment_subunits"} == plain.storyboard


def test_scoped_dialogue_keeps_distinct_word_subunits_of_one_segment(tmp_path):
    source = tmp_path / "speech_split.mp4"
    db = tmp_path / "speech.sqlite3"
    source.write_bytes(b"split speech source")
    candidates = [CandidateSegment(asset_id="src", file_path=str(source), source_start=0.0, source_end=12.0)]
    with SourceCatalog(db) as catalog:
        snapshot = catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
        transcript_id = save_transcript(
            catalog.connection, snapshot["source_id"], _split_speech_analysis(str(source))
        )

    provider = _FakeSelectionAndOverviewProvider()
    cache_dir = tmp_path / "cache"
    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(
            tmp_path / "ledger.json", identity={"job": "dlg-words"}, max_requests=20
        ) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
                source_duration=12.0,
                transcript_id=transcript_id,
            )
            assert ov.overview is not None
            scope, _ = select_brief_blocks(
                overview=ov.overview,
                brief="Opening apology",
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            assert scope is not None
            dlg = retrieve_scoped_dialogue(
                catalog=catalog,
                source_id=snapshot["source_id"],
                transcript_id=transcript_id,
                manifest=ov.overview.manifest,
                scope=scope,
                brief="Opening apology",
                target_duration_seconds=20.0,
                voice_budget_seconds=8.0,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )

    assert dlg.status == "candidates_ready"
    assert [span.word_range for _, span in dlg.excerpts] == [(0, 1), (1, 3)]
    assert [span.text for _, span in dlg.excerpts] == ["ごめんね。", "約束守れなくて。"]


def _single_voice(analysis: SpeechAnalysis, source_id: str) -> dict:
    from clipflow.dialogue.speakers import attribute_speech

    turns = [dict(start=0.0, end=analysis.duration, speaker_id="voice_00")]
    return attribute_speech(analysis, source_id, turns, method="fixture").model_dump(mode="json")


def test_paginate_dialogue_windows_adds_speaker_evidence_only_when_supplied():
    from clipflow.dialogue.speakers import SPEAKER_CONTEXT_PROMPT, validate_attribution

    analysis = _split_speech_analysis("source.mp4")
    seg = analysis.segments[0]
    window = {
        "transcript_id": "src:tr",
        "match_segment_indexes": [0],
        "context_segment_indexes": [],
        "segments": [{"segment_index": 0, "start": seg.start, "end": seg.end, "text": seg.text}],
        "clipped_before": False,
        "clipped_after": False,
    }
    originals = {"src:tr": ("src", analysis)}
    speakers = {"src:tr": validate_attribution(_single_voice(analysis, "src"), analysis, "src")}
    args = dict(target_duration_seconds=20.0, voice_budget_seconds=8.0, transcripts=originals)
    (plain,) = paginate_dialogue_windows([window], "brief", **args)
    (voiced,) = paginate_dialogue_windows([window], "brief", speaker_attributions=speakers, **args)

    assert "speaker_attribution" not in plain.storyboard
    assert SPEAKER_CONTEXT_PROMPT in voiced.system_prompt
    (context,) = voiced.storyboard["speaker_attribution"]
    assert context["segments"][0]["speaker_ids"] == ["voice_00"]
    assert {k: v for k, v in voiced.storyboard.items() if k != "speaker_attribution"} == plain.storyboard


def test_scoped_dialogue_shows_speakers_and_rejects_foreign_attribution(tmp_path):
    source = tmp_path / "speech_voice.mp4"
    db = tmp_path / "speech.sqlite3"
    source.write_bytes(b"voiced speech source")
    candidates = [CandidateSegment(asset_id="src", file_path=str(source), source_start=0.0, source_end=12.0)]
    analysis = _split_speech_analysis(str(source))
    with SourceCatalog(db) as catalog:
        snapshot = catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
        source_id = snapshot["source_id"]
        transcript_id = save_transcript(catalog.connection, source_id, analysis)

    provider = _FakeSelectionAndOverviewProvider()
    cache_dir = tmp_path / "cache"
    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(
            tmp_path / "ledger.json", identity={"job": "dlg-voice"}, max_requests=20
        ) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=source_id,
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
                source_duration=12.0,
                transcript_id=transcript_id,
            )
            assert ov.overview is not None
            scope, _ = select_brief_blocks(
                overview=ov.overview,
                brief="Opening apology",
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            assert scope is not None
            args = dict(
                catalog=catalog,
                source_id=source_id,
                transcript_id=transcript_id,
                manifest=ov.overview.manifest,
                scope=scope,
                brief="Opening apology",
                target_duration_seconds=20.0,
                voice_budget_seconds=8.0,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
            )
            dlg = retrieve_scoped_dialogue(**args, speaker_attribution=_single_voice(analysis, source_id))
            assert dlg.status == "candidates_ready"
            (context,) = provider.requests[-1].storyboard["speaker_attribution"]
            assert context["transcript_id"] == transcript_id

            dispatched = len(provider.requests)
            with pytest.raises(ValueError):
                retrieve_scoped_dialogue(**args, speaker_attribution=_single_voice(analysis, "other-source"))
            assert len(provider.requests) == dispatched


def test_source_context_selection_imports_without_media_or_sqlite():
    code = """
import sys
from clipflow.application.source_context import expand_selection_scope, resolve_scope_records, select_brief_blocks
assert not any(name in sys.modules for name in ("sqlite3", "cv2", "scenedetect", "librosa"))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
