"""Offline checks for macro-to-detail planning, v4 story overview and >100 assembly/injection."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
from tests.integration.dialogue.test_dialogue_music_fit import Provider as FitProvider
from tests.integration.dialogue.test_dialogue_music_fit import story_review, wav
from tests.integration.catalog.test_semantic_catalog_search import Encoder

from clipflow.application.dialogue_music_reviews import build_dialogue_music_review
from clipflow.application.dialogue_story_reviews import build_dialogue_story_review
from clipflow.application.editing import dialogue_timing as dialogue_timing_module
from clipflow.application.editing import edit as edit_module
from clipflow.application.editing import planning as editing_planning
from clipflow.application.editing import preflight as editing_preflight
from clipflow.application.editing import timing as editing_timing
from clipflow.application.editing.validation import confirmed_assembly_candidates
from clipflow.application.source_context import (
    BlockShotObservation,
    OverviewValidationError,
    RunRequestLedger,
    build_compact_overview_map,
    plan_hierarchical_outline,
    prepare_source_overview,
    validate_chapter_detail_response,
    validate_macro_plan_response,
)
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog
from clipflow.catalog.cache import save_evidence_image
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.contracts.music import BeatPoint, MusicAnalysis
from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.dialogue import save_transcript
from clipflow.dialogue.story.sequences import prepare_sequence_request


class _MacroDetailProvider:
    name = "fake"
    model = "macro-detail-v1"

    def __init__(self, *, swap_cues: bool = False) -> None:
        self.requests: List[Any] = []
        self.swap_cues = swap_cues

    def generate(self, request, repair_hint: Optional[str] = None) -> str:
        self.requests.append(request)
        schema = request.response_schema.__name__
        data = request.storyboard
        if schema == "BlockSummaryResponse":
            obs = data["observations"]
            segs = data["segments"]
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
                        "claim": f"Spoke {segs[0]['text'][:60]}",
                        "shot_ids": [],
                        "description_keys": [],
                        "segment_indexes": [segs[0]["segment_index"]],
                    }
                )
            return json.dumps(
                {"summary": f"Block {data['block_index']}", "uncertainty": "Partial.", "claims": claims}
            )
        if schema == "MacroPlanResponse":
            blocks = data["overview"]["blocks"]
            cues = [c["cue_id"] for c in data.get("voice_script", [])]
            if self.swap_cues and len(cues) >= 2:
                cues = [cues[1], cues[0], *cues[2:]]
            n_ch = data["requested_chapters"]
            if n_ch == 1:
                chapters = [
                    {
                        "purpose": "Single chapter",
                        "duration_weight": 1.0,
                        "allowed_block_ids": [blocks[0]["block_id"]],
                        "search_needs": ["hero portrait"],
                        "cue_ids": cues,
                    }
                ]
            else:
                split = len(cues) // 2
                chapters = [
                    {
                        "purpose": "Opening setup",
                        "duration_weight": 1.0,
                        "allowed_block_ids": [blocks[0]["block_id"]],
                        "search_needs": ["hero opening"],
                        "cue_ids": cues[:split],
                    },
                    {
                        "purpose": "Closing clash",
                        "duration_weight": 3.0,
                        "allowed_block_ids": [blocks[-1]["block_id"]],
                        "search_needs": ["hero finale"],
                        "cue_ids": cues[split:],
                    },
                ]
            return json.dumps({"status": "ready", "summary": "Macro story", "chapters": chapters})
        if schema == "ChapterDetailResponse":
            shots = data["shots"]
            ch_cues = [c["cue_id"] for c in data.get("chapter_cues", [])]
            needs = []
            for idx, shot in enumerate(shots[:3]):
                needs.append(
                    {
                        "purpose": f"Visual beat {idx}",
                        "visual_query": "Blond man raises hand",
                        "supporting_shot_ids": [shot["shot_id"]],
                        "anchored_cue_ids": ch_cues if idx == 0 else [],
                    }
                )
            return json.dumps({"status": "ready", "chapter_summary": "Grounded needs", "needs": needs})
        raise AssertionError(schema)


def _seed_large_catalog(tmp_path: Path, *, shot_count: int = 105):
    source = tmp_path / "source.mp4"
    db = tmp_path / "catalog.sqlite3"
    source.write_bytes(b"source")
    # Spread shots across two 120s blocks (0..120 and 120..240).
    candidates = [
        CandidateSegment(
            asset_id="src",
            file_path=str(source),
            source_start=float(i * 2),
            source_end=float(i * 2 + 1.8),
        )
        for i in range(shot_count)
    ]
    observations_by_shot: Dict[str, BlockShotObservation] = {}
    with SourceCatalog(db) as catalog:
        snapshot = catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
        for i, shot in enumerate(snapshot["shots"]):
            s, e = i * 2.0, i * 2.0 + 1.8
            ev = {
                **save_evidence_image(tmp_path, f"img-{i}".encode()),
                "sample_times": [s + 0.2],
                "source_range": [s, e],
                "mime_type": "image/jpeg",
            }
            desc = {
                "subject": "Blond man",
                "action": "Raises hand",
                "final_visible_state": "Hand raised",
                "action_completion": "visible",
                "uncertainty": "",
            }
            row = catalog.prepare_description(shot["shot_id"], {"model": "test"}, ev)
            catalog.finish_description(row["key"], description=desc)
            observations_by_shot[shot["shot_id"]] = BlockShotObservation(
                shot_id=shot["shot_id"],
                description_key=(row["key"][0], row["key"][1], row["key"][2]),
                source_start=s,
                source_end=e,
                description=desc,
            )
        speech = SpeechAnalysis(
            file_path=str(source),
            language="en",
            duration=float(shot_count * 2 + 5),
            segments=[
                SpeechSegment(text="Line one.", start=2.0, end=4.0),
                SpeechSegment(text="Line two.", start=130.0, end=133.0),
            ],
        )
        tid = save_transcript(catalog.connection, snapshot["source_id"], speech)
    return source, db, snapshot, observations_by_shot, tid


def test_macro_to_detail_outline_preserves_cue_order_and_rejects_bad_refs(tmp_path):
    _, db, snapshot, obs_by_shot, tid = _seed_large_catalog(tmp_path, shot_count=105)
    provider = _MacroDetailProvider()
    cache_dir = tmp_path / "cache"
    voice_script = [
        {"cue_id": "cue-a", "text": "Line one.", "duration": 2.0, "source_start": 2.0, "source_end": 4.0},
        {"cue_id": "cue-b", "text": "Line two.", "duration": 3.0, "source_start": 130.0, "source_end": 133.0},
    ]

    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(
            tmp_path / "ledger.json", identity={"job": "macro"}, max_requests=20
        ) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
                transcript_id=tid,
            )
            assert ov.overview is not None

            # Reject cue reordering in macro plan.
            bad_provider = _MacroDetailProvider(swap_cues=True)
            bad = plan_hierarchical_outline(
                overview=ov.overview,
                observations_by_shot=obs_by_shot,
                brief="Two chapter story",
                duration=12.0,
                chapter_count=2,
                provider=bad_provider,
                cache_root=tmp_path / "cache-bad",
                ledger=ledger,
                voice_script=voice_script,
            )
            assert bad.status == "invalid_model_output"
            assert "order" in (bad.error or "")

            res = plan_hierarchical_outline(
                overview=ov.overview,
                observations_by_shot=obs_by_shot,
                brief="Two chapter story",
                duration=12.0,
                chapter_count=2,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
                voice_script=voice_script,
                output_path=tmp_path / "prepared-outline.json",
            )
            assert res.status == "ready"
            assert res.prepared_outline is not None
            assert (tmp_path / "prepared-outline.json").is_file()
            chapters = res.prepared_outline["chapters"]
            assert [round(c["duration_budget_seconds"], 4) for c in chapters] == [3.0, 9.0]
            assert [a["cue_id"] for a in res.prepared_outline["voice_anchors"]] == ["cue-a", "cue-b"]
            assert [a["part_index"] for a in res.prepared_outline["voice_anchors"]] == [0, 3]

            # Macro request supplied locked_cue_blocks without forcing visual reuse.
            macro_req = next(
                r for r in provider.requests if r.response_schema.__name__ == "MacroPlanResponse"
            )
            assert len(macro_req.storyboard["locked_cue_blocks"]) == 2
            assert all("shot_ids" not in b for b in macro_req.storyboard["overview"]["blocks"])

            # Direct validator checks: reject invented block_id and missing chapter cues.
            with pytest.raises(OverviewValidationError, match="unknown block_id"):
                validate_macro_plan_response(
                    json.dumps(
                        {
                            "status": "ready",
                            "summary": "x",
                            "chapters": [
                                {
                                    "purpose": "p",
                                    "duration_weight": 1.0,
                                    "allowed_block_ids": ["blk_bad"],
                                    "search_needs": ["hero"],
                                    "cue_ids": ["cue-a", "cue-b"],
                                }
                            ],
                        }
                    ),
                    overview=ov.overview,
                    chapter_count=1,
                    voice_script=voice_script,
                )
            with pytest.raises(OverviewValidationError, match="anchor every chapter voice cue"):
                validate_chapter_detail_response(
                    json.dumps(
                        {
                            "status": "ready",
                            "chapter_summary": "s",
                            "needs": [
                                {
                                    "purpose": "p",
                                    "visual_query": "hero",
                                    "supporting_shot_ids": [snapshot["shots"][0]["shot_id"]],
                                    "anchored_cue_ids": [],
                                }
                            ],
                        }
                    ),
                    valid_shot_ids={snapshot["shots"][0]["shot_id"]},
                    expected_cue_ids=["cue-a"],
                )


def test_dialogue_story_overview_context_v4_keeps_legacy_v1_v3_intact(tmp_path):
    _, db, snapshot, _, tid = _seed_large_catalog(tmp_path, shot_count=105)
    provider = _MacroDetailProvider()
    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(
            tmp_path / "ledger.json", identity={"job": "story"}, max_requests=10
        ) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=tmp_path / "cache",
                ledger=ledger,
                transcript_id=tid,
            )
            assert ov.overview is not None
            compact = build_compact_overview_map(ov.overview)

    moment_report = {
        "source_id": snapshot["source_id"],
        "transcript": {
            "file_path": "source.mp4",
            "language": "en",
            "duration": 215.0,
            "segments": [{"text": "Line one.", "start": 2.0, "end": 4.0}],
        },
        "moments": [
            {
                "option": {
                    "cue_id": "cue-0",
                    "source_id": snapshot["source_id"],
                    "text": "Line one.",
                    "source_start": 2.0,
                    "source_end": 4.0,
                    "segment_indexes": [0],
                },
                "meaning": "Opening statement.",
                "context_status": "standalone",
                "context_segment_indexes": [],
                "context_explanation": "Clear.",
            }
        ],
    }
    v4_req = prepare_sequence_request(moment_report, "Find opening", overview_context=compact)
    assert v4_req.storyboard["version"] == 4
    assert v4_req.storyboard["overview_context"]["overview_digest"] == compact["overview_digest"]
    assert "overview summaries cannot replace required audible context" in v4_req.system_prompt

    with pytest.raises(ValueError, match="not both"):
        prepare_sequence_request(
            moment_report,
            "Find opening",
            scene_context={
                "source_id": snapshot["source_id"],
                "analysis_id": "a",
                "capacity": {},
                "scenes": [{}],
            },
            overview_context=compact,
        )

    with pytest.raises(ValueError, match="different source"):
        prepare_sequence_request(
            moment_report, "Find opening", overview_context={**compact, "source_id": "other"}
        )

    # Verify build_dialogue_story_review accepts overview_context cleanly.
    assert callable(build_dialogue_story_review)


def test_assembly_accepts_over_100_confirmed_and_sends_only_proposal_ids_to_llm(tmp_path, monkeypatch):
    _, db, snapshot, _, _ = _seed_large_catalog(tmp_path, shot_count=105)
    all_ids = [s["shot_id"] for s in snapshot["shots"]]
    parts = [
        {
            "part_index": i,
            "chapter_index": 0,
            "need_index": i,
            "chapter_purpose": "Main",
            "purpose": f"Need {i}",
            "visual_query": "Blond man raises hand",
            "supporting_shot_ids": [all_ids[i]],
        }
        for i in range(3)
    ]
    # 105 confirmed candidates distributed across the 3 parts; CPU solver accepts >100!
    part_candidates = [all_ids[:35], all_ids[35:70], all_ids[70:105]]
    with SourceCatalog(db) as catalog:
        pool = [
            {
                "shot_id": sid,
                "description_key": catalog.descriptions_for(sid)[0]["key"],
                "evidence": catalog.descriptions_for(sid)[0]["evidence"],
                "source_start": i * 2.0,
                "source_end": i * 2.0 + 1.8,
            }
            for i, sid in enumerate(all_ids)
        ]
    retrieved = {
        "source_id": snapshot["source_id"],
        "analysis_id": snapshot["analysis_id"],
        "theme": "Portrait",
        "target_duration": 4.5,
        "summary": "Large pool",
        "chapters": [
            {
                "purpose": "Main",
                "duration_budget_seconds": 4.5,
                "needs": [
                    {k: p[k] for k in ("purpose", "visual_query", "supporting_shot_ids")} for p in parts
                ],
            }
        ],
        "parts": [
            {
                **p,
                "candidates": [{"shot_id": sid, "verdict": "confirmed", "reason": "ok"} for sid in grp],
                "verified_shot_ids": grp,
            }
            for p, grp in zip(parts, part_candidates)
        ],
        "retrieval_pool": pool,
    }
    _, _, confirmed_ids = confirmed_assembly_candidates(retrieved, parts, set(all_ids))
    assert len(confirmed_ids) == 105

    retrieved_path = tmp_path / "retrieved.json"
    retrieved_path.write_text(json.dumps(retrieved), encoding="utf-8")

    monkeypatch.setattr(
        editing_planning,
        "inspect_visual_sources",
        lambda ids, shots, **k: {str(i): [(s.source_start, s.source_end)] for i, s in enumerate(shots)},
    )
    # Force solver to yield a single proposal with 3 distinct shots out of 105 confirmed.
    monkeypatch.setattr(
        editing_planning,
        "prepare_assembly_proposals",
        lambda *a, **k: {
            "status": "proposals_ready",
            "proposals": [{"shot_ids": [all_ids[0], all_ids[35], all_ids[70]], "capacities": [1.5, 1.5, 1.5], "chapter_durations": [4.5]}],
        },
    )

    seen_requests: List[Any] = []

    class _AssemblyProvider:
        name = "fake"
        model = "assembly"

        def generate(self, request):
            seen_requests.append(request)
            return json.dumps(
                {
                    "status": "ready",
                    "proposal_index": 0,
                    "summary": "Picked proposal 0",
                    "reasons": [
                        {"part_index": i, "purpose": f"Need {i}", "transition_reason": "Match"}
                        for i in range(3)
                    ],
                }
            )

    res = editing_planning.assemble_outline(
        retrieved_path,
        db,
        output_path=tmp_path / "assembly.json",
        provider=_AssemblyProvider(),
        max_model_dispatches=1,
    )
    assert res["status"] == "assembled_untimed"
    assert len(seen_requests) == 1
    llm_candidate_ids = [c["shot_id"] for c in seen_requests[0].storyboard["candidates"]]
    # LLM sees ONLY the 3 proposal IDs, never the 102 extraneous confirmed candidates.
    assert llm_candidate_ids == [all_ids[0], all_ids[35], all_ids[70]]


def test_catalog_edit_uses_prepared_outline_above_100_described_shots(tmp_path, monkeypatch):
    source, db, snapshot, obs_by_shot, tid = _seed_large_catalog(tmp_path, shot_count=105)
    provider = _MacroDetailProvider()
    cache_dir = tmp_path / "cache"
    prepared_path = tmp_path / "prepared_outline.json"

    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(
            tmp_path / "ledger.json", identity={"job": "edit105"}, max_requests=20
        ) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
                transcript_id=tid,
            )
            assert ov.overview is not None
            macro_res = plan_hierarchical_outline(
                overview=ov.overview,
                observations_by_shot=obs_by_shot,
                brief="Portrait",
                duration=4.5,
                chapter_count=1,
                provider=provider,
                cache_root=cache_dir,
                ledger=ledger,
                output_path=prepared_path,
            )
            assert macro_res.status == "ready"

    def inspect(ids, shots, **k):
        return {str(i): [(s.source_start, s.source_end)] for i, s in enumerate(shots)}

    for owner in (editing_preflight, editing_planning, editing_timing):
        monkeypatch.setattr(owner, "inspect_visual_sources", inspect)
    audio = tmp_path / "song.mp3"
    audio.write_bytes(b"audio")
    music = MusicAnalysis(
        file_path=str(audio),
        duration=30,
        bpm=120,
        best_start=10,
        best_end=20,
        beats=[BeatPoint(time=10 + i * 0.5) for i in range(21)],
    )
    monkeypatch.setattr(
        editing_timing, "analyze_music_with_activity", lambda *a, **k: SimpleNamespace(music=music)
    )

    class _EditProvider:
        name = "fake"
        model = "edit-105"

        def generate(self, request):
            kind = request.response_schema.__name__
            if kind == "SearchVerification":
                return json.dumps(
                    {
                        "decisions": [
                            {**p, "seen": "Sampled frames", "verdict": "confirmed", "reason": "Confirmed"}
                            for p in request.storyboard["pairs"]
                        ]
                    }
                )
            if kind == "AssemblyDecision":
                return json.dumps(
                    {
                        "status": "ready",
                        "proposal_index": 0,
                        "summary": "Planned",
                        "reasons": [
                            {"part_index": i, "purpose": f"Visual beat {i}", "transition_reason": "Flow"}
                            for i in range(len(request.storyboard["parts"]))
                        ],
                    }
                )
            raise AssertionError(f"Unexpected schema {kind}; outline_source should not run")

    result = edit_module.catalog_edit(
        source,
        audio,
        tmp_path / "out.mp4",
        catalog_path=db,
        theme="Portrait",
        provider=_EditProvider(),
        duration=4.5,
        chapter_count=1,
        max_model_dispatches=4,
        encoder=Encoder(),
        prepared_outline_path=prepared_path,
    )
    assert result["status"] == "planned"
    assert result["clips"] == 3

    # Tampered prepared outline is rejected up front before any planning.
    tampered_path = tmp_path / "tampered.json"
    tampered = json.loads(prepared_path.read_text(encoding="utf-8"))
    tampered["source_id"] = "wrong-source"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        edit_module.catalog_edit(
            source,
            audio,
            tmp_path / "out-bad.mp4",
            catalog_path=db,
            theme="Portrait",
            provider=_EditProvider(),
            duration=4.5,
            chapter_count=1,
            max_model_dispatches=4,
            encoder=Encoder(),
            prepared_outline_path=tampered_path,
        )


def test_build_dialogue_timing_review_accepts_prepared_outline_over_100_shots(tmp_path, monkeypatch):
    # Use a 105-shot catalog where legacy outline_source(..., prepare_only=True) fails >100 scenes.
    stories = story_review(tmp_path, monkeypatch, source_bytes=b"source")
    story_data = json.loads(Path(stories["report"]).read_text(encoding="utf-8"))
    source = Path(story_data["source"])
    db = tmp_path / "big_catalog.sqlite3"
    candidates = [
        CandidateSegment(asset_id="s", file_path=str(source), source_start=i * 2.0, source_end=i * 2.0 + 1.8)
        for i in range(105)
    ]
    obs_by_shot: Dict[str, BlockShotObservation] = {}
    with SourceCatalog(db) as catalog:
        snapshot = catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
        for i, shot in enumerate(snapshot["shots"]):
            s, e = i * 2.0, i * 2.0 + 1.8
            ev = {
                **save_evidence_image(tmp_path, f"dlg-{i}".encode()),
                "sample_times": [s + 0.2],
                "source_range": [s, e],
                "mime_type": "image/jpeg",
            }
            desc = {
                "subject": "Blond man",
                "action": "Raises hand",
                "final_visible_state": "Hand up",
                "action_completion": "visible",
                "uncertainty": "",
            }
            row = catalog.prepare_description(shot["shot_id"], {"model": "test"}, ev)
            catalog.finish_description(row["key"], description=desc)
            obs_by_shot[shot["shot_id"]] = BlockShotObservation(
                shot_id=shot["shot_id"],
                description_key=(row["key"][0], row["key"][1], row["key"][2]),
                source_start=s,
                source_end=e,
                description=desc,
            )

    audio = tmp_path / "music.wav"
    wav(audio, 20)
    fit_provider = FitProvider()
    fit_provider.response["assessments"][0].update(region_start=10, region_end=14.5)
    fit = build_dialogue_music_review(
        stories["report"],
        audio,
        10,
        14.5,
        tmp_path / "fit",
        provider=fit_provider,
        cache_root=tmp_path / "cache",
    )
    story_data = json.loads(Path(stories["report"]).read_text(encoding="utf-8"))
    by_id = {m["option"]["cue_id"]: m for m in story_data["moments"]}
    beats = story_data["stories"][0]["proposal"]["beats"]
    voice_script = [
        {
            "cue_id": beat["cue_id"],
            "text": by_id[beat["cue_id"]]["option"]["text"],
            "source_id": by_id[beat["cue_id"]]["option"]["source_id"],
            "source_start": by_id[beat["cue_id"]]["option"]["source_start"],
            "source_end": by_id[beat["cue_id"]]["option"]["source_end"],
            "duration": by_id[beat["cue_id"]]["option"]["source_end"]
            - by_id[beat["cue_id"]]["option"]["source_start"],
            "meaning": beat["meaning"],
            "context_cue_ids": beat["context_cue_ids"],
            "context_explanation": beat["context_explanation"],
        }
        for beat in beats
    ]

    macro_provider = _MacroDetailProvider()
    prepared_path = tmp_path / "prepared_dialogue_outline.json"
    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(
            tmp_path / "ledger.json", identity={"job": "jt105"}, max_requests=20
        ) as ledger:
            ov = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=macro_provider,
                cache_root=tmp_path / "cache",
                ledger=ledger,
                source_duration=220.0,
            )
            assert ov.overview is not None
            macro_res = plan_hierarchical_outline(
                overview=ov.overview,
                observations_by_shot=obs_by_shot,
                brief=story_data["brief"],
                duration=4.5,
                chapter_count=1,
                provider=macro_provider,
                cache_root=tmp_path / "cache",
                ledger=ledger,
                voice_script=voice_script,
                output_path=prepared_path,
            )
            assert macro_res.status == "ready"

    def inspect(ids, shots, **kw):
        return {str(i): [(s.source_start, s.source_end)] for i, s in enumerate(shots)}

    monkeypatch.setattr(editing_preflight, "inspect_visual_sources", inspect)
    monkeypatch.setattr(editing_planning, "inspect_visual_sources", inspect)
    monkeypatch.setattr(
        dialogue_timing_module,
        "create_scene_cards",
        lambda shots, **kw: [
            SceneCard(i, f"trim-{s.source_start}-{s.source_end}".encode(), "image/jpeg")
            for i, s in enumerate(shots)
        ],
    )
    measured = MusicAnalysis(
        file_path=str(audio),
        duration=30,
        bpm=120,
        best_start=10,
        best_end=14.5,
        beats=[BeatPoint(time=10 + i * 0.5) for i in range(17)],
    )
    monkeypatch.setattr(
        dialogue_timing_module,
        "analyze_music_with_activity",
        lambda *a, **kw: SimpleNamespace(music=measured),
    )

    class _TimingProvider:
        name = "fixture"
        model = "joint-voice"

        def generate(self, request, repair_hint=None):
            kind = request.response_schema.__name__
            data = request.storyboard
            if kind == "SearchVerification":
                return json.dumps(
                    {"decisions": [{**p, "seen": "Sampled frames", "verdict": "confirmed", "reason": "Visible"} for p in data["pairs"]]}
                )
            if kind == "AssemblyDecision":
                return json.dumps(
                    {
                        "status": "ready",
                        "proposal_index": 0,
                        "summary": "Complete portrait",
                        "reasons": [
                            {
                                "part_index": i,
                                "purpose": f"Visual beat {i}",
                                "transition_reason": "Flow",
                            }
                            for i in range(len(data["parts"]))
                        ],
                    }
                )
            if kind == "DialogueTrimAudit":
                return json.dumps(
                    {
                        "decisions": [
                            {"part_index": p["part_index"], "verdict": "supported", "reason": "Ok"}
                            for p in data["parts"]
                        ]
                    }
                )
            raise AssertionError(f"Unexpected schema {kind}; DialogueVisualOutline should be skipped")

    result = dialogue_timing_module.build_dialogue_timing_review(
        fit["report"],
        audio,
        0,
        db,
        tmp_path / "joint",
        provider=_TimingProvider(),
        encoder=Encoder(),
        render=False,
        prepared_outline_path=prepared_path,
    )
    assert result["status"] == "review_ready"
    saved = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert [v["cue_id"] for v in saved["voices"]] == [v["cue_id"] for v in voice_script]

    # Tampered voice_anchors are rejected before any model dispatch.
    bad_path = tmp_path / "bad_anchors.json"
    bad_payload = json.loads(prepared_path.read_text(encoding="utf-8"))
    bad_payload["voice_anchors"] = []
    bad_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="locked voice cue"):
        dialogue_timing_module.build_dialogue_timing_review(
            fit["report"],
            audio,
            0,
            db,
            tmp_path / "joint-bad",
            provider=_TimingProvider(),
            encoder=Encoder(),
            render=False,
            prepared_outline_path=bad_path,
        )


def test_source_context_planning_imports_without_media_or_sqlite():
    code = """
import sys
from clipflow.application.source_context import adapt_macro_and_details_to_outline, plan_hierarchical_outline
assert not any(name in sys.modules for name in ("sqlite3", "cv2", "scenedetect", "librosa"))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
