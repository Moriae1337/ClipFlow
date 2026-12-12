"""Offline checks for Increment E: adaptive preparation, backups, frozen revisions and unified ledger."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
from tests.integration.dialogue.test_dialogue_music_fit import wav
from tests.integration.dialogue.test_editing_dialogue_story import selection as story_selection
from tests.integration.catalog.test_semantic_catalog_search import Encoder

from clipflow.application.editing import dialogue_generation as dialogue_gen_module
from clipflow.application.editing import dialogue_timing as dialogue_timing_module
from clipflow.application.editing import planning as editing_planning
from clipflow.application.editing import preflight as editing_preflight
from clipflow.application.editing import timing as editing_timing
from clipflow.application.source_context import (
    DEFAULT_PREPARATION_BATCH_SHOTS,
    BlockRecipe,
    ManifestShot,
    RunRequestLedger,
    build_block_manifest,
    create_pilot_catalog_backup,
    filter_short_shots,
    prepare_scoped_description_wave,
    run_hierarchical_edit,
    select_adaptive_description_batch,
)
from clipflow.application.sources import descriptions as descriptions_module
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog
from clipflow.catalog.cache import save_evidence_image
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.contracts.music import BeatPoint, MusicAnalysis
from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.dialogue.models import IsolatedDialogue


def _make_source_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    shot_specs: Sequence[Tuple[float, float]],
    ready_indexes: Sequence[int] = (),
    transcript_segments: Sequence[Tuple[float, float, str]] = (),
    source_duration: float = 280.0,
) -> Tuple[Path, Path, Path, Dict[str, Any], Optional[SpeechAnalysis]]:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "audio.mp3"
    db = tmp_path / "catalog.sqlite3"
    source.write_bytes(b"fake-source-video")
    audio.write_bytes(b"fake-music")

    candidates = [
        CandidateSegment(
            asset_id="src",
            file_path=str(source),
            source_start=start,
            source_end=end,
            sample_fps=30.0,
        )
        for start, end in shot_specs
    ]
    with SourceCatalog(db) as catalog:
        snapshot = catalog.import_source(
            source,
            candidates,
            analysis_version=SOURCE_ANALYSIS_VERSION,
        )
        for idx in ready_indexes:
            shot = snapshot["shots"][idx]
            s = shot["candidate"]["source_start"]
            e = shot["candidate"]["source_end"]
            ev = {
                **save_evidence_image(db.parent, f"img-{idx}".encode()),
                "sample_times": [s + 0.1],
                "source_range": [s, e],
                "mime_type": "image/jpeg",
            }
            row = catalog.prepare_description(
                shot["shot_id"], {"provider": "fake", "model": "hierarchical-e-v1"}, ev
            )
            catalog.finish_description(
                row["key"],
                description={
                    "subject": f"Alley corner {idx}",
                    "action": f"Waiting in block {int(s // 120)}",
                    "final_visible_state": "Quiet doorway in shadow",
                    "action_completion": "visible",
                    "uncertainty": "None",
                },
            )

    monkeypatch.setattr(
        descriptions_module,
        "create_description_cards",
        lambda rows, max_frames=12: (
            [SceneCard(i, f"card-{c.source_start}".encode(), "image/jpeg") for i, c in enumerate(rows)],
            [[c.source_start + 0.05, max(c.source_start + 0.1, c.source_end - 0.05)] for c in rows],
        ),
    )

    def inspect(ids, shots, **kwargs):
        return {str(i): [(s.source_start, s.source_end)] for i, s in enumerate(shots)}

    for owner in (editing_preflight, editing_planning, editing_timing):
        monkeypatch.setattr(owner, "inspect_visual_sources", inspect)

    music = MusicAnalysis(
        file_path=str(audio),
        duration=30.0,
        bpm=120.0,
        best_start=0.0,
        best_end=20.0,
        beats=[BeatPoint(time=i * 0.5) for i in range(41)],
    )
    monkeypatch.setattr(
        editing_timing,
        "analyze_music_with_activity",
        lambda *args, **kwargs: SimpleNamespace(music=music),
    )
    monkeypatch.setattr(
        dialogue_gen_module,
        "analyze_music_with_activity",
        lambda *args, **kwargs: SimpleNamespace(music=music),
    )
    monkeypatch.setattr(
        dialogue_timing_module,
        "analyze_music_with_activity",
        lambda *args, **kwargs: SimpleNamespace(music=music),
    )
    monkeypatch.setattr(
        dialogue_timing_module,
        "create_scene_cards",
        lambda shots, **kwargs: [
            SceneCard(i, f"trim-{s.source_start}".encode(), "image/jpeg") for i, s in enumerate(shots)
        ],
    )

    analysis_obj: Optional[SpeechAnalysis] = None
    if transcript_segments:
        analysis_obj = SpeechAnalysis(
            file_path=str(source),
            duration=source_duration,
            language="en",
            segments=[SpeechSegment(start=s, end=e, text=t) for s, e, t in transcript_segments],
        )

    return source, audio, db, snapshot, analysis_obj


def _make_long_specs() -> List[Tuple[float, float]]:
    # Block 0 [0,120): 25 shots of 4.0s (first few + many undescribed)
    # Block 1 [120,240): 25 shots of 4.0s
    specs: List[Tuple[float, float]] = []
    for i in range(25):
        specs.append((i * 4.5, i * 4.5 + 4.0))
    for i in range(25):
        specs.append((120.0 + i * 4.5, 120.0 + i * 4.5 + 4.0))
    return specs


class _FullHierarchicalProvider:
    name = "fake"
    model = "hierarchical-e-v1"

    def __init__(
        self,
        *,
        reject_block0: bool = False,
        fail_description_call: Optional[int] = None,
        empty_selection: bool = False,
    ) -> None:
        self.requests: List[Any] = []
        self.reject_block0 = reject_block0
        self.fail_description_call = fail_description_call
        self.empty_selection = empty_selection
        self._desc_calls = 0

    def generate(self, request: Any, repair_hint: Optional[str] = None) -> str:
        self.requests.append(request)
        schema = request.response_schema.__name__
        data = request.storyboard

        if schema == "SceneDescriptionBatch":
            self._desc_calls += 1
            if self.fail_description_call == self._desc_calls:
                raise RuntimeError("transient VLM failure")
            descriptions = []
            for card in request.scene_cards:
                tag = card.image_bytes.decode("utf-8", errors="ignore")
                try:
                    ts = float(tag.split("-", 1)[1])
                except (IndexError, ValueError):
                    ts = 120.0
                if self.reject_block0 and ts < 120.0:
                    desc = {
                        "scene_id": card.candidate_index,
                        "subject": f"Alley corner {card.candidate_index}",
                        "action": "Waiting in empty block 0 alley",
                        "final_visible_state": "Quiet doorway in shadow",
                        "action_completion": "visible",
                        "uncertainty": "None",
                    }
                else:
                    desc = {
                        "scene_id": card.candidate_index,
                        "subject": f"Lantern crossing scene {card.candidate_index}",
                        "action": "Pedestrians crossing glowing city street",
                        "final_visible_state": "Pedestrians crossing glowing avenue",
                        "action_completion": "visible",
                        "uncertainty": "None",
                    }
                descriptions.append(desc)
            return json.dumps({"descriptions": descriptions})

        if schema == "BlockSummaryResponse":
            obs = data["observations"]
            segs = data["segments"]
            claims = []
            if obs:
                claims.append(
                    {
                        "claim": f"Observed {obs[0]['description']['action']}",
                        "shot_ids": [obs[0]["shot_id"]],
                        "description_keys": [obs[0]["description_key"]],
                        "segment_indexes": [],
                    }
                )
            if segs:
                claims.append(
                    {
                        "claim": f"Speech {segs[0]['text'][:60]}",
                        "shot_ids": [],
                        "description_keys": [],
                        "segment_indexes": [segs[0]["segment_index"]],
                    }
                )
            return json.dumps(
                {
                    "summary": f"Block {data['block_index']} coverage",
                    "uncertainty": "Only described shots summarized.",
                    "claims": claims,
                }
            )

        if schema == "BlockSelectionResponse":
            if self.empty_selection:
                return json.dumps(
                    {
                        "status": "insufficient_context",
                        "rationale": "Topic does not appear in source overview.",
                        "selected_block_ids": [],
                        "local_search_queries": [],
                    }
                )
            blocks = data["overview"]["blocks"]
            picked = [b["block_id"] for b in blocks if b["status"] == "summarized"] or [blocks[0]["block_id"]]
            return json.dumps(
                {
                    "status": "ready",
                    "rationale": "Selected summarized relevant block(s).",
                    "selected_block_ids": picked,
                    "local_search_queries": ["crossing neon street"],
                }
            )

        if schema == "RetrievedMomentSelection":
            win = data["evidence"]["windows"][0]
            segs = win["segments"]
            return json.dumps(
                {
                    "status": "ready",
                    "moments": [
                        {
                            "transcript_id": win["transcript_id"],
                            "segment_indexes": [segs[0]["segment_index"]],
                            "meaning": "Opening voice reflection",
                            "context_status": "standalone",
                            "context_segment_indexes": [],
                            "context_explanation": "Self-contained sentence",
                        }
                    ],
                }
            )

        if schema == "DialogueSequenceSelection":
            rows = [dict(option=m) for m in data["moments"]]
            return json.dumps(story_selection(rows))

        if schema == "DialogueMusicFit":
            return json.dumps(
                {
                    "selected_proposal": None,
                    "assessments": [
                        {
                            "proposal_index": 0,
                            "verdict": "needs_audition",
                            "relation": "reinforce",
                            "reason": "Fits intro beat cleanly",
                            "region_start": 0.0,
                            "region_end": 4.0,
                        }
                    ],
                }
            )

        if schema == "MacroPlanResponse":
            blocks = data["overview"]["blocks"]
            cues = [c["cue_id"] for c in data.get("voice_script", [])]
            preferred = (
                blocks[-1]["block_id"] if len(blocks) > 1 and self.reject_block0 else blocks[0]["block_id"]
            )
            return json.dumps(
                {
                    "status": "ready",
                    "summary": "Coherent arc over selected blocks.",
                    "chapters": [
                        {
                            "purpose": "Open city movement",
                            "duration_weight": 1.0,
                            "allowed_block_ids": [preferred],
                            "search_needs": ["crossing neon street", "pedestrians avenue", "city walker"],
                            "cue_ids": cues,
                        }
                    ],
                }
            )

        if schema == "ChapterDetailResponse":
            shots = data["shots"]
            if not shots:
                return json.dumps(
                    {"status": "insufficient_context", "chapter_summary": "Empty shots", "needs": []}
                )
            cues = [c["cue_id"] for c in data.get("chapter_cues", [])]
            chosen = shots[:3]
            return json.dumps(
                {
                    "status": "ready",
                    "chapter_summary": "Street scenes",
                    "needs": [
                        {
                            "purpose": f"Need {idx}",
                            "visual_query": "Pedestrians crossing street",
                            "supporting_shot_ids": [shot["shot_id"]],
                            "anchored_cue_ids": cues if idx == 0 else [],
                        }
                        for idx, shot in enumerate(chosen)
                    ],
                }
            )

        if schema == "SearchVerification":
            pairs = data["pairs"]
            cards_by_id = {card.candidate_index: card for card in request.scene_cards}
            decisions = []
            for pair in pairs:
                card = cards_by_id.get(pair["scene_id"])
                card_tag = card.image_bytes.decode("utf-8", errors="ignore") if card is not None else ""
                is_block0 = card_tag.startswith("img-")
                reject_this = self.reject_block0 and (is_block0 or card_tag.startswith("card-"))
                if card_tag.startswith("card-"):
                    try:
                        ts = float(card_tag.split("-", 1)[1])
                        reject_this = self.reject_block0 and ts < 120.0
                    except ValueError:
                        reject_this = self.reject_block0
                verdict = "rejected" if reject_this else "confirmed"
                decisions.append(
                    {
                        **pair,
                        "seen": "Sampled frames",
                        "verdict": verdict,
                        "reason": "Block 0 mismatch" if reject_this else "Visible pedestrians",
                    }
                )
            return json.dumps({"decisions": decisions})

        if schema == "AssemblyDecision":
            return json.dumps(
                {
                    "status": "ready",
                    "proposal_index": 0,
                    "summary": "Selected complete non-overlapping assembly",
                    "reasons": [
                        {"part_index": i, "purpose": f"Part {i}", "transition_reason": "Continuous motion"}
                        for i in range(len(data["parts"]))
                    ],
                }
            )

        if schema == "DialogueTrimAudit":
            return json.dumps(
                {
                    "decisions": [
                        {"part_index": p["part_index"], "verdict": "supported", "reason": "Clean hold"}
                        for p in data["parts"]
                    ]
                }
            )

        raise AssertionError(f"Unexpected schema request: {schema}")


_BLOCK0_REJECT_IDS: set = set()


def test_source_context_import_stays_lightweight():
    code = (
        "import sys; "
        "import clipflow.application.source_context as sc; "
        "heavy = {'sqlite3', 'cv2', 'scenedetect', 'librosa', 'torch'} & set(sys.modules); "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_describe_source_selected_shot_ids_preserves_order_and_resumes(tmp_path, monkeypatch):
    source, _, db, snapshot, _ = _make_source_catalog(
        tmp_path,
        monkeypatch,
        shot_specs=[(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0)],
        ready_indexes=(0,),
    )
    shot_ids = [s["shot_id"] for s in snapshot["shots"]]
    with pytest.raises(ValueError, match="both"):
        descriptions_module.describe_source(
            source,
            db,
            _FullHierarchicalProvider(),
            additional=1,
            job_path=tmp_path / "job.json",
            selected_shot_ids=[shot_ids[1]],
        )
    with pytest.raises(ValueError, match="Unknown selected shot_id"):
        descriptions_module.describe_source(
            source, db, _FullHierarchicalProvider(), selected_shot_ids=["missing-shot"]
        )

    provider = _FullHierarchicalProvider(fail_description_call=2)
    with pytest.raises(RuntimeError, match="transient VLM failure"):
        descriptions_module.describe_source(
            source,
            db,
            provider,
            selected_shot_ids=[shot_ids[0], shot_ids[3], shot_ids[1], shot_ids[2], shot_ids[3]],
            batch_size=2,
            reuse_ready=True,
        )
    # Resuming with the same selection only describes the remaining unfinished batch.
    resumed_provider = _FullHierarchicalProvider()
    done = descriptions_module.describe_source(
        source,
        db,
        resumed_provider,
        selected_shot_ids=[shot_ids[0], shot_ids[3], shot_ids[1], shot_ids[2]],
        batch_size=2,
        reuse_ready=True,
    )
    assert done["ready"] == 1
    with SourceCatalog(db) as catalog:
        assert (
            catalog.connection.execute(
                "SELECT COUNT(*) FROM shot_descriptions WHERE status = 'ready'"
            ).fetchone()[0]
            == 4
        )
    assert len(resumed_provider.requests) == 1


def test_filter_short_shots_and_adaptive_selector_cover_underdescribed_blocks_deterministically():
    shots: List[ManifestShot] = []
    # Mix short (<0.8s) and eligible (>=0.8s) shots across blocks 0 and 1.
    for i in range(6):
        shots.append(ManifestShot(f"b0-short-{i}", i * 2.0, i * 2.0 + 0.5))
    for i in range(15):
        shots.append(ManifestShot(f"b0-ok-{i}", 12.0 + i * 5.0, 12.0 + i * 5.0 + 3.0))
    for i in range(15):
        shots.append(ManifestShot(f"b1-ok-{i}", 120.0 + i * 5.0, 120.0 + i * 5.0 + 3.0))

    eligible, skipped = filter_short_shots(shots, min_hold=0.8)
    assert len(skipped) == 6
    assert len(eligible) == 30

    manifest = build_block_manifest(
        source_id="src",
        analysis_id="an",
        source_duration=220.0,
        shots=shots,
        ready_description_keys=(),
        recipe=BlockRecipe(),
    )
    # Block 0 already has 10 ready shots; Block 1 has 0 -> selector prioritizes Block 1 first.
    ready_ids = {f"b0-ok-{i}" for i in range(10)}
    first = select_adaptive_description_batch(
        manifest,
        shots,
        ready_ids,
        [b.block_id for b in manifest.blocks],
        min_hold=0.8,
        batch_size=DEFAULT_PREPARATION_BATCH_SHOTS,
    )
    second = select_adaptive_description_batch(
        manifest,
        shots,
        ready_ids,
        [b.block_id for b in manifest.blocks],
        min_hold=0.8,
        batch_size=DEFAULT_PREPARATION_BATCH_SHOTS,
    )
    assert first == second
    assert len(first) == 20
    assert all("short" not in sid for sid in first)
    assert sum(1 for sid in first if sid.startswith("b1-")) >= 15


def test_wave_headroom_and_frozen_manifest_resume_without_extra_requests(tmp_path, monkeypatch):
    specs = [(i * 4.5, i * 4.5 + 4.0) for i in range(10)]
    source, _, db, snapshot, _ = _make_source_catalog(tmp_path, monkeypatch, shot_specs=specs)
    shots = [
        ManifestShot(s["shot_id"], s["candidate"]["source_start"], s["candidate"]["source_end"])
        for s in snapshot["shots"]
    ]
    manifest = build_block_manifest(
        source_id=snapshot["source_id"],
        analysis_id=snapshot["analysis_id"],
        source_duration=60.0,
        shots=shots,
        ready_description_keys=(),
    )
    active_ids = [b.block_id for b in manifest.blocks]
    provider = _FullHierarchicalProvider()
    manifest_path = tmp_path / "wave_0_manifest.json"
    review_path = tmp_path / "wave_0_review.html"

    # Total budget = 3, tail reserve = 3 -> 0 left for wave -> cleanly fail before creating manifest.
    with RunRequestLedger.open(tmp_path / "ledger.json", identity={"id": "tight"}, max_requests=3) as ledger:
        blocked = prepare_scoped_description_wave(
            video_path=source,
            catalog_path=db,
            manifest=manifest,
            shots=shots,
            ready_shot_ids=set(),
            active_block_ids=active_ids,
            scope_id="scope-1",
            revision_id="rev-0",
            wave_index=0,
            manifest_path=manifest_path,
            review_path=review_path,
            provider=provider,
            ledger=ledger,
            min_remaining_after=3,
        )
        assert blocked.status == "model_budget_exhausted"
        assert ledger.total_dispatches == 0
        assert not manifest_path.exists()

    # Budget = 5, min_remaining_after = 3 -> allows up to 2 description requests (10 shots at batch 5).
    with RunRequestLedger.open(tmp_path / "ledger_ok.json", identity={"id": "ok"}, max_requests=5) as ledger:
        done = prepare_scoped_description_wave(
            video_path=source,
            catalog_path=db,
            manifest=manifest,
            shots=shots,
            ready_shot_ids=set(),
            active_block_ids=active_ids,
            scope_id="scope-1",
            revision_id="rev-0",
            wave_index=0,
            manifest_path=manifest_path,
            review_path=review_path,
            provider=provider,
            ledger=ledger,
            min_remaining_after=3,
            description_workers=2,
        )
        assert done.status == "described"
        assert manifest_path.is_file()
        assert len(done.selected_shot_ids) == 10
        assert ledger.total_dispatches == 2
        assert ledger.remaining_requests() == 3

        # Re-running with all frozen IDs already ready reuses manifest at zero cost.
        reused = prepare_scoped_description_wave(
            video_path=source,
            catalog_path=db,
            manifest=manifest,
            shots=shots,
            ready_shot_ids=set(done.selected_shot_ids),
            active_block_ids=active_ids,
            scope_id="scope-1",
            revision_id="rev-0",
            wave_index=0,
            manifest_path=manifest_path,
            review_path=review_path,
            provider=provider,
            ledger=ledger,
            min_remaining_after=3,
        )
        assert reused.status == "reused_manifest"
        assert reused.model_dispatches == 0


def test_pilot_sqlite_backup_preserves_assets_and_leaves_original_untouched(tmp_path, monkeypatch):
    _, _, db, snapshot, _ = _make_source_catalog(
        tmp_path,
        monkeypatch,
        shot_specs=[(0.0, 2.0), (2.0, 4.0)],
        ready_indexes=(0,),
    )
    orig_bytes = db.read_bytes()
    backup = create_pilot_catalog_backup(db)
    assert backup.parent == db.parent
    assert backup != db and backup.is_file()

    # Relative assets/<sha256>.jpg resolves cleanly from backup; mutating backup doesn't touch original DB.
    from clipflow.application.sources.descriptions import has_ready_description

    with SourceCatalog(backup) as bcat:
        assert has_ready_description(bcat, snapshot["shots"][0], backup.parent) is True
    with closing(sqlite3.connect(str(backup))) as conn:
        conn.execute("DELETE FROM shot_descriptions")
        conn.commit()
    assert db.read_bytes() == orig_bytes

    with pytest.raises(ValueError, match="same|parent|source catalog directory"):
        outside = tmp_path / "nested" / "bad.sqlite3"
        outside.parent.mkdir()
        create_pilot_catalog_backup(db, backup_path=outside)


def test_coordinator_rejects_unsupported_rollout_inputs_before_dispatch(tmp_path, monkeypatch):
    source, audio, db, _, transcript = _make_source_catalog(
        tmp_path,
        monkeypatch,
        shot_specs=[(0.0, 3.0), (3.0, 6.0)],
        ready_indexes=(0, 1),
        transcript_segments=[(0.0, 2.5, "One line")],
    )
    tpath = tmp_path / "transcript.json"
    assert transcript is not None
    tpath.write_text(transcript.model_dump_json(), encoding="utf-8")
    provider = _FullHierarchicalProvider()

    with pytest.raises(ValueError, match="dialogue_retrieval=True"):
        run_hierarchical_edit(
            source,
            audio,
            tmp_path / "out1.mp4",
            provider=provider,
            catalog_path=db,
            duration=3.0,
            max_model_dispatches=10,
            dialogue=True,
            dialogue_retrieval=False,
            transcript_path=tpath,
            encoder=Encoder(),
        )

    with pytest.raises(ValueError, match="dialogue_keywords"):
        run_hierarchical_edit(
            source,
            audio,
            tmp_path / "out2.mp4",
            provider=provider,
            catalog_path=db,
            duration=3.0,
            max_model_dispatches=10,
            dialogue=True,
            dialogue_retrieval=True,
            dialogue_keywords=["neon"],
            transcript_path=tpath,
            encoder=Encoder(),
        )
    assert not provider.requests


def test_coordinator_keeps_rejected_outline_picks_in_rev_0_and_resumes_idempotently(tmp_path, monkeypatch):
    global _BLOCK0_REJECT_IDS
    specs = _make_long_specs()
    # Start with 5 ready shots in block 0 [0,120) and 0 ready shots in block 1 [120,240).
    source, audio, db, snapshot, _ = _make_source_catalog(
        tmp_path,
        monkeypatch,
        shot_specs=specs,
        ready_indexes=(0, 1, 2, 3, 4),
    )
    _BLOCK0_REJECT_IDS = {s["shot_id"] for s in snapshot["shots"][:25]}
    try:
        provider = _FullHierarchicalProvider(reject_block0=True)
        out = tmp_path / "final.mp4"
        result = run_hierarchical_edit(
            source,
            audio,
            out,
            provider=provider,
            catalog_path=db,
            theme="Glowing city street crossing",
            duration=4.5,
            max_model_dispatches=30,
            encoder=Encoder(),
            description_workers=4,
            scene_workers=2,
        )
        assert result["status"] == "planned", result
        assert result["context_policy"] == "hierarchical-context-v1"
        # Live cf04: the checks reject the outline's own picks, which stay, so no revision is spent.
        assert result["revision_id"] == "rev-0"
        assert result["revisions_used"] == 1
        assert Path(result["plan"]).is_file()
        assert Path(result["timing"]).is_file()

        # Verify ledger persisted across all stages <= max_model_dispatches.
        ledger_data = json.loads((out.with_suffix(".catalog-job") / "run_ledger.json").read_text())
        assert len(ledger_data["requests"]) == result["model_dispatches"] <= 30

        # Resuming the completed job does zero model dispatches.
        resumed = run_hierarchical_edit(
            source,
            audio,
            out,
            provider=provider,
            catalog_path=db,
            theme="Glowing city street crossing",
            duration=4.5,
            max_model_dispatches=30,
            encoder=Encoder(),
        )
        assert resumed["status"] == "planned"
        assert resumed["new_model_dispatches"] == 0
        assert len(
            json.loads((out.with_suffix(".catalog-job") / "run_ledger.json").read_text())["requests"]
        ) == len(ledger_data["requests"])
    finally:
        _BLOCK0_REJECT_IDS = set()


def test_coordinator_dialogue_retrieval_single_ledger_end_to_end(tmp_path, monkeypatch):
    specs = [(i * 4.5, i * 4.5 + 4.0) for i in range(10)]
    source, audio, db, snapshot, analysis = _make_source_catalog(
        tmp_path,
        monkeypatch,
        shot_specs=specs,
        ready_indexes=tuple(range(10)),
        transcript_segments=[(0.5, 3.0, "The city wakes under amber light.")],
        source_duration=60.0,
    )
    tpath = tmp_path / "transcript.json"
    assert analysis is not None
    tpath.write_text(analysis.model_dump_json(), encoding="utf-8")

    class _Separator:
        def isolate(self, options, output_dir):
            output_dir.mkdir(parents=True, exist_ok=True)
            out = {}
            for option in options:
                p = output_dir / f"{option.cue_id}.wav"
                wav(p, option.source_end - option.source_start)
                out[option.cue_id] = IsolatedDialogue(str(p), 0.0, option.source_end - option.source_start)
            return out

    monkeypatch.setattr("clipflow.bootstrap.create_dialogue_separator", lambda: _Separator())
    monkeypatch.setattr(
        "clipflow.application.dialogue_reviews.export_moment_audio",
        lambda _video, start, end, target: wav(Path(target), end - start),
    )
    monkeypatch.setattr(
        "clipflow.application.dialogue_music_reviews.export_moment_audio",
        lambda _audio, start, end, target: wav(Path(target), end - start),
    )
    provider = _FullHierarchicalProvider()
    out = tmp_path / "dialogue_final.mp4"

    result = run_hierarchical_edit(
        source,
        audio,
        out,
        provider=provider,
        catalog_path=db,
        theme="Night city reflection",
        duration=4.5,
        max_model_dispatches=24,
        dialogue=True,
        dialogue_retrieval=True,
        voice_budget_seconds=4.0,
        transcript_path=tpath,
        encoder=Encoder(),
    )
    assert result["status"] == "planned", result
    assert Path(result["plan"]).is_file()
    assert Path(result["timing"]).is_file()
    assert Path(result["dialogue_report"]).is_file()

    ledger_data = json.loads((out.with_suffix(".catalog-job") / "run_ledger.json").read_text())
    stages = {item["stage"] for item in ledger_data["requests"]}
    assert "dialogue_scoped_retrieval" in stages
    assert "dialogue_stories" in stages
    assert "source_macro_plan" in stages
    assert "source_chapter_detail" in stages
    assert "dialogue_joint_timing" in stages


def test_coordinator_keeps_rejected_picks_and_diagnoses_evidence_and_tampering(tmp_path, monkeypatch):
    global _BLOCK0_REJECT_IDS
    specs = [(i * 4.5, i * 4.5 + 4.0) for i in range(6)]
    source, audio, db, snapshot, _ = _make_source_catalog(
        tmp_path,
        monkeypatch,
        shot_specs=specs,
        ready_indexes=tuple(range(6)),
        source_duration=40.0,
    )
    _BLOCK0_REJECT_IDS = {s["shot_id"] for s in snapshot["shots"]}
    try:
        out_confirmed = tmp_path / "confirmed_fail.mp4"
        res_conf = run_hierarchical_edit(
            source,
            audio,
            out_confirmed,
            provider=_FullHierarchicalProvider(reject_block0=True),
            catalog_path=db,
            theme="Portrait",
            duration=4.5,
            max_model_dispatches=15,
            encoder=Encoder(),
        )
        # The outline's own picks survive a rejecting check, so confirmed capacity does not run out.
        assert res_conf["status"] == "planned", res_conf
    finally:
        _BLOCK0_REJECT_IDS = set()

    # Empty selection with explored evidence emits no_relevant_evidence.
    res_none = run_hierarchical_edit(
        source,
        audio,
        tmp_path / "no_rel.mp4",
        provider=_FullHierarchicalProvider(empty_selection=True),
        catalog_path=db,
        theme="Unseen volcano",
        duration=4.5,
        max_model_dispatches=10,
        encoder=Encoder(),
    )
    assert res_none["status"] == "no_relevant_evidence"

    # External catalog tampering mid-frozen revision fails explicitly with source_evidence_changed.
    class _TamperingProvider(_FullHierarchicalProvider):
        model = "tamper-probe-v1"

        def generate(self, request: Any, repair_hint: Optional[str] = None) -> str:
            if request.response_schema.__name__ == "SearchVerification":
                with closing(sqlite3.connect(str(db))) as conn:
                    conn.execute(
                        "DELETE FROM shot_descriptions WHERE shot_id = ?", (snapshot["shots"][0]["shot_id"],)
                    )
                    conn.commit()
            return super().generate(request, repair_hint)

    res_tampered = run_hierarchical_edit(
        source,
        audio,
        tmp_path / "tampered.mp4",
        provider=_TamperingProvider(),
        catalog_path=db,
        theme="Portrait",
        duration=4.5,
        max_model_dispatches=15,
        encoder=Encoder(),
    )
    assert res_tampered["status"] == "source_evidence_changed"
