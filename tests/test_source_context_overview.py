"""Offline checks for bounded cacheable source overviews and durable run ledgers."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from clipflow.application.source_context import (
    BlockSummaryResponse,
    ContextBudgetExceededError,
    ManifestShot,
    ModelBudgetExhaustedError,
    OverviewValidationError,
    RunRequestLedger,
    SourceBlock,
    SourceOverview,
    build_block_manifest,
    build_compact_overview_map,
    cached_source_context_request,
    measure_text_request_bytes,
    prepare_source_overview,
    validate_block_summary_response,
)
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog
from clipflow.catalog.cache import save_evidence_image
from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.dialogue import save_transcript


class _FakeOverviewProvider:
    def __init__(self, handler=None, *, name: str = "fake", model: str = "fake-overview-v1") -> None:
        self.name = name
        self.model = model
        self.calls: List[Dict[str, Any]] = []
        self._handler = handler

    def generate(self, request, repair_hint: Optional[str] = None) -> str:
        self.calls.append(request.storyboard)
        if self._handler is not None:
            return self._handler(request)
        stage = request.storyboard["stage"]
        if stage == "source_overview_leaf":
            obs = request.storyboard["observations"]
            segs = request.storyboard["segments"]
            claims = []
            if obs:
                first = obs[0]
                claims.append(
                    {
                        "claim": f"Observed {first['shot_id']}",
                        "shot_ids": [first["shot_id"]],
                        "description_keys": [first["description_key"]],
                        "segment_indexes": [],
                    }
                )
            if segs:
                first_seg = segs[0]
                claims.append(
                    {
                        "claim": f"Spoken segment {first_seg['segment_index']}",
                        "shot_ids": [],
                        "description_keys": [],
                        "segment_indexes": [first_seg["segment_index"]],
                    }
                )
            return json.dumps(
                {
                    "summary": f"Block {request.storyboard['block_index']} p{request.storyboard['page_index']}",
                    "uncertainty": "Partial visual descriptions only.",
                    "claims": claims,
                }
            )
        leaves = request.storyboard["leaf_summaries"]
        first_claim = leaves[0]["claims"][0]
        return json.dumps(
            {
                "summary": f"Rollup block {request.storyboard['block_index']} from {len(leaves)} parts",
                "uncertainty": "Partial visual descriptions only.",
                "claims": [first_claim],
            }
        )


def _seed_catalog(tmp_path: Path, *, describe_indices=(0, 2)):
    source = tmp_path / "video.mp4"
    db = tmp_path / "catalog.sqlite3"
    source.write_bytes(b"fake video bytes")
    intervals = [
        (5.0, 15.0),
        (25.0, 35.0),
        (130.0, 145.0),
        (250.0, 265.0),
    ]
    candidates = [
        CandidateSegment(asset_id="src", file_path=str(source), source_start=s, source_end=e)
        for s, e in intervals
    ]
    with SourceCatalog(db) as catalog:
        snapshot = catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
        for idx in describe_indices:
            shot = snapshot["shots"][idx]
            s, e = intervals[idx]
            evidence = {
                **save_evidence_image(tmp_path, f"img-{idx}".encode()),
                "sample_times": [s + 1.0],
                "source_range": [s, e],
                "mime_type": "image/jpeg",
            }
            row = catalog.prepare_description(shot["shot_id"], {"model": "test"}, evidence)
            catalog.finish_description(
                row["key"],
                description={
                    "subject": f"Subject {idx}",
                    "action": f"Action {idx}",
                    "final_visible_state": f"State {idx}",
                    "action_completion": "visible",
                    "uncertainty": "",
                },
            )
        speech = SpeechAnalysis(
            file_path=str(source),
            language="ja",
            duration=300.0,
            segments=[
                SpeechSegment(text="First line", start=6.0, end=10.0),
                SpeechSegment(text="Middle silence line", start=132.0, end=136.0),
            ],
        )
        transcript_id = save_transcript(catalog.connection, snapshot["source_id"], speech)
    return db, snapshot, transcript_id


def test_validate_block_summary_rejects_invented_refs_and_oversized_utf8():
    valid_key = ("shot_1", "rec_1", "ev_1")
    valid_raw = json.dumps(
        {
            "summary": "Valid summary",
            "uncertainty": "Some shots undescribed.",
            "claims": [
                {
                    "claim": "Action seen",
                    "shot_ids": ["shot_1"],
                    "description_keys": [list(valid_key)],
                    "segment_indexes": [3],
                }
            ],
        }
    )
    parsed = validate_block_summary_response(
        valid_raw,
        valid_shot_ids={"shot_1"},
        valid_description_keys={valid_key},
        valid_segment_indexes={3},
    )
    assert parsed.summary == "Valid summary"

    # Reject unknown shot_id, description_key, segment_index, missing refs and multibyte UTF-8 overflow.
    bad_cases = [
        ("unknown shot_id", {"shot_ids": ["invented"], "description_keys": [], "segment_indexes": []}),
        (
            "unknown description_key",
            {"shot_ids": [], "description_keys": [["shot_1", "rec_1", "wrong"]], "segment_indexes": []},
        ),
        ("unknown segment_index", {"shot_ids": [], "description_keys": [], "segment_indexes": [99]}),
        ("at least one", {"shot_ids": [], "description_keys": [], "segment_indexes": []}),
    ]
    for pattern, refs in bad_cases:
        payload = {
            "summary": "Ok",
            "uncertainty": "Partial.",
            "claims": [{"claim": "Claim", **refs}],
        }
        with pytest.raises(OverviewValidationError, match=pattern):
            validate_block_summary_response(
                json.dumps(payload),
                valid_shot_ids={"shot_1"},
                valid_description_keys={valid_key},
                valid_segment_indexes={3},
            )

    # 200 Cyrillic chars <= 512 chars, but 400-600 UTF-8 bytes (> 512 bytes when 260 chars).
    multibyte_summary = "й" * 260
    assert len(multibyte_summary) == 260
    assert len(multibyte_summary.encode("utf-8")) == 520
    with pytest.raises(OverviewValidationError, match="UTF-8 bytes"):
        validate_block_summary_response(
            json.dumps(
                {
                    "summary": multibyte_summary,
                    "uncertainty": "Partial.",
                    "claims": [
                        {"claim": "C", "shot_ids": ["shot_1"], "description_keys": [], "segment_indexes": []}
                    ],
                }
            ),
            valid_shot_ids={"shot_1"},
            valid_description_keys={valid_key},
            valid_segment_indexes={3},
        )


def test_paginate_and_rollup_oversize_block_and_reject_single_oversized_item(tmp_path):
    db, snapshot, transcript_id = _seed_catalog(tmp_path, describe_indices=(0,))
    shot0 = snapshot["shots"][0]
    with SourceCatalog(db) as catalog:
        big_text = "word " * 160
        speech = SpeechAnalysis(
            file_path=snapshot["source_path"],
            language="en",
            duration=120.0,
            segments=[
                SpeechSegment(text=f"seg{i} {big_text}", start=float(i * 5 + 1), end=float(i * 5 + 4))
                for i in range(6)
            ],
        )
        long_tid = save_transcript(catalog.connection, snapshot["source_id"], speech)

    provider = _FakeOverviewProvider()
    ledger_path = tmp_path / "ledger.json"
    with SourceCatalog(db) as catalog:
        with RunRequestLedger.open(ledger_path, identity={"test": "oversize"}, max_requests=20) as ledger:
            # Force paging inside block 0 using a tight request budget (overhead ~1.8 KB, limit 4.5 KB).
            result = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=tmp_path / "cache",
                ledger=ledger,
                source_duration=300.0,
                transcript_id=long_tid,
                max_request_bytes=4500,
            )
            assert result.status == "ready"
            assert result.overview is not None
            block0 = result.overview.blocks[0]
            assert block0.leaf_pages >= 2
            assert block0.rollup_levels >= 1
            assert result.model_dispatches == block0.leaf_pages + block0.rollup_levels

            # A single evidence item exceeding the request byte budget fails explicitly without truncation.
            too_tight = prepare_source_overview(
                catalog=catalog,
                source_id=snapshot["source_id"],
                analysis_version=SOURCE_ANALYSIS_VERSION,
                provider=provider,
                cache_root=tmp_path / "cache-tight",
                ledger=ledger,
                source_duration=300.0,
                transcript_id=long_tid,
                max_request_bytes=2200,
            )
            assert too_tight.status == "context_budget_exceeded"
            assert "exceeds" in (too_tight.error or "")
            assert shot0["shot_id"]


def test_overview_cache_reuse_block_isolation_and_unexplored_blocks(tmp_path):
    db, snapshot, transcript_id = _seed_catalog(tmp_path, describe_indices=(0,))
    cache_dir = tmp_path / "cache"
    ledger_path = tmp_path / "ledger.json"
    provider = _FakeOverviewProvider()

    # Block 0 has obs+seg, Block 1 has seg only, Block 2 has shot 3 (undescribed) and 0 segments -> unexplored.
    with (
        SourceCatalog(db) as catalog,
        RunRequestLedger.open(ledger_path, identity={"test": "cache"}, max_requests=10) as ledger,
    ):
        first = prepare_source_overview(
            catalog=catalog,
            source_id=snapshot["source_id"],
            analysis_version=SOURCE_ANALYSIS_VERSION,
            provider=provider,
            cache_root=cache_dir,
            ledger=ledger,
            source_duration=300.0,
            transcript_id=transcript_id,
        )
        assert first.status == "ready"
        assert first.overview is not None
        assert [b.status for b in first.overview.blocks] == ["summarized", "summarized", "unexplored"]
        assert first.model_dispatches == 2
        assert first.cache_hits == 0
        assert ledger.total_dispatches == 2

        compact = build_compact_overview_map(first.overview)
        assert len(compact["blocks"]) == 3
        assert all("shot_ids" not in b and "claims" not in b for b in compact["blocks"])

        # Re-running (e.g. for another brief) reuses every block from cache with 0 model dispatches.
        second = prepare_source_overview(
            catalog=catalog,
            source_id=snapshot["source_id"],
            analysis_version=SOURCE_ANALYSIS_VERSION,
            provider=provider,
            cache_root=cache_dir,
            ledger=ledger,
            source_duration=300.0,
            transcript_id=transcript_id,
        )
        assert second.status == "ready"
        assert second.overview is not None
        assert second.overview.overview_digest == first.overview.overview_digest
        assert second.model_dispatches == 0
        assert second.cache_hits == 2
        assert ledger.total_dispatches == 2

        # Adding a description to shot 2 (in Block 1) recomputes ONLY Block 1; Block 0 hits cache!
        shot2 = snapshot["shots"][2]
        evidence2 = {
            **save_evidence_image(tmp_path, b"img-2"),
            "sample_times": [131.0],
            "source_range": [130.0, 145.0],
            "mime_type": "image/jpeg",
        }
        row2 = catalog.prepare_description(shot2["shot_id"], {"model": "test"}, evidence2)
        catalog.finish_description(
            row2["key"],
            description={
                "subject": "Added subject",
                "action": "Added action",
                "final_visible_state": "Added state",
                "action_completion": "visible",
                "uncertainty": "",
            },
        )
        third = prepare_source_overview(
            catalog=catalog,
            source_id=snapshot["source_id"],
            analysis_version=SOURCE_ANALYSIS_VERSION,
            provider=provider,
            cache_root=cache_dir,
            ledger=ledger,
            source_duration=300.0,
            transcript_id=transcript_id,
        )
        assert third.status == "ready"
        assert third.overview is not None
        assert third.model_dispatches == 1
        assert third.cache_hits == 1
        assert third.overview.overview_digest != first.overview.overview_digest


def test_compact_overview_map_rejects_oversized_map():
    shots = [ManifestShot("s1", 0.0, 10.0)]
    manifest = build_block_manifest(source_id="src", analysis_id="ana", source_duration=250.0, shots=shots)
    block_ovs = tuple(_make_dummy_block_overview(block, summary="x" * 400) for block in manifest.blocks)
    overview = SourceOverview(
        overview_digest="d", recipe_version="source-overview-v1", manifest=manifest, blocks=block_ovs
    )
    with pytest.raises(ContextBudgetExceededError, match="UTF-8 bytes"):
        build_compact_overview_map(overview, max_bytes=1200)


def _make_dummy_block_overview(block: SourceBlock, *, summary: str):
    from clipflow.application.source_context.models import BlockOverview

    return BlockOverview(
        block=block,
        status="unexplored",
        summary=summary,
        uncertainty="Unknown.",
        claims=(),
        evidence_digest="e",
        leaf_pages=0,
        rollup_levels=0,
        model_dispatches=0,
        cache_hits=0,
    )


def test_durable_ledger_reserves_before_call_counts_failures_and_resumes(tmp_path):
    db, snapshot, transcript_id = _seed_catalog(tmp_path, describe_indices=(0, 2))
    cache_dir = tmp_path / "cache"
    ledger_path = tmp_path / "ledger.json"

    observed_pre_call_status: List[str] = []

    class _InspectingProvider(_FakeOverviewProvider):
        def generate(self, request, repair_hint=None):
            saved = json.loads(ledger_path.read_text(encoding="utf-8"))
            observed_pre_call_status.append(saved["requests"][-1]["status"])
            return super().generate(request, repair_hint=repair_hint)

    provider = _InspectingProvider()
    with (
        SourceCatalog(db) as catalog,
        RunRequestLedger.open(ledger_path, identity={"job": "resume-test"}, max_requests=1) as ledger,
    ):
        ledger.require_wave_budget(1, min_remaining_after=0)
        with pytest.raises(ModelBudgetExhaustedError):
            ledger.require_wave_budget(1, min_remaining_after=1)

        partial = prepare_source_overview(
            catalog=catalog,
            source_id=snapshot["source_id"],
            analysis_version=SOURCE_ANALYSIS_VERSION,
            provider=provider,
            cache_root=cache_dir,
            ledger=ledger,
            source_duration=300.0,
            transcript_id=transcript_id,
        )
        assert partial.status == "model_budget_exhausted"
        assert len(partial.completed_block_ids) == 1
        assert len(partial.missing_block_ids) == 2
        assert observed_pre_call_status == ["reserved"]
        assert ledger.total_dispatches == 1

    # Resuming with a larger budget reuses cached Block 0 for 0 quota and finishes Block 1.
    with (
        SourceCatalog(db) as catalog,
        RunRequestLedger.open(ledger_path, identity={"job": "resume-test"}, max_requests=3) as resumed_ledger,
    ):
        resumed = prepare_source_overview(
            catalog=catalog,
            source_id=snapshot["source_id"],
            analysis_version=SOURCE_ANALYSIS_VERSION,
            provider=provider,
            cache_root=cache_dir,
            ledger=resumed_ledger,
            source_duration=300.0,
            transcript_id=transcript_id,
        )
        assert resumed.status == "ready"
        assert resumed.model_dispatches == 1
        assert resumed.cache_hits == 1
        assert resumed_ledger.total_dispatches == 2

    # Identity mismatch on existing ledger is rejected.
    with pytest.raises(ValueError, match="identity changed"):
        with RunRequestLedger.open(ledger_path, identity={"job": "other"}, max_requests=3):
            pass


def test_ledger_counts_failed_attempts_and_caps_concurrent_waves(tmp_path):
    ledger_path = tmp_path / "concurrent-ledger.json"

    class _FlakyProvider:
        name = "flaky"
        model = "flaky-1"
        supports_concurrent_requests = True

        def generate(self, request, repair_hint=None):
            raise RuntimeError("boom")

    with RunRequestLedger.open(ledger_path, identity={"job": "flaky"}, max_requests=2) as ledger:
        wrapped = ledger.provider_for(_FlakyProvider(), stage="source_overview_leaf")
        from clipflow.contracts.inference import DirectorRequest

        req = DirectorRequest("p", {"a": 1}, [], BlockSummaryResponse)
        with pytest.raises(RuntimeError, match="boom"):
            wrapped.generate(req)
        assert ledger.total_dispatches == 1
        assert ledger.snapshot()["requests"][0]["status"] == "failed"

        # Concurrent threads share the atomic reservation cap.
        class _ConcurrentOk:
            name = "ok"
            model = "ok-1"
            supports_concurrent_requests = True

            def generate(self, request, repair_hint=None):
                return "{}"

        ok_wrapped = ledger.provider_for(_ConcurrentOk(), stage="source_overview_leaf")
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(ok_wrapped.generate, req) for _ in range(4)]
        outcomes = []
        for f in futures:
            try:
                outcomes.append(("ok", f.result()))
            except ModelBudgetExhaustedError:
                outcomes.append(("exhausted", None))
        assert sum(1 for kind, _ in outcomes if kind == "ok") == 1
        assert sum(1 for kind, _ in outcomes if kind == "exhausted") == 3
        assert ledger.total_dispatches == 2


def test_source_context_overview_imports_without_media_or_sqlite():
    code = """
import sys
from clipflow.application.source_context import BlockSummaryResponse, RunRequestLedger
assert not any(name in sys.modules for name in ("sqlite3", "cv2", "scenedetect", "librosa"))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_measure_text_request_bytes_and_cache_namespace_guard(tmp_path):
    from clipflow.contracts.inference import DirectorRequest

    small = DirectorRequest("prompt", {"x": "a"}, [], BlockSummaryResponse)
    large = DirectorRequest("prompt", {"x": "й" * 100}, [], BlockSummaryResponse)
    assert measure_text_request_bytes(large) - measure_text_request_bytes(small) == 199
    with pytest.raises(ValueError, match="Unknown source-context cache namespace"):
        cached_source_context_request(tmp_path, small, _FakeOverviewProvider(), "sequence-needs")
