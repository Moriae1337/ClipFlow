"""Offline checks for deterministic hierarchical source-context block manifests."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest

from clipflow.application.source_context import (
    BlockManifest,
    BlockRecipe,
    ManifestShot,
    ManifestSpeechSegment,
    build_block_manifest,
    compute_block_bounds,
    manifest_to_dict,
)


def test_compute_block_bounds_scales_up_to_32_blocks_and_matches_long_source():
    short_width, short_bounds = compute_block_bounds(45.5)
    assert short_width == 120
    assert short_bounds == ((0.0, 45.5),)

    long_source_width, long_source_bounds = compute_block_bounds(2223.032)
    assert long_source_width == 120
    assert len(long_source_bounds) == 19
    assert long_source_bounds[0] == (0.0, 120.0)
    assert long_source_bounds[-2] == (2040.0, 2160.0)
    assert long_source_bounds[-1] == (2160.0, 2223.032)

    exact_width, exact_bounds = compute_block_bounds(3840.0)
    assert exact_width == 120
    assert len(exact_bounds) == 32
    assert exact_bounds[-1] == (3720.0, 3840.0)

    long_width, long_bounds = compute_block_bounds(7200.0)
    assert long_width == 225
    assert len(long_bounds) == 32
    assert long_bounds[0] == (0.0, 225.0)
    assert long_bounds[-1] == (6975.0, 7200.0)

    custom_width, custom_bounds = compute_block_bounds(
        9.0 + 1e-15, BlockRecipe(version="custom-v1", min_block_seconds=1, max_blocks=3)
    )
    assert custom_width == 4
    assert len(custom_bounds) == 3
    assert custom_bounds[-1][1] == 9.0 + 1e-15


def test_manifest_handles_boundaries_crossings_gaps_nonzero_starts_and_overlaps():
    shots = [
        ManifestShot("s_nonzero", 10.0, 50.0),
        ManifestShot("s_exact_mid", 110.0, 130.0),
        ManifestShot("s_multi_block", 0.0, 300.0),
        ManifestShot("s_tail", 260.0, 290.0),
    ]
    segments = [
        ManifestSpeechSegment(0, 15.0, 25.0),
        ManifestSpeechSegment(1, 20.0, 35.0),
        ManifestSpeechSegment(2, 118.0, 126.0),
    ]
    manifest = build_block_manifest(
        source_id="src_1",
        analysis_id="ana_1",
        source_duration=350.0,
        shots=shots,
        ready_description_keys=[
            ("s_nonzero", "rec_1", "ev_1"),
            ("s_tail", "rec_1", "ev_2"),
        ],
        transcript_id="src_1:tr_1",
        segments=segments,
    )

    assert isinstance(manifest, BlockManifest)
    assert manifest.block_width == 120
    assert [(b.start, b.end) for b in manifest.blocks] == [
        (0.0, 120.0),
        (120.0, 240.0),
        (240.0, 350.0),
    ]

    # Canonical placement puts every shot and segment in exactly one block.
    all_canonical_shots = [sid for block in manifest.blocks for sid in block.shot_ids]
    all_canonical_segments = [idx for block in manifest.blocks for idx in block.segment_indexes]
    assert len(all_canonical_shots) == 4
    assert set(all_canonical_shots) == {"s_nonzero", "s_exact_mid", "s_multi_block", "s_tail"}
    assert all_canonical_segments == [0, 1, 2]

    b0, b1, b2 = manifest.blocks
    # s_exact_mid has midpoint 120.0 -> goes canonically to b1 [120, 240).
    assert b0.shot_ids == ("s_nonzero",)
    assert b1.shot_ids == ("s_multi_block", "s_exact_mid")
    assert b2.shot_ids == ("s_tail",)

    # Cross-boundary records remain whole and appear in overlapping refs of each touched block.
    assert b0.overlapping_shot_ids == ("s_multi_block", "s_nonzero", "s_exact_mid")
    assert b1.overlapping_shot_ids == ("s_multi_block", "s_exact_mid")
    assert b2.overlapping_shot_ids == ("s_multi_block", "s_tail")

    # Segment 2 [118, 126] has midpoint 122.0 -> canonical b1, overlaps b0 and b1.
    assert b0.segment_indexes == (0, 1)
    assert b0.overlapping_segment_indexes == (0, 1, 2)
    assert b1.segment_indexes == (2,)
    assert b1.overlapping_segment_indexes == (2,)
    assert b2.segment_indexes == ()
    assert b2.overlapping_segment_indexes == ()

    # Overlapping intervals are unioned, not double-counted.
    assert b0.coverage.shot_covered_seconds == pytest.approx(120.0)
    assert b0.coverage.unindexed_seconds == pytest.approx(0.0)
    assert b0.coverage.described_shot_covered_seconds == pytest.approx(40.0)
    assert b0.coverage.speech_covered_seconds == pytest.approx(22.0)  # [15, 35] (20s) + [118, 120] (2s)
    assert "partial_described_coverage" in b0.coverage.limitations
    assert "boundary_crossing_shots" in b0.coverage.limitations
    assert "boundary_crossing_segments" in b0.coverage.limitations

    assert b1.coverage.described_shot_count == 0
    assert b1.coverage.described_overlapping_shot_count == 0
    assert "no_described_shots" in b1.coverage.limitations


def test_manifest_reports_gaps_empty_blocks_and_transcript_states_honestly():
    no_transcript = build_block_manifest(
        source_id="src_gap",
        analysis_id="ana_gap",
        source_duration=300.0,
        shots=[ManifestShot("s1", 25.0, 45.0)],
        ready_description_keys=[],
        transcript_id=None,
        segments=[],
    )
    b0, b1, b2 = no_transcript.blocks
    assert b0.coverage.shot_covered_seconds == pytest.approx(20.0)
    assert b0.coverage.unindexed_seconds == pytest.approx(100.0)
    assert b0.coverage.has_transcript is False
    assert b0.coverage.limitations == ("no_transcript", "partial_indexed_coverage", "no_described_shots")
    assert b1.coverage.shot_covered_seconds == 0.0
    assert b1.coverage.unindexed_seconds == pytest.approx(120.0)
    assert b1.coverage.limitations == ("no_transcript", "no_indexed_shots", "no_described_shots")
    assert b2.coverage.unindexed_seconds == pytest.approx(60.0)

    empty_transcript = build_block_manifest(
        source_id="src_gap",
        analysis_id="ana_gap",
        source_duration=300.0,
        shots=[],
        transcript_id="src_gap:empty",
        segments=[],
    )
    assert empty_transcript.blocks[0].coverage.has_transcript is True
    assert empty_transcript.blocks[0].coverage.limitations == ("no_indexed_shots", "no_described_shots")


def test_manifest_is_order_invariant_and_keeps_block_ids_across_new_evidence():
    shots = [
        ManifestShot("s1", 5.0, 20.0),
        ManifestShot("s2", 20.0, 20.0 + 30.0),
        ManifestShot("s3", 125.0, 145.0),
        ManifestShot("s4", 245.0, 265.0),
    ]
    keys = [
        ("s1", "rec_b", "ev_2"),
        ("s1", "rec_a", "ev_1"),
        ("s4", "rec_a", "ev_3"),
    ]
    segments = [
        ManifestSpeechSegment(0, 6.0, 12.0),
        ManifestSpeechSegment(1, 130.0, 138.0),
        ManifestSpeechSegment(2, 248.0, 255.0),
    ]
    baseline = build_block_manifest(
        source_id="src_1",
        analysis_id="ana_1",
        source_duration=280.0,
        shots=shots,
        ready_description_keys=keys,
        transcript_id="src_1:tr_1",
        segments=segments,
    )

    rng = random.Random(42)
    shuffled_shots = list(shots)
    shuffled_keys = list(keys)
    shuffled_segments = list(segments)
    rng.shuffle(shuffled_shots)
    rng.shuffle(shuffled_keys)
    rng.shuffle(shuffled_segments)

    reordered = build_block_manifest(
        source_id="src_1",
        analysis_id="ana_1",
        source_duration=280.0,
        shots=shuffled_shots,
        ready_description_keys=shuffled_keys,
        transcript_id="src_1:tr_1",
        segments=shuffled_segments,
    )
    assert reordered == baseline
    assert manifest_to_dict(reordered) == manifest_to_dict(baseline)
    json.dumps(manifest_to_dict(baseline), allow_nan=False)

    # Adding transcript and ready descriptions keeps every block_id identical.
    bare = build_block_manifest(
        source_id="src_1",
        analysis_id="ana_1",
        source_duration=280.0,
        shots=shots,
    )
    assert [b.block_id for b in bare.blocks] == [b.block_id for b in baseline.blocks]
    assert bare.manifest_id != baseline.manifest_id

    # Changing analysis_id or recipe changes block_ids.
    other_analysis = build_block_manifest(
        source_id="src_1",
        analysis_id="ana_2",
        source_duration=280.0,
        shots=shots,
    )
    assert [b.block_id for b in other_analysis.blocks] != [b.block_id for b in bare.blocks]

    with pytest.raises(FrozenInstanceError):
        baseline.blocks[0].start = 1.0  # type: ignore[misc]


def test_manifest_rejects_invalid_inputs():
    valid_shot = [ManifestShot("s1", 0.0, 10.0)]
    with pytest.raises(ValueError, match="source_duration"):
        build_block_manifest(source_id="s", analysis_id="a", source_duration=0, shots=[])
    with pytest.raises(ValueError, match="source_duration"):
        build_block_manifest(source_id="s", analysis_id="a", source_duration=True, shots=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Duplicate shot_id"):
        build_block_manifest(
            source_id="s",
            analysis_id="a",
            source_duration=50.0,
            shots=[ManifestShot("s1", 0.0, 5.0), ManifestShot("s1", 5.0, 10.0)],
        )
    with pytest.raises(ValueError, match="bounds"):
        build_block_manifest(
            source_id="s",
            analysis_id="a",
            source_duration=50.0,
            shots=[ManifestShot("s1", 10.0, 55.0)],
        )
    with pytest.raises(ValueError, match="unknown shot_id"):
        build_block_manifest(
            source_id="s",
            analysis_id="a",
            source_duration=50.0,
            shots=valid_shot,
            ready_description_keys=[("missing", "rec", "ev")],
        )
    with pytest.raises(ValueError, match="Duplicate ready description key"):
        build_block_manifest(
            source_id="s",
            analysis_id="a",
            source_duration=50.0,
            shots=valid_shot,
            ready_description_keys=[("s1", "rec", "ev"), ("s1", "rec", "ev")],
        )
    with pytest.raises(ValueError, match="transcript_id"):
        build_block_manifest(
            source_id="s",
            analysis_id="a",
            source_duration=50.0,
            shots=valid_shot,
            segments=[ManifestSpeechSegment(0, 1.0, 3.0)],
        )
    with pytest.raises(ValueError, match="Duplicate segment_index"):
        build_block_manifest(
            source_id="s",
            analysis_id="a",
            source_duration=50.0,
            shots=valid_shot,
            transcript_id="t1",
            segments=[ManifestSpeechSegment(0, 1.0, 3.0), ManifestSpeechSegment(0, 4.0, 6.0)],
        )


def test_source_context_manifest_imports_without_media_or_sqlite():
    code = """
import sys
from clipflow.application.source_context import ManifestShot, build_block_manifest
manifest = build_block_manifest(
    source_id="src", analysis_id="ana", source_duration=150.0,
    shots=[ManifestShot("s1", 0.0, 10.0)],
)
assert len(manifest.blocks) == 2
assert not any(name in sys.modules for name in ("sqlite3", "cv2", "scenedetect", "librosa"))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
