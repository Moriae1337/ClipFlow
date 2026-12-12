"""A library draft uses cached evidence, exact provenance and distinct source footage."""

import json
import shutil

import cv2
import numpy as np
import pytest
import soundfile as sf

from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog
from clipflow.catalog.cache import save_evidence_image
from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.plan import EditPlan
from clipflow.interfaces.cli import main


@pytest.fixture
def library(tmp_path):
    db = tmp_path / "catalog.sqlite3"
    audio = tmp_path / "music.wav"
    sf.write(audio, np.sin(np.arange(8 * 24000) * 2 * np.pi * 440 / 24000) * 0.2, 24000)

    def add(name, color, descriptions, version=SOURCE_ANALYSIS_VERSION, shot_seconds=2):
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 96))
        assert writer.isOpened()
        for _ in range(24 * shot_seconds * len(descriptions)):
            writer.write(np.full((96, 160, 3), color, dtype=np.uint8))
        writer.release()
        with SourceCatalog(db) as catalog:
            snapshot = catalog.import_source(
                path,
                [
                    CandidateSegment(
                        asset_id="s",
                        file_path=str(path),
                        source_start=i * shot_seconds,
                        source_end=(i + 1) * shot_seconds,
                        peak_motion_time=i * shot_seconds + 1,
                    )
                    for i in range(len(descriptions))
                ],
                analysis_version=version,
            )
            _, jpg = cv2.imencode(".jpg", np.full((96, 160, 3), color, dtype=np.uint8))
            for i, text in enumerate(descriptions):
                if text is None:
                    continue
                evidence = {
                    **save_evidence_image(tmp_path, jpg.tobytes()),
                    "source_range": [i * shot_seconds, (i + 1) * shot_seconds],
                    "sample_times": [i * shot_seconds + 0.2, i * shot_seconds + 1, i * shot_seconds + 1.8],
                    "mime_type": "image/jpeg",
                }
                row = catalog.prepare_description(
                    snapshot["shots"][i]["shot_id"], {"model": "cached-test"}, evidence
                )
                catalog.finish_description(
                    row["key"],
                    description={
                        "subject": text,
                        "action": "holds position",
                        "final_visible_state": text,
                        "action_completion": "uncertain",
                        "uncertainty": "",
                    },
                )
        return path, snapshot

    return tmp_path, db, audio, add


def draft(db, audio, output, queries, **kwargs):
    from clipflow.application.editing.library import generate_library_cut

    return generate_library_cut(db, audio, output, queries=queries, duration=2, **kwargs)


def test_cli_renders_two_sources_and_records_exact_clip_provenance(library, capsys):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["red person"])
    add("blue.mp4", (240, 0, 0), ["blue person"])
    output = root / "draft"
    assert (
        main(
            [
                "generate-library",
                "--catalog",
                str(db),
                "--audio",
                str(audio),
                "--output-dir",
                str(output),
                "--query",
                "red",
                "--query",
                "blue",
                "--duration",
                "2",
                "--render-preview",
                "--scene-workers",
                "2",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "rendered"
    report = json.loads((output / "report.json").read_text())
    plan = EditPlan.model_validate_json((output / "plan.json").read_text())
    assert report["model_dispatches"] == 0
    assert report["inspection"]["workers"] == 2
    assert len({s["source_id"] for s in report["selected"]}) == 2
    assert sum(s["frames"] for s in report["selected"]) == 60
    assert all(s["frames"] <= 30 and s["analysis_id"] and s["description_key"] for s in report["selected"])
    assert plan.total_visual_duration == pytest.approx(2)
    capture = cv2.VideoCapture(str(output / "preview.mp4"))
    colors = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        colors.append(int(np.argmax(frame.mean(axis=(0, 1)))))
    capture.release()
    assert colors == [2] * 30 + [0] * 30
    assert "red" in (output / "review.html").read_text(encoding="utf-8")


def test_direct_window_import_uses_one_snapshot_across_catalog_and_search(library):
    from clipflow.catalog.library_search import library_coverage, search_library_descriptions
    from clipflow.scenes.adapters.windows import window_version

    _, db, _, add = library
    path, first = add("solo.mp4", (0, 0, 240), ["sunrise"], version=window_version())
    with SourceCatalog(db) as catalog:
        def assert_selected(snapshot, term):
            selected = catalog.get_source_analysis(first["source_id"], SOURCE_ANALYSIS_VERSION)
            hits = search_library_descriptions(catalog.connection, term, SOURCE_ANALYSIS_VERSION)
            assert [hit["analysis_id"] for hit in hits] == [selected["analysis_id"]] == [snapshot["analysis_id"]]
            assert library_coverage(catalog.connection, SOURCE_ANALYSIS_VERSION) == dict(
                indexed_sources=1, total_shots=1, ready_shots=1)

        assert_selected(first, "sunrise")
        candidate = CandidateSegment(asset_id="s", file_path=str(path), source_start=0, source_end=2)
        for version, term in [(window_version() + "-later", "sunset"), (SOURCE_ANALYSIS_VERSION, "midday")]:
            snapshot = catalog.import_source(path, [candidate], analysis_version=version)
            row = catalog.prepare_description(snapshot["shots"][0]["shot_id"], {"model": "test"}, {"image": term})
            catalog.finish_description(row["key"], description={"subject": term, "action": "", "final_visible_state": ""})
            if version == SOURCE_ANALYSIS_VERSION:
                assert_selected(snapshot, term)
                assert not search_library_descriptions(catalog.connection, "sunrise", SOURCE_ANALYSIS_VERSION)
            else:
                assert_selected(first, "sunrise")
                assert not search_library_descriptions(catalog.connection, term, SOURCE_ANALYSIS_VERSION)


def test_global_retrieval_balances_sources_and_excludes_old_analysis(library):
    from clipflow.catalog.library_search import search_library_descriptions

    root, db, audio, add = library
    _, first = add("many.mp4", (0, 0, 240), ["person"] * 8)
    _, second = add("few.mp4", (240, 0, 0), ["person"])
    with SourceCatalog(db) as catalog:
        hits = search_library_descriptions(catalog.connection, "person", SOURCE_ANALYSIS_VERSION, limit=2)
        assert {h["source_id"] for h in hits} == {first["source_id"], second["source_id"]}
        assert all(h["analysis_id"] and h["candidate"] and h["description_key"] for h in hits)
    source = root / "many.mp4"
    with SourceCatalog(db) as catalog:
        historical = catalog.import_source(
            source,
            [
                CandidateSegment(
                    asset_id="s",
                    file_path=str(source),
                    source_start=0,
                    source_end=1,
                )
            ],
            analysis_version="historical",
        )
        row = catalog.prepare_description(
            historical["shots"][0]["shot_id"], {"model": "old"}, {"image": "old"}
        )
        catalog.finish_description(
            row["key"], description={"subject": "secret", "action": "", "final_visible_state": ""}
        )
        assert search_library_descriptions(catalog.connection, "secret", SOURCE_ANALYSIS_VERSION) == []


def test_missing_descriptions_produce_coverage_report_without_a_plan(library):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), [None, None])
    result = draft(db, audio, root / "empty-draft", ["person"])
    assert result["status"] == "insufficient_context"
    report = json.loads((root / "empty-draft" / "report.json").read_text())
    assert report["coverage"]["total_shots"] == 2
    assert report["coverage"]["ready_shots"] == 0
    assert not (root / "empty-draft" / "plan.json").exists()
    assert (root / "empty-draft" / "review.html").exists()


def test_one_source_cannot_fill_the_cut_by_repetition(library):
    root, db, audio, add = library
    add("one.mp4", (0, 0, 240), ["person"] * 3)
    result = draft(db, audio, root / "one-source", ["person"])
    assert result["status"] == "insufficient_capacity"
    assert not (root / "one-source" / "plan.json").exists()


def test_partial_coverage_can_produce_a_draft_but_is_disclosed(library):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person", None])
    add("blue.mp4", (240, 0, 0), ["person"])
    assert draft(db, audio, root / "partial", ["person"])["status"] == "planned"
    report = json.loads((root / "partial" / "report.json").read_text())
    assert report["coverage"]["ready_shots"] == 2
    assert report["coverage"]["total_shots"] == 3


def test_changed_source_is_not_silently_used(library):
    root, db, audio, add = library
    source, _ = add("red.mp4", (0, 0, 240), ["person"])
    add("blue.mp4", (240, 0, 0), ["person"])
    with source.open("ab") as handle:
        handle.write(b"changed")
    result = draft(db, audio, root / "changed", ["person"])
    assert result["status"] == "insufficient_capacity"
    report = json.loads((root / "changed" / "report.json").read_text())
    assert any("content" in item["reason"].lower() for item in report["excluded"])
    assert not (root / "changed" / "plan.json").exists()


def test_relocated_identical_content_uses_a_registered_copy(library):
    root, db, audio, add = library
    original, snapshot = add("red.mp4", (0, 0, 240), ["person"])
    add("blue.mp4", (240, 0, 0), ["person"])
    copy = root / "copy.mp4"
    shutil.copyfile(original, copy)
    from clipflow.application.sources.inventory import import_videos

    import_videos(root, db)
    original.unlink()
    result = draft(db, audio, root / "relocated", ["person"])
    assert result["status"] == "planned"
    plan = EditPlan.model_validate_json((root / "relocated" / "plan.json").read_text())
    assert str(copy) in {c.asset_path for c in plan.clips}


def test_existing_destination_is_never_overwritten(library):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person"])
    output = root / "existing"
    output.mkdir()
    sentinel = output / "plan.json"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        draft(db, audio, output, ["person"])
    assert sentinel.read_text() == "keep"


def test_candidate_budget_is_reported_instead_of_dropping_a_query(library):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["red"])
    add("blue.mp4", (240, 0, 0), ["blue"])
    result = draft(db, audio, root / "budget", ["red", "blue"], max_candidates=1)
    assert result["status"] == "search_budget_exhausted"
    assert not (root / "budget" / "plan.json").exists()


def test_mutation_during_render_removes_unverified_preview(library, monkeypatch):
    from clipflow.application.editing import library as module

    root, db, audio, add = library
    source, _ = add("red.mp4", (0, 0, 240), ["person"])
    add("blue.mp4", (240, 0, 0), ["person"])

    def render(plan, path, **kwargs):
        Path(path).write_bytes(b"not a valid preview")
        with source.open("ab") as handle:
            handle.write(b"changed")

    from pathlib import Path

    monkeypatch.setattr(module, "render_preview", render)
    result = draft(db, audio, root / "mutated", ["person"], render=True)
    assert result["status"] == "error"
    assert not (root / "mutated" / "preview.mp4").exists()
    assert not (root / "mutated" / "plan.json").exists()


def test_corrupt_cached_evidence_is_excluded(library):
    root, db, audio, add = library
    _, snapshot = add("red.mp4", (0, 0, 240), ["person"])
    add("blue.mp4", (240, 0, 0), ["person"])
    with SourceCatalog(db) as catalog:
        image = json.loads(
            catalog.connection.execute(
                "SELECT evidence_json FROM shot_descriptions WHERE shot_id=?",
                (snapshot["shots"][0]["shot_id"],),
            ).fetchone()[0]
        )["image"]
    (root / image).write_bytes(b"broken")
    assert draft(db, audio, root / "corrupt", ["person"])["status"] == "insufficient_capacity"
    report = json.loads((root / "corrupt" / "report.json").read_text())
    assert any("evidence" in item["reason"].lower() for item in report["excluded"])


@pytest.mark.parametrize(
    "options",
    [
        dict(duration=float("nan")),
        dict(max_source_share=float("inf")),
        dict(max_candidates=True),
        dict(fps=True),
        dict(queries=["!!!"]),
    ],
)
def test_invalid_configuration_creates_no_output(library, options):
    from clipflow.application.editing.library import generate_library_cut

    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person"])
    output = root / "invalid"
    with pytest.raises(ValueError):
        generate_library_cut(db, audio, output, **({"queries": ["person"], "duration": 2} | options))
    assert not output.exists()


def test_review_escapes_catalog_and_query_text(library):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person <script>alert(1)</script>"])
    add("blue.mp4", (240, 0, 0), ["person"])
    result = draft(db, audio, root / "escaped", ["person"])
    assert result["status"] == "planned"
    review = (root / "escaped" / "review.html").read_text(encoding="utf-8")
    assert "<script>" not in review
    assert "&lt;script&gt;" in review


def test_inspection_is_bounded_for_a_long_cached_scene(library, monkeypatch):
    from clipflow.application.editing import library as module

    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person"], shot_seconds=10)
    add("blue.mp4", (240, 0, 0), ["person"])
    original = module.inspect_visual_sources_batch

    def inspect(ids, candidates, **options):
        assert all(c.duration <= 6 for c in candidates)
        return original(ids, candidates, **options)

    monkeypatch.setattr(module, "inspect_visual_sources_batch", inspect)
    assert draft(db, audio, root / "bounded", ["person"])["status"] == "planned"


def test_first_audio_stream_must_cover_the_whole_cut(library):
    import subprocess

    from clipflow.application.editing.library import generate_library_cut

    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person"])
    multi = root / "multiple-audio.mka"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=1",
            "-i",
            str(audio),
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a",
            "pcm_s16le",
            str(multi),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="audio"):
        generate_library_cut(db, multi, root / "short-audio", queries=["person"], duration=2)
    assert not (root / "short-audio").exists()
