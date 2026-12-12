"""Parallel preparation preserves one deterministic, globally constrained edit."""

import json
from pathlib import Path
from threading import Barrier, Lock, get_ident

import pytest

from clipflow.application.editing.library import generate_library_cut
from clipflow.interfaces.cli import main
from tests.e2e.test_library_first_cut import library as library


def test_library_preparation_actually_overlaps(library, monkeypatch):
    from clipflow.scenes.adapters.inspection import SelectedSceneInspector

    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["red"])
    add("blue.mp4", (240, 0, 0), ["blue"])
    original = SelectedSceneInspector._scan_shot_frames
    barrier, lock, owners = Barrier(2), Lock(), set()
    active = maximum = 0

    def scan(self, *args):
        nonlocal active, maximum
        with lock:
            owners.add(get_ident())
            active += 1
            maximum = max(maximum, active)
        try:
            barrier.wait(timeout=10)
            return original(self, *args)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(SelectedSceneInspector, "_scan_shot_frames", scan)
    result = generate_library_cut(
        db, audio, root / "parallel", queries=["red", "blue"], duration=2, scene_workers=2
    )
    assert result["status"] == "planned"
    assert maximum == 2 and len(owners) == 2 and get_ident() not in owners
    report = json.loads((root / "parallel" / "report.json").read_text())
    assert report["inspection"]["workers"] == 2
    assert report["inspection"]["candidates"] == 2
    assert report["inspection"]["wall_seconds"] >= 0 and report["model_dispatches"] == 0


def test_serial_and_parallel_produce_identical_plans(library):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person", "person"])
    add("blue.mp4", (240, 0, 0), ["person"])
    add("green.mp4", (0, 240, 0), ["person"])
    reports = []
    for workers in (1, 3):
        output = root / f"workers-{workers}"
        assert (
            generate_library_cut(db, audio, output, queries=["person"], duration=2, scene_workers=workers)[
                "status"
            ]
            == "planned"
        )
        reports.append(
            (json.loads((output / "plan.json").read_text()), json.loads((output / "report.json").read_text()))
        )
    assert reports[0][0] == reports[1][0]
    assert reports[0][1]["selected"] == reports[1][1]["selected"]
    assert reports[0][1]["excluded"] == reports[1][1]["excluded"] == []


def test_failed_inspection_keeps_good_sources(library, monkeypatch):
    from clipflow.scenes.adapters.inspection import SelectedSceneInspector

    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person"])
    add("blue.mp4", (240, 0, 0), ["person"])
    _, broken = add("broken.mp4", (0, 240, 0), ["person"])
    original = SelectedSceneInspector._scan_shot_frames

    def scan(self, candidate, *args):
        if Path(candidate.file_path).name == "broken.mp4":
            raise ValueError("deliberate broken decode")
        return original(self, candidate, *args)

    monkeypatch.setattr(SelectedSceneInspector, "_scan_shot_frames", scan)
    result = generate_library_cut(
        db, audio, root / "partial", queries=["person"], duration=2, scene_workers=3
    )
    assert result["status"] == "planned"
    report = json.loads((root / "partial" / "report.json").read_text())
    assert len({c["source_id"] for c in report["selected"]}) == 2
    assert not any(c["source_id"] == broken["source_id"] for c in report["selected"])
    assert any("deliberate broken decode" in c["reason"] for c in report["excluded"])


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, "2", 9])
def test_invalid_workers_create_no_output(library, workers):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person"])
    with pytest.raises(ValueError, match="workers"):
        generate_library_cut(
            db, audio, root / "invalid", queries=["person"], duration=2, scene_workers=workers
        )
    assert not (root / "invalid").exists()


def test_cli_bounds_workers_by_candidates(library, capsys):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["person"])
    add("blue.mp4", (240, 0, 0), ["person"])
    output = root / "cli"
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
                "person",
                "--duration",
                "2",
                "--scene-workers",
                "8",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "planned"
    report = json.loads((output / "report.json").read_text())
    assert report["inspection"]["workers_requested"] == 8
    assert report["inspection"]["workers"] == 2


def test_one_decoder_per_worker(monkeypatch):
    from clipflow.contracts.media import CandidateSegment
    from clipflow.scenes.adapters import inspection as adapter
    from clipflow.scenes.refinement.inspection import inspect_visual_sources_batch
    from tests.integration.scenes.test_refinement_concurrency import captures

    instances = captures(monkeypatch)
    factory, lock = adapter.cv2.VideoCapture, Lock()
    active = maximum = 0

    def open_capture(path):
        nonlocal active, maximum
        capture = factory(path)
        with lock:
            active += 1
            maximum = max(maximum, active)
        release = capture.release

        def close():
            nonlocal active
            try:
                release()
            finally:
                with lock:
                    active -= 1

        capture.release = close
        return capture

    monkeypatch.setattr(adapter.cv2, "VideoCapture", open_capture)
    scenes = [
        CandidateSegment(asset_id=str(i), file_path=f"fake-{i}", source_start=0, source_end=1)
        for i in range(8)
    ]
    evidence, errors = inspect_visual_sources_batch(list(range(8)), scenes, scene_workers=2)
    assert not errors and len(evidence) == 8
    assert maximum <= 2 and active == 0
    assert all(c.releases == 1 for c in instances)


def test_batch_isolates_errors_original_inspector_stays_strict(monkeypatch):
    from clipflow.scenes.refinement.inspection import inspect_visual_sources, inspect_visual_sources_batch
    from tests.integration.scenes.test_refinement_concurrency import candidates, captures

    captures(monkeypatch, failure=ValueError("decode failed"))
    evidence, errors = inspect_visual_sources_batch([0, 1, 2], candidates(), scene_workers=2)
    assert set(evidence) == {"0", "2"} and set(errors) == {1}
    assert isinstance(errors[1], ValueError)
    with pytest.raises(ValueError, match="decode failed"):
        inspect_visual_sources([0, 1, 2], candidates(), scene_workers=2)


def test_strict_inspection_error_is_not_replaced_by_cleanup_error(monkeypatch):
    from clipflow.scenes.adapters import inspection as adapter
    from clipflow.scenes.refinement.inspection import inspect_visual_sources
    from tests.integration.scenes.test_refinement_concurrency import candidates, captures

    captures(monkeypatch, failure=ValueError("decode failed"))
    factory = adapter.cv2.VideoCapture

    def capture(path):
        instance = factory(path)
        release = instance.release

        def close():
            release()
            raise RuntimeError("cleanup failed")

        instance.release = close
        return instance

    monkeypatch.setattr(adapter.cv2, "VideoCapture", capture)
    with pytest.raises(ValueError, match="decode failed"):
        inspect_visual_sources([1], candidates(), scene_workers=1)


@pytest.mark.parametrize("decode_fails", [False, True])
def test_source_switch_defers_cleanup_and_still_inspects_next_source(monkeypatch, decode_fails):
    from clipflow.scenes.adapters import inspection as adapter
    from clipflow.scenes.refinement.inspection import inspect_visual_sources
    from tests.integration.scenes.test_refinement_concurrency import candidates, captures

    instances = captures(monkeypatch, failure=ValueError("decode failed") if decode_fails else None)
    factory = adapter.cv2.VideoCapture

    def capture(path):
        instance = factory(path)
        if path == "first":
            release = instance.release

            def close():
                release()
                raise RuntimeError("first cleanup failed")

            instance.release = close
        return instance

    monkeypatch.setattr(adapter.cv2, "VideoCapture", capture)
    scenes = candidates()
    scenes[0].file_path, scenes[1].file_path = "first", "second"
    error = ValueError if decode_fails else RuntimeError
    message = "decode failed" if decode_fails else "first cleanup failed"
    with pytest.raises(error, match=message):
        inspect_visual_sources([0, 1], scenes, scene_workers=1)
    assert len(instances) == 2, "cleanup prevented inspection of the next source"
    assert all(c.releases == 1 for c in instances)
