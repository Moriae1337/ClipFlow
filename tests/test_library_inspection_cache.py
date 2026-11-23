"""Repeated drafts reuse exact measured spans without bypassing source verification."""

import json

import pytest

from clipflow.application.editing.library import generate_library_cut
from test_library_first_cut import library as library


def run(library, name, **options):
    root, database, audio, _ = library
    output = root / name
    result = generate_library_cut(database, audio, output, queries=["person"], duration=2, **options)
    report = json.loads((output / "report.json").read_text())
    plan = json.loads((output / "plan.json").read_text()) if (output / "plan.json").exists() else None
    return result, report, plan


def populate(library):
    add = library[3]
    add("red.mp4", (0, 0, 240), ["person"])
    add("blue.mp4", (240, 0, 0), ["person"])


def test_second_draft_skips_scene_decode_and_keeps_identical_plan(library, monkeypatch):
    from clipflow.application.editing import library as module

    populate(library)
    first = run(library, "first", scene_workers=2)
    assert first[1]["inspection"]["cache_hits"] == 0
    assert first[1]["inspection"]["cache_writes"] == 2
    monkeypatch.setattr(
        module, "inspect_visual_sources_batch", lambda *a, **k: pytest.fail("Decoded cached scenes")
    )
    second = run(library, "second", scene_workers=1)
    assert second[0]["status"] == "planned"
    assert second[2] == first[2] and second[1]["selected"] == first[1]["selected"]
    assert second[1]["inspection"]["cache_hits"] == 2
    assert second[1]["inspection"]["cache_misses"] == 0
    assert second[1]["inspection"]["workers"] == 0


def test_refresh_reinspects_and_replaces_entries(library, monkeypatch):
    from clipflow.application.editing import library as module

    populate(library)
    first = run(library, "first")
    actual, calls = module.inspect_visual_sources_batch, []

    def inspect(ids, candidates, **kwargs):
        calls.extend(ids)
        return actual(ids, candidates, **kwargs)

    monkeypatch.setattr(module, "inspect_visual_sources_batch", inspect)
    second = run(library, "refresh", refresh_inspection=True)
    assert second[0]["status"] == "planned" and len(calls) == 2
    assert second[1]["inspection"]["cache_hits"] == 0
    assert second[1]["inspection"]["cache_writes"] == 2
    assert first[2] == second[2]


@pytest.mark.parametrize("damage", ["json", "bounds", "oversized", "symlink", "nested", "huge"])
def test_bad_cache_reinspects_only_the_bad_entry(library, monkeypatch, damage):
    from clipflow.application.editing import library as module

    populate(library)
    first = run(library, "first")
    path = sorted((library[0] / "library-inspections").glob("*.json"))[0]
    if damage == "json":
        path.write_text("{broken")
    elif damage == "nested":
        depth = min(__import__("sys").getrecursionlimit() + 100, 60000)
        path.write_bytes(b"[" * depth + b"]" * depth)
    elif damage == "oversized":
        path.write_bytes(b" " * (128 * 1024 + 1))
    elif damage == "symlink":
        outside = library[0].parent / (library[0].name + "-outside.json")
        outside.write_text("untouched")
        path.unlink()
        path.symlink_to(outside)
    else:
        from clipflow.catalog.payloads import payload_identity

        data = json.loads(path.read_text())
        data["spans"] = [[0, 10**400]] if damage == "huge" else [[-1, 999]]
        data["sha256"] = payload_identity({k: data[k] for k in ("identity", "spans")})
        path.write_text(json.dumps(data))
    actual, calls = module.inspect_visual_sources_batch, []

    def inspect(ids, candidates, **kwargs):
        calls.extend(ids)
        return actual(ids, candidates, **kwargs)

    monkeypatch.setattr(module, "inspect_visual_sources_batch", inspect)
    second = run(library, "second")
    assert second[0]["status"] == "planned" and len(calls) == 1
    assert second[2] == first[2]
    assert second[1]["inspection"]["cache_hits"] == 1
    assert second[1]["inspection"]["cache_invalid"] == 1
    if damage == "symlink":
        assert outside.read_text() == "untouched"


def test_source_changed_before_cache_use_cannot_produce_plan(library, monkeypatch):
    from clipflow.application.editing import library as module

    populate(library)
    run(library, "first")
    original = module._resolve_sources

    def resolve(*args, **kwargs):
        result = original(*args, **kwargs)
        with (library[0] / "red.mp4").open("ab") as stream:
            stream.write(b"changed")
        return result

    monkeypatch.setattr(module, "_resolve_sources", resolve)
    result, report, plan = run(library, "changed")
    assert result["status"] == "error" and plan is None
    assert "changed" in report["error"].lower()


def test_change_during_inspection_does_not_poison_cache(library, monkeypatch):
    from clipflow.application.editing import library as module

    populate(library)
    original = module.inspect_visual_sources_batch

    def inspect(*args, **kwargs):
        result = original(*args, **kwargs)
        with (library[0] / "red.mp4").open("ab") as stream:
            stream.write(b"changed")
        return result

    monkeypatch.setattr(module, "inspect_visual_sources_batch", inspect)
    result, _, plan = run(library, "changed")
    assert result["status"] == "error" and plan is None
    assert not list((library[0] / "library-inspections").glob("*.json"))


def test_recipe_change_invalidates_all_entries(library, monkeypatch):
    from clipflow.application.editing import inspection_cache as cache

    populate(library)
    first = run(library, "first")
    original = cache.inspection_recipe
    monkeypatch.setattr(cache, "inspection_recipe", lambda: {**original(), "test_version": 2})
    second = run(library, "new-recipe")
    assert second[0]["status"] == "planned" and second[2] == first[2]
    assert second[1]["inspection"]["cache_hits"] == 0
    assert second[1]["inspection"]["cache_writes"] == 2


def test_nonboolean_refresh_creates_no_output(library):
    populate(library)
    root, db, audio, _ = library
    with pytest.raises(ValueError, match="refresh_inspection"):
        generate_library_cut(db, audio, root / "bad", queries=["person"], refresh_inspection=1)
    assert not (root / "bad").exists()


def test_readonly_cache_does_not_discard_measured_plan(library, monkeypatch):
    from clipflow.application.editing import inspection_cache as cache

    populate(library)

    def denied(*args, **kwargs):
        raise PermissionError("Cache is read-only")

    monkeypatch.setattr(cache, "write_json_atomic", denied)
    result, report, _ = run(library, "readonly")
    assert result["status"] == "planned"
    assert report["inspection"]["cache_writes"] == 0
    assert len(report["inspection"]["cache_warnings"]) == 2


def test_failed_scene_is_retried_not_cached_as_empty(library, monkeypatch):
    from clipflow.application.editing import library as module

    populate(library)
    original = module.inspect_visual_sources_batch

    def fail_one(ids, candidates, **kwargs):
        fresh, errors = original(ids[1:], candidates, **kwargs)
        errors[ids[0]] = ValueError("transient scene failure")
        return fresh, errors

    monkeypatch.setattr(module, "inspect_visual_sources_batch", fail_one)
    first = run(library, "partial")
    assert first[1]["inspection"]["cache_writes"] == 1
    monkeypatch.setattr(module, "inspect_visual_sources_batch", original)
    second = run(library, "retry")
    assert second[0]["status"] == "planned"
    assert second[1]["inspection"]["cache_hits"] == 1
    assert second[1]["inspection"]["cache_misses"] == 1


def test_cli_refresh_is_explicit_and_preserves_plan(library, capsys):
    from clipflow.interfaces.cli import main

    populate(library)
    first = run(library, "first")
    root, db, audio, _ = library
    assert (
        main(
            [
                "generate-library",
                "--catalog",
                str(db),
                "--audio",
                str(audio),
                "--output-dir",
                str(root / "cli"),
                "--query",
                "person",
                "--duration",
                "2",
                "--refresh-inspection",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "planned"
    assert json.loads((root / "cli" / "plan.json").read_text()) == first[2]
    assert json.loads((root / "cli" / "report.json").read_text())["inspection"]["cache_writes"] == 2


def test_inspection_cache_benchmark_compares_forced_and_warm_drafts(library):
    from tools.benchmark_library_inspection import benchmark

    populate(library)
    root, db, audio, _ = library
    report = benchmark(db, audio, root / "benchmark", queries=["person"], duration=2, repeats=1)
    assert report["results_identical"] is True
    assert report["model_calls"] == 0
    assert len(report["runs"]) == 2
    assert report["runs"][0]["inspection"]["cache_writes"] == 2
    assert report["runs"][1]["inspection"]["cache_hits"] == 2


def test_loaded_inspection_implementation_change_invalidates_cache(library, monkeypatch):
    from clipflow.scenes.adapters.inspection import SelectedSceneInspector

    populate(library)
    first = run(library, "first")
    original, calls = SelectedSceneInspector._scan_shot_frames, []

    def new_scan(self, *args):
        calls.append(True)
        return original(self, *args)

    monkeypatch.setattr(SelectedSceneInspector, "_scan_shot_frames", new_scan)
    second = run(library, "new-implementation")
    assert second[0]["status"] == "planned" and second[2] == first[2]
    assert len(calls) == 2
    assert second[1]["inspection"]["cache_hits"] == 0


def test_actual_cut_detector_setting_change_invalidates_cache(library, monkeypatch):
    from clipflow.scenes.refinement import shot_bounds

    populate(library)
    first = run(library, "first")
    monkeypatch.setattr(shot_bounds, "CUT_SIDE_FRAMES", shot_bounds.CUT_SIDE_FRAMES + 1)
    second = run(library, "new-cut-setting")
    assert second[0]["status"] == "planned" and second[2] == first[2]
    assert second[1]["inspection"]["cache_hits"] == 0
    assert second[1]["inspection"]["cache_writes"] == 2


def test_namespace_symlink_never_reads_or_writes_external_cache(library):
    import shutil

    populate(library)
    first = run(library, "first")
    namespace = library[0] / "library-inspections"
    outside = library[0].parent / (library[0].name + "-external-cache")
    outside.mkdir()
    (outside / "sentinel").write_text("untouched")
    shutil.rmtree(namespace)
    namespace.symlink_to(outside, target_is_directory=True)
    second = run(library, "second")
    assert second[0]["status"] == "planned" and second[2] == first[2]
    assert second[1]["inspection"]["cache_hits"] == 0
    assert second[1]["inspection"]["cache_writes"] == 0
    assert [p.name for p in outside.iterdir()] == ["sentinel"]


def test_cache_reuse_survives_process_restart(library):
    import subprocess
    import sys

    populate(library)
    first = run(library, "first")
    root, db, audio, _ = library
    code = """import json,sys
from pathlib import Path
from clipflow.application.editing.library import generate_library_cut
result=generate_library_cut(sys.argv[1],sys.argv[2],sys.argv[3],queries=['person'],duration=2)
assert result['status']=='planned'
print(json.loads((Path(sys.argv[3])/'report.json').read_text())['inspection']['cache_hits'])
"""
    completed = subprocess.run(
        [sys.executable, "-c", code, str(db), str(audio), str(root / "restarted")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "2"
    assert json.loads((root / "restarted" / "plan.json").read_text()) == first[2]


def test_catalog_stages_reuse_one_inspection_of_the_same_scenes(tmp_path):
    # 33c6c1bb: capacity, verified capacity, assembly and timing inspected the same scenes again.
    from clipflow.application.editing.inspection_cache import cached_safe_spans
    from clipflow.contracts.media import CandidateSegment

    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    shots = [CandidateSegment(asset_id="s", file_path=str(source), source_start=a, source_end=a + 2.0)
             for a in (0.0, 4.0)]
    calls = []

    def inspect(ids, candidates, scene_workers):
        calls.append(list(ids))
        return {str(i): [(candidates[i].source_start, candidates[i].source_end)] for i in ids}

    first = cached_safe_spans(shots, "src", tmp_path, scene_workers=2, inspect=inspect)
    again = cached_safe_spans(shots[::-1], "src", tmp_path, scene_workers=2, inspect=inspect)
    assert calls == [[0, 1]]
    assert again == {"0": first["1"], "1": first["0"]}
