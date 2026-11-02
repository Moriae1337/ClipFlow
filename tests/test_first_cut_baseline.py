"""The render baseline must measure real media and describe its limits."""
import json

import pytest


def test_render_baseline_reports_validated_frames_and_trace(tmp_path):
    from tools.benchmark_first_cut import benchmark

    output = tmp_path / "baseline"
    report = benchmark(output, repeats=1)
    assert report == json.loads((output / "baseline.json").read_text())
    assert report["scope"] == "synthetic_render_only"
    assert report["model_calls"] == 0
    assert report["workload"]["planned_frames"] == 94
    assert report["versions"]["ffmpeg"].startswith("ffmpeg version")
    assert report["versions"]["python"]
    run = report["runs"][0]
    assert run["decoded_frames"] == 94
    assert run["cache_state"] == "uncontrolled"
    assert run["render_seconds"] > 0
    trace = json.loads((output / run["trace_path"]).read_text())
    assert run["trace_run_id"] == trace["run_id"]
    render = next(s for s in trace["spans"] if s["name"] == "render.ffmpeg_preview")
    assert render["attributes"]["resource_lane"] == "render"
    assert render["attributes"]["media_seconds"] == pytest.approx(94 / 30)
    assert (output / "preview-1.mp4").stat().st_size > 0


def test_render_baseline_rejects_existing_directory(tmp_path):
    from tools.benchmark_first_cut import benchmark

    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        benchmark(tmp_path, repeats=1)
    assert sentinel.read_text() == "keep"
