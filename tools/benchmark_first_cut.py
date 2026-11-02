"""Run a synthetic render baseline: python -m tools.benchmark_first_cut --output-dir NEW_DIR.

This measures rendering and output validation, not ASR, VLM or library search.
Disk/OS cache state is not controlled; repeated runs are not a cold/warm model test.
"""
import argparse
import json
import os
import platform
import subprocess
from pathlib import Path
from time import perf_counter

from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.rendering import render_preview
from clipflow.tracing import trace_run


def _run(arguments):
    return subprocess.run(arguments, capture_output=True, text=True, check=True).stdout


def benchmark(output_dir: Path, repeats: int = 3) -> dict:
    """Generate tiny media and retain validated previews, traces and baseline.json.

    The destination must be new, so rerunning cannot overwrite previous evidence.
    """
    if type(repeats) is not int or not 1 <= repeats <= 20:
        raise ValueError("Use 1–20 repetitions")
    output_dir = Path(output_dir)
    versions = {
        "python": platform.python_version(),
        "ffmpeg": _run(["ffmpeg", "-version"]).splitlines()[0],
        "ffprobe": _run(["ffprobe", "-version"]).splitlines()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    sources = []
    for index, (color, rate) in enumerate(zip(("red", "lime", "blue"), ("24", "30", "30000/1001"))):
        source = output_dir / f"source-{index}.mp4"
        _run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r={rate}:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
            "-output_ts_offset", str(index), str(source),
        ])
        sources.append(str(source))
    music = output_dir / "music.wav"
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=4", str(music),
    ])
    plan = EditPlan(music_path=str(music), music_start=0, music_end=9 * .35, clips=[
        TimelineClip(asset_path=sources[i % 3], source_start=.2, source_end=.55,
                     timeline_start=i * .35, timeline_end=(i + 1) * .35)
        for i in range(9)
    ])
    report = {
        "schema_version": 1,
        "scope": "synthetic_render_only",
        "model_calls": 0,
        "versions": versions,
        "workload": {"generated": True, "source_count": 3, "clip_count": 9,
                     "planned_frames": 94, "output_fps": 30, "source_rates": ["24", "30", "30000/1001"],
                     "source_offsets_seconds": [0, 1, 2], "resolution": [320, 180]},
        "unmeasured_stages": ["library_decode", "asr", "vlm", "retrieval", "planning"],
        "runs": [],
    }
    for iteration in range(1, repeats + 1):
        preview = output_dir / f"preview-{iteration}.mp4"
        with trace_run("synthetic-first-cut-render") as trace:
            started = perf_counter()
            render_preview(plan, str(preview), scale_width=320, scale_height=180, fps=30)
            render_seconds = perf_counter() - started
            started = perf_counter()
            with trace.span("baseline.validate"):
                probe = json.loads(_run([
                    "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                    "-show_entries", "stream=nb_read_frames,avg_frame_rate", "-of", "json", str(preview),
                ]))["streams"][0]
                decoded_frames = int(probe["nb_read_frames"])
                if decoded_frames != 94 or probe["avg_frame_rate"] != "30/1":
                    raise RuntimeError(f"Render failed frame/rate validation: {probe}")
            validation_seconds = perf_counter() - started
        trace_path = f"trace-{iteration}.json"
        trace.write(output_dir / trace_path)
        report["runs"].append({
            "iteration": iteration, "cache_state": "uncontrolled", "decoded_frames": decoded_frames,
            "render_seconds": render_seconds, "validation_seconds": validation_seconds,
            "trace_path": trace_path, "trace_run_id": trace.run_id,
        })
    write_json_atomic(output_dir / "baseline.json", report, overwrite=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.output_dir, args.repeats), indent=2))
