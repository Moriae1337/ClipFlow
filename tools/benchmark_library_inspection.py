"""Compare forced scene reinspection with verified cache reuse on an existing catalog.

No models or rendering. The catalog cache is populated/refreshed by this benchmark.
This is not cold-disk timing; both modes keep full source identity verification.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from clipflow.application.editing.library import generate_library_cut
from clipflow.catalog.payloads import payload_identity
from clipflow.infrastructure.json_io import write_json_atomic


def benchmark(catalog, audio, output_dir, *, queries, duration=8, repeats=3, scene_workers=4):
    if type(repeats) is not int or not 1 <= repeats <= 5:
        raise ValueError("Use 1–5 repetitions")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        scope="forced_reinspection_vs_verified_cache",
        model_calls=0,
        runs=[],
        limitations=[
            "OS caches and background load uncontrolled",
            "not rendering or AI quality",
            "full source hashes are still required",
        ],
    )
    for iteration in range(repeats):
        for refresh in (True, False):
            mode = "forced" if refresh else "cached"
            folder = output / f"{iteration}-{mode}"
            started = perf_counter()
            result = generate_library_cut(
                catalog,
                audio,
                folder,
                queries=queries,
                duration=duration,
                scene_workers=scene_workers,
                refresh_inspection=refresh,
            )
            elapsed = perf_counter() - started
            if result["status"] != "planned":
                raise RuntimeError(f"Benchmark draft failed: {result['report']}")
            draft = json.loads((folder / "report.json").read_text())
            plan = json.loads((folder / "plan.json").read_text())
            if draft["model_dispatches"]:
                raise RuntimeError("Benchmark unexpectedly dispatched a model")
            report["runs"].append(
                dict(
                    repeat=iteration + 1,
                    mode=mode,
                    wall_seconds=elapsed,
                    inspection=draft["inspection"],
                    plan_digest=payload_identity(plan),
                    selected_digest=payload_identity(draft["selected"]),
                )
            )
    report["results_identical"] = (
        len({r["plan_digest"] for r in report["runs"]}) == 1
        and len({r["selected_digest"] for r in report["runs"]}) == 1
    )
    report["summary"] = [
        dict(
            mode=mode,
            median_wall_seconds=median(r["wall_seconds"] for r in report["runs"] if r["mode"] == mode),
            median_inspection_seconds=median(
                r["inspection"]["wall_seconds"] for r in report["runs"] if r["mode"] == mode
            ),
        )
        for mode in ("forced", "cached")
    ]
    write_json_atomic(output / "benchmark.json", report, ensure_ascii=False, overwrite=False)
    if not report["results_identical"]:
        raise RuntimeError("Cached inspection changed the planned edit; inspect benchmark.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--query", action="append", required=True)
    parser.add_argument("--duration", type=float, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scene-workers", type=int, default=4)
    args = parser.parse_args()
    result = benchmark(
        args.catalog,
        args.audio,
        args.output_dir,
        queries=args.query,
        duration=args.duration,
        repeats=args.repeats,
        scene_workers=args.scene_workers,
    )
    print(
        json.dumps(dict(results_identical=result["results_identical"], summary=result["summary"]), indent=2)
    )


if __name__ == "__main__":
    main()
