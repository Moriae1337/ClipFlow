"""Compare real batch indexing with automatic and bounded FFmpeg decoders.

Run: python -m tools.benchmark_window_indexing --output-dir NEW_DIR
No inference. Synthetic CFR inputs only; OS caches and thermal state are uncontrolled.
"""

import argparse
import html
import json
import os
import platform
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2

from clipflow.application.sources.library_indexing import index_library
from clipflow.catalog import SourceCatalog
from clipflow.catalog.payloads import payload_identity
from clipflow.infrastructure.json_io import write_json_atomic

DURATIONS = (24, 8, 4)


def _analysis_digest(database, report):
    evidence = {}
    with SourceCatalog(database) as catalog:
        for job in report["jobs"]:
            snapshot = catalog.get_analysis(job["source_id"], job["analysis_version"])
            if snapshot is None:
                raise RuntimeError("Benchmark source did not publish a complete analysis")
            evidence[job["source_id"]] = [
                dict(candidate=shot["candidate"], motion_profile=shot["motion_profile"])
                for shot in snapshot["shots"]
            ]
    return payload_identity(evidence)


def _html_report(output, report):
    rows = ""
    for summary in report["summary"]:
        rows += (
            "<tr>"
            + "".join(
                "<td>" + html.escape(str(summary[k])) + "</td>"
                for k in (
                    "decoder_policy",
                    "workers",
                    "median_wall_seconds",
                    "median_media_seconds_per_wall_second",
                )
            )
            + "</tr>"
        )
    text = """<!doctype html><html lang="uk"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ClipFlow · Batch benchmark</title><style>body{font:17px/1.65 system-ui;max-width:1100px;margin:48px auto;padding:0 24px;background:#101827;color:#e9eef8}h1,h2,a{color:#8ee6ca}td,th{padding:12px;text-align:left;border-bottom:1px solid #456}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>Batch-обробка: бюджет потоків декодера</h1><p>OpenCV може створювати багато потоків усередині кожного FFmpeg-декодера. Коли декодерів кілька, вони конкурують за ресурси. Ми порівнюємо попередній автоматичний режим із одним потоком декодування на воркер.</p><p>Тут вимірюється реальна індексація трьох синтетичних відео: імпорт, розбиття на вікна, детекція сцен, виміри руху, запис у SQLite і перевірка повного джерела. Моделі AI не викликаються.</p><table><tr><th>Політика</th><th>Воркери</th><th>Медіана часу, с</th><th>Секунд медіа / секунду роботи</th></tr>"""
    text += (
        rows
        + '</table><h2>Що означає перевірка якості</h2><p>Порівнюємо точні межі сцен, оцінки якості/руху та повні motion profiles усіх опублікованих джерел. Рівність доводить незмінність цих результатів на цьому наборі, але не якість готового монтажу чи моделі.</p><p>Порядок режимів чергується між повторами. Кеш файлової системи, фонові задачі, температура CPU не контролюються. Це короткі синтетичні H.264 CFR-відео; висновки для двогодинних 4K-джерел потребують окремого вимірювання.</p><h2>Чесні межі бюджету</h2><p>Обмежено потоки FFmpeg-декодера. Це не загальна межа потоків процесу: OpenCV-обчислення і сторонні бібліотеки можуть мати власні потоки. Глобальний cv2.setNumThreads не змінюється.</p><p><a href="https://docs.opencv.org/4.13.0/d4/d15/group__videoio__flags__base.html">Джерело: офіційна документація OpenCV, CAP_PROP_N_THREADS</a> · <a href="benchmark.json">Повний JSON із вимірами</a></p><pre>'
    )
    text += html.escape(json.dumps(report, ensure_ascii=False, indent=2)) + "</pre></html>"
    (output / "review.html").write_text(text, encoding="utf-8")


def benchmark(output_dir: Path, repeats: int = 3):
    if type(repeats) is not int or not 1 <= repeats <= 5:
        raise ValueError("Use 1–5 repetitions")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    folder = output / "videos"
    folder.mkdir()
    for index, seconds in enumerate(DURATIONS):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size=640x360:rate=24:duration={seconds}",
                "-vf",
                f"hue=h={45 * (index + 1)}:enable=gte(t\\,{seconds / 2})",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                str(folder / f"{index}-source.mp4"),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
    source = folder / "0-source.mp4"
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot inspect benchmark decoder")
        legacy_threads = cap.get(cv2.CAP_PROP_N_THREADS)
    finally:
        cap.release()
    report = dict(
        scope="synthetic_mixed_duration_window_indexing",
        model_calls=0,
        opencv=cv2.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        cpu_count=os.cpu_count(),
        opencv_processing_threads=cv2.getNumThreads(),
        legacy_decoder_threads=legacy_threads,
        bounded_decoder_threads=1,
        source_seconds=list(DURATIONS),
        source_fps=24,
        source_resolution=[640, 360],
        window_seconds=2,
        repeats=repeats,
        runs=[],
        limitations=[
            "synthetic CFR H264 only",
            "OS caches and thermal state uncontrolled",
            "not ASR/VLM/rendering or real-model quality",
            "decoder threads are not total process threads",
        ],
    )
    cases = [("legacy_auto", 1), ("legacy_auto", 4), ("bounded_one", 1), ("bounded_one", 4)]
    for iteration in range(repeats):
        # Rotate start order to reduce consistently favoring the last (warmer-cache) case.
        order = cases[iteration % len(cases) :] + cases[: iteration % len(cases)]
        for policy, workers in order:
            database = output / f"{iteration}-{policy}-{workers}.sqlite3"
            completed_frames, completed_at, starts = {}, {}, []
            started = perf_counter()

            def progress(
                event,
                started=started,
                starts=starts,
                completed_frames=completed_frames,
                completed_at=completed_at,
            ):
                name = Path(event["path"]).name
                elapsed = perf_counter() - started
                if event["status"] == "running":
                    starts.append(dict(source=name, start_frame=event["start_frame"], seconds=elapsed))
                elif event["status"] == "succeeded":
                    completed_frames[name] = (
                        completed_frames.get(name, 0) + event["end_frame"] - event["start_frame"]
                    )
                    if completed_frames[name] == event["frame_count"]:
                        completed_at[name] = elapsed

            result = index_library(
                folder,
                database,
                workers=workers,
                window_seconds=2,
                progress=progress,
                decoder_threads=0 if policy == "legacy_auto" else 1,
            )
            elapsed = perf_counter() - started
            queue = result["queue"]
            if result["inventory"]["counts"]["errors"] or queue["counts"]["succeeded"] != len(DURATIONS):
                raise RuntimeError("Batch indexing failed; timing is not a successful benchmark")
            if queue["window_counts"]["failed"] or len(completed_at) != len(DURATIONS):
                raise RuntimeError("Incomplete window evidence")
            report["runs"].append(
                dict(
                    repeat=iteration + 1,
                    decoder_policy=policy,
                    workers=workers,
                    wall_seconds=elapsed,
                    media_seconds_per_wall_second=sum(DURATIONS) / elapsed,
                    sources_succeeded=queue["counts"]["succeeded"],
                    window_counts=queue["window_counts"],
                    execution=result["execution"],
                    analysis_digest=_analysis_digest(database, queue),
                    source_completion_seconds=completed_at,
                    dispatches=starts,
                )
            )
    report["results_identical"] = len({r["analysis_digest"] for r in report["runs"]}) == 1
    report["summary"] = []
    for policy, workers in cases:
        runs = [r for r in report["runs"] if (r["decoder_policy"], r["workers"]) == (policy, workers)]
        report["summary"].append(
            dict(
                decoder_policy=policy,
                workers=workers,
                median_wall_seconds=round(median(r["wall_seconds"] for r in runs), 4),
                median_media_seconds_per_wall_second=round(
                    median(r["media_seconds_per_wall_second"] for r in runs), 4
                ),
            )
        )
    write_json_atomic(output / "benchmark.json", report, ensure_ascii=False, overwrite=False)
    _html_report(output, report)
    if not report["results_identical"]:
        raise RuntimeError("Analysis changed across decoder policies/worker counts; inspect benchmark.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    report = benchmark(args.output_dir, args.repeats)
    print(
        json.dumps(dict(results_identical=report["results_identical"], summary=report["summary"]), indent=2)
    )


if __name__ == "__main__":
    main()
