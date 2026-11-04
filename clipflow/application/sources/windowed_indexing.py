"""Coordinate fair bounded CPU windows; workers never share a SQLite connection."""

import json
import math
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

from clipflow.application.sources.inventory import import_videos
from clipflow.catalog import SourceCatalog
from clipflow.catalog.cache import catalog_lock, source_signature
from clipflow.catalog.window_queue import WindowQueue
from clipflow.infrastructure.sqlite import atomic_write
from clipflow.scenes.adapters.windows import (
    analyze_window,
    assemble_windows,
    inspect_frames,
    validate_window,
    window_recipe,
    window_version,
)
from clipflow.tracing import submit_with_trace


def validate_limits(workers, window_seconds, decoder_threads=0):
    if type(decoder_threads) is not int or not 0 <= decoder_threads <= 16:
        raise ValueError("Decoder threads must be an integer from 0 (automatic) to 16")
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("Workers must be an integer from 1 to 16")
    if type(window_seconds) not in (int, float) or not math.isfinite(window_seconds) or not 0 < window_seconds <= 600:
        raise ValueError("Window seconds must be finite and between 0 and 600")


def window_status(catalog_path):
    with SourceCatalog(catalog_path) as catalog:
        return WindowQueue(catalog.connection, window_version()).report()


def _publish_terminal(catalog, queue):
    for job in queue.terminal():
        rows = queue.evidence(job["job_id"])
        with atomic_write(catalog.connection):
            queue.start_parent(job["job_id"])
        try:
            failures = [row for row in rows if row["status"] == "failed"]
            if failures:
                raise ValueError(f"{len(failures)} window(s) failed; use --retry-failed")
            analysis = assemble_windows(job["path"], job["source_id"], [json.loads(r["result_json"]) for r in rows])
            snapshot = catalog.import_source(
                Path(job["path"]), analysis.candidates, analysis_version=queue.version,
                motion_profiles=[asdict(p) for p in analysis.motion_profiles], expected_digest=job["source_id"],
            )
        except Exception as error:
            queue.finish(job, error=str(error) or type(error).__name__)
        else:
            queue.finish(job, result=snapshot)


def index_windows(folder, catalog_path, *, window_seconds, workers, retry_failed=False, progress=None, decoder_threads=0):
    validate_limits(workers, window_seconds, decoder_threads)
    catalog_path = Path(catalog_path).resolve()
    with catalog_lock(catalog_path, "indexing"):
        inventory = import_videos(folder, catalog_path)
        with SourceCatalog(catalog_path) as catalog:
            queue = WindowQueue(catalog.connection, window_version())
            queue.enqueue(inventory["files"])
            queue.recover(retry_failed)
            for job in queue.report()["jobs"]:
                if job["status"] in ("succeeded", "failed"):
                    continue
                try:
                    media = catalog.get_media_file(Path(job["path"]))
                    if source_signature(job["path"]) != media["signature"]:
                        raise ValueError("Source changed since inventory")
                    count, fps = inspect_frames(job["path"], media, decoder_threads)
                    queue.prepare(job, signature=media["signature"], frame_count=count, fps=fps,
                                  window_frames=max(1, round(window_seconds * fps)), recipe=window_recipe())
                except Exception as error:
                    with atomic_write(catalog.connection):
                        queue.start_parent(job["job_id"])
                    queue.finish(job, error=str(error) or type(error).__name__)
            _publish_terminal(catalog, queue)
            futures = {}
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clipflow-window") as pool:
                while True:
                    while len(futures) < workers:
                        job = queue.claim(tuple({j["job_id"] for j in futures.values()}))
                        if job is None:
                            break
                        job["decoder_threads"] = decoder_threads
                        if progress:
                            progress(job)
                        futures[submit_with_trace(pool, analyze_window, job)] = job
                    if not futures:
                        break
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=lambda f: futures[f]["window_id"]):
                        job = futures.pop(future)
                        try:
                            result = future.result()
                            validate_window(job, result)
                            if source_signature(job["path"]) != job["signature"]:
                                raise ValueError("Source changed before window commit")
                        except Exception as error:
                            queue.finish_window(job, error=str(error) or type(error).__name__)
                            status = "failed"
                        else:
                            queue.finish_window(job, result=result)
                            status = "succeeded"
                        _publish_terminal(catalog, queue)
                        if progress:
                            progress({**job, "status": status})
            return {"inventory": inventory, "queue": queue.report(),
                    "execution": {"workers": workers, "decoder_threads": decoder_threads,
                                  "decoder_policy": "automatic" if decoder_threads == 0 else "explicit_ffmpeg_budget"}}
