"""Generate a local first-cut draft from cached descriptions across a video library."""

import html
import json
import math
import subprocess
from pathlib import Path
from time import perf_counter

from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.application.sources.descriptions import _reusable_evidence
from clipflow.catalog import SourceCatalog
from clipflow.catalog.cache import fingerprint_source
from clipflow.catalog.library_search import library_coverage, search_library_descriptions
from clipflow.catalog.search import query_terms
from clipflow.contracts.media import CandidateSegment
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.planning.library_cut import plan_library_cut
from clipflow.rendering.renderer import render_preview
from clipflow.scenes.refinement.inspection import inspect_visual_sources_batch, resolve_scene_workers


def _probe(path, *, count_frames=False):
    command = ["ffprobe", "-v", "error"]
    if count_frames:
        command.append("-count_frames")
    result = subprocess.run(
        command + ["-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    return json.loads(result.stdout)


def _review(output, report):
    """Escape all user/catalog content; the report is evidence, not executable markup."""

    def escape(value):
        return html.escape(str(value))

    rows = "".join(
        "<tr>"
        + "".join(
            "<td>" + escape(c[key]) + "</td>"
            for key in ("asset_path", "source_start", "source_end", "frames", "queries", "description")
        )
        + "</tr>"
        for c in report["selected"]
    )
    document = """<!doctype html><html lang="uk"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>ClipFlow · Library first cut</title><style>
    body{font:17px/1.6 system-ui;max-width:1200px;margin:40px auto;padding:0 24px;background:#101827;color:#e9eef8}
    h1{color:#83e4c4}a{color:#83e4c4}td,th{padding:12px;text-align:left;border-bottom:1px solid #40506b}
    table{width:100%;font-size:14px}pre{white-space:pre-wrap;overflow-wrap:anywhere}video{width:100%}
    .table{overflow:auto}</style><h1>ClipFlow: чернетка з бібліотеки</h1>"""
    document += "<p>Стан: <strong>" + escape(report["status"]) + "</strong></p>"
    document += "<p>Пошук зіставляє слова із збереженими описами. Нових AI-запитів: 0. "
    document += "Це технічна чернетка: сюжет і синхронізацію з бітами ще не побудовано. "
    document += "Опис стосується вибірки кадрів сцени; зміст конкретного trim не перевірено моделлю.</p>"
    if report["status"] == "rendered":
        document += '<video controls src="preview.mp4"></video>'
    if report["status"] in ("planned", "rendered"):
        document += '<p><a href="plan.json">EditPlan JSON</a></p>'
    document += '<div class="table"><table><tr><th>Джерело</th><th>Початок у відео</th>'
    document += (
        "<th>Кінець у відео</th><th>Кадри</th><th>Запити (від 0)</th><th>Збережений опис</th></tr>" + rows
    )
    document += "</table></div><h2>Повний звіт і походження</h2><pre>"
    document += escape(json.dumps(report, ensure_ascii=False, indent=2)) + "</pre></html>"
    (output / "review.html").write_text(document, encoding="utf-8")


def _resolve_sources(connection, hits):
    """Resolve each content identity once, including registered identical copies."""
    resolved, excluded = {}, []
    for hit in hits:
        sid = hit["source_id"]
        if sid in resolved:
            continue
        resolved[sid] = None
        paths = [hit["source_path"]] + [
            r[0]
            for r in connection.execute(
                "SELECT path FROM media_files WHERE source_id=? ORDER BY path", (sid,)
            )
        ]
        for path in dict.fromkeys(paths):
            try:
                if fingerprint_source(Path(path)) == sid:
                    resolved[sid] = str(Path(path).resolve())
                    break
            except (OSError, ValueError):
                pass
        if resolved[sid] is None:
            excluded.append(
                {"source_id": sid, "reason": "Content identity unavailable: missing or changed file"}
            )
    return resolved, excluded


def _verify_audio(path, duration):
    """Decode the rendered first audio stream, bounded to the requested 120s maximum.

    Container duration can belong to a different stream. Counting PCM samples also
    works when per-stream duration metadata is missing (e.g. Matroska).
    """
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-t",
            str(duration),
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=300,
    )
    if len(result.stdout) / 16000 + 1 / 8000 < duration:
        raise ValueError("Selected audio stream does not cover the whole planned duration")


def _inspection_candidate(candidate):
    """Inspect at most six seconds of a long scene around its measured peak."""
    peak = candidate.peak_motion_time
    if peak is None or not math.isfinite(peak) or not candidate.source_start <= peak <= candidate.source_end:
        peak = (candidate.source_start + candidate.source_end) / 2
    start = max(candidate.source_start, min(peak - 3, candidate.source_end - 6))
    return candidate.model_copy(
        update={"source_start": start, "source_end": min(candidate.source_end, start + 6)}
    )


def _verify_preview(path, frames, fps):
    _verify_audio(path, frames / fps)
    probe = _probe(path, count_frames=True)
    videos = [s for s in probe["streams"] if s["codec_type"] == "video"]
    audio = [s for s in probe["streams"] if s["codec_type"] == "audio"]
    if not videos or not audio or int(videos[0].get("nb_read_frames", 0)) != frames:
        raise ValueError("Preview must contain the exact planned frame count and audio")
    numerator, denominator = map(int, videos[0]["avg_frame_rate"].split("/"))
    if denominator == 0 or numerator / denominator != fps:
        raise ValueError("Preview frame rate differs from the plan")
    if abs(float(videos[0]["duration"]) - frames / fps) > 1 / fps:
        raise ValueError("Preview duration differs from the plan")


def generate_library_cut(
    catalog_path,
    audio_path,
    output_dir,
    *,
    queries,
    duration=40,
    render=False,
    max_candidates=32,
    max_source_share=0.5,
    fps=30,
    scene_workers=None,
):
    """Publish a plan only after measured capacity and input identities pass checks.

    Work is bounded to 64 candidates, eight queries and 120 output seconds.
    Insufficient capacity refers to this retrieved pool, not the entire library.
    """
    database, audio, output = (Path(p).resolve() for p in (catalog_path, audio_path, output_dir))
    if not database.is_file():
        raise FileNotFoundError("Catalog must already exist")
    if not isinstance(queries, (list, tuple)) or not 1 <= len(queries) <= 8:
        raise ValueError("Supply 1–8 plain-text queries")
    if any(not query_terms(query) for query in queries):
        raise ValueError("Every query must contain searchable words")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 64:
        raise ValueError("Candidate budget must be 1–64")
    if type(fps) is not int or fps not in (24, 30, 60):
        raise ValueError("FPS must be 24, 30 or 60")
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 1 <= duration <= 120:
        raise ValueError("Duration must be finite and between 1 and 120 seconds")
    if (
        type(max_source_share) not in (int, float)
        or not math.isfinite(max_source_share)
        or not 0 < max_source_share <= 1
    ):
        raise ValueError("Source share must be finite and in (0,1]")
    if scene_workers is not None and (type(scene_workers) is not int or not 1 <= scene_workers <= 8):
        raise ValueError("scene_workers must be None (auto) or an integer from 1 to 8")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    frames = round(duration * fps)
    audio_digest = fingerprint_source(audio)
    _verify_audio(audio, frames / fps)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "error",
        "queries": list(queries),
        "model_dispatches": 0,
        "selected": [],
        "excluded": [],
        "coverage": {},
        "inspection": {
            "workers_requested": "auto" if scene_workers is None else scene_workers,
            "workers": 0,
            "candidates": 0,
            "wall_seconds": 0,
        },
        "fps": fps,
        "total_frames": frames,
        "max_candidates": max_candidates,
        "max_source_share": max_source_share,
        "source_frame_limit": math.ceil(frames * max_source_share),
        "effective_source_share": math.ceil(frames * max_source_share) / frames,
        "source_share_rounding": "ceiling to whole frames (less than one extra frame)",
        "inspection_seconds_per_candidate": 6,
        "audio_sha256": audio_digest,
        "limitations": "Lexical cached evidence; no narrative/beat synchronization; trim content unverified; bounded greedy selection.",
    }
    preview = output / "preview.mp4"
    try:
        with SourceCatalog(database) as catalog:
            # One read transaction keeps coverage, observations and source locations consistent.
            catalog.connection.execute("BEGIN")
            report["coverage"] = library_coverage(catalog.connection, SOURCE_ANALYSIS_VERSION)
            groups = [
                search_library_descriptions(
                    catalog.connection, query, SOURCE_ANALYSIS_VERSION, limit=max_candidates + 1
                )
                for query in queries
            ]
            pool = {}
            for position in range(max_candidates + 1):
                for group in groups:
                    if position < len(group):
                        hit = group[position]
                        if hit["shot_id"] not in pool and len(pool) < max_candidates:
                            pool[hit["shot_id"]] = {**hit, "queries": []}
            for hit in pool.values():
                hit["queries"] = [
                    q for q, group in enumerate(groups) if any(h["shot_id"] == hit["shot_id"] for h in group)
                ]
            report["query_matches"] = [len(g) for g in groups]
            report["search_truncated"] = any(len(g) > max_candidates for g in groups) or any(
                h["shot_id"] not in pool for g in groups for h in g
            )
            if any(not g for g in groups):
                report["status"] = "insufficient_context"
            elif any(not any(q in h["queries"] for h in pool.values()) for q in range(len(queries))):
                report["status"] = "search_budget_exhausted"
            else:
                paths, excluded = _resolve_sources(catalog.connection, pool.values())
                report["excluded"].extend(excluded)
                ready = []
                for hit in pool.values():
                    path = paths[hit["source_id"]]
                    if path is None:
                        continue
                    try:
                        candidate = CandidateSegment.model_validate({**hit["candidate"], "file_path": path})
                        if not _reusable_evidence(
                            {"candidate": candidate.model_dump()},
                            {"evidence": hit["evidence"]},
                            database.parent,
                        ):
                            raise ValueError("Cached evidence is corrupt or not aligned with the candidate")
                        ready.append((hit, candidate))
                    except (OSError, ValueError, RuntimeError, KeyError) as error:
                        report["excluded"].append({"shot_id": hit["shot_id"], "reason": str(error)})
                workers = resolve_scene_workers(len(ready), scene_workers) if ready else 0
                report["inspection"].update(workers=workers, candidates=len(ready))
                started = perf_counter()
                spans_by_id, errors = (
                    inspect_visual_sources_batch(
                        list(range(len(ready))),
                        [_inspection_candidate(c) for _, c in ready],
                        scene_workers=workers,
                    )
                    if ready
                    else ({}, {})
                )
                report["inspection"]["wall_seconds"] = perf_counter() - started
                inspected = []
                for index, (hit, candidate) in enumerate(ready):
                    if index in errors:
                        report["excluded"].append({"shot_id": hit["shot_id"], "reason": str(errors[index])})
                        continue
                    valid = [
                        (a, b)
                        for a, b in spans_by_id.get(str(index), [])
                        if math.isfinite(a)
                        and math.isfinite(b)
                        and candidate.source_start <= a < b <= candidate.source_end
                    ]
                    if not valid:
                        report["excluded"].append(
                            {"shot_id": hit["shot_id"], "reason": "No measured safe source span"}
                        )
                        continue
                    inspected.append(
                        {
                            **hit,
                            "candidate": candidate.model_dump(),
                            "safe_span": max(valid, key=lambda span: span[1] - span[0]),
                        }
                    )
                planned = plan_library_cut(
                    inspected,
                    query_count=len(queries),
                    music_path=audio,
                    total_frames=frames,
                    fps=fps,
                    max_source_share=max_source_share,
                )
                if planned is None:
                    report["status"] = "insufficient_capacity"
                else:
                    plan, selected = planned
                    report["selected"] = selected
                    used = {c["source_id"]: c["asset_path"] for c in selected}

                    def verify_inputs():
                        if fingerprint_source(audio) != audio_digest:
                            raise ValueError("Music content changed during generation")
                        for sid, path in used.items():
                            if fingerprint_source(Path(path)) != sid:
                                raise ValueError("Source content changed during generation")

                    verify_inputs()
                    if render:
                        render_preview(plan, str(preview), fps=fps)
                        verify_inputs()
                        _verify_preview(preview, frames, fps)
                    verify_inputs()
                    write_json_atomic(output / "plan.json", plan.model_dump(), overwrite=False)
                    report["status"] = "rendered" if render else "planned"
        write_json_atomic(output / "report.json", report, ensure_ascii=False, overwrite=False)
        _review(output, report)
    except Exception as error:
        preview.unlink(missing_ok=True)
        (output / "plan.json").unlink(missing_ok=True)
        report.update(status="error", error=str(error))
        write_json_atomic(output / "report.json", report, ensure_ascii=False)
        _review(output, report)
    return {
        "status": report["status"],
        "output": str(output),
        "report": str(output / "report.json"),
        "review": str(output / "review.html"),
    }
