"""Run resumable multi-source first cuts using existing indexing, fusion and audit stages."""

import hashlib
import html
import json
import math
import os
import re
from pathlib import Path
from threading import Condition, Thread
from uuid import uuid4

from clipflow.application.batch.model import DurableModel, pending_request, request_card, validate_response
from clipflow.application.batch.store import STAGES, BatchStore
from clipflow.catalog.cache import catalog_lock, fingerprint_source, source_signature
from clipflow.catalog.payloads import encode_json, payload_identity
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.planning.defaults import DEFAULT_EDIT_SECONDS


class BatchStopped(BaseException):
    """Unwind native contexts without turning cooperative stops into model failures."""


class NeedsInput(ValueError):
    pass


class BatchJobs:
    def __init__(self, workspace, *, condition=None, require_idle=None):
        self.workspace = workspace
        self.condition = condition or Condition()
        self.require_idle = require_idle or (lambda: None)
        self._active = None
        self._thread = None
        self._closed = False
        self._signatures = {}

    @property
    def active(self):
        return self._active is not None

    @property
    def active_job_id(self):
        return self._active

    def _contained(self, path):
        return self.workspace.contained(Path(path))

    def _directory(self, job_id):
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("Invalid batch job ID")
        raw = self.workspace.root / "output" / "mcp" / ("batch_" + job_id)
        if raw.is_symlink():
            raise ValueError("Batch directory must not be a symbolic link")
        return self._contained(raw)

    def _store(self, job_id):
        directory = self._directory(job_id)
        for name in (
            "batch.sqlite3",
            "batch.sqlite3-wal",
            "batch.sqlite3-shm",
            "batch.sqlite3-journal",
            "batch.run.lock",
        ):
            path = directory / name
            if path.is_symlink():
                raise ValueError("Batch journal paths must not be symbolic links")
            self._contained(path)
        store = BatchStore(directory / "batch.sqlite3")
        if not store.path.is_file():
            raise ValueError("Unknown batch job")
        config = store.snapshot()["config"]
        if config["job_id"] != job_id:
            raise ValueError("Batch configuration belongs to another job")
        self._contained(config["folder"])
        self._contained(config["audio"])
        return store

    def _notify(self):
        with self.condition:
            self.condition.notify_all()

    def start(
        self,
        folder,
        audio,
        *,
        queries,
        brief="",
        duration=DEFAULT_EDIT_SECONDS,
        workers=4,
        window_seconds=60,
        decoder_threads=0,
        scene_workers=4,
        descriptions_per_video=5,
        max_model_requests=64,
        render=True,
    ):
        from clipflow.application.sources.windowed_indexing import validate_limits
        from clipflow.catalog.search import query_terms

        validate_limits(workers, window_seconds, decoder_threads)
        if (
            not isinstance(queries, (list, tuple))
            or not 1 <= len(queries) <= 8
            or any(not isinstance(q, str) or not query_terms(q) or len(q) > 1000 for q in queries)
        ):
            raise ValueError("Supply 1–8 searchable query strings")
        if type(duration) not in (int, float) or not math.isfinite(duration) or not 1 <= duration <= 120:
            raise ValueError("Duration must be finite and between 1 and 120 seconds")
        if not isinstance(brief, str) or len(brief) > 4000 or type(render) is not bool:
            raise ValueError("Invalid brief or render option")
        for value, lower, upper, label in (
            (scene_workers, 1, 8, "Scene workers"),
            (descriptions_per_video, 1, 1000, "Description limit"),
            (max_model_requests, 1, 1000, "Model request budget"),
        ):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{label} must be an integer from {lower} to {upper}")
        source = Path(folder)
        folder = self._contained(source if source.is_absolute() else self.workspace.root / source)
        if not folder.is_dir():
            raise ValueError("Source folder must exist")
        if (self.workspace.root / "output" / "mcp").is_relative_to(folder):
            raise ValueError(
                "Source folder must not contain batch output directories; choose a dedicated video folder"
            )
        audio = self.workspace.audio(audio)
        with self.condition:
            self._idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run("batch_" + job_id)
            config = dict(
                job_id=job_id,
                folder=str(folder),
                audio=str(audio),
                queries=list(queries),
                brief=brief,
                duration=duration,
                workers=workers,
                window_seconds=window_seconds,
                decoder_threads=decoder_threads,
                scene_workers=scene_workers,
                descriptions_per_video=descriptions_per_video,
                max_model_requests=max_model_requests,
                render=render,
            )
            store = BatchStore.create(directory / "batch.sqlite3", config)
            self._launch(job_id, store)
            return self.status(job_id)

    def _idle(self):
        if self._closed:
            raise RuntimeError("Batch server is closed")
        if self.active:
            raise RuntimeError("Another batch operation is active")
        self.require_idle()

    def _launch(self, job_id, store, maximum=None):
        self._idle()
        lock = catalog_lock(store.path.parent / "batch", "run")
        lock.__enter__()  # Nonblocking cross-process ownership before mutating checkpoints.
        try:
            job = store.snapshot()
            if maximum is not None:
                if type(maximum) is not int or not job["max_requests"] <= maximum <= 1000:
                    raise ValueError("Model budget can only increase, up to 1000")
            store.update(
                state="running",
                cancel=0,
                error=None,
                message="Resuming saved stages",
                max_requests=maximum if maximum is not None else job["max_requests"],
            )
            self._active = job_id
            self._thread = Thread(
                target=self._execute,
                args=(job_id, store, lock),
                daemon=True,
                name="clipflow-batch-" + job_id[:8],
            )
            self._thread.start()
        except BaseException:
            self._active = None
            lock.__exit__(None, None, None)
            raise

    def resume(self, job_id, *, max_model_requests=None):
        with self.condition:
            store = self._store(job_id)
            if self._active == job_id:
                return self.status(job_id)
            if store.snapshot()["state"] == "completed":
                self._validate_completed(store)
                return self.status(job_id)
            self._launch(job_id, store, max_model_requests)
            return self.status(job_id)

    def _check(self, store):
        if self._closed:
            raise BatchStopped("paused")
        with store.db() as db:
            if db.execute("SELECT cancel FROM job WHERE id=1").fetchone()[0]:
                raise BatchStopped("cancelled")

    def _guard_inputs(self):
        for path, signature in self._signatures.items():
            if source_signature(path) != signature:
                raise ValueError("Batch source changed during processing")

    def _pin(self, path, expected=None):
        path = self._contained(path)
        before = source_signature(path)
        digest = fingerprint_source(path)
        if source_signature(path) != before or (expected is not None and digest != expected):
            raise ValueError("Batch source content changed; restore inputs or start a new job")
        self._signatures[str(path)] = before
        return digest

    def _tree(self, directory):
        for root, directories, files in os.walk(directory, followlinks=False):
            for name in directories + files:
                path = Path(root) / name
                if path.is_symlink():
                    raise ValueError("Batch output tree must not contain symbolic links")
                self._contained(path)

    def _analyses(self, store, jobs):
        from clipflow.catalog import SourceCatalog

        with SourceCatalog(self._contained(store.path.parent / "catalog.sqlite3")) as catalog:
            snapshots = [catalog.get_analysis(job["source_id"], job["analysis_version"]) for job in jobs]
            if any(snapshot is None for snapshot in snapshots):
                raise ValueError("Completed batch index is missing; cannot skip indexing")
            return snapshots

    def _descriptions(self, store, snapshots):
        from clipflow.catalog import SourceCatalog

        records = []
        assets = []
        with SourceCatalog(self._contained(store.path.parent / "catalog.sqlite3")) as catalog:
            for snapshot in snapshots:
                for shot in snapshot["shots"]:
                    for record in catalog.descriptions_for(shot["shot_id"]):
                        if record["status"] == "ready":
                            records.append(record)
                            assets.append(self._contained(store.path.parent / record["evidence"]["image"]))
        return payload_identity(records), assets

    def _validate_completed(self, store):
        job = store.snapshot()
        directory = store.path.parent
        self._tree(directory)
        indexed = None
        for stage in job["stages"]:
            if stage["status"] != "done":
                continue
            summary = directory / "stages" / f"{stage['name']}-{stage['attempts']:04d}" / "stage-summary.json"
            if str(summary) not in stage["artifacts"]:
                raise ValueError("Completed batch checkpoint summary is missing")
            for name, digest in stage["artifacts"].items():
                path = self._contained(name)
                if not path.is_relative_to(directory) or fingerprint_source(path) != digest:
                    raise ValueError("Completed batch artifact changed or disappeared")
            if json.loads(summary.read_text(encoding="utf-8")) != stage["result"]:
                raise ValueError("Completed batch checkpoint result differs from its summary")
            if stage["name"] == "index":
                indexed = self._analyses(store, stage["result"]["jobs"])
                if payload_identity(indexed) != stage["result"]["analysis_digest"]:
                    raise ValueError("Completed batch index content changed")
            if stage["name"] == "describe":
                digest, _ = self._descriptions(store, indexed)
                if digest != stage["result"]["description_digest"]:
                    raise ValueError("Completed batch descriptions changed")

    def _execute(self, job_id, store, lock):
        current = None
        failure = None
        final = "completed"
        try:
            self._signatures = {}
            self._validate_completed(store)
            job = store.snapshot()
            cfg = job["config"]
            if job["audio_sha256"] is None:
                from clipflow.application.editing.library import _verify_audio

                _verify_audio(Path(cfg["audio"]), round(cfg["duration"] * 30) / 30)
                store.update(audio_sha256=self._pin(cfg["audio"]))
            else:
                self._pin(cfg["audio"], job["audio_sha256"])
            index = next(s for s in job["stages"] if s["name"] == "index")
            if index["status"] == "done":
                for source in index["result"]["files"]:
                    path = self._contained(source["path"])
                    if not path.is_relative_to(Path(cfg["folder"])):
                        raise ValueError("Batch source is outside its input folder")
                    self._pin(path, source["source_id"])
            for name in STAGES:
                self._check(store)
                self._guard_inputs()
                stage = next(s for s in store.snapshot()["stages"] if s["name"] == name)
                if stage["status"] == "done":
                    continue
                current = name
                self._tree(store.path.parent)
                with store.db(write=True) as db:
                    db.execute(
                        "UPDATE stages SET status='running',attempts=attempts+1,error=NULL WHERE name=?",
                        (name,),
                    )
                    attempt = db.execute("SELECT attempts FROM stages WHERE name=?", (name,)).fetchone()[0]
                    db.execute(
                        "UPDATE job SET state='running',message=?,revision=revision+1 WHERE id=1",
                        ("Running " + name,),
                    )
                self._notify()
                work = self._contained(store.path.parent / "stages" / f"{name}-{attempt:04d}")
                work.mkdir(parents=True, exist_ok=False)
                result, artifacts = self._run_stage(name, job_id, store, cfg, work)
                self._check(store)
                self._guard_inputs()
                summary = work / "stage-summary.json"
                write_json_atomic(summary, result, ensure_ascii=False, overwrite=False)
                hashes = {
                    str(self._contained(path)): fingerprint_source(self._contained(path))
                    for path in [*artifacts, summary]
                }
                with store.db(write=True) as db:
                    if db.execute("SELECT cancel FROM job WHERE id=1").fetchone()[0]:
                        raise BatchStopped("cancelled")
                    db.execute(
                        "UPDATE stages SET status='done',result=?,artifacts=? WHERE name=?",
                        (encode_json(result), encode_json(hashes), name),
                    )
                    db.execute("UPDATE job SET revision=revision+1 WHERE id=1")
                current = None
                self._notify()
        except BatchStopped as error:
            failure = str(error)
            final = str(error)
        except BaseException as error:
            failure = str(error) or type(error).__name__
            final = "needs_input" if isinstance(error, NeedsInput) else "failed"
        finally:
            with self.condition:
                try:
                    with store.db(write=True) as db:
                        cancelled = db.execute("SELECT cancel FROM job WHERE id=1").fetchone()[0]
                        if cancelled:
                            final = "cancelled"
                        if current:
                            db.execute(
                                "UPDATE stages SET status=?,error=? WHERE name=? AND status<>?",
                                (final, failure, current, "done"),
                            )
                        db.execute(
                            "UPDATE job SET state=?,error=?,message=?,revision=revision+1 WHERE id=1",
                            (
                                final,
                                failure,
                                "Pipeline finished; editorial review still required"
                                if final == "completed"
                                else (failure or final),
                            ),
                        )
                finally:
                    lock.__exit__(None, None, None)
                    self._active = None
                    self._thread = None
                    self.condition.notify_all()

    def _run_stage(self, name, job_id, store, cfg, work):
        self._validate_completed(store)
        stages = {s["name"]: s["result"] for s in store.snapshot()["stages"]}
        catalog = self._contained(store.path.parent / "catalog.sqlite3")
        model = DurableModel(self, job_id, store, name)
        if name == "index":
            from clipflow.application.sources.library_indexing import index_library

            def progress(event):
                self._check(store)
                store.update(message="Indexing " + Path(event["path"]).name + ": " + event["status"])
                self._notify()

            result = index_library(
                Path(cfg["folder"]),
                catalog,
                workers=cfg["workers"],
                window_seconds=cfg["window_seconds"],
                decoder_threads=cfg["decoder_threads"],
                retry_failed=True,
                progress=progress,
            )
            if result["inventory"]["counts"]["errors"] or result["queue"]["counts"]["failed"]:
                raise ValueError("Batch indexing has failed files/windows; fix inputs and resume")
            files = [dict(path=r["path"], source_id=r["source_id"]) for r in result["inventory"]["files"]]
            if not files:
                raise NeedsInput("No supported source videos found")
            for source in files:
                self.workspace.video(source["path"])
                self._pin(source["path"], source["source_id"])
            jobs = [
                {key: r[key] for key in ("source_id", "path", "analysis_version", "analysis_id")}
                for r in result["queue"]["jobs"]
            ]
            snapshots = self._analyses(store, jobs)
            return dict(
                files=files,
                jobs=jobs,
                analysis_digest=payload_identity(snapshots),
                counts=result["queue"]["counts"],
                window_counts=result["queue"]["window_counts"],
            ), []
        if name == "describe":
            from clipflow.application.sources.descriptions import describe_source

            reports = []
            for source in stages["index"]["jobs"]:
                self._check(store)
                self._guard_inputs()
                self.workspace.video(source["path"])
                described = describe_source(
                    source["path"],
                    catalog,
                    model,
                    limit=cfg["descriptions_per_video"],
                    batch_size=5,
                    reuse_ready=True,
                )
                reports.append({**described, "review": str(described["review"])})
            snapshots = self._analyses(store, stages["index"]["jobs"])
            digest, assets = self._descriptions(store, snapshots)
            return dict(sources=reports, description_digest=digest), assets
        if name == "plan":
            from clipflow.application.editing.library import generate_library_cut

            source_count = len(stages["index"]["files"])
            max_source_share = 1.0 if source_count <= 1 else 0.5
            result = generate_library_cut(
                catalog,
                cfg["audio"],
                work / "cut",
                queries=cfg["queries"],
                brief=cfg["brief"],
                duration=cfg["duration"],
                max_source_share=max_source_share,
                scene_workers=cfg["scene_workers"],
                fusion_provider=model,
            )
            if result["status"] != "planned":
                details = json.loads((work / "cut" / "report.json").read_text())
                if result["status"] == "error":
                    raise ValueError(details.get("error", "Batch planning failed"))
                raise NeedsInput(
                    "Planning stopped: " + result["status"] + "; inspect the stage report and source coverage"
                )
            files = [
                work / "cut" / f
                for f in (
                    "plan.json",
                    "report.json",
                    "review.html",
                    "context.json",
                    "fusion-request.json",
                    "fusion-response.json",
                )
            ]
            return dict(
                cut_dir=str(work / "cut"), plan=str(work / "cut" / "plan.json"), review=result["review"]
            ), files
        if name == "render":
            if not cfg["render"]:
                return dict(skipped=True), []
            from clipflow.application.editing.library import _verify_preview
            from clipflow.contracts.plan import EditPlan
            from clipflow.rendering import render_preview

            path = self._contained(stages["plan"]["plan"])
            raw = path.read_bytes()
            checkpoint = next(s for s in store.snapshot()["stages"] if s["name"] == "plan")
            if hashlib.sha256(raw).hexdigest() != checkpoint["artifacts"].get(str(path)):
                raise ValueError("Completed batch plan artifact changed")
            plan = EditPlan.model_validate_json(raw)
            sources = {str(self._contained(s["path"])) for s in stages["index"]["files"]}
            if (
                self.workspace.audio(plan.music_path) != Path(cfg["audio"])
                or any(str(self.workspace.video(c.asset_path)) not in sources for c in plan.clips)
                or plan.dialogue_overlays
            ):
                raise ValueError("Batch plan contains media outside the pinned inputs")
            preview = work / "preview.mp4"
            from clipflow.application.editing.motion_review import motion_review

            with motion_review(plan) as review_data:
                render_preview(plan, str(preview), fps=30)
            _verify_preview(preview, round(cfg["duration"] * 30), 30)
            return dict(preview=str(preview), **review_data), [preview]
        if name == "audit":
            from clipflow.application.editing.cut_audit import prepare_cut_audit, review_cut_audit

            output = work / "audit"
            prepare_cut_audit(stages["plan"]["cut_dir"], output)
            result = review_cut_audit(output, provider=model)
            files = [p for p in output.rglob("*") if p.is_file() and not p.name.endswith(".lock")]
            return dict(
                review=result["review"],
                report=str(output / "report.json"),
                verdict=result["overall_verdict"],
                accepted_automatically=False,
            ), files
        if name == "finish":
            outputs = dict(
                plan=stages["plan"]["plan"],
                cut_review=stages["plan"]["review"],
                audit_review=stages["audit"]["review"],
                audit_report=stages["audit"]["report"],
                review=str(work / "review.html"),
            )
            if "preview" in stages["render"]:
                outputs["preview"] = stages["render"]["preview"]
            rows = "".join(
                f'<li><a href="{html.escape(Path(value).as_uri())}">{html.escape(key)}</a></li>'
                for key, value in outputs.items()
                if key != "review"
            )
            document = (
                '<!doctype html><html lang="uk"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ClipFlow batch</title><style>body{font:18px/1.6 system-ui;max-width:1000px;margin:48px auto;padding:24px;background:#101827;color:#e9eef8}a,h1{color:#8ee6ca}</style><h1>Чернетка batch-пайплайна</h1><p>Готово до перегляду. Це не автоматичне схвалення монтажу. Аудит вибірки кадрів: '
                + html.escape(stages["audit"]["verdict"])
                + ". Перевірка повного руху та мовлення не виконувалася.</p><ul>"
                + rows
                + "</ul></html>"
            )
            Path(outputs["review"]).write_text(document, encoding="utf-8")
            return dict(
                outputs=outputs, audit_verdict=stages["audit"]["verdict"], accepted_automatically=False
            ), [Path(outputs["review"])]
        raise ValueError("Unknown batch stage")

    def status(self, job_id, wait_seconds=0):
        if (
            type(wait_seconds) not in (int, float)
            or not math.isfinite(wait_seconds)
            or not 0 <= wait_seconds <= 20
        ):
            raise ValueError("Status wait must be 0–20 seconds")
        with self.condition:
            store = self._store(job_id)
            job = store.snapshot()
            revision = job["revision"]
            if wait_seconds and self._active == job_id and job["state"] == "running":
                self.condition.wait_for(
                    lambda: store.snapshot()["revision"] != revision or self._active != job_id, wait_seconds
                )
                job = store.snapshot()
            finish = next(s["result"] for s in job["stages"] if s["name"] == "finish") or {}
            outputs = finish.get("outputs", {})
            for path in outputs.values():
                self._contained(path)
            return dict(
                job_id=job_id,
                state=job["state"],
                message=job["message"],
                error=job["error"],
                active_in_this_process=self._active == job_id,
                cancel_requested=bool(job["cancel"]),
                percent=sum(s["status"] == "done" for s in job["stages"]) * 100 // len(STAGES),
                pending_request_id=job["pending_request_id"],
                model_requests=job["model_requests"],
                max_model_requests=job["max_requests"],
                directory=str(store.path.parent),
                stages=[{k: s[k] for k in ("name", "status", "attempts", "error")} for s in job["stages"]],
                outputs=outputs,
                audit_verdict=finish.get("audit_verdict"),
                accepted_automatically=False,
            )

    def request(self, job_id):
        store = self._store(job_id)
        job = store.snapshot()
        if job["cancel"] or job["state"] in ("failed", "needs_input", "completed"):
            raise ValueError("Batch is not awaiting an answer; resume it first")
        return pending_request(store)

    def card(self, job_id, request_id, scene_id):
        self.request(job_id)
        return request_card(self, self._store(job_id), request_id, scene_id)

    def submit(self, job_id, request_id, response):
        with self.condition:
            if self._closed:
                raise RuntimeError("Batch server is closed")
            store = self._store(job_id)
            request = self.request(job_id)
            if request["request_id"] != request_id:
                raise ValueError("Unknown, stale, or already answered batch request")
            try:
                for card in request["scene_cards"]:
                    request_card(self, store, request_id, card["scene_id"])
                validate_response(request, response)
            except (ValueError, TypeError, OverflowError, RecursionError) as error:
                with store.db(write=True) as db:
                    db.execute(
                        "UPDATE requests SET error=? WHERE request_id=?", (str(error)[:1000], request_id)
                    )
                raise ValueError(str(error)) from error
            with store.db(write=True) as db:
                if db.execute("SELECT cancel FROM job WHERE id=1").fetchone()[0]:
                    raise ValueError("Batch was cancelled")
                changed = db.execute(
                    "UPDATE requests SET response=?,response_hash=?,status='answered',error=NULL WHERE request_id=? AND status='pending'",
                    (response, hashlib.sha256(response.encode("utf-8")).hexdigest(), request_id),
                ).rowcount
                if changed != 1:
                    raise ValueError("Stale batch response")
                db.execute(
                    "UPDATE job SET state='running',message='Answer saved; continuing',revision=revision+1 WHERE id=1"
                )
                db.execute(
                    "UPDATE stages SET status='running' WHERE name=(SELECT stage FROM requests WHERE request_id=?)",
                    (request_id,),
                )
            self.condition.notify_all()
            if self._active != job_id:
                try:
                    self.resume(job_id)
                except RuntimeError:
                    pass  # Answer remains durable if another native operation owns the process/OS gate.
            return self.status(job_id)

    def cancel(self, job_id):
        with self.condition:
            store = self._store(job_id)
            with store.db(write=True) as db:
                state = db.execute("SELECT state FROM job WHERE id=1").fetchone()[0]
                if state != "completed":
                    db.execute(
                        "UPDATE job SET cancel=1,state=?,message=?,revision=revision+1 WHERE id=1",
                        ("cancelling" if self._active == job_id else "cancelled", "Cancellation requested"),
                    )
            self.condition.notify_all()
            return self.status(job_id)

    def list_jobs(self):
        root = self._contained(self.workspace.root / "output" / "mcp")
        results = []
        for path in sorted(root.glob("batch_*")):
            if re.fullmatch(r"batch_[0-9a-f]{32}", path.name):
                results.append(self.status(path.name[6:]))
        return results

    def close(self):
        with self.condition:
            self._closed = True
            thread = self._thread
            self.condition.notify_all()
        if thread is not None:
            thread.join(timeout=2)
