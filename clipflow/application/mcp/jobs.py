"""Coordinate background edit jobs while model decisions arrive through MCP."""

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Lock, Thread
from typing import Any, Optional
from uuid import uuid4

from clipflow.application import live_activity
from clipflow.application.editing.song import DEFAULT_QUALITY, song_settings
from clipflow.application.mcp.bridge import ConnectedModel, EditCancelled
from clipflow.application.mcp.workspace import Workspace
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.infrastructure.source_identity import source_signature
from clipflow.planning.defaults import DEFAULT_EDIT_SECONDS, DEFAULT_TARGET_THEME

# 0846d8d1: the agent ended its turn to answer the user, and the 30-min deadline killed a song
# with three of four chapters done. A song waits for the agent; cancel_edit still stops it.
SONG_REQUEST_TIMEOUT_SECONDS = 12 * 3600
WAITING_HINT_SECONDS = 120
REPLACE_WAIT_SECONDS = 10  # a job waiting on an answer stops at once; this only covers thread exit


def _audio_seconds(path: Path) -> Optional[float]:
    """Return the audio length in seconds, or ``None`` when it cannot be read here."""
    import subprocess

    try:
        # A separate ffprobe: importing audio libraries inside the stdio server stalled the MCP test.
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True, timeout=30, stdin=subprocess.DEVNULL,
        )
        return float(result.stdout.strip())
    except Exception:
        return None  # Later stages report unreadable audio with their own errors.
MAX_NOTE_CHARS = 500
# A pace correction becomes plain note text: the chapter outline sees it next to the beat grid.
PACE_NOTES = {
    "faster": "Faster cutting: more and shorter shots, a cut on about every beat.",
    "slower": "Slower cutting: fewer and longer shots, a cut every two to four beats.",
}

SHORT_EDIT_SECONDS = 40.0


@dataclass
class EditJob:
    """Mutable run state protected by the owning registry's condition lock."""

    job_id: str
    workspace: Workspace
    directory: Path
    videos: list
    audio: Optional[Path]
    brief: str
    duration: float
    model: ConnectedModel
    catalog_path: Optional[Path] = None
    music_interpretation_path: Optional[Path] = None
    max_model_requests: int = 16
    transcript_path: Optional[Path] = None
    dialogue_enabled: bool = False
    dialogue_retrieval: bool = False
    voice_budget_seconds: Optional[float] = None
    # A song's quality preset and explicit knobs, passed to make_song_edit as given.
    song_settings: Optional[dict] = None
    dialogue_keywords: Optional[str] = None
    scene_workers: int = 4
    description_workers: int = 4
    block_indexes: Optional[list] = None
    speech: bool = False
    block_map_path: Optional[Path] = None
    block_selection_path: Optional[Path] = None
    music_start: Optional[float] = None
    state: str = "running"
    operation: str = "generate"
    operation_state: str = "running"
    percent: int = 0
    message: str = "Starting edit"
    error: Optional[str] = None
    cancelled: bool = False
    result: object = None
    outputs: dict = field(default_factory=dict)
    thread: Optional[Thread] = None
    # Song chapter corrections in request order; each is queued, running, done, kept_previous or failed.
    revisions: list = field(default_factory=list)
    revisions_closed: bool = False
    # A run_step job: the step's name, its resolved inputs and its output file.
    step_name: Optional[str] = None
    step_inputs: dict = field(default_factory=dict)
    step_output: Optional[Path] = None


def _with_next(result: dict) -> dict:
    """Tell the agent what follows a render state: keep calling while it renders, then look_final."""
    # Live 2026-12-10: "rendering" with no next step read as the end; the agent waited for the user.
    if result.get("state") == "rendering":
        return dict(result, next="call apply_cut again with the same plan in ~20 s until state is done, then look_final")
    if result.get("state") == "done":
        return dict(result, next="look_final with look_final_args (original chapter paths), then answer the review")
    return result


def _cut_revision(workspace: Workspace, plans: list[Path]) -> str:
    """Fingerprint ordered plans and the sidecars used to validate and render them."""
    from clipflow.application.editing.agent_cut import cut_artifact

    files, media = [], set()
    for plan in plans:
        data = plan.read_bytes()
        files.append((str(plan), hashlib.sha256(data).hexdigest()))
        for suffix in (".voices.json", ".check.json", ".seen.json"):
            path = cut_artifact(plan, suffix)
            files.append(hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)
        edit = json.loads(data)
        if edit.get("music_path"):
            media.add(edit["music_path"])
        for track in ("clips", "dialogue_overlays"):
            media.update(item["asset_path"] for item in edit.get(track, []) if item.get("asset_path"))
    for name in sorted(media):
        source = workspace.contained(workspace.root / name)
        files.append((name, source_signature(source) if source.is_file() else None))
    return digest_json(files)


class EditJobs:
    """Keep one active native operation and synchronize its model handoffs."""

    def __init__(self, workspace: Workspace, operations=None):
        if operations is None:
            from clipflow.application.mcp.operations import EditOperations

            operations = EditOperations()
        self.workspace = workspace
        self.operations = operations
        self._condition = Condition()
        self._looks_lock = Lock()
        self._jobs: dict[str, EditJob] = {}
        self._cuts: dict[tuple, tuple[dict, dict]] = {}  # active or failed request and its status
        self._preps: dict[tuple, dict] = {}  # background prepare_source runs by video and catalog
        self._active = None
        self._closed = False
        self._revision = 0
        # Set by the server entry point when another server already holds this workspace.
        self.warning: Optional[str] = None
        from clipflow.application.batch.jobs import BatchJobs

        self.batches = BatchJobs(workspace, condition=self._condition, require_idle=self._require_idle)

    def _changed(self):
        with self._condition:
            self._revision += 1
            self._condition.notify_all()

    def _job(self, job_id: str) -> EditJob:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise ValueError("Unknown edit job") from None

    def _require_idle(self):
        if self._closed:
            raise RuntimeError("Edit server is closed")
        job_id = self._active or self.batches.active_job_id
        if job_id is not None:
            job_type = "edit" if self._active is not None else "batch"
            raise RuntimeError(
                f"Another media operation is still computing "
                f"(job_id={job_id}, job_type={job_type}). "
                "Check get_job_status. Use cancel_job only if requested."
            )

    def _replace_waiting(self) -> None:
        """Cancel an active edit that only waits for an agent answer, so a new start is not blocked.

        A stopped agent chat never reaches the server: live f9c89275 held the slot for up to 30 min.
        Work that is still computing keeps its slot.
        """
        job = self._jobs.get(self._active) if self._active else None
        if job is None or job.operation not in ("generate", "song") or not job.model.pending_ids():
            return
        self.cancel(job.job_id)
        self._condition.wait_for(lambda: self._active != job.job_id, REPLACE_WAIT_SECONDS)

    def start_edit(
        self,
        videos: list,
        audio: str,
        *,
        brief: str = DEFAULT_TARGET_THEME,
        duration: float = DEFAULT_EDIT_SECONDS,
        model: Optional[str] = None,
        catalog_path: Optional[str] = None,
        music_interpretation_path: Optional[str] = None,
        max_model_requests: Optional[int] = None,
        dialogue: bool = False,
        transcript_path: Optional[str] = None,
        dialogue_retrieval: bool = False,
        voice_budget_seconds: Optional[float] = None,
        dialogue_keywords: Optional[str] = None,
        scene_workers: int = 4,
        description_workers: int = 4,
        block_selection: Optional[str] = None,
        music_start: Optional[float] = None,
    ) -> dict:
        """Start one catalog edit; source preparation shares the connected request limit."""
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Duration must be finite and positive")
        if max_model_requests is None:
            # Live 0244246c: 16 requests ran out on a 40 s dialogue after three outline revisions.
            max_model_requests = 16 + 4 * math.ceil(duration / 10) if dialogue else 16
        if len(videos) != 1 or not isinstance(brief, str) or not brief.strip():
            raise ValueError("Provide one source video and a nonempty creative brief")
        if type(max_model_requests) is not int or not 1 <= max_model_requests <= 100:
            raise ValueError("Use 1-100 model requests")
        if type(scene_workers) is not int or not 1 <= scene_workers <= 8:
            raise ValueError("Scene workers must be an integer from 1 to 8")
        if type(description_workers) is not int or not 1 <= description_workers <= 8:
            raise ValueError("Description workers must be an integer from 1 to 8")

        def contained_file(value):
            path = Path(value)
            return self.workspace.contained(path if path.is_absolute() else self.workspace.root / path)

        catalog = self.workspace.catalog(catalog_path)
        if type(dialogue) is not bool or (transcript_path is not None and not dialogue):
            raise ValueError("A transcript requires explicit dialogue=True")
        if type(dialogue_retrieval) is not bool or (dialogue_retrieval and not dialogue):
            raise ValueError("Dialogue retrieval requires explicit dialogue=True")
        if (voice_budget_seconds is not None or dialogue_keywords is not None) and not dialogue_retrieval:
            raise ValueError("Voice budget and keywords require dialogue_retrieval=True")
        if voice_budget_seconds is not None and (
            type(voice_budget_seconds) not in (int, float)
            or not math.isfinite(voice_budget_seconds)
            or not 0 < voice_budget_seconds <= duration
        ):
            raise ValueError("Voice budget must be positive and not exceed clip duration")
        if dialogue_retrieval:
            from clipflow.dialogue.retrieval.lexical import compile_keyword_query
            from clipflow.dialogue.retrieval.requests import validate_retrieval_constraints

            validate_retrieval_constraints(
                brief,
                duration,
                voice_budget_seconds if voice_budget_seconds is not None else duration,
            )
            if dialogue_keywords is not None:
                compile_keyword_query(dialogue_keywords)
        transcript = contained_file(transcript_path) if transcript_path is not None else None
        if transcript is not None and (not transcript.is_file() or transcript.suffix.lower() != ".json"):
            raise ValueError("Transcript must be an existing workspace JSON file")
        if catalog.suffix.lower() not in (".sqlite3", ".sqlite", ".db") or catalog.is_dir():
            raise ValueError("Catalog path must identify a SQLite file")
        interpretation = None
        if music_interpretation_path is not None:
            interpretation = contained_file(music_interpretation_path)
            if not interpretation.is_file() or interpretation.suffix.lower() != ".json":
                raise ValueError("Music interpretation must be an existing workspace JSON cache")
        if block_selection is None and not dialogue and duration > SHORT_EDIT_SECONDS:
            # Whole-video edits over ~100 described scenes cannot fill long music (37-minute source, 2026-11-10).
            raise ValueError(
                f"start_edit covers at most {SHORT_EDIT_SECONDS:g} s without block_selection; "
                "for longer music use start_song_edit"
            )
        selection = None
        if block_selection is not None:
            if dialogue:
                raise ValueError("Block selection does not support dialogue edits yet")
            selection = contained_file(block_selection)
            if not selection.is_file() or selection.suffix.lower() != ".json":
                raise ValueError("Block selection must identify an existing workspace JSON file")
        if music_start is not None and (
            type(music_start) not in (int, float) or not math.isfinite(music_start) or music_start < 0
            or dialogue or music_interpretation_path is not None
        ):
            raise ValueError("Music start must be a finite song second of at least 0, without dialogue or "
                             "music interpretation")
        sources = [self.workspace.video(videos[0])]
        music = self.workspace.audio(audio)
        length = _audio_seconds(music)
        if length is not None and (music_start or 0) + duration > length + 1e-6:
            # Live eac6d94c: a too-short song failed only after minutes of transcription.
            raise ValueError(f"Music is {length:.1f} s, shorter than the requested {duration:g} s")
        with self._condition:
            self._replace_waiting()
            self._require_idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run(job_id)
            connected = ConnectedModel(
                model=model, on_change=self._changed, max_requests=max_model_requests,
                max_pending=description_workers,
            )
            if model is None:
                connected.model = "connected-agent-" + job_id
            job = EditJob(
                job_id,
                self.workspace,
                directory,
                sources,
                music,
                brief,
                duration,
                connected,
                catalog_path=catalog,
                music_interpretation_path=interpretation,
                max_model_requests=max_model_requests,
                dialogue_enabled=dialogue,
                dialogue_retrieval=dialogue_retrieval,
                voice_budget_seconds=voice_budget_seconds,
                dialogue_keywords=dialogue_keywords,
                transcript_path=transcript,
                scene_workers=scene_workers,
                description_workers=description_workers,
                block_selection_path=selection,
                music_start=music_start,
            )
            self._jobs[job_id] = job
            self._launch(job, "generate")
            return self._snapshot(job)

    def start_song_edit(
        self,
        video: str,
        audio: str,
        brief: str,
        *,
        model: Optional[str] = None,
        catalog_path: Optional[str] = None,
        max_model_requests: int = 300,
        scene_workers: int = 4,
        description_workers: int = 4,
        dialogue: bool = False,
        voice_budget_seconds: Optional[float] = None,
        quality: str = DEFAULT_QUALITY,
        chapter_workers: Optional[int] = None,
        plan_attempts: Optional[int] = None,
        duration: Optional[float] = None,
        music_start: Optional[float] = None,
    ) -> dict:
        """Start one whole-song edit: block map, chapters, join and render under one request limit."""
        from clipflow.application.editing.block_selection import MAX_BRIEF_CHARS

        if not isinstance(brief, str) or not brief.strip() or len(brief) > MAX_BRIEF_CHARS:
            raise ValueError(f"Brief must contain 1-{MAX_BRIEF_CHARS} characters")
        if type(max_model_requests) is not int or not 1 <= max_model_requests <= 1000:
            raise ValueError("Use 1-1000 model requests")
        if type(scene_workers) is not int or not 1 <= scene_workers <= 8:
            raise ValueError("Scene workers must be an integer from 1 to 8")
        if type(description_workers) is not int or not 1 <= description_workers <= 8:
            raise ValueError("Description workers must be an integer from 1 to 8")
        catalog = self.workspace.catalog(catalog_path)
        if catalog.suffix.lower() not in (".sqlite3", ".sqlite", ".db") or catalog.is_dir():
            raise ValueError("Catalog path must identify a SQLite file")
        source, music = self.workspace.video(video), self.workspace.audio(audio)
        request = dict(video=str(source), audio=str(music), brief=brief, catalog=str(catalog))
        if type(dialogue) is not bool:
            raise ValueError("dialogue must be true or false")
        if voice_budget_seconds is not None and (
            not dialogue or type(voice_budget_seconds) not in (int, float) or not 0 < voice_budget_seconds < 1000
        ):
            raise ValueError("voice_budget_seconds needs dialogue=True and a positive number of seconds")
        if dialogue:
            # Only voice songs carry these, so earlier unfinished songs still match for resuming.
            request.update(dialogue=True, voice_budget_seconds=voice_budget_seconds)
        song_settings(quality, chapter_workers, plan_attempts)
        # Like the voice, only settings that differ from the default join the request.
        if quality != DEFAULT_QUALITY:
            request["quality"] = quality
        if duration is not None and (type(duration) not in (int, float) or not 10 <= duration < 1000):
            raise ValueError("duration must be 10-1000 seconds of the song")
        if music_start is not None and (duration is None or type(music_start) not in (int, float) or music_start < 0):
            raise ValueError("music_start needs a duration and a song second from 0")
        for key, value in (("chapter_workers", chapter_workers), ("plan_attempts", plan_attempts),
                           ("duration", duration), ("music_start", music_start)):
            if value is not None:
                request[key] = value
        with self._condition:
            self._replace_waiting()
            self._require_idle()
            found = self._unfinished_song_model(request) if model is None else None
            revisions = []
            if found:
                # Corrections of the unfinished run are redone too; their answers are cached as well.
                revisions = self._saved_revisions(self.workspace.root / "output" / "mcp" / found[1])
            return self._launch_song(
                request, model or (found[0] if found else None), max_model_requests, scene_workers,
                description_workers, revisions,
                f"Resuming the whole-song edit with the answers of job {found[1]}"
                if found else "Starting the whole-song edit",
            )

    def _launch_song(self, request, model, max_model_requests, scene_workers, description_workers,
                     revisions, message):
        """Create and start a song job under the held lock; ``model`` None names a new agent identity."""
        with self._condition:
            self._require_idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run(job_id)
            # Chapters run side by side, each with its own description batches.
            connected = ConnectedModel(
                model=model, on_change=self._changed, max_requests=max_model_requests,
                max_pending=min(8, description_workers * song_settings(**{
                    k: request[k] for k in ("quality", "chapter_workers", "plan_attempts") if k in request
                })["chapter_workers"]),
                timeout_seconds=SONG_REQUEST_TIMEOUT_SECONDS,
            )
            if model is None:
                connected.model = "connected-agent-" + job_id
            # An earlier run's answers are cached under its model name, so reusing it asks nothing again.
            write_json_atomic(directory / "song.request.json", dict(request, model=connected.model))
            job = EditJob(
                job_id, self.workspace, directory, [Path(request["video"])], Path(request["audio"]),
                request["brief"], 0.0, connected, catalog_path=Path(request["catalog"]),
                max_model_requests=max_model_requests, scene_workers=scene_workers,
                description_workers=description_workers,
            )
            job.message = message
            job.revisions = revisions
            job.dialogue_enabled = bool(request.get("dialogue"))
            job.voice_budget_seconds = request.get("voice_budget_seconds")
            job.song_settings = {k: request[k] for k in (
                "quality", "chapter_workers", "plan_attempts", "duration", "music_start") if k in request}
            if revisions:
                self._save_revisions(job)
            self._jobs[job_id] = job
            self._launch(job, "song")
            return self._snapshot(job)

    def revise_chapter(
        self, job_id: str, chapter: int, note: str = "", pace: Optional[str] = None,
        restore_version: Optional[int] = None,
    ) -> dict:
        """Queue a user's correction of one song chapter; after the song ends, start a follow-up job.

        During the run the correction takes the next free chapter worker, ahead of chapters that
        have not started. A finished or failed song is edited again under its model name, so every
        earlier answer and correction comes from the cache and only the new correction asks the agent.

        :param restore_version: Bring back an earlier version of the chapter instead of redoing it.
        :raises ValueError: Not a song job, unknown chapter or version, or neither a note nor a pace.
        :raises RuntimeError: The song is being joined, or another operation is active.
        """
        if type(chapter) is not int or chapter < 0:
            raise ValueError("Chapter must be a zero-based chapter index from chapters_ready")
        if pace is not None and pace not in PACE_NOTES:
            raise ValueError("Pace must be one of: " + ", ".join(PACE_NOTES))
        note = note.strip() if isinstance(note, str) else ""
        if restore_version is not None and (type(restore_version) is not int or restore_version < 0):
            raise ValueError("restore_version must be 0 (the first version) or a later correction's version")
        if len(note) > MAX_NOTE_CHARS or not (note or pace or restore_version is not None):
            raise ValueError(f"Give a note of 1-{MAX_NOTE_CHARS} characters, a pace, or both")
        text = (
            f"Restore version {restore_version}" if restore_version is not None
            else " ".join(part for part in (note, PACE_NOTES.get(pace or "")) if part)
        )
        with self._condition:
            job = self._job(job_id)
            if job.operation != "song":
                raise ValueError("Only start_song_edit jobs have chapters to revise")
            count = self._chapter_count(job)
            if count is None:
                raise ValueError("The chapter plan is not ready yet; wait for the first chapter preview")
            if chapter >= count:
                raise ValueError(f"This song has chapters 0-{count - 1}")
            version = 1 + max((r["version"] for r in job.revisions if r["chapter"] == chapter), default=0)
            known = {0, *(r["version"] for r in job.revisions if r["chapter"] == chapter)}
            if restore_version is not None and restore_version not in known:
                raise ValueError(f"Chapter {chapter} has versions {sorted(known)}")
            revision = dict(chapter=chapter, note=text, version=version, state="queued",
                            **({"restore": restore_version} if restore_version is not None else {}))
            if job.state == "running":
                if job.revisions_closed:
                    raise RuntimeError(
                        "The song is being joined now; send this correction again when the job completes"
                    )
                job.revisions.append(revision)
                self._save_revisions(job)
                self._changed()
                return dict(job_id=job_id, revision=revision, message=(
                    f"Chapter {chapter} correction {version} is queued; its preview appears in "
                    "outputs.chapters_ready. Keep answering requests."
                ))
            request = json.loads((job.directory / "song.request.json").read_text(encoding="utf-8"))
            earlier = [dict(r, state="queued") for r in self._saved_revisions(job.directory)]
            started = self._launch_song(
                # Every setting but the model, so a voiced or faster song is corrected as it was made.
                {k: v for k, v in request.items() if k != "model"},
                request["model"],
                job.max_model_requests, job.scene_workers, job.description_workers, [*earlier, revision],
                f"Re-editing chapter {chapter} for job {job_id}; finished chapters come from saved answers",
            )
            return dict(started, revision=revision)

    def _chapter_count(self, job) -> Optional[int]:
        try:
            return len(json.loads((job.directory / "map_outline.json").read_text(encoding="utf-8"))["chapters"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _saved_revisions(self, directory: Path) -> list:
        """Return a run's corrections, all queued again, or an empty list."""
        try:
            saved = json.loads((directory / "song.revisions.json").read_text(encoding="utf-8"))["revisions"]
        except (OSError, ValueError, KeyError, TypeError):
            return []
        return [
            dict(chapter=r["chapter"], note=r["note"], version=r["version"], state="queued",
                 **({"restore": r["restore"]} if "restore" in r else {}))
            for r in saved
        ]

    def _save_revisions(self, job):
        write_json_atomic(job.directory / "song.revisions.json", dict(revisions=job.revisions), ensure_ascii=False)

    def _next_revision(self, job, blocked, close):
        """Hand the song the first queued correction it can run; ``close`` ends intake before the join."""
        with self._condition:
            for revision in job.revisions:
                if revision["state"] == "queued" and revision["chapter"] not in blocked:
                    revision["state"] = "running"
                    self._save_revisions(job)
                    self._changed()
                    return {k: revision[k] for k in ("chapter", "note", "version", "restore") if k in revision}
            if close:
                job.revisions_closed = True
                self._changed()
            return None

    def _revision_finished(self, job, outcome):
        with self._condition:
            for revision in job.revisions:
                if (revision["chapter"], revision["version"]) == (outcome["chapter"], outcome["version"]):
                    revision.update({k: outcome[k] for k in ("state", "status", "reason") if k in outcome})
            self._save_revisions(job)
            self._changed()

    def _unfinished_song_model(self, request: dict) -> Optional[tuple]:
        """Return the model and job of the newest unfinished song edit with the same inputs, if any."""
        runs = sorted(
            (self.workspace.root / "output" / "mcp").glob("*/song.request.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in runs:
            old = json.loads(path.read_text(encoding="utf-8"))
            # A retired provider may have supplied part or all of this run's decisions.
            if "vision_provider" in old:
                continue
            if {k: old.get(k) for k in request} == request and not (path.parent / "song.result.json").exists():
                return old["model"], path.parent.name
        return None

    def run_step(
        self, step: str, inputs: dict, model: Optional[str] = None, max_model_requests: int = 40,
    ) -> dict:
        """Run one pipeline step on workspace files; its output goes to a new run folder.

        A local step returns its result. A model step starts a job whose requests the agent answers,
        like start_block_map; ``model`` reuses the cached answers of a job with that model name.

        :raises ValueError: Unknown step or input, a path outside the workspace, or a missing file.
        :raises RuntimeError: Another operation is active (model steps only).
        """
        from clipflow.application import steps

        spec = steps.check_step_inputs(step, inputs)
        resolved = dict(inputs)
        def workspace_file(key, value):
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a workspace path")
            if key == "audio":
                return self.workspace.audio(value)
            path = Path(value)
            found = self.workspace.catalog(path) if key == "catalog" else self.workspace.contained(self.workspace.root / path)
            if not found.is_file():
                raise ValueError(f"{key}: no such file in the workspace: {value}")
            return found

        for key in spec.files & set(inputs):
            if key in spec.lists:
                resolved[key] = [workspace_file(key, v) for v in steps.split_list(key, inputs[key])]
            else:
                resolved[key] = workspace_file(key, inputs[key])
        if "catalog" in spec.optional and "catalog" not in inputs:
            resolved["catalog"] = self.workspace.catalog()
        if not spec.model:
            directory = self.workspace.create_run("step-" + uuid4().hex)
            return steps.run_step(step, resolved, directory / (step + spec.suffix))
        if type(max_model_requests) is not int or not 1 <= max_model_requests <= 100:
            raise ValueError("Use 1-100 model requests")
        for key in ("brief",):
            if key in resolved and (not isinstance(resolved[key], str) or not resolved[key].strip()):
                raise ValueError(f"{key} must be text")
        with self._condition:
            self._require_idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run(job_id)
            # Several pending requests let one agent answer them in a single batch.
            connected = ConnectedModel(
                model=model, on_change=self._changed, max_requests=max_model_requests, max_pending=4
            )
            if model is None:
                connected.model = "connected-agent-" + job_id
            job = EditJob(
                job_id, self.workspace, directory, [], None, f"step {step}", 0.0, connected,
                max_model_requests=max_model_requests, step_name=step, step_inputs=resolved,
                step_output=directory / (step + spec.suffix),
            )
            job.message = f"Running step {step}"
            self._jobs[job_id] = job
            self._launch(job, "step")
            return self._snapshot(job)

    def prepare_source(self, video: str, catalog_path: Optional[str] = None, *, wait_seconds: float = 0,
                       until_shots: bool = False) -> dict:
        """Start or check the background preparation of a source: shots, then its transcript.

        Repeat the call until state is not preparing; a new episode's cutting and Whisper take minutes.

        :param wait_seconds: Maximum time to wait for this preparation before returning its current state.
        :param until_shots: End the wait after indexing while transcription continues in the same job.
        :returns: ``state`` "preparing", "done" with ``sources.preparation.prepare_source``'s result, or
            "failed" with ``error``.
        """
        if not 0 <= wait_seconds <= 120:
            raise ValueError("Wait must be between 0 and 120 seconds")
        catalog = self.workspace.catalog(catalog_path)
        source = self.workspace.video(video)
        stat = source.stat()
        key = (str(source), str(catalog), stat.st_ino, stat.st_mtime_ns, stat.st_size)
        with self._condition:
            task = self._preps.get(key)
            if task is not None and task["state"] == "failed" and not task.pop("_reported", False):
                # Report a failure once; the next call tries again.
                task["_reported"] = True
                return {k: v for k, v in task.items() if k != "_reported"}
            if task is None or task["state"] == "failed":
                task = self._preps[key] = dict(state="preparing", video=str(source))
                self._journal("prepare_source", video=source.name)
                completed = live_activity.worker_completed.get()
                Thread(target=self._prepare, args=(source, catalog, task, completed), daemon=True).start()
            if wait_seconds:
                self._condition.wait_for(
                    lambda: task["state"] != "preparing" or (until_shots and "shots" in task), wait_seconds
                )
                if task["state"] == "failed":
                    task["_reported"] = True
            return {k: v for k, v in task.items() if k != "_reported"}

    def _prepare(self, source: Path, catalog: Path, task: dict, completed=None) -> None:
        """Run ``prepare_source`` and record its result or error in ``task``."""
        from clipflow.application.sources.preparation import prepare_source, shots_ready

        def publish(count, seconds):
            with self._condition:
                task.update(shots=count, seconds={"shots": seconds}, transcript="preparing")
                self._condition.notify_all()

        token = shots_ready.set(publish)
        try:
            result = dict(state="done", **prepare_source(source, catalog))
        except Exception as error:  # reported to the agent; the server keeps running
            result = dict(state="failed", error=f"{type(error).__name__}: {error}")
        finally:
            shots_ready.reset(token)
        with self._condition:
            for field in ("shots", "seconds", "transcript"):
                task.pop(field, None)
            task.update(result)
            self._condition.notify_all()
        if completed:
            completed(result)

    def look_source(self, video: str, start: float, end: float, catalog_path: Optional[str] = None,
                    page: Optional[int] = None, *, include_frames: bool = True) -> dict:
        """See shots of a workspace source range; see ``agent_cut.look_source``."""
        from clipflow.application.editing.agent_cut import look_source

        catalog = self.workspace.catalog(catalog_path)
        result = look_source(self.workspace.video(video), float(start), float(end), catalog=catalog, page=page,
                             include_frames=include_frames)
        self._journal("look_source", start=start, end=end, page=page, shots=len(result["shots"]),
                      thinned=result["thinned"], sheets=len(result["sheets"]))
        return result

    def sfx_registry(self):
        """Read sound providers for one request without affecting other editing tools."""
        from clipflow.application.mcp.sfx_registry import SFXRegistry

        return SFXRegistry(self.workspace)

    def search_sfx(self, query: str, folders: Optional[list[str]], page: int, limit: int) -> dict:
        """Search local folders without contacting external providers."""
        return self.sfx_registry().search("local", query, page, limit, folders=folders)

    def search_overlays(self, query: str, folders: Optional[list[str]], page: int, limit: int,
                        providers: Optional[list[str]] = None) -> dict:
        """Browse local overlay candidates without opening media."""
        from clipflow.application.mcp.overlay_providers import registry

        libraries = registry(self.workspace, folders)
        selected = ["local"] if providers is None else providers
        if len(selected) != 1 or selected[0] not in libraries:
            raise ValueError("Select one registered overlay provider: local")
        return libraries[selected[0]].search(query, page, limit)

    def search_provider_overlays(self, provider: str, query: str, page: int = 1, limit: int = 5) -> dict:
        """Search one explicitly selected online video library."""
        from clipflow.application.mcp.overlay_providers import search_online

        return search_online(self.workspace, provider, query, page, limit)

    def inspect_provider_overlay(self, asset_id: str, frames: int = 6) -> dict:
        """Preview a single online candidate."""
        from clipflow.application.mcp.overlay_providers import online_asset

        provider, key = online_asset(self.workspace, asset_id)
        return provider.inspect(key, frames)

    def import_provider_overlay(self, asset_id: str, quality: str) -> dict:
        """Acquire the chosen size and return a workspace path."""
        from clipflow.application.mcp.overlay_providers import online_asset

        provider, key = online_asset(self.workspace, asset_id)
        return provider.import_asset(key, quality)

    def inspect_overlay(self, path: Optional[str] = None, frames: int = 6, asset_id: Optional[str] = None) -> dict:
        """Sample a local overlay independently of its placement."""
        from clipflow.application.mcp.local_overlays import inspect_overlay
        from clipflow.application.mcp.overlay_providers import registry, resolve

        if (path is None) == (asset_id is None):
            raise ValueError("Supply exactly one of path or asset_id")
        if asset_id is not None:
            provider, key = resolve(registry(self.workspace), asset_id)
            return provider.inspect(key, frames)
        return inspect_overlay(self.workspace, path, frames)

    def import_overlay(self, asset_id: str) -> dict:
        """Return a workspace path and the provider's provenance record."""
        from clipflow.application.mcp.overlay_providers import registry, resolve

        provider, key = resolve(registry(self.workspace), asset_id)
        return provider.import_asset(key)

    def add_overlay(self, **placement) -> dict:
        """Append an overlay to a fresh or saved composition."""
        from clipflow.application.mcp.overlay_layers import add_overlay

        return add_overlay(self.workspace, **placement)

    def update_layer(self, composition, layer_id, index=None, **changes) -> dict:
        """Keep earlier revisions intact when editing a placement."""
        from clipflow.application.mcp.overlay_layers import update_layer

        return update_layer(self.workspace, composition, layer_id, changes, index)

    def inspect_composition(self, composition: str) -> dict:
        """Read a saved composition revision."""
        from clipflow.application.mcp.overlay_layers import inspect_composition

        return inspect_composition(self.workspace, composition)

    def preview_composition(self, composition: str, start_frame: int = 0, duration_frames=None) -> dict:
        """Render the requested composition range in a separate directory."""
        from clipflow.application.mcp.overlay_layers import preview_composition

        return preview_composition(self.workspace, composition, start_frame, duration_frames)

    def search_openverse_sfx(self, query: str, page: int, limit: int) -> dict:
        """Search public CC0 listings only on explicit online requests."""
        return self.sfx_registry().search("openverse", query, page, limit)

    def list_fonts(self, query: str = "", offset: int = 0, limit: int = 40) -> dict:
        """Find candidate ASS font names on the rendering host."""
        from clipflow.rendering.fonts import list_fonts

        return list_fonts(query, offset, limit)

    def preview_fonts(self, text: str, fonts: list[str]) -> dict:
        """Compare a plain title and return renderer diagnostics with a sample sheet."""
        from clipflow.rendering.fonts import preview_fonts

        return preview_fonts(text, fonts)

    def measure_text(
        self, text: str, font: str, font_size: float, spacing: float = 0, outline: float = 0,
    ) -> dict:
        """Measure a static title using the host's ASS renderer."""
        from clipflow.rendering.fonts import measure_text

        return measure_text(text, font, font_size, spacing, outline)

    def measure_overlay(self, overlay: str, timestamps: list[float], width: int, height: int) -> dict:
        """Measure sampled ASS layers in output pixels without rendering a video."""
        from clipflow.application.mcp.visual_assets import materialize
        from clipflow.rendering.measure_overlay import measure_overlay

        return measure_overlay(materialize(self.workspace, overlay, video=False), timestamps, width, height)

    def preview_overlay(
        self,
        video: str,
        overlay: str,
        start: float,
        end: float,
        height: Optional[int] = 540,
    ) -> dict:
        """Render a workspace overlay over a video-relative interval.

        :returns: Workspace-relative preview path, requested bounds and measured output metadata.
        """
        return self._overlay(video, overlay, start=start, end=end, height=height)

    def mix_sfx(self, video: str, cues: list, dry_run: bool = False) -> dict:
        """Validate media paths and render into a fresh workspace run."""
        from clipflow.application.sources.inventory import probe_video
        from clipflow.rendering.sfx import mix_sfx

        source = self.workspace.video(video, allow_generated=True)
        sounds = [(cue, self.workspace.sound_effect(cue.path)) for cue in cues]
        meta = probe_video(source)
        if not meta["has_audio"]:
            raise ValueError("Expected a finished video with audio")
        output = None if dry_run else self.workspace.create_run("sfx-" + uuid4().hex) / "mix.mp4"
        result = mix_sfx(source, sounds, meta["duration_seconds"], output)
        if output is not None:
            result["output"] = output.relative_to(self.workspace.root).as_posix()
        return result

    def composite_layers(self, video: str, layers: list) -> dict:
        """Validate full-length overlays and publish a new MP4 only after verification."""
        import os
        from subprocess import SubprocessError
        from tempfile import TemporaryDirectory

        from clipflow.application.sources.inventory import probe_color_metadata, probe_video
        from clipflow.rendering.composition import render_composite
        from clipflow.rendering.layer_compatibility import check_layer, probe_layer_media

        if not layers:
            raise ValueError("Expected at least one layer")

        def sdr(path: Path) -> dict:
            tags = probe_color_metadata(path)
            if (tags["color_transfer"] in ("smpte2084", "arib-std-b67")
                    or tags["color_primaries"] == "bt2020" or (tags["bit_depth"] or 0) > 8):
                raise ValueError(f"{path.name}: expected 8-bit SDR, got {tags}")
            return tags

        source = self.workspace.video(video, allow_generated=True)
        color = sdr(source)
        base = probe_layer_media(source)
        resolved = []
        for number, item in enumerate(layers, 1):
            try:
                path = self.workspace.video(item.path, allow_generated=True)
                evidence = probe_layer_media(path)
                report = check_layer(base, evidence)
                if not report["compatible"]:
                    raise ValueError(", ".join(report["problems"]))
                sdr(path)
            except (ValueError, OSError, RuntimeError, SubprocessError) as error:
                raise ValueError(f"Layer {number} ({item.path}): {error}") from error
            resolved.append((item, path))

        directory = self.workspace.create_run("composite-" + uuid4().hex)
        output = directory / "composite.mp4"
        with TemporaryDirectory(dir=directory) as work:
            temp = Path(work) / output.name
            warnings = render_composite(base, resolved, color, temp)
            meta = probe_video(temp)
            os.link(temp, output)
        return {
            "output": output.relative_to(self.workspace.root).as_posix(),
            "layers_applied": len(resolved), "warnings": warnings,
            "duration": meta["duration_seconds"], "width": meta["width"], "height": meta["height"],
            "fps": meta["fps"], "has_audio": meta["has_audio"],
        }

    def render_overlay(self, video: str, overlay: str, transparent: bool = False) -> dict:
        """Export a new composited MP4 or a separate transparent MOV layer."""
        return self._overlay(video, overlay, start=0.0, end=None, height=None, transparent=transparent)

    def _overlay(
        self, video: str, overlay: str, *, start: float, end: Optional[float], height: Optional[int],
        transparent: bool = False,
    ) -> dict:
        """Render an excerpt or, with no end bound, the entire video through EOF."""
        from clipflow.application.mcp.visual_assets import materialize
        from clipflow.application.sources.inventory import probe_video
        from clipflow.rendering.overlay import render_overlay_with_diagnostics

        source = self.workspace.video(video, allow_generated=True)

        asset = materialize(self.workspace, overlay, video=False)
        duration = probe_video(source)["duration_seconds"]
        source_end = duration if end is None else end

        if not 0 <= start < source_end <= duration:
            raise ValueError("Preview range outside video duration")

        directory = self.workspace.create_run("overlay-" + uuid4().hex)
        filename = "layer.mov" if transparent else ("final.mp4" if end is None else "preview.mp4")
        rendered, diagnostics = render_overlay_with_diagnostics(
            video=source,
            overlay=asset,
            output=directory / filename,
            start=start,
            end=end,
            height=height,
            transparent=transparent,
        )
        result = probe_video(rendered)
        path_key = "output" if end is None else "preview"
        return {
            path_key: str(rendered.relative_to(self.workspace.root)),
            **({"alpha_mode": "straight", "codec": "qtrle"} if transparent else {}),
            **({"font_diagnostics": diagnostics} if diagnostics is not None else {}),
            "source_start": start,
            "source_end": source_end,
            "duration": result["duration_seconds"],
            "width": result["width"],
            "height": result["height"],
            "fps": result["fps"],
            "has_audio": result["has_audio"],
        }

    def preview_grade(
        self, video: str, start: float, end: float, gradient: Optional[list[str]] = None, mix: float = 0.65,
        curves: Optional[dict[str, list[list[float]]]] = None,
        exposure: float = 0.0, contrast: float = 1.0, saturation: float = 1.0,
        selective: Optional[list] = None, luma_mask: Optional[dict] = None,
        color_mask: Optional[dict] = None, bloom: Optional[dict] = None,
        glow: Optional[dict] = None, grain: Optional[dict] = None,
        vignette: Optional[dict] = None,
    ) -> dict:
        """Render a color preview into a fresh workspace directory."""
        from clipflow.application.sources.inventory import probe_color_metadata, probe_video
        from clipflow.rendering.bloom import Bloom
        from clipflow.rendering.glow import Glow
        from clipflow.rendering.grade import NEUTRAL, PrimaryGrade, render_grade_preview, validate_grade
        from clipflow.rendering.grain import FilmGrain
        from clipflow.rendering.luma import LumaMask
        from clipflow.rendering.selective import ColorMask, SelectiveColor
        from clipflow.rendering.vignette import Vignette

        primary = PrimaryGrade(exposure, contrast, saturation)
        rules = [SelectiveColor.model_validate(rule) for rule in selective or []]
        effect = Bloom.model_validate(bloom) if bloom is not None else None
        halo = Glow.model_validate(glow) if glow is not None else None
        texture = FilmGrain.model_validate(grain) if grain is not None else None
        falloff = Vignette.model_validate(vignette) if vignette is not None else None
        validate_grade(gradient, mix, curves, primary, rules, effect, halo, texture, falloff)
        mask = LumaMask.model_validate(luma_mask) if luma_mask is not None else None
        color = ColorMask.model_validate(color_mask) if color_mask is not None else None
        source = self.workspace.video(video, allow_generated=True)
        if not 0 <= start < end <= probe_video(source)["duration_seconds"]:
            raise ValueError("Preview range outside video duration")
        tags = probe_color_metadata(source)
        if tags["pixel_format"] not in ("yuv420p", "yuv420p10le") or tags["color_range"] not in ("tv", "pc"):
            raise ValueError("Expected yuv420p or yuv420p10le with known range")
        if any(tags[k] != "bt709" for k in ("color_space", "color_primaries", "color_transfer")):
            raise ValueError("Grade previews require tagged SDR BT.709")
        output = self.workspace.create_run("grade-" + uuid4().hex) / "preview.mp4"
        render_grade_preview(
            source, output, stream_index=tags["stream_index"], color_range=tags["color_range"],
            start=start, end=end, gradient=gradient, mix=mix, curves=curves, primary=primary,
            selective=rules, luma_mask=mask, color_mask=color, bloom=effect, glow=halo, grain=texture,
            vignette=falloff,
        )
        return {
            "preview": output.relative_to(self.workspace.root).as_posix(),
            "source_start": start, "source_end": end, "gradient": gradient, "mix": mix,
            **({"curves": curves} if curves else {}),
            **({"vignette": falloff.model_dump()} if falloff else {}),
            **({"grain": texture.model_dump()} if texture else {}),
            **({"glow": halo.model_dump()} if halo else {}),
            **({"bloom": effect.model_dump()} if effect else {}),
            **({"color_mask": color.model_dump()} if color else {}),
            **({"luma_mask": mask.model_dump()} if mask else {}),
            **({"selective": [rule.model_dump() for rule in rules]} if rules else {}),
            **({"exposure": exposure, "contrast": contrast, "saturation": saturation} if primary != NEUTRAL else {}),
            **probe_video(output),
        }

    def analyze_color(self, video: str, timestamps: list[float], colors: int = 5) -> dict:
        """Measure color on workspace footage or a rendered preview."""
        from clipflow.application.sources.color import analyze_color

        path = self.workspace.video(video, allow_generated=True)
        return analyze_color(path, timestamps, colors)

    def inspect_frames(self, video: str, timestamps: list[float]) -> dict:
        """Inspect workspace footage or an existing render."""
        from clipflow.application.editing.inspection import inspect_frames

        path = self.workspace.video(video, allow_generated=True)
        return inspect_frames(path, timestamps)

    def look_shot(self, video: str, shot: Optional[str] = None, start: Optional[float] = None,
                  end: Optional[float] = None, frames: int = 8, size: str = "large", crop: Optional[list] = None,
                  catalog_path: Optional[str] = None, inspect_repeats: bool = False, inspect_motion: bool = False) -> dict:
        """Show one workspace shot or short range up close; see ``agent_cut.look_shot``."""
        from clipflow.application.editing.agent_cut import look_shot

        catalog = self.workspace.catalog(catalog_path)
        source = self.workspace.video(video)
        revision = source_signature(source)
        result = look_shot(source, catalog=catalog, shot=shot, start=start, end=end,
                           frames=frames, size=size, crop=crop, **({"inspect_motion": True} if inspect_motion else {}),
                           **({"inspect_repeats": True} if inspect_repeats else {}))
        if source_signature(source) != revision:
            raise ValueError("Source changed during look_shot; inspect it again")
        if result["sheets"]:
            self._remember_looked(revision, result["shot"], result["range"])
        self._journal("look_shot", shot=result["shot"], range=result["range"], frames=frames, size=size,
                      crop=crop, cuts=result["cuts"], sheets=len(result["sheets"]))
        return result

    def _looked_file(self, revision: str) -> Path:
        """Locate the review record for one source revision inside this workspace."""
        return self.workspace.contained(self.workspace.root / "output" / "mcp" / "looks" / f"{revision}.json")

    @staticmethod
    def _read_looks(path: Path) -> dict:
        """Return recorded shot IDs and source intervals in first-seen order."""
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(shots=[], ranges=[])

    def _looked(self, video: Path) -> dict:
        """Read only reviews tied to the current source revision."""
        return self._read_looks(self._looked_file(source_signature(video)))

    def _remember_looked(self, revision: str, shot: Optional[str], window: list) -> None:
        """Persist a new observation without overwriting concurrent looks."""
        from clipflow.catalog.cache import catalog_lock

        path = self._looked_file(revision)
        with self._looks_lock, catalog_lock(path, "review"):
            seen = self._read_looks(path)
            items, value = (seen["shots"], shot) if shot else (seen["ranges"], list(window))
            if value not in items:
                items.append(value)
                write_json_atomic(path, seen)

    def find_lines(self, video: str, start: float, end: float, catalog_path: Optional[str] = None,
                   include_details: bool = False, selections: Optional[list] = None, search=None,
                   inspect_audio: bool = False) -> dict:
        """List transcript lines of a workspace source range; see ``agent_cut.find_lines``."""
        from clipflow.application.editing.agent_cut import find_lines

        catalog = self.workspace.catalog(catalog_path)
        if search is not None and search.speaker_transcript:
            path = self.workspace.contained(self.workspace.root / search.speaker_transcript)
            if path.suffix.lower() != ".json" or not path.is_file():
                raise ValueError("Expected a workspace speaker transcript JSON file")
            search = search.model_copy(update={"speaker_transcript": str(path)})
        result = find_lines(self.workspace.video(video), float(start), float(end), catalog=catalog,
                            include_details=include_details, selections=selections, search=search,
                            inspect_audio=inspect_audio)
        self._journal("find_lines", start=start, end=end, lines=len(result["lines"]))
        return result

    def _journal(self, tool: str, **fields) -> None:
        """Append one agent-cut tool call to ``output/mcp/agent-cut.log.jsonl``; never fails the call.

        Live f565: nothing showed which ranges the agent looked at before picking shots.
        """
        import time

        try:
            log = self.workspace.contained(self.workspace.root / "output" / "mcp" / "agent-cut.log.jsonl")
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), tool=tool, **fields),
                                        ensure_ascii=False) + "\n")
        except (OSError, ValueError):
            pass

    def _cut_file(self, key: str, value: str) -> Path:
        """Resolve a workspace ``.edit_plan.json`` given by the agent."""
        path = Path(value)
        found = self.workspace.contained(path if path.is_absolute() else self.workspace.root / path)
        if not found.is_file() or not found.name.endswith(".edit_plan.json"):
            raise ValueError(f"{key} must be a plan path that try_cut returned: {value}")
        return found

    def _song_dir(self, audio: Path) -> Path:
        """Return the folder caching one song's analysis for look_song and try_cut."""
        from clipflow.catalog import fingerprint_source

        return self.workspace.contained(self.workspace.root / "output" / "mcp" / ("song-" + fingerprint_source(audio)[:12]))

    def cached_song(self, audio: str) -> dict:
        """Read the existing summary without initiating music analysis."""
        directory = self._song_dir(self.workspace.audio(audio))
        summary = directory / "song.json"
        if (self.workspace.contained(summary) != summary or not summary.is_file()
                or summary.stat().st_nlink != 1 or summary.stat().st_size > 1024 * 1024):
            raise ValueError("Prepare this song with inspect_music first")
        data = json.loads(summary.read_text(encoding="utf-8"))
        return {key: data[key] for key in ("duration", "bpm", "energy", "chapters")}

    def look_song(self, audio: str, start: Optional[float] = None, end: Optional[float] = None) -> dict:
        """Describe a workspace song for chapter planning, or zoom into a range; see ``agent_cut.look_song``."""
        from clipflow.application.editing.agent_cut import look_song

        song = self.workspace.audio(audio)
        return look_song(song, self._song_dir(song), start, end)

    def _song_plan_file(self, directory: Path, source: Path) -> Path:
        """Keep chapter plans separate for each video revision sharing this song."""
        return self.workspace.contained(directory / "plans" / f"{source_signature(source)}.json")

    def plan_song(self, video: str, audio: str, brief: str, chapters: list, why: str = "",
                  catalog_path: Optional[str] = None) -> dict:
        """Check and keep the agent's plan; try_cut then cuts only planned chapters, against their needs.

        Live 36cd/36bf: chapters cut one by one spent the story's ending early and jumped back 138-221 s.

        :raises ValueError: An empty or too long brief, or a song look_song has not described yet.
        """
        from clipflow.application.editing.agent_cut import look_song, plan_song
        from clipflow.application.editing.block_selection import MAX_BRIEF_CHARS

        if not isinstance(brief, str) or not brief.strip() or len(brief) > MAX_BRIEF_CHARS:
            raise ValueError(f"Brief must contain 1-{MAX_BRIEF_CHARS} characters")
        catalog = self.workspace.catalog(catalog_path)
        song = self.workspace.audio(audio)
        directory = self._song_dir(song)
        if not (directory / "song.json").is_file():
            raise ValueError(f"call look_song first: see {song.name}'s energy and chapter edges before planning")
        source = self.workspace.video(video)
        saved_path = self._song_plan_file(directory, source)
        saved = json.loads(saved_path.read_text(encoding="utf-8")) if saved_path.is_file() else {}
        whole = look_song(song, directory)
        result = plan_song(source, list(chapters), catalog=catalog, song=whole, brief=brief, why=str(why or ""),
                           looked=self._looked(source),
                           saved=saved.get("chapters") if saved.get("video") == str(source) else None,
                           hits=self._chapter_hits(song, whole, chapters))
        if self._song_plan_file(directory, source) != saved_path:
            raise ValueError("Video changed during planning. Review the current source and call plan_song again.")
        write_json_atomic(saved_path, dict(result, video=str(source)), ensure_ascii=False)
        self._journal("plan_song", chapters=[c["source"] for c in result["chapters"]], status=result["status"],
                      moments=[len(c.get("moments", [])) for c in result["chapters"]], why=bool(result["why"]),
                      problems=result["problems"], todo=result.get("todo", []), notes=result.get("notes", []))
        return result

    def _chapter_hits(self, song: Path, whole: dict, chapters: list) -> Optional[list]:
        """Return each chapter window's beats and hits with strength, or ``None`` when the song cannot be read."""
        from clipflow.application.editing.agent_cut import song_hits
        from clipflow.application.steps import load_music

        try:
            music = load_music(whole["music"], song)
            spans = [song_hits(music, float(c["music_start"]), float(c["music_start"]) + float(c["duration"]))
                     for c in chapters]
        except (KeyError, OSError, TypeError, ValueError):
            return None
        return [sorted([*s["beats"], *s["hits"]], key=lambda h: h["time"]) for s in spans]

    def _planned_chapter(self, song: Path, video: Path, music_start: float, duration: float) -> Optional[dict]:
        """Return the plan_song chapter for this song window, with the plan's brief and status, or ``None``."""
        path = self._song_plan_file(self._song_dir(song), video)
        if not path.is_file():
            return None
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan.get("video") != str(video):
            return None
        for chapter in plan["chapters"]:
            if abs(chapter["music_start"] - music_start) <= 0.05 and abs(chapter["duration"] - duration) <= 0.05:
                return dict(chapter, brief=plan.get("brief"), plan_status=plan.get("status"))
        return None

    def try_cut(
        self, video: str, shots: Optional[list], needs: Optional[list], audio: str, music_start: float, duration: float,
        catalog_path: Optional[str] = None, lines: Optional[list] = None, previous: Optional[list] = None,
        trims: Optional[list] = None, holds: Optional[list] = None, own_lines: bool = False,
        events: Optional[list[dict]] = None,
        speeds: Optional[list] = None,
        include_words: bool = False,
        auto_shift: bool = False,
        cut_times: Optional[list] = None,
        ramps: Optional[list[dict]] = None,
        retiming: Optional[list[dict]] = None,
    ) -> dict:
        """Time the agent's shots and lines for a planned chapter in a new run folder; see ``agent_cut.try_cut``."""
        from clipflow.application.editing.agent_cut import try_cut

        catalog = self.workspace.catalog(catalog_path)
        song = self.workspace.audio(audio)
        earlier = [self._cut_file("previous", p) for p in previous or []]
        music = self._song_dir(song) / "music.json"
        directory = self.workspace.create_run("cut-" + uuid4().hex)
        source = self.workspace.video(video)
        result = try_cut(source, list(shots) if shots else None, song, directory / "cut.mp4",
                         music_start=float(music_start), duration=float(duration), catalog=catalog,
                         music=music if music.is_file() else None, lines=list(lines) if lines is not None else None,
                         previous=earlier or None, needs=list(needs) if needs is not None else None,
                         trims=list(trims) if trims else None, holds=list(holds) if holds else None,
                         chapter=self._planned_chapter(song, source, float(music_start), float(duration)),
                         looked=self._looked(source), own_lines=own_lines, auto_shift=auto_shift, events=events,
                         **({"cut_times": list(cut_times)} if cut_times is not None else {}),
                         **({"include_words": True} if include_words else {}),
                         **({"retiming": retiming} if retiming is not None else {}),
                         **({"ramps": ramps} if ramps is not None else {}),
                         **({"speeds": list(speeds)} if speeds is not None else {}))
        self._journal("try_cut", run=directory.name, planned=bool(result.get("brief")), music_start=music_start,
                      duration=duration, shots=len(shots) if shots else "moments", needs=list(needs or []),
                      trims=list(trims or []),
                      **({"cut_times": list(cut_times)} if cut_times is not None else {}),
                      **({"retiming": retiming} if retiming is not None else {}),
                      **({"ramps": ramps} if ramps is not None else {}),
                      **({"speeds": list(speeds)} if speeds is not None else {}),
                      holds=list(holds or []), lines=len(lines or []), status=result["status"], problems=result["problems"],
                      notes=result.get("notes", []),
                      fixed=result.get("fixed", []))
        return result

    def revise_dialogue(self, plan: str, lines: list, catalog_path: Optional[str] = None,
                        include_words: bool = False) -> dict:
        """Write a new voice revision without rerunning shot selection or timing."""
        from clipflow.application.editing.dialogue_revision import revise_dialogue

        parent = self._cut_file("plan", plan)
        revision = _cut_revision(self.workspace, [parent])
        catalog = self.workspace.catalog(catalog_path)
        directory = self.workspace.create_run("cut-" + uuid4().hex)
        result = revise_dialogue(parent, directory / "cut.edit_plan.json", lines, catalog, include_words)
        if revision != _cut_revision(self.workspace, [parent]):
            raise ValueError("Chapter changed during dialogue revision. Review the current plan.")
        self._journal("revise_dialogue", parent=parent.parent.name, run=directory.name, lines=len(lines))
        return result

    def check_cut(self, plan: str, answer: Optional[dict] = None) -> dict:
        """Show a tried cut one clip at a time and record each answer; see ``agent_cut.check_cut``."""
        from clipflow.application.editing.agent_cut import check_cut

        found = self._cut_file("plan", plan)
        result = check_cut(found, dict(answer) if answer is not None else None)
        self._journal("check_cut", run=found.parent.name, answer=answer, status=result["status"],
                      shown=result.get("clip"), problems=result["problems"])
        return result

    def _review_inputs(self, plan: Optional[str], plans: Optional[list]) -> list[Path]:
        """Resolve original chapter paths in their render order."""
        if (plan is None) == (not plans):
            raise ValueError("Give either plan (one cut) or plans (chapters in song order), as for apply_cut")
        return [self._cut_file("plan", plan)] if plan is not None else [self._cut_file("plans", p) for p in plans]

    def _finished_cut(self, found: list[Path]) -> dict:
        """Require a published render matching the current chapter revisions."""
        revision = _cut_revision(self.workspace, found)
        with self._condition:
            rendered = None if tuple(found) in self._cuts else self._saved_cut(found, revision)
        if rendered is None:
            raise ValueError("apply_cut has not finished for these plans; call apply_cut until state is done")
        return rendered

    def cut_audio_plan(self, plan=None, plans=None):
        """Prepare editable audio from the latest matching completed cut."""
        from clipflow.application.editing.audio_handoff import cut_audio_plan

        result = self._finished_cut(self._review_inputs(plan, plans))
        return cut_audio_plan(self.workspace, result)

    def look_final(self, plan: Optional[str] = None, plans: Optional[list] = None,
                   answer: Optional[dict] = None) -> dict:
        """Show frames of a finished apply_cut render around its cuts and lines; see ``agent_cut.look_final``.

        :raises ValueError: Neither or both of plan and plans, or a render that has not finished.
        """
        from clipflow.application.editing.agent_cut import look_final

        found = self._review_inputs(plan, plans)
        rendered = self._finished_cut(found)
        from clipflow.application.editing import speech_review

        expected = ["none" if speech == "none" else "synced" for speech in speech_review.observations(found)]
        result = look_final(Path(rendered["plan"]), Path(rendered["preview"]),
                            dict(answer) if answer is not None else None,
                            **({"expected_speech": expected} if expected else {}))
        self._journal("look_final", plans=[p.parent.name for p in found], status=result["status"], answer=answer,
                      marks=len(result.get("marks", [])))
        return result

    def apply_cut(
        self, plan: Optional[str] = None, source_effects: bool = True, catalog_path: Optional[str] = None,
        plans: Optional[list] = None, keep: Optional[list] = None, duck_db: Optional[float] = None,
    ) -> dict:
        """Start or check the background render of a try_cut plan, or of chapter plans joined into one song.

        Repeat the call with the same plan(s) until state is not rendering. Live cut-3386: the render took
        ~3.5 min and the agent's 3-min tool call gave up first.

        :param keep: Open problems kept on purpose, ``{"chapter", "problem", "why"}``; any other open problem
            stops the render (song-cut-016a applied with 24 open although told to apply only when ok).
        :param duck_db: Music dip under each line, 0 to -12 dB; ``None`` is -4.
        :returns: ``state`` "open" with ``open_problems``, "rendering", "done" with ``agent_cut.apply_cut``'s
            result, or "failed" with ``error``.
        """
        from clipflow.application.editing import speech_review
        from clipflow.application.editing.agent_cut import unresolved
        from clipflow.rendering.voice_levels import DEFAULT_DUCK_DB, duck_gain

        duck_db = DEFAULT_DUCK_DB if duck_db is None else float(duck_db)
        duck_gain(duck_db)
        if (plan is None) == (not plans):
            raise ValueError("Give either plan (one cut) or plans (chapters in song order)")
        found = [self._cut_file("plan", plan)] if plan is not None else [self._cut_file("plans", p) for p in plans]
        if len(found) != len(set(found)):
            raise ValueError("plans repeat a chapter")
        catalog = self.workspace.catalog(catalog_path)
        key = tuple(found)
        revision = _cut_revision(self.workspace, found)
        blocked = [f"chapter {i}: {issue}" for i, path in enumerate(found)
                   for issue in speech_review.blockers(path)]
        if blocked:
            if any(speech_review.read(path, ".seen.json").get("status") == "rejected" for path in found):
                return dict(state="rejected", open_problems=blocked, next="revise picture or dialogue with try_cut")
            return dict(state="open", open_problems=blocked, next="check_cut requires visible speech review")
        request = dict(revision=revision, catalog=str(catalog), source_effects=bool(source_effects),
                       duck_db=duck_db, dialogue_version=2)
        with self._condition:
            if key in self._cuts:
                active, task = self._cuts[key]
                if active == request:
                    return _with_next(dict(task))
                if task["state"] == "rendering":
                    raise ValueError("Another version of these plans is rendering; wait for it to finish")
                del self._cuts[key]
            saved = self._saved_cut(found, revision, request)
            if saved is not None:
                review = dict(plan=str(found[0])) if len(found) == 1 else dict(plans=[str(p) for p in found])
                verdict = speech_review.read(Path(saved["plan"]), ".look.json")
                if verdict.get("status") == "rejected":
                    return dict(state="rejected", open_problems=verdict["problems"], next="revise with try_cut")
                return _with_next(dict(saved, look_final_args=review))
            left = unresolved(found, keep or ())
            if left:
                return dict(state="open", open_problems=left, next=(
                    "fix them with try_cut and check_cut, or keep one on purpose: "
                    'keep=[{"chapter": n, "problem": "<exact text>", "why": "<reason>"}]'))
            output = self.workspace.create_run("render-" + uuid4().hex)
            task = dict(state="rendering", plans=[str(p) for p in found])
            self._cuts[key] = request, task
            self._journal("apply_cut", plans=[p.parent.name for p in found], duck_db=duck_db)
            completed = live_activity.worker_completed.get()
            Thread(target=self._render_cut, args=(found, request, output, completed), daemon=True).start()
            return _with_next(dict(task))

    def wait_for_cut(self, plans: list[str], seconds: float) -> bool:
        """Wait for a render to leave the active registry before rechecking its receipt."""
        if not 0 <= seconds <= 120:
            raise ValueError("Wait must be between 0 and 120 seconds")
        key = tuple(Path(name) for name in plans)
        with self._condition:
            def finished():
                return key not in self._cuts or self._cuts[key][1]["state"] != "rendering"

            return self._condition.wait_for(finished, seconds)

    def _scene_digest(self, result: dict) -> Optional[str]:
        """Hash the separate scene audio when available."""
        scene = result.get("scene_audio") or {}
        if scene.get("status") != "included" or not scene.get("path"):
            return None
        try:
            path = self.workspace.contained(Path(scene["path"]))
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest()
        except (OSError, ValueError):
            return None

    def _render_identity(self, result: dict) -> Optional[str]:
        """Identify the final plan by content and its preview by bounded file samples."""
        plan = self.workspace.contained(Path(result["plan"]))
        preview = self.workspace.contained(Path(result["preview"]))
        if not plan.is_file() or not preview.is_file():
            return None
        try:
            return digest_json([str(plan), hashlib.sha256(plan.read_bytes()).hexdigest(), source_signature(preview)])
        except FileNotFoundError:
            return None

    def _saved_cut(self, plans: list, revision: str, request: Optional[dict] = None) -> Optional[dict]:
        """Return the matching render only while its final plan and preview still match the receipt."""
        path = self._cut_result_file(plans)
        if not path.is_file():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        saved = record.get("request", {})
        if saved.get("dialogue_version") != 2:
            return None
        if saved.get("revision") != revision or (request is not None and saved != request):
            return None
        identity = record.get("output_identity")
        if not identity or self._render_identity(record["result"]) != identity:
            return None
        result = record["result"]
        if result.get("source_effects"):
            expected = record.get("scene_digest")
            if not expected or self._scene_digest(result) != expected:
                result = dict(result, scene_audio=dict(
                    status="unverified",
                    path=None,
                    warning="Scene WAV is missing, changed or unverified. "
                            "The rendered preview retains its original mix.",
                ))
        return result

    def _cut_result_file(self, found: list) -> Path:
        """Return the file that keeps a finished apply_cut result for these plans across server restarts."""
        key = hashlib.sha256("\n".join(str(p) for p in found).encode("utf-8")).hexdigest()[:16]
        return self.workspace.root / "output" / "mcp" / "agent-cut-results" / f"{key}.json"

    def _render_cut(self, plans: list, request: dict, output: Path, completed=None) -> None:
        """Publish a completed revision or expose a worker or publication failure to the poller."""
        from clipflow.application.editing.agent_cut import apply_cut

        try:
            result = dict(state="done", **apply_cut(
                plans if len(plans) > 1 else plans[0], catalog=Path(request["catalog"]),
                source_effects=request["source_effects"], output_dir=output, duck_db=request["duck_db"],
            ))
            if _cut_revision(self.workspace, plans) != request["revision"]:
                raise ValueError("The cut changed during rendering; call apply_cut again")
            identity = self._render_identity(result)
            if identity is None:
                raise ValueError("Missing render output")
            receipt = dict(request=request, result=result, output_identity=identity)
            receipt["scene_digest"] = self._scene_digest(result)
            write_json_atomic(self._cut_result_file(plans), receipt, ensure_ascii=False)
        except Exception as error:
            result = dict(state="failed", error=f"{type(error).__name__}: {error}", plans=[str(p) for p in plans])
        with self._condition:
            if result["state"] == "done":
                del self._cuts[tuple(plans)]
            else:
                self._cuts[tuple(plans)] = request, result
            self._condition.notify_all()
        if completed:
            completed(result)

    def start_block_map(
        self,
        video: str,
        *,
        catalog_path: Optional[str] = None,
        block_indexes: Optional[list] = None,
        model: Optional[str] = None,
        max_model_requests: int = 100,
        speech: bool = False,
        workers: int = 1,
    ) -> dict:
        """Start a block map over an indexed source; up to ``workers`` requests are published at once."""
        if type(max_model_requests) is not int or not 1 <= max_model_requests <= 100:
            raise ValueError("Use 1-100 model requests")
        if type(workers) is not int or not 1 <= workers <= 8:
            raise ValueError("Use 1-8 block workers")
        if block_indexes is not None and (
            not isinstance(block_indexes, list) or any(type(i) is not int for i in block_indexes)
        ):
            raise ValueError("Block indexes must be a list of integers")
        if type(speech) is not bool:
            raise ValueError("Speech must be true or false")
        catalog = self.workspace.catalog(catalog_path)
        if catalog.suffix.lower() not in (".sqlite3", ".sqlite", ".db") or not catalog.is_file():
            raise ValueError("Catalog path must identify an existing SQLite file")
        source = self.workspace.video(video)
        with self._condition:
            self._require_idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run(job_id)
            # Several pending requests let one agent answer them in a single batch.
            connected = ConnectedModel(
                model=model, on_change=self._changed, max_requests=max_model_requests, max_pending=workers
            )
            if model is None:
                connected.model = "connected-agent-" + job_id
            job = EditJob(
                job_id, self.workspace, directory, [source], None, "block map", 0.0, connected,
                catalog_path=catalog, max_model_requests=max_model_requests, block_indexes=block_indexes,
                speech=speech, description_workers=workers,
            )
            job.message = "Mapping source blocks"
            self._jobs[job_id] = job
            self._launch(job, "block_map")
            return self._snapshot(job)

    def start_block_selection(
        self, block_map: str, brief: str, *, model: Optional[str] = None, duration: Optional[float] = None
    ) -> dict:
        """Start choosing block-map blocks for a brief: one request plus at most one repair."""
        from clipflow.application.editing.block_selection import MAX_BRIEF_CHARS

        if not isinstance(brief, str) or not brief.strip() or len(brief) > MAX_BRIEF_CHARS:
            raise ValueError(f"Brief must contain 1-{MAX_BRIEF_CHARS} characters")
        if duration is not None and (
            type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
        ):
            raise ValueError("Duration must be finite and positive")
        path = Path(block_map)
        source = self.workspace.contained(path if path.is_absolute() else self.workspace.root / path)
        if source.suffix.lower() != ".json" or not source.is_file():
            raise ValueError("Block map must identify an existing JSON file")
        with self._condition:
            self._require_idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run(job_id)
            connected = ConnectedModel(model=model, on_change=self._changed, max_requests=2, max_pending=1)
            if model is None:
                connected.model = "connected-agent-" + job_id
            job = EditJob(
                # Duration 0.0 means the selection was not sized for a clip.
                job_id, self.workspace, directory, [], None, brief, float(duration or 0.0), connected,
                max_model_requests=2, block_map_path=source,
            )
            job.message = "Selecting blocks for the brief"
            self._jobs[job_id] = job
            self._launch(job, "block_selection")
            return self._snapshot(job)

    def start_map_outline(
        self,
        block_map: str,
        audio: str,
        brief: str,
        *,
        catalog_path: Optional[str] = None,
        model: Optional[str] = None,
    ) -> dict:
        """Start planning song-length chapters over a block map: one request plus at most one repair."""
        from clipflow.application.editing.block_selection import MAX_BRIEF_CHARS

        if not isinstance(brief, str) or not brief.strip() or len(brief) > MAX_BRIEF_CHARS:
            raise ValueError(f"Brief must contain 1-{MAX_BRIEF_CHARS} characters")
        path = Path(block_map)
        source = self.workspace.contained(path if path.is_absolute() else self.workspace.root / path)
        if source.suffix.lower() != ".json" or not source.is_file():
            raise ValueError("Block map must identify an existing JSON file")
        catalog = self.workspace.catalog(catalog_path)
        if catalog.suffix.lower() not in (".sqlite3", ".sqlite", ".db") or not catalog.is_file():
            raise ValueError("Catalog path must identify an existing SQLite file")
        music = self.workspace.audio(audio)
        with self._condition:
            self._require_idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run(job_id)
            connected = ConnectedModel(model=model, on_change=self._changed, max_requests=2, max_pending=1)
            if model is None:
                connected.model = "connected-agent-" + job_id
            job = EditJob(
                job_id, self.workspace, directory, [], music, brief, 0.0, connected,
                catalog_path=catalog, max_model_requests=2, block_map_path=source,
            )
            job.message = "Planning chapters over the block map"
            self._jobs[job_id] = job
            self._launch(job, "map_outline")
            return self._snapshot(job)

    def start_episode_map(
        self, block_map: str, *, catalog_path: Optional[str] = None, model: Optional[str] = None
    ) -> dict:
        """Start grouping a block map into story episodes: one request per page plus at most one repair each."""
        import json

        from clipflow.application.editing.episode_map import EPISODE_PAGE_BLOCKS

        path = Path(block_map)
        source = self.workspace.contained(path if path.is_absolute() else self.workspace.root / path)
        if source.suffix.lower() != ".json" or not source.is_file():
            raise ValueError("Block map must identify an existing JSON file")
        blocks = json.loads(source.read_text(encoding="utf-8")).get("blocks")
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("Block map must contain mapped blocks")
        catalog = self.workspace.catalog(catalog_path)
        if catalog.suffix.lower() not in (".sqlite3", ".sqlite", ".db") or not catalog.is_file():
            raise ValueError("Catalog path must identify an existing SQLite file")
        # Each page may need one repair.
        requests = 2 * math.ceil(len(blocks) / EPISODE_PAGE_BLOCKS)
        with self._condition:
            self._require_idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run(job_id)
            connected = ConnectedModel(model=model, on_change=self._changed, max_requests=requests, max_pending=1)
            if model is None:
                connected.model = "connected-agent-" + job_id
            job = EditJob(
                job_id, self.workspace, directory, [], None, "", 0.0, connected,
                catalog_path=catalog, max_model_requests=requests, block_map_path=source,
            )
            job.message = "Grouping blocks into episodes"
            self._jobs[job_id] = job
            self._launch(job, "episode_map")
            return self._snapshot(job)

    def start_block_descriptions(
        self,
        video: str,
        block_selection: str,
        *,
        catalog_path: Optional[str] = None,
        model: Optional[str] = None,
        max_model_requests: int = 16,
    ) -> dict:
        """Start detailed descriptions of the shots in blocks chosen for a brief."""
        if type(max_model_requests) is not int or not 1 <= max_model_requests <= 100:
            raise ValueError("Use 1-100 model requests")
        catalog = self.workspace.catalog(catalog_path)
        if catalog.suffix.lower() not in (".sqlite3", ".sqlite", ".db") or not catalog.is_file():
            raise ValueError("Catalog path must identify an existing SQLite file")
        selection = Path(block_selection)
        selection = self.workspace.contained(selection if selection.is_absolute() else self.workspace.root / selection)
        if selection.suffix.lower() != ".json" or not selection.is_file():
            raise ValueError("Block selection must identify an existing JSON file")
        source = self.workspace.video(video)
        with self._condition:
            self._require_idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run(job_id)
            # One request at a time: connected agents rate-limit concurrent model calls.
            connected = ConnectedModel(
                model=model, on_change=self._changed, max_requests=max_model_requests, max_pending=1
            )
            if model is None:
                connected.model = "connected-agent-" + job_id
            job = EditJob(
                job_id, self.workspace, directory, [source], None, "block descriptions", 0.0, connected,
                catalog_path=catalog, max_model_requests=max_model_requests, block_selection_path=selection,
            )
            job.message = "Describing shots in chosen blocks"
            self._jobs[job_id] = job
            self._launch(job, "block_descriptions")
            return self._snapshot(job)

    def _launch(self, job, operation):
        self._active = job.job_id
        job.operation = operation
        job.operation_state = job.state = "running"
        job.cancelled = False
        job.error = None
        job.percent = 0
        job.thread = Thread(target=self._execute, args=(job,), name=f"clipflow-{operation}", daemon=True)
        job.thread.start()
        self._changed()

    def _progress(self, job, percent, message):
        with self._condition:
            if job.cancelled:
                raise EditCancelled("Edit cancelled")
            job.percent, job.message = percent, str(message)[:1000]
            self._changed()

    def _chapter_ready(self, job, chapter):
        """Publish a finished chapter's preview while the song job keeps running."""
        with self._condition:
            job.outputs.setdefault("chapters_ready", []).append(chapter)
            self._changed()

    def _execute(self, job):
        result: Any = None
        failure = None
        try:
            if job.operation == "song":
                result = self.operations.song(
                    job, lambda percent, message: self._progress(job, percent, message),
                    chapter_ready=lambda chapter: self._chapter_ready(job, chapter),
                    next_revision=lambda blocked, close: self._next_revision(job, blocked, close),
                    revision_finished=lambda outcome: self._revision_finished(job, outcome),
                )
            elif job.operation == "generate":
                result = self.operations.generate(
                    job, lambda percent, message: self._progress(job, percent, message)
                )
            else:
                result = getattr(self.operations, job.operation)(job)
        except BaseException as error:
            failure = error
        with self._condition:
            try:
                if failure is not None:
                    raise failure
                if job.cancelled:
                    raise EditCancelled("Edit cancelled")
                # Completion and cancellation linearize here, including final publication.
                self.workspace.contained(job.directory)
                if job.operation == "generate":
                    job.outputs.update(self.operations.publish(job, result))
                    job.result = result
                elif job.operation == "song":
                    # The song is joined and rendered; render_edit and inspect_edit reuse its plan.
                    job.result, outputs = result
                    job.outputs.update(outputs)
                elif job.operation == "render":
                    destination = self.workspace.contained(job.directory / "preview.mp4")
                    self.workspace.contained(Path(result)).replace(destination)
                    job.outputs["preview"] = str(destination)
                elif job.operation == "block_map":
                    job.outputs["block_map"] = str(self.workspace.contained(Path(result)))
                elif job.operation == "step":
                    job.outputs.update(result)
                elif job.operation in ("block_selection", "block_descriptions", "map_outline", "episode_map"):
                    job.outputs[job.operation] = str(self.workspace.contained(Path(result)))
                else:
                    destination = self.workspace.contained(job.directory / f"inspection-{uuid4().hex}")
                    self.workspace.contained(Path(result)).replace(destination)
                    job.outputs["review"] = str(destination / "index.html")
                job.state = job.operation_state = "completed"
                job.percent, job.message = 100, f"{job.operation.capitalize()} completed"
                if job.operation in ("generate", "song") and "draft_review" in job.outputs:
                    review = json.loads(Path(job.outputs["draft_review"]).read_text(encoding="utf-8"))["review"]
                    job.message = (
                        f"{job.operation.capitalize()} completed as a draft: {len(review)} shot(s) need review"
                    )
                if job.outputs.get("unmet_brief_parts"):
                    # 33c6c1bb: the outline knew the death scene was missing, but nobody told the user.
                    job.message += (
                        ". Not found in the video, tell the user: " + "; ".join(job.outputs["unmet_brief_parts"])
                    )
            except BaseException as error:
                cancelled = job.cancelled or isinstance(error, EditCancelled)
                job.operation_state = "cancelled" if cancelled else "failed"
                job.state = "completed" if job.result is not None else job.operation_state
                job.error = None if cancelled else f"{type(error).__name__}: {error}"[:2000]
                # b1b51267: after a failure the agent began reading ClipFlow code instead of reporting.
                job.message = "Operation cancelled" if cancelled else (
                    "Operation failed. Report the error to the user and stop; do not read or change ClipFlow code."
                    + (" Starting the same song edit again resumes from finished chapters."
                       if job.operation == "song" else "")
                )
            finally:
                self._active = None
                self._changed()

    def _snapshot(self, job) -> dict:
        pending_ids = job.model.pending_ids()
        pending_id = next(iter(pending_ids), None)
        waiting = job.model.waiting_seconds() if pending_id and job.state == "running" else 0.0
        hint = (
            {"hint": f"No answer for {waiting / 60:.0f} min. "
                     "Continue answering requests or use cancel_job "
                     'with job_type="edit" if requested.'}
            if waiting >= WAITING_HINT_SECONDS else {}
        )
        return {
            "job_id": job.job_id,
            "state": "awaiting_model" if pending_id and job.state == "running" else job.state,
            "operation": job.operation,
            "operation_state": job.operation_state,
            "percent": job.percent,
            "message": job.message,
            "error": job.error,
            "cancel_requested": job.cancelled,
            "active": self._active == job.job_id,
            "pending_request_id": pending_id,
            "pending_request_ids": pending_ids,
            "waiting_seconds": round(waiting),
            **hint,
            "directory": str(job.directory),
            "outputs": dict(job.outputs),
            **({"revisions": [dict(r) for r in job.revisions]} if job.revisions else {}),
            "scene_workers": job.scene_workers,
            "description_workers": job.description_workers,
            **({"warning": self.warning} if self.warning else {}),
        }

    def list_jobs(self) -> list[dict]:
        """Return current session job snapshots in reverse creation order."""
        with self._condition:
            return [self._snapshot(job) for job in reversed(self._jobs.values())]

    def status(self, job_id: str, wait_seconds: float = 0) -> dict:
        """Read progress, optionally waiting up to twenty seconds for a change."""
        if not math.isfinite(wait_seconds) or not 0 <= wait_seconds <= 20:
            raise ValueError("Status wait must be between 0 and 20 seconds")
        with self._condition:
            job = self._job(job_id)
            if wait_seconds and self._active == job_id and job.model.pending_id() is None:
                revision = self._revision
                self._condition.wait_for(lambda: self._revision != revision, wait_seconds)
            return self._snapshot(job)

    def pending_ids(self, job_id: str) -> list[str]:
        """List this job's unanswered request IDs in publication order."""
        with self._condition:
            return self._job(job_id).model.pending_ids()

    def request(self, job_id: str, request_id: Optional[str] = None) -> dict:
        """Read the exact unanswered model request for this job."""
        with self._condition:
            pending = self._job(job_id).model.pending(request_id)
            if pending is None:
                raise ValueError("No model request is pending")
            return pending

    def response_cards(self, job_id: str, request_id: str):
        """Read the candidate images for a tool response."""
        with self._condition:
            return self._job(job_id).model.response_cards(request_id)

    def record_included(self, job_id: str, included: dict[str, list[int]]) -> None:
        """Record included images for pending requests in this job."""
        with self._condition:
            self._job(job_id).model.record_included(included)

    def card(self, job_id: str, request_id: str, scene_id: int):
        """Return a scene card belonging to the current request."""
        with self._condition:
            return self._job(job_id).model.card(request_id, scene_id)

    def submit(self, job_id: str, request_id: str, response: str) -> dict:
        """Deliver a response only to the named pending request."""
        with self._condition:
            job = self._job(job_id)
            job.model.submit(request_id, response)
            return self._snapshot(job)

    def cancel(self, job_id: str) -> dict:
        """Cancel cooperatively while retaining the active slot until worker exit."""
        with self._condition:
            job = self._job(job_id)
            if self._active == job_id:
                job.cancelled = True
                job.model.cancel()
            return self._snapshot(job)

    def _followup(self, job_id, operation):
        with self._condition:
            self._require_idle()
            job = self._job(job_id)
            if job.result is None:
                raise ValueError("A completed edit plan is required")
            self._launch(job, operation)
            return self._snapshot(job)

    def start_join(self, plans: list) -> dict:
        """Join completed chapter plans into a new completed job; render it with render_edit."""
        from clipflow.application.editing.join import join_edit_plans
        from clipflow.contracts.plan import EditPlan
        from clipflow.infrastructure.json_io import write_json_atomic

        if not isinstance(plans, list) or not 2 <= len(plans) <= 16 or not all(isinstance(p, str) for p in plans):
            raise ValueError("Pass 2-16 chapter plan paths")
        paths = [
            self.workspace.contained(Path(p) if Path(p).is_absolute() else self.workspace.root / p) for p in plans
        ]
        if any(p.suffix.lower() != ".json" or not p.is_file() for p in paths):
            raise ValueError("Each plan must be an existing edit plan JSON file")
        joined = join_edit_plans([EditPlan.model_validate_json(p.read_text(encoding="utf-8")) for p in paths])
        with self._condition:
            self._require_idle()
            job_id = uuid4().hex
            directory = self.workspace.create_run(job_id)
            destination = directory / "preview.edit_plan.json"
            write_json_atomic(destination, joined.model_dump(mode="json"), ensure_ascii=False)
            # No model is involved; the bridge only satisfies the job shape that status reads.
            job = EditJob(
                job_id, self.workspace, directory, [], Path(joined.music_path), "joined chapters",
                joined.music_end - joined.music_start, ConnectedModel(model="none", max_requests=1),
                state="completed", operation="join", operation_state="completed", percent=100,
                message=f"Joined {len(paths)} chapter plans", result=joined,
                outputs={"plan": str(destination), "chapter_plans": [str(p) for p in paths]},
            )
            self._jobs[job_id] = job
            self._changed()
            return self._snapshot(job)

    def render(self, job_id: str) -> dict:
        """Start a preview render while preserving the completed plan."""
        return self._followup(job_id, "render")

    def inspect(self, job_id: str) -> dict:
        """Start selected-cut evidence export while preserving the completed plan."""
        return self._followup(job_id, "inspect")

    def close(self) -> None:
        """Cancel outstanding work; native operations observe cancellation when able."""
        with self._condition:
            self._closed = True
            if self._active is not None:
                self.cancel(self._active)
        self.batches.close()
        index = getattr(self.workspace, "_sfx_service", None)
        if index is not None:
            index.close()
