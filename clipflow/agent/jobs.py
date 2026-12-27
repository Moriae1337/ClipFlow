"""Run the compact editor's cut, look and render operations for one workspace."""

import hashlib
import json
from pathlib import Path
from threading import Condition, Lock, Thread
from typing import Any, Optional
from uuid import uuid4

from clipflow.agent import edit_defaults
from clipflow.core.contracts.project import MAX_WAIT_SECONDS
from clipflow.core.files import digest_json, file_digest, source_signature, write_json_atomic
from clipflow.core.workspace import Workspace
from clipflow.editing.dialogue import speech_review
from clipflow.live import activity as live_activity

MAX_BRIEF_CHARS = 2000
_DIALOGUE_VERSION = 2


def _check_wait(seconds: float) -> None:
    if not 0 <= seconds <= MAX_WAIT_SECONDS:
        raise ValueError(f"Wait must be between 0 and {MAX_WAIT_SECONDS} seconds")


def _catalog_id(path):
    """Detect removed or replaced catalogs without invalidating regular SQLite updates."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_dev, info.st_ino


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
    files: list = []
    media: set[str] = set()
    for plan in plans:
        data = plan.read_bytes()
        files.append((str(plan), hashlib.sha256(data).hexdigest()))
        for suffix in (speech_review.VOICES, speech_review.CHECK, speech_review.SEEN):
            path = speech_review.cut_artifact(plan, suffix)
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

    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self._condition = Condition()
        self._looks_lock = Lock()
        self._cuts: dict[tuple, tuple[dict, dict]] = {}  # active or failed request and its status
        self._preps: dict[tuple, dict] = {}  # background prepare_source runs by video and catalog
        # Set by the server entry point when another server already holds this workspace.
        self.warning: Optional[str] = None

    def prepare_source(self, video: str, catalog_path: Optional[str] = None, *, wait_seconds: float = 0,
                       until_shots: bool = False) -> dict:
        """Start or check the background preparation of a source: shots, then its transcript.

        Repeat the call until state is not preparing; a new episode's cutting and Whisper take minutes.

        Args:
            wait_seconds: Maximum time to wait for this preparation before returning its current state.
            until_shots: End the wait after indexing while transcription continues in the same job.

        Returns:
            `state` "preparing", "done" with `sources.preparation.prepare_source`'s result, or "failed"
            with `error`.
        """
        _check_wait(wait_seconds)
        catalog = self.workspace.catalog(catalog_path)
        source = self.workspace.video(video)
        stat = source.stat()
        key = (str(source), str(catalog), stat.st_ino, stat.st_mtime_ns, stat.st_size)
        with self._condition:
            task = self._preps.get(key)
            if task and task.get("_catalog_id") and task["_catalog_id"] != _catalog_id(catalog):
                task = None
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
            return {k: v for k, v in task.items() if not k.startswith("_")}

    def _prepare(self, source: Path, catalog: Path, task: dict, completed=None) -> None:
        """Run `prepare_source` and record its result or error in `task`."""
        from clipflow.source.preparation import prepare_source, shots_ready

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
            if result["state"] == "done":
                task["_catalog_id"] = _catalog_id(catalog)
            self._condition.notify_all()
        if completed:
            completed(result)

    def source_seconds(self, video: str) -> float:
        """Return the length of a workspace source."""
        from clipflow.source.inventory import probe_video

        return float(probe_video(self.workspace.video(video))["duration_seconds"])

    def look_source(self, video: str, start: float, end: float, catalog_path: Optional[str] = None,
                    page: Optional[int] = None, *, include_frames: bool = True) -> dict:
        """See shots of a workspace source range; see `agent_cut.look_source`."""
        from clipflow.editing.review.source_look import look_source

        catalog = self.workspace.catalog(catalog_path)
        result = look_source(self.workspace.video(video), float(start), float(end), catalog=catalog, page=page,
                             include_frames=include_frames)
        self._journal("look_source", start=start, end=end, page=page, shots=len(result["shots"]),
                      thinned=result["thinned"], sheets=len(result["sheets"]))
        return result

    def look_shot(self, video: str, shot: Optional[str] = None, start: Optional[float] = None,
                  end: Optional[float] = None, frames: int = 8, size: str = "large", crop: Optional[list] = None,
                  catalog_path: Optional[str] = None, inspect_repeats: bool = False, inspect_motion: bool = False) -> dict:
        """Show one workspace shot or short range up close; see `agent_cut.look_shot`."""
        from clipflow.editing.review.source_look import look_shot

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
        from clipflow.source.catalog.catalog_cache import catalog_lock

        path = self._looked_file(revision)
        with self._looks_lock, catalog_lock(path, "review"):
            seen = self._read_looks(path)
            items, value = (seen["shots"], shot) if shot else (seen["ranges"], list(window))
            if value not in items:
                items.append(value)
                write_json_atomic(path, seen)

    def find_lines(self, video: str, start: float, end: float, catalog_path: Optional[str] = None,
                   include_details: bool = False, selections: Optional[list] = None,
                   inspect_audio: bool = False) -> dict:
        """List transcript lines of a workspace source range; see `agent_cut.find_lines`."""
        from clipflow.editing.dialogue.line_placement import find_lines

        catalog = self.workspace.catalog(catalog_path)
        source = self.workspace.video(video)
        try:
            result = find_lines(source, float(start), float(end), catalog=catalog,
                                include_details=include_details, selections=selections,
                                inspect_audio=inspect_audio)
        except ValueError as error:
            # Two lines calls failed while Whisper was still running; report progress instead.
            if selections or "has no transcript" not in str(error) or not self.is_preparing(source):
                raise
            return dict(range=[float(start), float(end)], lines=[], state="preparing", transcript="preparing",
                        note="The transcript is still preparing. Retry after inspect_scene with wait_seconds.")
        self._journal("find_lines", start=start, end=end, lines=len(result["lines"]))
        return result

    def is_preparing(self, source: Path) -> bool:
        """Return whether a background preparation of `source` is still running."""
        with self._condition:
            return any(task.get("video") == str(source) and task["state"] == "preparing"
                       for task in self._preps.values())

    def _journal(self, tool: str, **fields) -> None:
        """Append one agent-cut tool call to `output/mcp/agent-cut.log.jsonl`; never fails the call.

        Nothing showed which ranges the agent looked at before picking shots.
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
        """Resolve a workspace `.edit_plan.json` given by the agent."""
        path = Path(value)
        found = self.workspace.contained(path if path.is_absolute() else self.workspace.root / path)
        if not found.is_file() or not found.name.endswith(".edit_plan.json"):
            raise ValueError(f"{key} must be a plan path that try_cut returned: {value}")
        return found

    def _song_dir(self, audio: Path) -> Path:
        """Return the folder caching one song's analysis for look_song and try_cut."""
        from clipflow.source.catalog.catalog_cache import fingerprint_source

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
        """Describe a workspace song for chapter planning, or zoom into a range; see `agent_cut.look_song`."""
        from clipflow.editing.cut.song_plan import look_song

        song = self.workspace.audio(audio)
        return look_song(song, self._song_dir(song), start, end)

    def _song_plan_file(self, directory: Path, source: Path) -> Path:
        """Keep chapter plans separate for each video revision sharing this song."""
        return self.workspace.contained(directory / "plans" / f"{source_signature(source)}.json")

    def plan_song(self, video: str, audio: str, brief: str, chapters: list, why: str = "",
                  catalog_path: Optional[str] = None) -> dict:
        """Check and keep the agent's plan; try_cut then cuts only planned chapters, against their needs.

        Live 36cd/36bf: chapters cut one by one spent the story's ending early and jumped back 138-221 s.

        Raises:
            ValueError: An empty or too long brief, or a song look_song has not described yet.
        """
        from clipflow.editing.cut.song_plan import look_song, plan_song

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
        """Return each chapter window's beats and hits with strength, or `None` when the song cannot be read."""
        from clipflow.editing.cut.free_cut import load_music
        from clipflow.editing.cut.song_plan import song_hits

        try:
            music = load_music(whole["music"], song)
            spans = [song_hits(music, float(c["music_start"]), float(c["music_start"]) + float(c["duration"]))
                     for c in chapters]
        except (KeyError, OSError, TypeError, ValueError):
            return None
        return [sorted([*s["beats"], *s["hits"]], key=lambda h: h["time"]) for s in spans]

    def _planned_chapter(self, song: Path, video: Path, music_start: float, duration: float) -> Optional[dict]:
        """Return the plan_song chapter for this song window, with the plan's brief and status, or `None`."""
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
        """Time the agent's shots and lines for a planned chapter in a new run folder; see `agent_cut.try_cut`."""
        from clipflow.editing.cut.agent_cut import try_cut

        catalog = self.workspace.catalog(catalog_path)
        song = self.workspace.audio(audio)
        earlier: list[Path | str] = [self._cut_file("previous", p) for p in previous or []]
        music = self._song_dir(song) / "music.json"
        directory = self.workspace.create_run("cut-" + uuid4().hex)
        source = self.workspace.video(video)
        # Only given options are passed and logged.
        timing: dict[str, Any] = {name: value for name, value in dict(
            cut_times=list(cut_times) if cut_times is not None else None, retiming=retiming, ramps=ramps,
            speeds=list(speeds) if speeds is not None else None).items() if value is not None}
        words: dict[str, Any] = {"include_words": True} if include_words else {}
        result = try_cut(source, list(shots) if shots else None, song, directory / "cut.mp4",
                         music_start=float(music_start), duration=float(duration), catalog=catalog,
                         music=music if music.is_file() else None, lines=list(lines) if lines is not None else None,
                         previous=earlier or None, needs=list(needs) if needs is not None else None,
                         trims=list(trims) if trims else None, holds=list(holds) if holds else None,
                         chapter=self._planned_chapter(song, source, float(music_start), float(duration)),
                         looked=self._looked(source), own_lines=own_lines, auto_shift=auto_shift, events=events,
                         **words, **timing)
        self._journal("try_cut", run=directory.name, planned=bool(result.get("brief")), music_start=music_start,
                      duration=duration, shots=len(shots) if shots else "moments", needs=list(needs or []),
                      trims=list(trims or []), **timing,
                      holds=list(holds or []), lines=len(lines or []), status=result["status"], problems=result["problems"],
                      notes=result.get("notes", []),
                      fixed=result.get("fixed", []))
        return result

    def revise_dialogue(self, plan: str, lines: list, catalog_path: Optional[str] = None,
                        include_words: bool = False) -> dict:
        """Write a new voice revision without rerunning shot selection or timing."""
        from clipflow.editing.dialogue.line_revision import revise_dialogue

        parent = self._cut_file("plan", plan)
        revision = _cut_revision(self.workspace, [parent])
        catalog = self.workspace.catalog(catalog_path)
        directory = self.workspace.create_run("cut-" + uuid4().hex)
        result = revise_dialogue(parent, directory / "cut.edit_plan.json", lines, catalog, include_words)
        if revision != _cut_revision(self.workspace, [parent]):
            raise ValueError("Chapter changed during dialogue revision. Review the current plan.")
        self._journal("revise_dialogue", parent=parent.parent.name, run=directory.name, lines=len(lines))
        return result

    def check_cut(self, plan: str, answer: Optional[dict | list[dict]] = None) -> dict:
        """Show a tried cut one clip at a time and record each answer; see `agent_cut.check_cut`."""
        from clipflow.editing.cut.agent_cut import check_clips, check_cut

        found = self._cut_file("plan", plan)
        result = check_clips(found, answer) if isinstance(answer, list) else check_cut(found, answer)
        self._journal("check_cut", run=found.parent.name, answer=answer, status=result["status"],
                      shown=result.get("clip"), problems=result["problems"])
        return result

    def _review_inputs(self, plan: Optional[str], plans: Optional[list]) -> list[Path]:
        """Resolve original chapter paths in their render order."""
        if (plan is None) == (not plans):
            raise ValueError("Give either plan (one cut) or plans (chapters in song order), as for apply_cut")
        return [self._cut_file("plan", plan)] if plan is not None else [self._cut_file("plans", p) for p in plans or []]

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
        from clipflow.sound.sound_timeline import cut_audio_plan

        result = self._finished_cut(self._review_inputs(plan, plans))
        return cut_audio_plan(self.workspace, result)

    def look_final(self, plan: Optional[str] = None, plans: Optional[list] = None,
                   answer: Optional[dict] = None) -> dict:
        """Show frames of a finished apply_cut render around its cuts and lines; see `agent_cut.look_final`.

        Raises:
            ValueError: Neither or both of plan and plans, or a render that has not finished.
        """
        from clipflow.editing.cut.agent_cut import look_final

        found = self._review_inputs(plan, plans)
        rendered = self._finished_cut(found)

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

        Args:
            keep: Open problems kept on purpose, `{"chapter", "problem", "why"}`; any other open problem
                stops the render (song-cut-016a applied with 24 open although told to apply only when ok).
            duck_db: Music dip under each line, 0 to -12 dB; `None` is -4.

        Returns:
            `state` "open" with `open_problems`, "rendering", "done" with `agent_cut.apply_cut`'s
            result, or "failed" with `error`.
        """
        from clipflow.editing.cut.agent_cut import unresolved
        from clipflow.sound.mix.voice_levels import DEFAULT_DUCK_DB, duck_gain

        chosen_duck = duck_db is not None
        duck_db = DEFAULT_DUCK_DB if duck_db is None else float(duck_db)
        duck_gain(duck_db)
        if (plan is None) == (not plans):
            raise ValueError("Give either plan (one cut) or plans (chapters in song order)")
        found = [self._cut_file("plan", plan)] if plan is not None else [self._cut_file("plans", p) for p in plans or []]
        if len(found) != len(set(found)):
            raise ValueError("plans repeat a chapter")
        catalog = self.workspace.catalog(catalog_path)
        key = tuple(found)
        revision = _cut_revision(self.workspace, found)
        blocked = [f"chapter {i}: {issue}" for i, path in enumerate(found)
                   for issue in speech_review.blockers(path)]
        if blocked:
            if any(speech_review.read(path, speech_review.SEEN).get("status") == "rejected" for path in found):
                return dict(state="rejected", open_problems=blocked, next="revise picture or dialogue with try_cut")
            return dict(state="open", open_problems=blocked, next="check_cut requires visible speech review")
        request = dict(revision=revision, catalog=str(catalog), source_effects=bool(source_effects),
                       duck_db=duck_db, dialogue_version=_DIALOGUE_VERSION)
        video = edit_defaults.draft_format(self.workspace, found)
        if video:
            request["video"] = video
        with self._condition:
            if key in self._cuts:
                active, task = self._cuts[key]
                if active == request and not task.get("_reported"):
                    # Report a failure once; the next call renders again.
                    if task["state"] == "failed":
                        task["_reported"] = True
                    return _with_next({k: v for k, v in task.items() if k != "_reported"})
                if task["state"] == "rendering":
                    raise ValueError("Another version of these plans is rendering; wait for it to finish")
                del self._cuts[key]
            saved = self._saved_cut(found, revision, request)
            if saved is not None:
                if chosen_duck:
                    saved = {k: v for k, v in saved.items() if k != "sound_defaults"}
                review = dict(plan=str(found[0])) if len(found) == 1 else dict(plans=[str(p) for p in found])
                verdict = speech_review.read(Path(saved["plan"]), speech_review.LOOK)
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
        _check_wait(seconds)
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
            return file_digest(self.workspace.contained(Path(scene["path"])))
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
        if saved.get("dialogue_version") != _DIALOGUE_VERSION:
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
        from clipflow.editing.cut.agent_cut import apply_cut

        try:
            result = dict(state="done", **apply_cut(
                plans if len(plans) > 1 else plans[0], catalog=Path(request["catalog"]),
                source_effects=request["source_effects"], output_dir=output, duck_db=request["duck_db"],
                **({"video": request["video"]} if "video" in request else {}),
            ))
            if _cut_revision(self.workspace, plans) != request["revision"]:
                raise ValueError("The cut changed during rendering; call apply_cut again")
            identity = self._render_identity(result)
            if identity is None:
                raise ValueError("Missing render output")
            receipt: dict[str, Any] = dict(request=request, result=result, output_identity=identity)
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

    def close(self) -> None:
        """Stop background SFX indexing for this workspace."""
        if self.workspace.sfx_index is not None:
            self.workspace.sfx_index.close()
