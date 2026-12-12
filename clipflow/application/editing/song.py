"""Make one whole-song edit: block map, episodes for long sources, chapter outline, every chapter, join and render."""

import json
import logging
import subprocess
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional

from clipflow.infrastructure.json_io import write_json_atomic

KEPT_STATUSES = ("planned", "draft_needs_review")
# A correction replaces a chapter only when its result ranks at least as high as the current one.
STATUS_RANK = {"draft_needs_review": 1, "planned": 2}
# Speed against care for one song: chapters edited at once, plans tried per chapter, and whether a
# chapter takes its outline's card-chosen shots without the image check. An explicit knob wins over its preset.
QUALITY_PRESETS = {
    "fast": dict(chapter_workers=3, plan_attempts=1, trust_outline=True),
    "normal": dict(chapter_workers=3, plan_attempts=2, trust_outline=False),
}
DEFAULT_QUALITY = "normal"
# Block summaries past this go through episodes first; a 37-minute source's 75 blocks hold ~27k characters.
EPISODE_MAP_CHARS = 20_000

logger = logging.getLogger(__name__)


def find_block_map(candidates: Iterable[Path], source_id: str, analysis_id: str) -> Optional[Path]:
    """Return the newest complete block map of this exact source analysis, if any.

    Block summaries are cached under the provider's model name, which differs per connected job;
    reusing a finished map avoids paying for every block again.
    """
    best = None
    for path in candidates:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        blocks = data.get("blocks") if isinstance(data, dict) else None
        if (
            isinstance(blocks, list)
            and blocks
            and data.get("source_id") == source_id
            and data.get("analysis_id") == analysis_id
            and len(blocks) == data.get("blocks_total")
            and (best is None or Path(path).stat().st_mtime > best.stat().st_mtime)
        ):
            best = Path(path)
    return best


def song_talking_shots(output: Path) -> set:
    """Return shots any chapter of this song saw with a talking face, so every chapter avoids them.

    Chapters run side by side, so a report being replaced right now is skipped until the next call.
    """
    from clipflow.application.editing.retrieval import talking_shot_ids

    found: set = set()
    for report in Path(output).glob("*.catalog-job/**/verified*.json"):
        try:
            found |= talking_shot_ids(report)
        except (OSError, ValueError, KeyError):
            continue
    return found


def song_settings(
    quality: str = DEFAULT_QUALITY, chapter_workers: Optional[int] = None, plan_attempts: Optional[int] = None
) -> Dict[str, Any]:
    """Resolve a quality preset and explicit knobs into ``chapter_workers``, ``plan_attempts`` and ``trust_outline``.

    :raises ValueError: An unknown quality, 1-4 chapter workers or 1-3 plan attempts exceeded.
    """
    if quality not in QUALITY_PRESETS:
        raise ValueError("quality must be one of: " + ", ".join(QUALITY_PRESETS))
    if chapter_workers is not None and (type(chapter_workers) is not int or not 1 <= chapter_workers <= 4):
        raise ValueError("chapter_workers must be an integer from 1 to 4")
    if plan_attempts is not None and (type(plan_attempts) is not int or not 1 <= plan_attempts <= 3):
        raise ValueError("plan_attempts must be an integer from 1 to 3")
    preset = QUALITY_PRESETS[quality]
    return dict(chapter_workers=chapter_workers or preset["chapter_workers"],
                plan_attempts=plan_attempts or preset["plan_attempts"], trust_outline=preset["trust_outline"])


def song_window(audio: Path, output: Path, duration: float, music_start: Optional[float] = None) -> Path:
    """Cut the song to one ``duration`` window, the liveliest one unless ``music_start`` is given.

    :returns: A WAV that starts at 0 s; the voice, chapters and render all use it as the song.
    :raises ValueError: The window does not fit inside the song.
    """
    from clipflow.application.editing.timing import analyze_music_with_activity

    music = analyze_music_with_activity(str(audio), target_window=duration).music
    start = music.best_start if music_start is None else music_start
    if start < 0 or start + duration > music.duration + 1e-6:
        raise ValueError(f"Song window {start:g}-{start + duration:g} s must lie within the {music.duration:.2f} s song")
    target = Path(output) / "song.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", repr(float(start)), "-t",
                    repr(float(duration)), "-i", str(audio), str(target)], check=True, stdin=subprocess.DEVNULL)
    return target


def needs_episodes(block_map: Path) -> bool:
    """Tell whether the chapter plan should read episodes instead of every block summary."""
    blocks = json.loads(Path(block_map).read_text(encoding="utf-8")).get("blocks", [])
    return sum(len(b.get("summary", "")) for b in blocks) > EPISODE_MAP_CHARS


def fallback_with_voice(plan, lines: list, voice: dict, directory: Path, music):
    """Isolate a fallback chapter's lines and lay them over its footage, mixed like a voiced chapter.

    :param lines: The chapter's voice lines, in story order.
    :param voice: Song voice result; ``moments`` names the report with each line's source option.
    :raises ValueError: A line has no source option or its voice cannot be isolated.
    """
    from dataclasses import fields

    from clipflow.application.editing.dialogue_generation import isolate_verified_dialogue_stems
    from clipflow.application.editing.fallback import place_fallback_voice
    from clipflow.dialogue.models import DialogueOption
    from clipflow.rendering.voice_levels import fit_voice_mix

    moments = json.loads(Path(voice["moments"]).read_text(encoding="utf-8"))["moments"]
    by_id = {m["option"]["cue_id"]: m["option"] for m in moments}
    if any(l["cue_id"] not in by_id for l in lines):
        raise ValueError("A fallback line has no source option")
    names = {f.name for f in fields(DialogueOption)}
    options = [DialogueOption(**{k: tuple(v) if isinstance(v, list) else v
                                 for k, v in by_id[l["cue_id"]].items() if k in names}) for l in lines]
    directory.mkdir(parents=True, exist_ok=True)
    stems = isolate_verified_dialogue_stems(options, directory, joint_sha256="fallback")["stems"]
    plan = place_fallback_voice(
        plan, [(stems[o.cue_id]["asset_path"], stems[o.cue_id]["source_start"], stems[o.cue_id]["source_end"])
               for o in options], music)
    mix = fit_voice_mix(plan) if plan.dialogue_overlays else None
    if mix is not None:
        plan = plan.model_copy(update={"dialogue_overlays": [
            o.model_copy(update={"gain": g, "music_duck": d})
            for o, g, d in zip(plan.dialogue_overlays, mix["gains"], mix["ducks"])]})
    return plan


def find_episode_map(candidates: Iterable[Path], block_map: Path) -> Optional[Path]:
    """Return the newest episode map built from exactly this block map, if any."""
    from clipflow.application.editing.job import _digest

    digest, best = _digest(block_map), None
    for path in candidates:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("block_map_sha256") == digest and data.get("episodes") and (
                best is None or Path(path).stat().st_mtime > best.stat().st_mtime):
            best = Path(path)
    return best


def make_song_edit(
    video: Path,
    audio: Path,
    output_dir: Path,
    *,
    catalog_path: Path,
    brief: str,
    provider: Any,
    block_maps: Iterable[Path] = (),
    episode_maps: Iterable[Path] = (),
    dialogue: bool = False,
    voice_budget_seconds: Optional[float] = None,
    max_model_dispatches: int = 300,
    scene_workers: int = 4,
    description_workers: int = 4,
    quality: str = DEFAULT_QUALITY,
    chapter_workers: Optional[int] = None,
    plan_attempts: Optional[int] = None,
    duration: Optional[float] = None,
    music_start: Optional[float] = None,
    progress: Callable[[float, str], None] = lambda percent, message: None,
    chapter_ready: Callable[[dict], None] = lambda chapter: None,
    next_revision: Callable[[set, bool], Optional[dict]] = lambda blocked, close: None,
    revision_finished: Callable[[dict], None] = lambda revision: None,
    source_effects: bool = True,
) -> Dict[str, Any]:
    """Plan and render the whole song as consecutive chapters with one connected provider.

    :param block_maps: Existing ``block_map.json`` files that may be reused for this source.
    :param episode_maps: Existing ``episode_map.json`` files; one built from the chosen block map is reused.
    :param dialogue: Choose one story of source voice lines for the whole song (``voice/song.voice.json``).
    :param voice_budget_seconds: Most line seconds; ``None`` makes the whole song the ceiling.
    :param max_model_dispatches: Per-chapter cap; the provider's own lifetime limit bounds the whole song.
    :param quality: ``fast`` (one plan per chapter, its card-chosen shots unchecked) or ``normal``.
    :param chapter_workers: Chapters edited at once; fallbacks, join and review stay in music order.
    :param plan_attempts: Plans each chapter may try before its draft; ``None`` takes the preset's.
    :param duration: Seconds of the song to edit; ``None`` edits the whole song.
    :param music_start: Song second where that window starts; ``None`` takes the liveliest window.
    :param chapter_ready: Called from a chapter thread with each planned chapter's preview, as it finishes;
        a failed first pass is reported too, without a preview.
    :param next_revision: ``(blocked, close)`` returns the first queued correction
        ``{chapter, note, version}`` (plus ``restore``: an earlier version to bring back) whose
        chapter is not in ``blocked``, or None; ``close=True`` comes
        once before the join and must atomically return a last correction or stop accepting new ones.
    :param revision_finished: Called with each correction's outcome: ``done``, ``kept_previous`` or ``failed``.
    :param source_effects: Mix each clip's own source sound effects quietly under the rendered song.
    :returns: Joined plan path, rendered preview, outline, per-chapter results and draft review entries.
    :raises ValueError: An unindexable source, an outline without chapters, or a chapter that stopped;
        finished chapters stay in ``output_dir`` for inspection.
    """
    settings = song_settings(quality, chapter_workers, plan_attempts)
    chapter_workers = settings["chapter_workers"]
    from clipflow.application.editing.block_map import map_source_blocks
    from clipflow.application.editing.episode_map import map_episodes
    from clipflow.application.editing.fallback import fallback_chapter_plan
    from clipflow.application.editing.join import join_edit_plans, voice_join_problems
    from clipflow.application.editing.map_outline import outline_map
    from clipflow.application.editing.timing import analyze_music_with_activity, check_music_windows
    from clipflow.application.generate import generate_edit
    from clipflow.application.sources.preparation import ensure_shots
    from clipflow.catalog import fingerprint_source
    from clipflow.catalog.cache import shared_catalog_locks
    from clipflow.contracts.plan import EditPlan
    from clipflow.rendering import render_preview
    from clipflow.tracing import submit_with_trace

    output = Path(output_dir)
    if duration is not None:
        progress(1, "Cutting the song window")
        audio = song_window(audio, output, duration, music_start)
    progress(2, "Indexing source")
    source_id = fingerprint_source(video)
    snapshot = ensure_shots(video, catalog_path)
    block_map = find_block_map(block_maps, source_id, snapshot["analysis_id"])
    if block_map is None:
        progress(5, "Mapping source blocks")
        block_map = output / "block_map.json"
        map_source_blocks(
            video, catalog_path, provider=provider, output_path=block_map, workers=description_workers
        )
    episodes = None
    if needs_episodes(block_map):
        episodes = find_episode_map(episode_maps, block_map)
        if episodes is None:
            progress(8, "Grouping blocks into episodes")
            episodes = Path(map_episodes(block_map, catalog_path, provider=provider, output_dir=output)["output"])
    voice = None
    if dialogue:
        from clipflow.application.editing.song_voice import song_voice_story

        progress(9, "Choosing the voice story")
        voice = song_voice_story(
            video, audio, catalog_path, brief, json.loads(Path(block_map).read_text(encoding="utf-8")),
            provider=provider, directory=output / "voice",
            episode_map=json.loads(Path(episodes).read_text(encoding="utf-8")) if episodes else None,
            voice_budget_seconds=voice_budget_seconds,
        )
        if voice["status"] != "ready":
            # No usable lines never stops the song; it is cut to the music alone.
            logger.warning("No voice story for the song: %s stage", voice.get("stage"))
    progress(10, "Planning chapters over the song")
    lines = voice["lines"] if voice and voice["status"] == "ready" else None
    retries = 0
    while True:
        planned = outline_map(block_map, audio, catalog_path, brief, provider=provider, output_dir=output,
                              episode_map_path=episodes, voice_lines=lines)
        outline = json.loads(Path(planned["output"]).read_text(encoding="utf-8"))
        if outline["chapters"] or not lines:
            break
        # Never stop the song for its voice: the longest line goes, the song is planned again,
        # and only when no line is left is it cut to the music alone.
        longest = max(lines, key=lambda l: l["source_end"] - l["source_start"])
        logger.warning("Chapter outline is %s with the voice story; dropping line %s",
                       outline["status"], longest["cue_id"])
        retries += 1
        Path(planned["output"]).rename(output / f"map_outline.{retries}.{outline['status']}.json")
        lines = [l for l in lines if l is not longest]
    if voice and voice["status"] == "ready" and lines != voice["lines"]:
        voice = dict(voice, lines=lines or [], status="ready" if lines else "dropped")
    if not outline["chapters"]:
        raise ValueError(f"Chapter outline is {outline['status']}: no chapters to edit")
    # b1b51267 failed on its last chapter after 40 min; every window is checked before the first chapter.
    check_music_windows(audio, [(c["music_start"], c["duration"]) for c in outline["chapters"]])
    count = len(outline["chapters"])

    by_index = {c["index"]: c for c in outline["chapters"]}
    notes: Dict[int, list] = {}

    def edit_chapter(chapter, version):
        """Edit one chapter version; return its result and its preview entry, if one was rendered."""
        i = chapter["index"]
        name = f"chapter-{i}" if not version else f"chapter-{i}.r{version}"
        step = f"correction {version}" if version else chapter["title"]
        progress(10 + 80 * i / count, f"Chapter {i + 1}/{count}: {step}")
        def cut(target, extra="", **voiced):
            # Fast edits skip the image check that flags talking faces; the outline sees the cards and
            # must avoid them where no voice plays.
            quiet = ("\nAvoid shots where a face is talking: no voice plays here."
                     if settings["trust_outline"] and not voiced.get("dialogue") else "")
            # Live 0c9d: one cited shot per need left no slack after trims; 3 of 4 chapters became drafts.
            spare = ("\nCite every card shot that could carry a need, not only the best one: "
                     "spare shots keep the cut whole." if settings["trust_outline"] else "")
            return generate_edit(
                video,
                audio,
                target,
                provider=provider,
                catalog_path=catalog_path,
                # Every earlier note stays, so a second correction does not undo the first.
                theme=chapter["purpose"] + extra + quiet + spare
                + "".join(f"\nUser correction: {n}" for n in notes.get(i, ())),
                duration=chapter["duration"],
                music_start=chapter["music_start"],
                block_selection_path=output / chapter["selection"],
                max_model_dispatches=max_model_dispatches,
                scene_workers=scene_workers,
                description_workers=description_workers,
                known_talking=lambda: song_talking_shots(output),
                plan_attempts=settings["plan_attempts"],
                trust_outline=settings["trust_outline"],
                **voiced,
            )

        lines = chapter.get("voice_lines") if voice and voice["status"] == "ready" else None
        try:
            result = None
            if lines:
                from clipflow.application.editing.song_voice import chapter_story

                try:
                    story = chapter_story(voice["stories"], [l["cue_id"] for l in lines], output / "voice" / name)
                    result = cut(output / f"{name}.mp4", dialogue=True, voice_story=story,
                                 transcript_path=voice.get("transcript"))
                except ValueError as error:
                    logger.warning("Chapter %d/%d voice failed: %s", i + 1, count, error)
                if result is not None and result["status"] not in KEPT_STATUSES:
                    logger.warning("Chapter %d/%d voice ended %s", i + 1, count, result["status"])
                    result = None
            if result is None:
                # A voiced chapter that cannot be cut with its lines still plays its music and footage.
                # Live 6616: the voiced purpose ("give the closing cue space") made the music-only cut
                # hold an empty 8 s establishing shot; the outline must know the voice is gone.
                silent = ("\nThe planned voice lines could not be used: cut this chapter to the music alone."
                          if lines else "")
                result = cut(output / (f"{name}.music.mp4" if lines else f"{name}.mp4"), extra=silent)
        except Exception as error:
            if isinstance(error, (RuntimeError, TimeoutError)):
                raise  # Cancellation, replay misses and a silent agent still stop the song; it resumes later.
            # Live ea8b: a TypeError in one chapter's feedback stopped a song with two finished chapters.
            return dict(status="failed", error=f"{type(error).__name__}: {error}"), None
        if result["status"] not in KEPT_STATUSES:
            return result, None
        try:
            plan = EditPlan.model_validate_json(Path(result["plan"]).read_text(encoding="utf-8"))
            from clipflow.application.editing.retiming import draft_plan

            preview = render_preview(draft_plan(plan), str(output / f"{name}.preview.mp4"))
        except (OSError, ValueError, RuntimeError) as error:
            # A preview lets the user follow the song; it never stops it.
            logger.warning("Chapter %d/%d preview failed: %s", i + 1, count, error)
            return result, None
        return result, dict(index=i, title=chapter["title"], start=chapter["music_start"],
                            end=chapter["music_start"] + chapter["duration"], status=result["status"],
                            version=version, preview=str(preview), review=len(result.get("review", [])),
                            clips=len(plan.clips))

    # Chapters own disjoint blocks and share no shots; two at once let one chapter's local
    # scene preparation overlap the agent's answers for the other. A user's correction takes the
    # next free worker, ahead of chapters that have not started; the join waits for all of them.
    results: Dict[int, dict] = {}
    versions: Dict[int, int] = {}
    # Every kept version with the notes it was made from, so the user can go back to it.
    history: Dict[int, Dict[int, tuple]] = {}
    pending, busy, failure = deque(outline["chapters"]), set(), []
    condition = threading.Condition()

    def take():
        with condition:
            while not failure:
                # Only finished chapters that no worker holds can be corrected.
                revision = next_revision((set(by_index) - set(results)) | busy, False)
                if revision is None and pending:
                    chapter = pending.popleft()
                elif revision is None and busy:
                    condition.wait(timeout=1.0)
                    continue
                else:
                    if revision is None:
                        revision = next_revision(set(), True)
                        if revision is None:
                            return None
                    chapter = by_index[revision["chapter"]]
                    if "restore" not in revision:
                        notes.setdefault(chapter["index"], []).append(revision["note"])
                busy.add(chapter["index"])
                return chapter, revision
            return None

    def work():
        while (task := take()) is not None:
            chapter, revision = task
            i = chapter["index"]
            if revision is not None and "restore" in revision:
                restore(i, revision)
                continue
            try:
                result, entry = edit_chapter(chapter, revision["version"] if revision else 0)
            except BaseException as error:
                with condition:
                    failure.append(error)
                    condition.notify_all()
                raise
            with condition:
                replaced = revision is None or (
                    STATUS_RANK.get(result["status"], 0) >= STATUS_RANK.get(results[i]["status"], 0))
                version = revision["version"] if revision else 0
                if result["status"] in KEPT_STATUSES:
                    history.setdefault(i, {})[version] = (result, entry, list(notes.get(i, ())))
                if replaced:
                    results[i], versions[i] = result, version
                busy.discard(i)
                condition.notify_all()
            if entry is not None and replaced:
                chapter_ready(entry)
            elif revision is None and result["status"] not in KEPT_STATUSES:
                chapter_ready(dict(index=i, title=chapter["title"], start=chapter["music_start"],
                                   end=chapter["music_start"] + chapter["duration"], status=result["status"],
                                   version=0, error=result.get("error", result["status"])))
            if revision is not None:
                state = ("done" if result["status"] in KEPT_STATUSES else "failed") if replaced else "kept_previous"
                revision_finished(dict(revision, state=state, status=result["status"], **(
                    {} if state == "done" else dict(reason=result.get("error", result["status"])))))

    def restore(i, revision):
        """Make an earlier kept version current again; later corrections build on its notes."""
        with condition:
            found = history.get(i, {}).get(revision["restore"])
            if found:
                results[i], versions[i], notes[i] = found[0], revision["restore"], list(found[2])
            busy.discard(i)
            condition.notify_all()
        if found is None:
            revision_finished(dict(revision, state="failed", status="missing",
                                   reason=f"Chapter {i} has no kept version {revision['restore']}"))
            return
        if found[1] is not None:
            chapter_ready(dict(found[1], restored=True))
        revision_finished(dict(revision, state="done", status=found[0]["status"]))

    with shared_catalog_locks(), ThreadPoolExecutor(max_workers=chapter_workers) as pool:
        for future in [submit_with_trace(pool, work) for _ in range(chapter_workers)]:
            future.result()
    chapters, plans, review = [], [], []
    for chapter in outline["chapters"]:
        result = results[chapter["index"]]
        i = chapter["index"]
        if result["status"] not in KEPT_STATUSES:
            # Never cut the song: a failed chapter becomes block footage on the beat for a human to review.
            reason = result.get("error", result["status"])
            logger.warning("Chapter %d/%d fell back to block footage: %s", i + 1, count, reason)
            selection = json.loads((output / chapter["selection"]).read_text(encoding="utf-8"))
            music = analyze_music_with_activity(str(audio), target_window=15).music
            start = chapter["music_start"]
            fallback = fallback_chapter_plan(
                snapshot, selection, music, start, start + chapter["duration"], video, audio,
                used=[(c.source_start, c.source_end) for plan in plans for c in plan.clips],
            )
            lines = chapter.get("voice_lines") if voice and voice["status"] == "ready" else None
            if lines:
                # Live cf04: two fallback chapters played music only and lost 4 of 8 lines.
                try:
                    fallback = fallback_with_voice(fallback, lines, voice, output / f"chapter-{i}.fallback-voice",
                                                   music)
                except (ValueError, OSError) as error:
                    logger.warning("Chapter %d/%d fallback keeps music only: %s", i + 1, count, error)
            path = output / f"chapter-{i}.fallback.edit_plan.json"
            write_json_atomic(path, fallback.model_dump(mode="json"), ensure_ascii=False)
            result = dict(status="draft_needs_review", plan=str(path),
                          review=[dict(fallback=True, reason=reason)])
        chapters.append(dict(index=i, title=chapter["title"], status=result["status"],
                             plan=result.get("plan"), review=len(result.get("review", [])), version=versions[i]))
        plans.append(EditPlan.model_validate_json(Path(result["plan"]).read_text(encoding="utf-8")))
        review += [dict(entry, chapter_index=i) for entry in result.get("review", [])]
    progress(92, "Joining chapters")
    joined = join_edit_plans(plans) if len(plans) > 1 else plans[0]
    # Never stops the song: the agent learns which lines to listen to.
    problems = voice_join_problems(plans)
    if problems:
        logger.warning("Voice at chapter joins: %s", "; ".join(problems))
    plan_path = output / "song.edit_plan.json"
    write_json_atomic(plan_path, joined.model_dump(mode="json"), ensure_ascii=False)
    progress(95, "Rendering the whole song")
    from clipflow.application.editing.motion_review import motion_review

    with motion_review(joined) as review_data:
        preview = Path(render_preview(joined, str(output / "song.mp4")))
    effects = None
    if source_effects:
        progress(97, "Adding source sound effects")
        from clipflow.application.editing.effects import add_source_effects
        from clipflow.bootstrap import create_effects_separator

        try:
            effects = add_source_effects(joined, preview, output / "effects", create_effects_separator())
        except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
            # Never stops the song: it keeps music and voice only, as before.
            logger.warning("Source effects skipped: %s", error)
    report = dict(
        status="draft_needs_review" if review else "completed",
        plan=str(plan_path),
        preview=str(preview),
        **review_data,
        map_outline=planned["output"],
        block_map=str(block_map),
        episode_map=str(episodes) if episodes else None,
        voice_story=voice["path"] if voice else None,
        source_effects=str(effects) if effects else None,
        chapters=chapters,
        review=review,
        # The outline names brief parts that no block shows; the agent should tell the user.
        unmet_brief_parts=outline.get("unmet_brief_parts", []),
        **({"voice_review": problems} if problems else {}),
    )
    write_json_atomic(output / "song.result.json", report, ensure_ascii=False)
    return dict(report, edit_plan=joined)
