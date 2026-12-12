"""Public pipeline steps: each reads files and writes one file, so any part can run alone."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from clipflow.catalog import fingerprint_source
from clipflow.contracts.music import MusicAnalysis
from clipflow.contracts.retiming import available_playback_duration
from clipflow.contracts.search import description_query
from clipflow.contracts.sequence import (
    MAX_NEED_PURPOSE_CHARS,
    MAX_NEEDS_PER_CHAPTER,
    MAX_SEQUENCE_PARTS,
)
from clipflow.infrastructure.json_io import write_json_atomic

MUSIC_FORMAT = 1
DEFAULT_CATALOG = ".clipflow-library/catalog.sqlite3"
CATALOG_HELP = "catalog.sqlite3 of the source (default " + DEFAULT_CATALOG + ")"
PathLike = Union[Path, str]


def analyze_music_file(audio: PathLike, output: PathLike) -> Path:
    """Write ``music.json``: tempo, beats and onsets of the whole song on the song clock.

    :raises FileExistsError: ``output`` already exists.
    """
    from clipflow.application.editing.timing import analyze_music_with_activity

    music = analyze_music_with_activity(str(audio), target_window=15).music
    output = Path(output)
    write_json_atomic(
        output,
        dict(format=MUSIC_FORMAT, kind="music", audio_sha256=fingerprint_source(audio),
             music=music.model_dump(mode="json")),
        overwrite=False,
    )
    return output


def load_music(path: PathLike, audio: PathLike) -> MusicAnalysis:
    """Read ``music.json`` made for ``audio``.

    :raises ValueError: Another kind of file, or the analysis of a different song.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != "music" or data.get("format") != MUSIC_FORMAT:
        raise ValueError(f"{Path(path).name} is not a music.json file")
    if data.get("audio_sha256") != fingerprint_source(audio):
        raise ValueError(f"{Path(path).name} analyses a different song than {Path(audio).name}")
    return MusicAnalysis.model_validate(data["music"])


def time_to_music(
    assembly: PathLike,
    audio: PathLike,
    output: PathLike,
    *,
    music_start: float,
    duration: float,
    catalog: PathLike,
    music: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Lay picked shots on a song window without any model request.

    :param assembly: A chapter's ``assembly.json`` or ``draft-assembly.json``.
    :param output: New ``.mp4`` path; the plan and timing are written next to it.
    :param music_start: Song second where the window starts; ``duration`` is in seconds too.
    :param music: ``music.json`` for ``audio``; without it the song is analysed again.
    :returns: Timing result with ``plan`` and ``timing`` paths.
    :raises ValueError: The window leaves the song, the music file does not match, or the shots
        cannot be timed on this music.
    """
    from clipflow.application.editing.timing import pin_music_window, time_sequence

    analysis = load_music(music, audio) if music is not None else None
    window = pin_music_window(audio, music_start, duration, analysis)
    return time_sequence(assembly, audio, output, catalog_path=catalog, duration=duration, music_window=window)


MAX_FREE_SHOTS = MAX_SEQUENCE_PARTS


def resolve_shot_ids(snapshot: dict, shots: List[str], allow_repeats: bool = False) -> List[dict]:
    """Return the snapshot shots named by full ids or unique prefixes of 8+ characters, in order.

    :param allow_repeats: Keep a repeated id; the caller checks that its uses keep different parts.
    :raises ValueError: An unknown, ambiguous or too short id, a repeated one unless allowed, or too many shots for the sequence format.
    """
    if len(shots) > MAX_FREE_SHOTS:
        raise ValueError(f"At most {MAX_FREE_SHOTS} shots; got {len(shots)}")
    picked = []
    for wanted in shots:
        wanted = str(wanted).strip()
        if len(wanted) < 8:
            raise ValueError(f"Shot id {wanted!r} is too short; give at least 8 characters")
        found = [s for s in snapshot["shots"] if s["shot_id"].startswith(wanted)]
        if len(found) != 1:
            raise ValueError(f"Shot {wanted} is {'ambiguous' if found else 'not in this video'}")
        if found[0] in picked and not allow_repeats:
            raise ValueError(f"Shot {wanted} is used twice")
        picked.append(found[0])
    return picked


def repeat_problems(shots: List[dict], kept: Sequence[Tuple[float, float]],
                    trims: Optional[Sequence[Optional[Sequence[float]]]]) -> Optional[str]:
    """Name a shot used twice without a trim on every use or with kept parts that overlap, else ``None``."""
    uses_by_shot: Dict[str, List[int]] = {}
    for i, s in enumerate(shots):
        uses_by_shot.setdefault(s["shot_id"], []).append(i)
    for sid, uses in uses_by_shot.items():
        if len(uses) < 2:
            continue
        if any(not trims or trims[i] is None for i in uses):
            return f"shot {sid[:8]} is used {len(uses)} times; give each use its own trim"
        parts = sorted(kept[i] for i in uses)
        if any(b > c - 1 / 30 for (_, b), (c, _) in zip(parts, parts[1:])):
            return f"shot {sid[:8]} is used twice with overlapping trims; keep different parts of it"
    return None


FREE_EDIT_SUMMARY = "Free edit: shots in the order the agent chose."


def trim_range(shot: dict, trim: Optional[Sequence[float]]) -> Tuple[float, float]:
    """Return the source range of a shot the agent kept, its whole shot when ``trim`` is None.

    :raises ValueError: ``trim`` is not ``[in, out]`` source seconds inside the shot.
    """
    a, b = shot["candidate"]["source_start"], shot["candidate"]["source_end"]
    if trim is None:
        return a, b
    if (not isinstance(trim, (list, tuple)) or len(trim) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in trim)
            or not a - 0.05 <= trim[0] < trim[1] <= b + 0.05):
        raise ValueError(f"trim {trim} of shot {shot['shot_id'][:8]} must be [in, out] inside its {a:.2f}-{b:.2f} s")
    return max(a, float(trim[0])), min(b, float(trim[1]))


def desired_holds(holds: Sequence[Optional[float]], lengths: Sequence[float], duration: float,
                  min_hold: float) -> List[float]:
    """Return each shot's ideal hold: the agent's wish or an even share of the rest, scaled to ``duration``.

    :raises ValueError: A wish under ``min_hold`` or over its shot's kept length.
    """
    if len(holds) != len(lengths):
        raise ValueError(f"give holds: one number of seconds or null per shot; got {len(holds)} for {len(lengths)} shots")
    for i, (h, length) in enumerate(zip(holds, lengths)):
        if h is not None and (type(h) not in (int, float) or not min_hold <= h <= length):
            raise ValueError(f"hold {h} of shot {i} must be {min_hold:g}-{length:.1f} s (its kept length)")
    free = [h for h in holds if h is None]
    rest = duration - math.fsum(h for h in holds if h is not None)
    share = max(min_hold, rest / len(free)) if free else 0.0
    wished = [share if h is None else float(h) for h in holds]
    scale = duration / math.fsum(wished)
    return [round(w * scale, 3) for w in wished]


def free_assembly(snapshot: dict, shots: List[dict], queries: List[str], duration: float, min_hold: float,
                  brief: str = "", purposes: Optional[List[str]] = None, final_hold: Optional[float] = None,
                  trims: Optional[List[Optional[Sequence[float]]]] = None,
                  holds: Optional[List[Optional[float]]] = None,
                  speeds: Optional[List[Optional[float]]] = None) -> dict:
    """Build a timing-ready assembly that keeps the given shots in order, one need per shot.

    :param queries: One searchable text per shot, e.g. its description.
    :param brief: What the edit is about; kept as the assembly's ``theme`` (the free-edit summary when empty).
    :param purposes: What each shot must show, e.g. its plan need; a generic label when omitted.
    :param final_hold: Shortest hold of the last shot in seconds; timing ignores it for a shorter last shot.
    :param trims: Per shot ``None`` or ``[in, out]`` source seconds to keep; timing never leaves that part.
    :param holds: Per shot ``None`` or desired seconds on screen; kept as ``holds``, scaled to ``duration``.
    :param speeds: Effective playback multipliers in shot order, after dialogue protection.
    :raises ValueError: A trim outside its shot, a hold outside ``min_hold`` and its kept length, shots too short for ``min_hold`` or that cannot fill
        ``duration`` seconds.
    """
    from clipflow.application.editing.retiming import resolve_speeds
    from clipflow.application.editing.validation import validate_sequence_outline

    if trims is not None and len(trims) != len(shots):
        raise ValueError(f"give trims: one [in, out] or null per shot; got {len(trims)} for {len(shots)} shots")
    kept = [trim_range(s, trims[i] if trims else None) for i, s in enumerate(shots)]
    repeated = repeat_problems(shots, kept, trims)
    if repeated:
        raise ValueError(repeated)
    # Timing re-checks with safe spans; this rough check gives a clear message first.
    rates = resolve_speeds(speeds, len(kept))
    lengths = [available_playback_duration(a, b, rate) for (a, b), rate in zip(kept, rates)]
    short = [s["shot_id"][:8] for s, length in zip(shots, lengths) if length < min_hold]
    if short:
        raise ValueError(f"Shots shorter than {min_hold} s: {', '.join(short)}")
    if sum(lengths) < duration:
        # Live 2026-12-10: "add shots" alone grew a cut from 5 to 22 tight trims; name the footage the trims leave.
        spare = [(i, (s["candidate"]["source_end"] - s["candidate"]["source_start"] - (b - a)) / rates[i])
                 for i, (s, (a, b)) in enumerate(zip(shots, kept))]
        spare = sorted(((i, left) for i, left in spare if left >= 0.3), key=lambda item: -item[1])[:5]
        hint = ("; your trims leave out " + ", ".join(f"{left:.1f} s of clip {i}" for i, left in spare) +
                ": widen them" if spare else "")
        raise ValueError(f"Shots cover {sum(lengths):.1f} of {duration:g} s; add shots or shorten{hint}")
    ending = final_hold if final_hold is not None and lengths[-1] >= final_hold else min_hold
    floor = (len(shots) - 1) * min_hold + max(min_hold, ending)
    if floor > duration + 1e-8:
        raise ValueError(f"{len(shots)} shots need at least {floor:g} s; remove shots")
    ideals = desired_holds(holds, lengths, duration, min_hold) if holds is not None else None
    # Spread the selected shots evenly across the fewest chapters the sequence format allows.
    count = math.ceil(len(shots) / MAX_NEEDS_PER_CHAPTER)
    sizes = [len(shots) // count + (i < len(shots) % count) for i in range(count)]
    if ideals is None:
        budgets = [duration * size / len(shots) for size in sizes]
    else:
        # Wished holds move time between the internal chapters too; even budgets would pull it back.
        edges = [sum(sizes[:i]) for i in range(count + 1)]
        budgets = [math.fsum(ideals[a:b]) for a, b in zip(edges, edges[1:])]
    budgets[-1] = duration - math.fsum(budgets[:-1])
    chapters, start = [], 0
    for i, size in enumerate(sizes):
        needs = [dict(purpose=(purposes[j][:MAX_NEED_PURPOSE_CHARS] if purposes else "") or f"Shot {j + 1} chosen by the agent",
                      visual_query=queries[j],
                      supporting_shot_ids=[shots[j]["shot_id"]]) for j in range(start, start + size)]
        chapters.append(dict(purpose=f"Part {i + 1} of a free edit", duration_budget_seconds=budgets[i], needs=needs))
        start += size
    summary = FREE_EDIT_SUMMARY
    _, parts = validate_sequence_outline(json.dumps(dict(status="ready", summary=summary, chapters=chapters)),
                                         {s["shot_id"] for s in shots}, duration, len(chapters))
    for part, shot in zip(parts, shots):
        part["allowed_shot_ids"] = [shot["shot_id"]]
    return dict(
        status="assembled_untimed", source_id=snapshot["source_id"], analysis_id=snapshot["analysis_id"],
        theme=brief.strip() or summary, summary=summary, target_duration=duration, chapter_durations=budgets, min_hold=min_hold,
        **({"final_hold": final_hold} if final_hold is not None else {}),
        **({"holds": ideals} if ideals is not None else {}),
        **({"speeds": rates} if any(rate != 1.0 for rate in rates) else {}),
        chapters=chapters, parts=parts,
        shots=[dict(shot_id=s["shot_id"], part_index=i, chapter_index=p["chapter_index"],
                    source_start=s["candidate"]["source_start"], source_end=s["candidate"]["source_end"],
                    **({"trim": list(kept[i])} if trims and trims[i] is not None else {}))
               for i, (s, p) in enumerate(zip(shots, parts))],
    )


def free_edit(
    video: PathLike,
    shots: List[str],
    audio: PathLike,
    output: PathLike,
    *,
    music_start: float,
    duration: float,
    catalog: PathLike = DEFAULT_CATALOG,
    music: Optional[PathLike] = None,
    brief: str = "",
    purposes: Optional[List[str]] = None,
    final_hold: Optional[float] = None,
    trims: Optional[List[Optional[Sequence[float]]]] = None,
    holds: Optional[List[Optional[float]]] = None,
    speeds: Optional[List[Optional[float]]] = None,
    min_hold: Optional[float] = None,
    cut_times: Optional[List[Optional[float]]] = None,
) -> Dict[str, Any]:
    """Lay the agent's own ordered shots on a song window, without a model.

    :param shots: Shot ids from ``search``, in edit order; unique 8+ character prefixes are enough.
    :param brief: What the edit is about; stored as the assembly's theme.
    :param purposes: What each shot must show, one per shot; stored as the assembly's need purposes.
    :param final_hold: Shortest hold of the last shot in seconds when this window ends the edit.
    :param trims: Per shot ``None`` or ``[in, out]`` source seconds to keep, e.g. without a caption at its start.
    :param holds: Per shot ``None`` or desired seconds on screen; soft, cuts still land on music events.
    :param cut_times: One original song second or None per gap between consecutive shots.
    :param min_hold: Shortest playback time per shot in seconds, at least one planning frame.
    :param speeds: Effective playback multipliers in shot order.
    :param output: New ``.mp4`` path; ``.assembly.json``, the plan and timing are written next to it.
    :raises ValueError: The video is not indexed, a shot is unknown or repeated, or the shots cannot
        fill the window.
    """
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog
    from clipflow.planning.sequence_timing import cut_min_hold

    with SourceCatalog(Path(catalog)) as database:
        snapshot = database.get_source_analysis(fingerprint_source(video), SOURCE_ANALYSIS_VERSION)
        if snapshot is None:
            raise ValueError(f"Index {Path(video).name} first")
        picked = resolve_shot_ids(snapshot, shots, allow_repeats=True)
        queries = []
        for shot in picked:
            ready = [r["description"] for r in database.descriptions_for(shot["shot_id"]) if r["status"] == "ready"]
            text = " ".join(str(ready[0].get(k) or "") for k in ("subject", "action")).strip() if ready else ""
            queries.append(description_query(text) or f"shot at {shot['candidate']['source_start']:g} s")
    assembly = Path(output).with_suffix(".assembly.json")
    report = free_assembly(snapshot, picked, queries, duration, cut_min_hold(min_hold), brief,
                           purposes, final_hold, trims, holds, speeds)
    if cut_times is not None:
        report["cut_times"] = cut_times
    write_json_atomic(assembly, report, ensure_ascii=False, overwrite=False)
    result = time_to_music(assembly, audio, output, music_start=music_start, duration=duration,
                           catalog=catalog, music=music)
    return dict(result, assembly=str(assembly))


def search_shots(video: PathLike, queries: List[str], output: PathLike, *, catalog: PathLike = DEFAULT_CATALOG,
                 limit: int = 6) -> Dict[str, Any]:
    """Find described shots of an indexed video by meaning; writes a JSON list and an HTML review.

    :param queries: One to eight plain-text descriptions, e.g. "a man kicks the door".
    :param limit: Hits kept per query.
    """
    from clipflow.application.sources.search import search_source

    return search_source(video, catalog, list(queries), output_path=output, limit=limit, search_mode="semantic")


def fallback_chapter(
    video: PathLike,
    audio: PathLike,
    block_selection: PathLike,
    output: PathLike,
    *,
    music_start: float,
    duration: float,
    catalog: PathLike = DEFAULT_CATALOG,
    music: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Lay a chapter's block footage on the beats in source order, with no model, for a human to review.

    :param block_selection: A ``chapter-<i>.block_selection.json`` from a song plan.
    :raises ValueError: The video is not indexed, the window leaves the song, or the blocks are too short.
    """
    from clipflow.application.editing.fallback import fallback_chapter_plan
    from clipflow.application.editing.timing import pin_music_window
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog

    with SourceCatalog(Path(catalog)) as database:
        snapshot = database.get_source_analysis(fingerprint_source(video), SOURCE_ANALYSIS_VERSION)
    if snapshot is None:
        raise ValueError(f"Index {Path(video).name} first")
    window = pin_music_window(audio, music_start, duration, load_music(music, audio) if music is not None else None)
    selection = json.loads(Path(block_selection).read_text(encoding="utf-8"))
    plan = fallback_chapter_plan(snapshot, selection, window, music_start, music_start + duration, video, audio)
    write_json_atomic(Path(output), plan.model_dump(mode="json"), ensure_ascii=False, overwrite=False)
    return dict(status="draft_needs_review", plan=str(output), clips=len(plan.clips))


def join_plans(plans: List[PathLike], output: PathLike) -> Dict[str, Any]:
    """Join chapter edit plans of one song into one plan; chapters must meet without gaps.

    :raises ValueError: Fewer than two plans, different songs, or a gap or overlap between chapters.
    """
    from clipflow.application.editing.join import join_edit_plans
    from clipflow.contracts.plan import EditPlan

    joined = join_edit_plans([EditPlan.model_validate_json(Path(p).read_text(encoding="utf-8")) for p in plans])
    write_json_atomic(Path(output), joined.model_dump(mode="json"), ensure_ascii=False, overwrite=False)
    return dict(plan=str(output), clips=len(joined.clips))


def render_plan(plan: PathLike, output: PathLike) -> Dict[str, Any]:
    """Render an edit plan to an MP4 preview.

    :raises ValueError: ``output`` exists already.
    """
    from clipflow.contracts.plan import EditPlan
    from clipflow.rendering import render_preview

    if Path(output).exists():
        raise ValueError(f"{Path(output).name} exists; choose a new file")
    edit = EditPlan.model_validate_json(Path(plan).read_text(encoding="utf-8"))
    return dict(output=str(render_preview(edit, str(output))))


def describe_blocks(video: PathLike, block_selection: PathLike, output: PathLike, *, provider: Any,
                    catalog: PathLike = DEFAULT_CATALOG, workers: int = 1) -> Dict[str, Any]:
    """Describe every usable shot of the chosen blocks, so needs and search can see them.

    :raises ValueError: The selection is not ready or belongs to another video.
    """
    from clipflow.application.editing.block_selection import describe_selected_blocks

    result = describe_selected_blocks(video, catalog, block_selection, provider=provider, workers=workers)
    write_json_atomic(Path(output), result, ensure_ascii=False, overwrite=False)
    return dict(report=str(output))


def map_blocks(video: PathLike, output: PathLike, *, provider: Any, catalog: PathLike = DEFAULT_CATALOG,
               workers: int = 1) -> Dict[str, Any]:
    """Summarize every ~30 s block of an indexed video into ``block_map.json``."""
    from clipflow.application.editing.block_map import map_source_blocks

    map_source_blocks(video, catalog, provider=provider, output_path=Path(output), workers=workers)
    return dict(block_map=str(output))


def plan_song(block_map: PathLike, audio: PathLike, brief: str, output: PathLike, *, provider: Any,
              catalog: PathLike = DEFAULT_CATALOG) -> Dict[str, Any]:
    """Split the song into chapters over the block map; files go to the folder of ``output``.

    :returns: ``map_outline.json`` path and one ``chapter-<i>.block_selection.json`` per chapter.
    """
    from clipflow.application.editing.map_outline import outline_map

    folder = Path(output).parent
    result = outline_map(block_map, audio, catalog, brief, provider=provider, output_dir=folder)
    return dict(result, song_plan=str(result["output"]))


def chapter_needs(
    video: PathLike,
    brief: str,
    duration: float,
    output: PathLike,
    *,
    provider: Any,
    catalog: PathLike = DEFAULT_CATALOG,
    block_selection: Optional[PathLike] = None,
    audio: Optional[PathLike] = None,
    music_start: Optional[float] = None,
    music: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Ask for a chapter's shot list: one need per shot, each cited to described shots.

    Same request as a song chapter's first outline, so its answer is shared through the cache.

    :param block_selection: Limits the needs to the shots of these blocks, as a song chapter does.
    :param music_start: With ``audio``, the needs see the beat grid of that song window.
    """
    import math

    from clipflow.application.editing.block_selection import selection_shot_ids
    from clipflow.application.editing.planning import outline_source
    from clipflow.application.editing.timing import pin_music_window
    from clipflow.application.generate import MIN_HOLD_SECONDS
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog
    from clipflow.planning import beat_grid

    scope = None
    if block_selection is not None:
        with SourceCatalog(Path(catalog)) as database:
            snapshot = database.get_source_analysis(fingerprint_source(video), SOURCE_ANALYSIS_VERSION)
        if snapshot is None:
            raise ValueError(f"Index {Path(video).name} first")
        # Same one-frame margin a song chapter removes from each shot.
        scope = selection_shot_ids(snapshot, block_selection, MIN_HOLD_SECONDS + 1 / 30)
    grid = None
    if audio is not None and music_start is not None:
        analysis = load_music(music, audio) if music is not None else None
        grid = beat_grid(pin_music_window(audio, music_start, duration, analysis), music_start, duration)
    chapters = min(8, max(1, math.ceil(duration / 10)))
    outline_source(video, catalog, theme=brief.strip(), output_path=Path(output), duration=duration,
                   chapter_count=chapters, provider=provider, shot_scope=scope, beat_grid=grid)
    return dict(needs=str(output))


def check_candidates(needs: PathLike, output: PathLike, *, provider: Any, catalog: PathLike = DEFAULT_CATALOG,
                     wide: bool = False) -> Dict[str, Any]:
    """Search candidates for every need and check them on images; writes the verified list.

    :param wide: Ten hits per need instead of six, in smaller sheets, as a short chapter does.
    """
    from clipflow.application.editing.retrieval import retrieve_outline

    result = retrieve_outline(needs, catalog, output_path=Path(output), provider=provider, max_model_dispatches=8,
                              hits_per_need=10 if wide else 6, batch_size=4 if wide else 12)
    return dict(candidates=str(output), distinct_assignment_possible=result.get("distinct_assignment_possible"))


def pick_shots(
    candidates: PathLike,
    output: PathLike,
    *,
    provider: Any,
    catalog: PathLike = DEFAULT_CATALOG,
    audio: Optional[PathLike] = None,
    music_start: Optional[float] = None,
    duration: Optional[float] = None,
    music: Optional[PathLike] = None,
    draft: bool = False,
) -> Dict[str, Any]:
    """Pick one confirmed shot per need; with a song window, only picks that land on its beats.

    :param draft: Also allow unconfirmed shots, for a chapter a human will review.
    :raises ValueError: ``music_start`` without ``audio`` and ``duration``.
    """
    from clipflow.application.editing.planning import assemble_outline
    from clipflow.application.editing.timing import pin_music_window
    from clipflow.planning import CUT_MIN_HOLD_SECONDS

    window = None
    if music_start is not None:
        if audio is None or duration is None:
            raise ValueError("A song window needs audio, music_start and duration")
        window = pin_music_window(audio, music_start, duration,
                                  load_music(music, audio) if music is not None else None)
    verdicts = ("confirmed", "uncertain", "not_checked", "rejected") if draft else ("confirmed",)
    result = assemble_outline(candidates, catalog, output_path=Path(output), provider=provider,
                              max_model_dispatches=1, music_window=window, verdicts=verdicts,
                              min_hold=CUT_MIN_HOLD_SECONDS)
    return dict(assembly=str(output), status=result["status"])


def voice_story(inputs: Dict[str, Any], output: PathLike, provider: Any) -> dict:
    """Choose one story of the source's own lines for a whole song."""
    from clipflow.application.editing.song_voice import song_voice_story

    episodes = inputs.get("episode_map")
    result = song_voice_story(
        inputs["video"], inputs["audio"], inputs.get("catalog", DEFAULT_CATALOG), inputs["brief"],
        json.loads(Path(inputs["block_map"]).read_text(encoding="utf-8")), provider=provider,
        directory=Path(output).parent / "voice",
        episode_map=json.loads(Path(episodes).read_text(encoding="utf-8")) if episodes else None,
        voice_budget_seconds=inputs.get("voice_budget_seconds"),
    )
    return dict(voice_story=result["path"], status=result["status"])


@dataclass(frozen=True)
class Step:
    """One pipeline step that runs alone: what it takes and what file it writes.

    :ivar run: ``(inputs, output)``, plus the provider for a model step.
    """

    run: Callable[..., Any]
    suffix: str
    about: str
    inputs: Dict[str, str]
    optional: frozenset = frozenset()
    files: frozenset = frozenset()
    numbers: frozenset = frozenset()
    integers: frozenset = frozenset()
    lists: frozenset = frozenset()
    model: bool = False


STEPS: Dict[str, Step] = {
    "music": Step(
        run=lambda inputs, output: dict(output=str(analyze_music_file(inputs["audio"], output))),
        suffix=".json",
        about="Write music.json: tempo, beats and onsets of a whole song.",
        inputs={"audio": "song file (.mp3, .wav, ...)"},
        files=frozenset({"audio"}),
    ),
    "time_to_music": Step(
        # Timing does not render: "output" would name an MP4 that was never written.
        run=lambda inputs, output: {k: v for k, v in time_to_music(
            inputs["assembly"], inputs["audio"], output, music_start=inputs["music_start"],
            duration=inputs["duration"], catalog=inputs.get("catalog", DEFAULT_CATALOG), music=inputs.get("music"),
        ).items() if k != "output"},
        suffix=".mp4",
        about="Lay a chapter's picked shots on any song window, without a model; writes an edit plan.",
        inputs={
            "assembly": "a chapter's assembly.json or draft-assembly.json",
            "audio": "song file",
            "music_start": "song second where the window starts",
            "duration": "window length in seconds",
            "catalog": "catalog.sqlite3 of the source (default " + DEFAULT_CATALOG + ")",
            "music": "music.json made for this song, to skip analysing it again",
        },
        optional=frozenset({"catalog", "music"}),
        files=frozenset({"assembly", "audio", "catalog", "music"}),
        numbers=frozenset({"music_start", "duration"}),
    ),
    "free_edit": Step(
        # Timing does not render: "output" would name an MP4 that was never written.
        run=lambda inputs, output: {k: v for k, v in free_edit(
            inputs["video"], inputs["shots"], inputs["audio"], output, music_start=inputs["music_start"],
            duration=inputs["duration"], catalog=inputs.get("catalog", DEFAULT_CATALOG), music=inputs.get("music"),
        ).items() if k != "output"},
        suffix=".mp4",
        about="Lay your own shots, in your order, on the beats of a song window, without a model.",
        inputs={
            "video": "indexed source video",
            "shots": "shot ids from search, in edit order (8+ first characters are enough)",
            "audio": "song file",
            "music_start": "song second where the edit starts",
            "duration": "edit length in seconds",
            "catalog": CATALOG_HELP,
            "music": "music.json made for this song",
        },
        optional=frozenset({"catalog", "music"}),
        files=frozenset({"video", "audio", "catalog", "music"}),
        numbers=frozenset({"music_start", "duration"}),
        lists=frozenset({"shots"}),
    ),
    "search": Step(
        run=lambda inputs, output: search_shots(
            inputs["video"], inputs["queries"], output, catalog=inputs.get("catalog", DEFAULT_CATALOG),
            limit=inputs.get("limit", 6),
        ),
        suffix=".json",
        about="Find described shots of an indexed video by text, without a model.",
        inputs={
            "video": "indexed source video",
            "queries": "1-8 descriptions of what to find",
            "catalog": "catalog.sqlite3 of the source (default " + DEFAULT_CATALOG + ")",
            "limit": "hits per query (default 6)",
        },
        optional=frozenset({"catalog", "limit"}),
        files=frozenset({"video", "catalog"}),
        integers=frozenset({"limit"}),
        lists=frozenset({"queries"}),
    ),
    "fallback": Step(
        run=lambda inputs, output: fallback_chapter(
            inputs["video"], inputs["audio"], inputs["block_selection"], output,
            music_start=inputs["music_start"], duration=inputs["duration"],
            catalog=inputs.get("catalog", DEFAULT_CATALOG), music=inputs.get("music"),
        ),
        suffix=".edit_plan.json",
        about="Lay a chapter's block footage on the beats in source order, without a model, for review.",
        inputs={
            "video": "indexed source video",
            "audio": "song file",
            "block_selection": "a chapter-<i>.block_selection.json from a song plan",
            "music_start": "song second where the chapter starts",
            "duration": "chapter length in seconds",
            "catalog": "catalog.sqlite3 of the source (default " + DEFAULT_CATALOG + ")",
            "music": "music.json made for this song",
        },
        optional=frozenset({"catalog", "music"}),
        files=frozenset({"video", "audio", "block_selection", "catalog", "music"}),
        numbers=frozenset({"music_start", "duration"}),
    ),
    "join": Step(
        run=lambda inputs, output: join_plans(inputs["plans"], output),
        suffix=".edit_plan.json",
        about="Join chapter edit plans of one song into one plan.",
        inputs={"plans": "two or more chapter .edit_plan.json files that meet without gaps"},
        files=frozenset({"plans"}),
        lists=frozenset({"plans"}),
    ),
    "render": Step(
        run=lambda inputs, output: render_plan(inputs["plan"], output),
        suffix=".mp4",
        about="Render an edit plan to an MP4 preview.",
        inputs={"plan": "an .edit_plan.json"},
        files=frozenset({"plan"}),
    ),
    "describe": Step(
        run=lambda inputs, output, provider: describe_blocks(
            inputs["video"], inputs["block_selection"], output, provider=provider,
            catalog=inputs.get("catalog", DEFAULT_CATALOG),
        ),
        suffix=".json",
        about="Describe every usable shot of chosen blocks, so needs and search can use them.",
        inputs={"video": "indexed source video", "block_selection": "a chapter-<i>.block_selection.json",
                "catalog": CATALOG_HELP},
        optional=frozenset({"catalog"}),
        files=frozenset({"video", "block_selection", "catalog"}),
        model=True,
    ),
    "block_map": Step(
        run=lambda inputs, output, provider: map_blocks(
            inputs["video"], output, provider=provider, catalog=inputs.get("catalog", DEFAULT_CATALOG),
        ),
        suffix=".json",
        about="Summarize every ~30 s block of an indexed video into block_map.json.",
        inputs={"video": "indexed source video", "catalog": CATALOG_HELP},
        optional=frozenset({"catalog"}),
        files=frozenset({"video", "catalog"}),
        model=True,
    ),
    "song_plan": Step(
        run=lambda inputs, output, provider: plan_song(
            inputs["block_map"], inputs["audio"], inputs["brief"], output, provider=provider,
            catalog=inputs.get("catalog", DEFAULT_CATALOG),
        ),
        suffix=".json",
        about="Split a song into chapters over a block map; writes map_outline.json and block selections.",
        inputs={"block_map": "block_map.json of the video", "audio": "song file", "brief": "what the edit is about",
                "catalog": CATALOG_HELP},
        optional=frozenset({"catalog"}),
        files=frozenset({"block_map", "audio", "catalog"}),
        model=True,
    ),
    "chapter_needs": Step(
        run=lambda inputs, output, provider: chapter_needs(
            inputs["video"], inputs["brief"], inputs["duration"], output, provider=provider,
            catalog=inputs.get("catalog", DEFAULT_CATALOG), block_selection=inputs.get("block_selection"),
            audio=inputs.get("audio"), music_start=inputs.get("music_start"), music=inputs.get("music"),
        ),
        suffix=".json",
        about="Ask for a chapter's shot list: one need per shot, cited to described shots.",
        inputs={"video": "indexed source video", "brief": "what the chapter shows", "duration": "seconds",
                "catalog": CATALOG_HELP, "block_selection": "limit to these blocks' shots",
                "audio": "song file, to show the needs its beats", "music_start": "song second of the chapter",
                "music": "music.json made for this song"},
        optional=frozenset({"catalog", "block_selection", "audio", "music_start", "music"}),
        files=frozenset({"video", "catalog", "block_selection", "audio", "music"}),
        numbers=frozenset({"duration", "music_start"}),
        model=True,
    ),
    "check": Step(
        run=lambda inputs, output, provider: check_candidates(
            inputs["needs"], output, provider=provider, catalog=inputs.get("catalog", DEFAULT_CATALOG),
        ),
        suffix=".json",
        about="Search candidates for every need and check them on images.",
        inputs={"needs": "a chapter_needs result (outline JSON)", "catalog": CATALOG_HELP},
        optional=frozenset({"catalog"}),
        files=frozenset({"needs", "catalog"}),
        model=True,
    ),
    "pick": Step(
        run=lambda inputs, output, provider: pick_shots(
            inputs["candidates"], output, provider=provider, catalog=inputs.get("catalog", DEFAULT_CATALOG),
            audio=inputs.get("audio"), music_start=inputs.get("music_start"), duration=inputs.get("duration"),
            music=inputs.get("music"),
        ),
        suffix=".json",
        about="Pick one confirmed shot per need; writes assembly.json for time_to_music.",
        inputs={"candidates": "a check result (verified JSON)", "catalog": CATALOG_HELP,
                "audio": "song file, to pick only shots that land on its beats",
                "music_start": "song second of the chapter", "duration": "seconds",
                "music": "music.json made for this song"},
        optional=frozenset({"catalog", "audio", "music_start", "duration", "music"}),
        files=frozenset({"candidates", "catalog", "audio", "music"}),
        numbers=frozenset({"music_start", "duration"}),
        model=True,
    ),
    "voice_story": Step(
        run=voice_story,
        suffix=".json",
        about="Choose one story of the source's own lines for a whole song; writes voice/song.voice.json.",
        inputs={"video": "indexed source video", "audio": "song file", "brief": "what the edit is about",
                "block_map": "block_map.json of the video", "episode_map": "episode_map.json",
                "voice_budget_seconds": "total line seconds", "catalog": CATALOG_HELP},
        optional=frozenset({"episode_map", "voice_budget_seconds", "catalog"}),
        files=frozenset({"video", "audio", "block_map", "episode_map", "catalog"}),
        numbers=frozenset({"voice_budget_seconds"}),
        model=True,
    ),
}


def list_steps() -> List[dict]:
    """Describe every step: name, inputs, output type and whether it needs a model."""
    return [
        dict(step=name, about=step.about, needs_model=step.model, output=step.suffix,
             inputs={key: text + (" (optional)" if key in step.optional else "") for key, text in step.inputs.items()})
        for name, step in STEPS.items()
    ]


def check_step_inputs(name: str, inputs: Dict[str, Any]) -> Step:
    """Return the named step after checking that ``inputs`` has exactly its keys.

    :raises ValueError: Unknown step, or a missing or unknown input.
    """
    step = STEPS.get(name)
    if step is None:
        raise ValueError(f"Unknown step {name!r}; steps: {', '.join(STEPS)}")
    if not isinstance(inputs, dict):
        raise ValueError("inputs must map input names to values")
    missing = sorted(set(step.inputs) - step.optional - set(inputs))
    unknown = sorted(set(inputs) - set(step.inputs))
    if missing or unknown:
        raise ValueError(f"Step {name} needs {', '.join(missing) or 'nothing more'}"
                         + (f"; unknown: {', '.join(unknown)}" if unknown else ""))
    return step


def split_list(key: str, value: Any) -> List[Any]:
    """Return a list input as a list; text is split at ``;``.

    :raises ValueError: Neither a list nor text, or empty.
    """
    if isinstance(value, str):
        value = [part.strip() for part in value.split(";") if part.strip()]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{key} must be a list, or text with items separated by ';'")
    return list(value)


def run_step(name: str, inputs: Dict[str, Any], output: PathLike, provider: Any = None) -> dict:
    """Run one step and write its result to ``output``; a model step asks ``provider``.

    Number inputs may arrive as text and list inputs as one ``;``-separated text, as the CLI passes them.

    :raises ValueError: Unknown step, a missing or unknown input, a bad number, or a model step
        without a provider.
    """
    step = check_step_inputs(name, inputs)
    if step.model and provider is None:
        raise ValueError(f"Step {name} needs a model; run it through the MCP run_step tool")
    values = dict(inputs)
    for key in step.lists & set(values):
        values[key] = split_list(key, values[key])
    for key in step.integers & set(values):
        if isinstance(values[key], bool) or not str(values[key]).strip().isdigit():
            raise ValueError(f"{key} must be a whole number")
        values[key] = int(values[key])
    for key in step.numbers & set(values):
        try:
            values[key] = float(values[key])
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number of seconds") from None
        if not math.isfinite(values[key]):
            raise ValueError(f"{key} must be a finite number of seconds")
    result = step.run(values, Path(output), provider) if step.model else step.run(values, Path(output))
    return dict(step=name, **{k: str(v) if isinstance(v, Path) else v for k, v in dict(result).items()})
