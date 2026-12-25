"""Validate agent-chosen shots and lay them on the music as a free edit."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from clipflow.core.contracts.retiming import available_playback_duration
from clipflow.core.contracts.sound.music import MusicAnalysis
from clipflow.core.files import write_json_atomic
from clipflow.editing.cut.sequence_timing import MAX_SHOTS, MAX_SHOTS_PER_GROUP

MUSIC_FORMAT = 1
DEFAULT_CATALOG = ".clipflow-library/catalog.sqlite3"
PathLike = Union[Path, str]


def load_music(path: PathLike, audio: PathLike) -> MusicAnalysis:
    """Read `music.json` made for `audio`.

    Raises:
        ValueError: Another kind of file, or the analysis of a different song.
    """
    # Imported per call like agent_cut, so both sides of the check use the same function.
    from clipflow.source.catalog.catalog_cache import fingerprint_source

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != "music" or data.get("format") != MUSIC_FORMAT:
        raise ValueError(f"{Path(path).name} is not a music.json file")
    if data.get("audio_sha256") != fingerprint_source(audio):
        raise ValueError(f"{Path(path).name} analyses a different song than {Path(audio).name}")
    return MusicAnalysis.model_validate(data["music"])


def resolve_shot_ids(snapshot: dict, shots: List[str], allow_repeats: bool = False) -> List[dict]:
    """Return the snapshot shots named by full ids or unique prefixes of 8+ characters, in order.

    Args:
        allow_repeats: Keep a repeated id; the caller checks that its uses keep different parts.

    Raises:
        ValueError: An unknown, ambiguous or too short id, a repeated one unless allowed, or too many shots
            for one timing.
    """
    if len(shots) > MAX_SHOTS:
        raise ValueError(f"At most {MAX_SHOTS} shots; got {len(shots)}")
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
    """Name a shot used twice without a trim on every use or with kept parts that overlap, else `None`."""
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


def trim_range(shot: dict, trim: Optional[Sequence[float]]) -> Tuple[float, float]:
    """Return the source range of a shot the agent kept, its whole shot when `trim` is None.

    Raises:
        ValueError: `trim` is not `[in, out]` source seconds inside the shot.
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
    """Return each shot's ideal hold: the agent's wish or an even share of the rest, scaled to `duration`.

    Raises:
        ValueError: A wish under `min_hold` or over its shot's kept length.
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


def _check_lengths(shots: List[dict], kept: List[Tuple[float, float]], rates: List[float], lengths: List[float],
                   duration: float, min_hold: float) -> None:
    """Refuse shots that are too short or too many, naming footage the trims leave out.

    Timing checks again with safe spans; this rough check gives a clear message first.
    """
    short = [s["shot_id"][:8] for s, length in zip(shots, lengths) if length < min_hold]
    problems = [f"Shots shorter than {min_hold} s: {', '.join(short)}"] if short else []
    if sum(lengths) < duration:
        # "Add shots" alone grew a cut from 5 to 22 tight trims; name the footage the trims leave.
        spare = [(i, (s["candidate"]["source_end"] - s["candidate"]["source_start"] - (b - a)) / rates[i])
                 for i, (s, (a, b)) in enumerate(zip(shots, kept))]
        spare = sorted(((i, left) for i, left in spare if left >= 0.3), key=lambda item: -item[1])[:5]
        hint = ("; your trims leave out " + ", ".join(f"{left:.1f} s of clip {i}" for i, left in spare) +
                ": widen them" if spare else "")
        problems.append(f"Shots cover {sum(lengths):.1f} of {duration:g} s; add shots or shorten{hint}")
    if problems:
        raise ValueError("; ".join(problems))
    floor = len(shots) * min_hold
    if floor > duration + 1e-8:
        raise ValueError(f"{len(shots)} shots need at least {floor:g} s; remove shots")


def _shot_groups(shots: int, duration: float, ideals: Optional[List[float]]) -> Tuple[List[int], List[float]]:
    """Spread the shots evenly across the fewest groups; each group's seconds softly steady the pace.

    Returns:
        How many shots each group takes, and its seconds; together they fill `duration` exactly.
    """
    count = math.ceil(shots / MAX_SHOTS_PER_GROUP)
    sizes = [shots // count + (i < shots % count) for i in range(count)]
    if ideals is None:
        budgets = [duration * size / shots for size in sizes]
    else:
        # Wished holds move time between the groups too; even budgets would pull it back.
        edges = [sum(sizes[:i]) for i in range(count + 1)]
        budgets = [math.fsum(ideals[a:b]) for a, b in zip(edges, edges[1:])]
    budgets[-1] = duration - math.fsum(budgets[:-1])
    return sizes, budgets


def free_assembly(snapshot: dict, shots: List[dict], duration: float, min_hold: float,
                  trims: Optional[List[Optional[Sequence[float]]]] = None,
                  holds: Optional[List[Optional[float]]] = None,
                  speeds: Optional[List[Optional[float]]] = None) -> dict:
    """Build a timing-ready assembly that keeps the given shots in order.

    Args:
        trims: Per shot `None` or `[in, out]` source seconds to keep; timing never leaves that part.
        holds: Per shot `None` or desired seconds on screen; kept as `holds`, scaled to `duration`.
        speeds: Effective playback multipliers in shot order, after dialogue protection.

    Raises:
        ValueError: A trim outside its shot, a hold outside `min_hold` and its kept length, shots too short
            for `min_hold` or that cannot fill `duration` seconds.
    """
    from clipflow.editing.cut.speed_policy import resolve_speeds

    if trims is not None and len(trims) != len(shots):
        raise ValueError(f"give trims: one [in, out] or null per shot; got {len(trims)} for {len(shots)} shots")
    kept, bad = [], []
    for i, shot in enumerate(shots):
        try:
            kept.append(trim_range(shot, trims[i] if trims else None))
        except ValueError as error:
            bad.append(str(error))
    if bad:
        raise ValueError("; ".join(bad))
    repeated = repeat_problems(shots, kept, trims)
    if repeated:
        raise ValueError(repeated)
    rates = resolve_speeds(speeds, len(kept))
    lengths = [available_playback_duration(a, b, rate) for (a, b), rate in zip(kept, rates)]
    _check_lengths(shots, kept, rates, lengths, duration, min_hold)
    ideals = desired_holds(holds, lengths, duration, min_hold) if holds is not None else None
    sizes, budgets = _shot_groups(len(shots), duration, ideals)
    groups = [group for group, size in enumerate(sizes) for _ in range(size)]
    return dict(
        source_id=snapshot["source_id"], analysis_id=snapshot["analysis_id"], min_hold=min_hold, group_seconds=budgets,
        **({"holds": ideals} if ideals is not None else {}),
        **({"speeds": rates} if any(rate != 1.0 for rate in rates) else {}),
        shots=[dict(shot_id=s["shot_id"], group=group,
                    source_start=s["candidate"]["source_start"], source_end=s["candidate"]["source_end"],
                    **({"trim": list(kept[i])} if trims and trims[i] is not None else {}))
               for i, (s, group) in enumerate(zip(shots, groups))],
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
    trims: Optional[List[Optional[Sequence[float]]]] = None,
    holds: Optional[List[Optional[float]]] = None,
    speeds: Optional[List[Optional[float]]] = None,
    min_hold: Optional[float] = None,
    cut_times: Optional[List[Optional[float]]] = None,
) -> Dict[str, Any]:
    """Lay the agent's own ordered shots on a song window, without a model.

    Args:
        shots: Shot ids from `search`, in edit order; unique 8+ character prefixes are enough.
        trims: Per shot `None` or `[in, out]` source seconds to keep, e.g. without a caption at its start.
        holds: Per shot `None` or desired seconds on screen; soft, cuts still land on music events.
        cut_times: One original song second or None per gap between consecutive shots.
        min_hold: Shortest playback time per shot in seconds, at least one planning frame.
        speeds: Effective playback multipliers in shot order.
        music: `music.json` for `audio`; without it the song is analysed again.
        output: New `.mp4` path; `.assembly.json`, the plan and timing are written next to it.

    Raises:
        ValueError: The video is not indexed, a shot is unknown or repeated, the window leaves the song, the
            music file does not match, or the shots cannot fill the window.
    """
    from clipflow.editing.cut.sequence_timing import cut_min_hold
    from clipflow.editing.cut.shot_timing import pin_music_window, time_sequence
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog
    from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

    with SourceCatalog(Path(catalog)) as database:
        snapshot = database.get_source_analysis(fingerprint_source(video), SOURCE_ANALYSIS_VERSION)
        if snapshot is None:
            raise ValueError(f"Index {Path(video).name} first")
        picked = resolve_shot_ids(snapshot, shots, allow_repeats=True)
    assembly = Path(output).with_suffix(".assembly.json")
    report = free_assembly(snapshot, picked, duration, cut_min_hold(min_hold), trims, holds, speeds)
    if cut_times is not None:
        report["cut_times"] = cut_times
    write_json_atomic(assembly, report, ensure_ascii=False, overwrite=False)
    analysis = load_music(music, audio) if music is not None else None
    window = pin_music_window(audio, music_start, duration, analysis)
    result = time_sequence(assembly, audio, output, catalog_path=catalog, duration=duration, music_window=window,
                           video=video)
    return dict(result, assembly=str(assembly))
