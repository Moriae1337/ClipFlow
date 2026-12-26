"""Time one candidate cut: lay the shots, place its lines, and collect notes and problems."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

from clipflow.core.contracts.sound.speech import MOSTLY_SPEECH
from clipflow.editing.cut.cut_notes import (
    ending_problems,
    holds_problem,
    overrun_notes,
    picked_sheets,
    quiet_shift,
    scene_notes,
    seam_notes,
    seam_problems,
    still_under_loud,
    voice_overlap,
    was_looked,
)
from clipflow.editing.cut.cut_report import describe_cut, save_cut
from clipflow.editing.cut.song_plan import off_plan
from clipflow.editing.dialogue.line_placement import (
    clear_edges,
    cut_findings,
    in_sync,
    line_spans,
    order_notes,
    place_lines,
)
from clipflow.editing.review.source_look import (
    MUTED_NOTE,
    MUTED_SHARE,
    load_transcript,
    manual_audio,
    muted_share,
    muted_spans,
    muted_text,
    source_speech,
    transcript_snapshot,
)
from clipflow.source.dialogue.transcript_search import source_speech_fraction

PathLike = Union[Path, str]


class _Refused(Exception):
    """A cut that cannot be made; try_cut reports the reason instead of raising it."""

    def __init__(self, *problems, notes=(), sheets=()):
        super().__init__(*problems)
        self.problems, self.notes, self.sheets = list(problems), list(notes), list(sheets)


@contextmanager
def _refusing():
    """Turn a rejected value into a refused cut."""
    try:
        yield
    except ValueError as error:
        raise _Refused(str(error)) from error


class _Evidence(NamedTuple):
    """What the catalog knows about the source, for the shots and lines of one cut."""

    speech: Any  # Spoken [start, end] spans, or None without a transcript.
    transcript: Any
    snapshot: Optional[dict]  # Indexed shots, or None when the source was never indexed.
    lines: List[dict]
    picked: List[dict]
    kept: List[Tuple[float, float]]  # Source range each picked shot may use after its trim.

    @property
    def shots(self) -> List[dict]:
        return (self.snapshot or {}).get("shots", [])


def _read_evidence(cut: "CutAttempt") -> _Evidence:
    """Resolve dialogue and kept source ranges together for timing and review."""
    from clipflow.editing.cut.free_cut import resolve_shot_ids, trim_range
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog
    from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

    shots, lines, trims = cut.shots or [], cut.lines, cut.trims
    source_id = fingerprint_source(cut.video)
    with SourceCatalog(Path(cut.catalog)) as database:
        pinned = [row["transcript_id"] for row in lines or [] if isinstance(row, dict) and "transcript_id" in row]
        if cut.word_snapshot is None and not pinned:
            speech = source_speech(database, source_id)
            transcript = load_transcript(database, source_id)
        else:
            from clipflow.editing.dialogue.dialogue_timing import spoken_spans

            shared = cut.word_snapshot if cut.word_snapshot is not None else {}
            if not shared:
                revision, transcript = transcript_snapshot(database, source_id)
                shared.update(source=source_id, revision=revision, transcript=transcript)
            if shared["source"] != source_id:
                raise ValueError("Source changed during dialogue selection")
            if any(not revision or revision != shared["revision"] for revision in pinned):
                raise ValueError("transcript_id changed; refresh find_lines before selecting dialogue")
            transcript = shared["transcript"]
            speech = spoken_spans(transcript.model_dump(mode="json")) if transcript is not None else None
        snapshot = database.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
    if lines and transcript is None:
        transcript = manual_audio(cut.video, lines)
    spans = line_spans(transcript, lines) if lines else []
    picked = resolve_shot_ids(snapshot, shots, allow_repeats=True) if snapshot else []
    if trims is not None and len(trims) != len(shots):
        raise ValueError(f"give trims: one [in, out] or null per shot; got {len(trims)} for {len(shots)} shots")
    kept = [trim_range(s, trims[i] if trims else None) for i, s in enumerate(picked)]
    return _Evidence(speech, transcript, snapshot, spans, picked, kept)


@dataclass
class CutAttempt:
    """One candidate cut. `run` lists the steps; each step reads what the earlier ones left here.

    The first block is the request, as documented by `try_cut`. Steps fill its open fields from the plan,
    so a retry made with `replace` starts from the same choices and transcript revision.
    """

    video: PathLike
    shots: Optional[List[str]]
    audio: PathLike
    output: PathLike
    music_start: float
    duration: float
    catalog: PathLike
    music: Optional[PathLike]
    lines: Optional[List[dict]]
    previous: Optional[List[PathLike]]
    chapter: Optional[dict]
    needs: Optional[List[int]]
    trims: Optional[List[Optional[List[float]]]]
    holds: Optional[List[Optional[float]]]
    looked: Optional[dict]
    own_lines: bool
    events: Optional[List[dict]]
    speeds: Optional[List[Optional[float]]]
    ramps: Optional[List[dict]]
    retiming: Optional[List[dict]]
    auto_shift: bool
    cut_times: Optional[List[Optional[float]]]
    word_snapshot: Optional[dict]

    # None until `_set_speeds` or `_lay_shots` reads it.
    evidence: _Evidence = field(default=None, init=False)  # type: ignore[assignment]
    fixed: List[str] = field(default_factory=list, init=False)
    notes: List[str] = field(default_factory=list, init=False)

    def run(self) -> Dict[str, Any]:
        """Make the cut, check it and write it beside `output`."""
        try:
            self._follow_plan()
            self._set_speeds()
            self._lay_shots()
            self._align_events()
            self._place_lines()
            self._move_to_quiet_parts()
            self._clear_edges()
            self._check_sound()
            self._write_notes()
            self._write_problems()
            self._attach_ramps()
        except _Refused as refusal:
            return dict(status="problems", brief=self.brief, story=self.story, problems=refusal.problems,
                        notes=refusal.notes, plan=None, clips=[], voices=[], sheets=refusal.sheets)
        save_cut(self)
        return self._with_own_lines() or describe_cut(self)

    @property
    def brief(self):
        return (self.chapter or {}).get("brief")

    @property
    def story(self):
        return (self.chapter or {}).get("story")

    @property
    def rooms(self) -> List[Optional[Tuple[float, float]]]:
        """Source range each clip may move in, or `None` when its shot is unknown."""
        return [found[:2] if found else None for found in self.owners]

    def _follow_plan(self):
        """Require an approved chapter and take shots, trims, speeds and lines it already chose."""
        chapter = self.chapter
        if chapter is None:
            raise _Refused(f"no plan_song chapter covers {self.music_start:.2f} s for {self.duration:.2f} s; "
                           "call look_song, then plan_song (one chapter is enough for a short edit)")
        if chapter.get("plan_status", "ok") == "draft":
            raise _Refused("the plan is a draft: look_shot more shots and add the moments plan_song asks for, then cut")
        if chapter.get("plan_status", "ok") != "ok":
            raise _Refused("the plan still has problems; fix them with plan_song until its status is ok, then cut")
        self.planned_needs, self.final = chapter["needs"], bool(chapter.get("final"))
        self.moments = moments = chapter.get("moments") or []
        if self.shots is None:
            if not moments:
                raise _Refused("give shots, or plan moments with plan_song and leave shots out to cut them")
            self.shots, self.needs = [m["shot"] for m in moments], list(range(len(moments)))
            if self.retiming is None and self.speeds is None and any("speed" in m for m in moments):
                self.speeds = [m.get("speed") for m in moments]
            if self.trims is None and any("trim" in m for m in moments):
                self.trims = [m.get("trim") for m in moments]
            if self.lines is None and any("line" in m for m in moments):
                self.lines = [dict(segments=m["line"], at_clip=j) for j, m in enumerate(moments) if "line" in m]
        self.needs = self.needs if self.needs is not None else []
        count = len(self.planned_needs)
        if len(self.needs) != len(self.shots) or any(type(n) is not int or not 0 <= n < count for n in self.needs):
            raise _Refused(f"give needs: one index of this chapter's {count} needs per shot "
                           f"(0-{count - 1}), e.g. needs=[0, 0, 1, 2] for four shots")
        problem = holds_problem(self.holds, self.duration, chapter.get("min_hold"))
        if problem:
            raise _Refused(problem)

    def _set_speeds(self):
        """Resolve playback speeds, keeping clips that carry source dialogue at normal speed."""
        from clipflow.editing.cut.speed_policy import expand_retiming, protect_dialogue_speeds, resolve_ramps

        locks = []
        with _refusing():
            if self.retiming is not None:
                if self.speeds is not None or self.ramps is not None:
                    raise ValueError("Use retiming alone or the legacy speeds and ramps.")
                self.speeds, self.ramps = expand_retiming(self.retiming, len(self.shots))
            self.requested, self.curves = resolve_ramps(self.ramps, self.speeds, len(self.shots))
            self.rates = self.requested
            # Only a retimed line needs source evidence before the original timing checks.
            if self.lines and (self.curves or any(rate != 1.0 for rate in self.requested)):
                self.evidence = _read_evidence(self)
                if self.evidence.snapshot is None:
                    raise ValueError(f"Index {Path(self.video).name} first")
                bound = [span for span in self.evidence.lines if "at_clip" in span]
                self.rates, locks = protect_dialogue_speeds(self.requested, self.evidence.kept, bound)
                for span in bound:
                    i = span["at_clip"]
                    a, b = self.evidence.kept[i]
                    if i in self.curves and a < span["source_end"] and span["source_start"] < b:
                        self.curves.pop(i)
                        if i not in locks:
                            locks.append(i)
        self.corrections = [f"clip {i} restored from {self.requested[i]:g}x to 1.0x to preserve dialogue lip sync"
                            for i in locks]

    def _lay_shots(self):
        """Lay the shots on the beats and find which picked shot every resulting clip belongs to."""
        from clipflow.editing.cut.free_cut import free_edit

        optional = {}
        if self.cut_times is not None:
            optional["cut_times"] = self.cut_times
        if "min_hold" in self.chapter:
            optional["min_hold"] = self.chapter["min_hold"]
        if self.speeds is not None or self.curves:
            optional["speeds"] = self.rates
        try:
            self.laid = free_edit(
                self.video, self.shots, self.audio, self.output, music_start=self.music_start, duration=self.duration,
                catalog=self.catalog, music=self.music, trims=self.trims, holds=self.holds, **optional)
        except ValueError as error:
            raise self._untimed(error) from error
        with _refusing():
            self.evidence = self.evidence or _read_evidence(self)
        self.plan_path = Path(self.laid["plan"])
        self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        self.owners = [self._owner(clip) for clip in self.plan["clips"]]

    def _untimed(self, error) -> _Refused:
        """Explain a timing failure with pictures of the shots and any malformed line."""
        # 10 of 18 tries failed with a bare timing error and no picture to fix it from.
        problems = [getattr(error, "diagnosis", None) or str(error)]
        sheets = picked_sheets(self.video, self.shots or [], self.catalog)
        if self.lines and self.evidence is None:
            # Name a malformed line now, not after every timing problem is solved.
            try:
                _read_evidence(self)
            except ValueError as problem:
                if not any(str(problem) in known for known in problems):
                    problems.append(str(problem))
        return _Refused(*problems, notes=self.corrections, sheets=sheets)

    def _owner(self, clip):
        """Return the clip's usable source range, shot ID and position among the picked shots."""
        def inside(a, b):
            return a - 0.05 <= clip["source_start"] and clip["source_end"] <= b + 0.05

        # By position: a shot used twice with two trims owns two clips with their own need and hold.
        for i, (a, b) in enumerate(self.evidence.kept):
            if inside(a, b):
                return a, b, self.evidence.picked[i]["shot_id"], i
        for shot in self.evidence.shots:
            a, b = shot["candidate"]["source_start"], shot["candidate"]["source_end"]
            if inside(a, b):
                return a, b, shot["shot_id"], None
        return None

    def _align_events(self):
        """Slide clips so that their chosen source events land on their song times."""
        self.timed, self.aligned = self.plan["clips"], {}
        if self.events or self.cut_times is not None:
            self.timing = json.loads(Path(self.laid["timing"]).read_text(encoding="utf-8"))
        if self.events:
            from clipflow.editing.cut.shot_timing import align_events

            with _refusing():
                self.timed, self.aligned = align_events(self.timed, self.events, self.timing,
                                                        self.plan["music_start"], self.curves)

    def _place_lines(self):
        """Start each line on its clip, moving the picture under it for lip sync."""
        with _refusing():
            self.clips, self.voices, self.problems = place_lines(self.timed, self.evidence.lines, self.rooms)
        for i in self.aligned:
            if abs(self.clips[i]["source_start"] - self.timed[i]["source_start"]) > 1e-9:
                raise _Refused(f"clip {i}: dialogue sync conflicts with the event, change its target or line")
        self.fixed += [f"clip {i} shifted by {(clip['source_start'] - raw['source_start']) * 1000:+.3f} ms for dialogue"
                       for i, (clip, raw) in enumerate(zip(self.clips, self.timed))
                       if clip["source_start"] != raw["source_start"]]

    def _move_to_quiet_parts(self):
        """Move a clip full of unplayed speech to a quieter part of the same shot."""
        # Live f565: "pick a quieter shot" made the agent swap action for still scenery; a quiet part of
        # the same shot keeps the action.
        speech = self.evidence.speech
        if not self.auto_shift or not speech:
            return
        for i, (clip, room) in enumerate(zip(self.clips, self.rooms)):
            if i in self.aligned or not room or any(in_sync(clip, voice) for voice in self.voices):
                continue
            if source_speech_fraction(clip["source_start"], clip["source_end"], speech) >= MOSTLY_SPEECH:
                moved = quiet_shift(clip, room, speech)
                if moved is not None:
                    self.clips[i] = moved
                    self.fixed.append(f"clip {i} moved to a quiet part of its shot")

    def _clear_edges(self):
        """Slide clips off frames of a neighboring shot, or note the ones that must stay."""
        self.edge_notes = []
        rooms = [room if self.auto_shift and i not in self.aligned else None for i, room in enumerate(self.rooms)]

        def clear(i):
            return clear_edges(self.clips[i], rooms[i], i, [v for v in self.voices if in_sync(self.clips[i], v)])

        with ThreadPoolExecutor(min(4, len(self.clips)) or 1, thread_name_prefix="clipflow-edges") as pool:
            # Each edge is its own seek and decode, and the clips do not depend on each other.
            edges = list(pool.map(clear, range(len(self.clips))))
        for i, (slid, note) in enumerate(edges):
            if slid is not self.clips[i]:
                self.clips[i] = slid
                self.fixed.append(note)
            elif note:
                self.edge_notes.append(note)

    def _check_sound(self):
        """Find unvoiced speech, silent source ranges and still pictures under loud music."""
        segments = self.evidence.transcript.segments if self.evidence.transcript is not None else []
        spoken = [(n, s.words[0].start if s.words else s.start, s.words[-1].end if s.words else s.end)
                  for n, s in enumerate(segments) if s.text.strip()]
        self.findings, self.offers = cut_findings(self.clips, self.evidence.speech, self.voices, spoken)
        # Transcript timing can suggest where to look. Only a motion review establishes visible speech.
        self.diagnostics = [dict(code="review_dialogue", severity="warning", message=m) for m in self.findings]
        muted = muted_spans(self.video)
        for span in self.evidence.lines:
            if any(a <= span["source_start"] and span["source_end"] <= b for a, b in muted):
                raise _Refused(f"line {span['line']} has no source audio; remove it or choose another line")
        for i, clip in enumerate(self.clips):
            a, b = clip["source_start"], clip["source_end"]
            if muted_share(a, b, muted) >= MUTED_SHARE:
                self.edge_notes.append(f"clip {i} overlaps a part with no sound ({muted_text(a, b, muted)}); "
                                       f"{MUTED_NOTE}")
        song = Path(self.music).with_name("song.json") if self.music is not None else None
        if song is not None and song.is_file():
            motion = {s["shot_id"]: s["candidate"].get("motion_score") for s in self.evidence.shots}
            energy = json.loads(song.read_text(encoding="utf-8")).get("energy", [])
            self.edge_notes += still_under_loud(
                self.clips, [motion.get(o[2]) if o else None for o in self.owners], energy, self.voices)

    def _write_notes(self):
        """Collect advice that does not block the render."""
        self.earlier = [json.loads(Path(p).read_text(encoding="utf-8"))["clips"] for p in self.previous or []]
        notes = (self.corrections + self.edge_notes + overrun_notes(self.clips, self.voices, self.rooms)
                 + scene_notes(self.voices, self.rooms) + order_notes(self.clips))
        if self.looked is not None:
            by_id = {s["shot_id"]: s for s in self.evidence.shots}
            notes += [f"clip {i}: you did not look_shot this shot; look at it before you keep it"
                      for i, o in enumerate(self.owners)
                      if o and o[2] in by_id and not was_looked(by_id[o[2]], self.looked)]
        self.ideals = (json.loads(Path(self.laid["assembly"]).read_text(encoding="utf-8")).get("holds")
                       if self.holds else None)
        # Every wish is scaled by one factor; the first given hold shows it.
        scale = (next((self.ideals[i] / h for i, h in enumerate(self.holds or []) if h is not None), 1.0)
                 if self.ideals else 1.0)
        if abs(scale - 1) > 0.01:
            notes.append(f"holds add up to {self.duration / scale:.1f} s for {self.duration:g} s of music; "
                         f"each was scaled by {scale:.2f}")
        if self.earlier:
            notes = seam_notes(self.clips, self.earlier) + notes
        self.notes = notes

    def _write_problems(self):
        """Collect what must be fixed: bad joins, clips outside the chapter and needs without a shot."""
        if self.earlier:
            self.problems += seam_problems(self.clips, self.earlier)
        outside = off_plan(self.clips, self.chapter["source"])
        self.range_indices = list(range(len(self.problems), len(self.problems) + len(outside)))
        self.problems += outside
        # The agent's own plan is what the cut is checked against: an idea left without a shot is named.
        self.problems += [f'need {k} ("{text}") has no shot; add one or change the plan with plan_song'
                          for k, text in enumerate(self.planned_needs) if k not in self.needs]
        if self.final:
            self.problems += ending_problems(self.needs, self.planned_needs)
        self.clip_needs = [self.needs[o[3]] if o and o[3] is not None else None for o in self.owners]

    def _attach_ramps(self):
        """Add speed ramps last, once every clip has its final source range."""
        from clipflow.editing.cut.speed_policy import attach_ramp

        with _refusing():
            for i, curve in self.curves.items():
                if any(voice_overlap(self.clips[i], v) > 0 for v in self.voices):
                    self.notes.append(f"clip {i}: verify no visible speech over retimed dialogue")
                self.clips[i] = attach_ramp(self.clips[i], curve)

    def _with_own_lines(self) -> Optional[Dict[str, Any]]:
        """Return a version whose silent talking clips speak their own lines, if it adds no problem."""
        if not self.own_lines or not self.offers:
            return None

        def again(added, name):
            output = Path(self.output)
            return replace(self, output=output.with_name(f"{output.stem}-{name}.mp4"),
                           lines=[*(self.lines or []), *added], own_lines=False, retiming=None).run()

        tries = [self.offers] + ([[line] for line in self.offers] if len(self.offers) > 1 else [])
        chosen: List[dict] = []
        for k, added in enumerate(tries):
            added = [*chosen, *added] if k else added
            voiced = again(added, "voiced" if not k else f"voiced{k}")
            warnings = {item["message"] for item in voiced.get("dialogue_diagnostics", [])}
            if not (set(voiced["problems"]) - set(self.problems) or warnings - set(self.findings)):
                chosen, best = added, voiced
                if not k:
                    break
        if not chosen:
            return None
        texts = {v["at_clip"]: v["text"] for v in best["voices"] if "at_clip" in v}
        best["notes"] = [f'clip {line["at_clip"]} talked with no voice; it now speaks its own line '
                         f'{line["segments"][0]} ("{texts.get(line["at_clip"], "")}"), whole. If the edit gets '
                         "too talky, pick a quiet shot or trim it to its quiet part" for line in chosen] + best["notes"]
        return best
