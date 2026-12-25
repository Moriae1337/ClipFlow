"""Tools for an agent that edits by itself: look at the source, try a cut, read its problems."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

from clipflow.core.contracts.retiming import preview_frame
from clipflow.core.contracts.sound.speech import MOSTLY_SPEECH
from clipflow.core.files import write_json_atomic
from clipflow.editing.cut.cut_notes import (
    ending_problems,
    holds_problem,
    overrun_notes,
    picked_sheets,
    quiet_shift,
    scene_notes,
    seam_notes,
    seam_problems,
    source_used,
    still_under_loud,
    voice_overlap,
    was_looked,
)
from clipflow.editing.cut.song_plan import off_plan
from clipflow.editing.dialogue import speech_review
from clipflow.editing.dialogue.line_placement import (
    clear_edges,
    cut_findings,
    in_sync,
    line_spans,
    order_notes,
    place_lines,
)
from clipflow.editing.dialogue.speech_review import cut_artifact, requires_isolation_review
from clipflow.editing.review.source_look import (
    MUTED_NOTE,
    MUTED_SHARE,
    SHOT_ID_CHARS,
    cut_sheets,
    load_transcript,
    manual_audio,
    muted_share,
    muted_spans,
    muted_text,
    shot_frame_times,
    source_speech,
    transcript_snapshot,
)
from clipflow.source.dialogue.transcript_search import source_speech_fraction

PathLike = Union[Path, str]


def try_cut(
    video: PathLike,
    shots: Optional[List[str]],
    audio: PathLike,
    output: PathLike,
    *,
    music_start: float,
    duration: float,
    catalog: PathLike,
    music: Optional[PathLike] = None,
    lines: Optional[List[dict]] = None,
    previous: Optional[List[PathLike]] = None,
    chapter: Optional[dict],
    needs: Optional[List[int]] = None,
    trims: Optional[List[Optional[List[float]]]] = None,
    holds: Optional[List[Optional[float]]] = None,
    looked: Optional[dict] = None,
    own_lines: bool = False,
    events: Optional[List[dict]] = None,
    speeds: Optional[List[Optional[float]]] = None,
    ramps: Optional[List[dict]] = None,
    include_words: bool = False,
    auto_shift: bool = False,
    cut_times: Optional[List[Optional[float]]] = None,
    retiming: Optional[List[dict]] = None,
) -> Dict[str, Any]:
    """Lay the agent's shots on the beats, start its lines on their clips, and report problems plus sheets.

    A cut that cannot be timed is reported in `problems`, not raised, so the agent can fix it.

    Args:
        output: New `.mp4` path; the assembly, plan, timing and `.voices.json` are written next to it.
        include_words: Return preview-clock words and save them beside the selected plan only.
        lines: Select `find_lines` segments and either `at_clip` or `at_music` in original song seconds.
        previous: Plans of the song's earlier chapters, in order; repeats and the join are checked.
        chapter: This cut's plan_song chapter with the plan's `brief` and `plan_status`; `None` or a
            plan with problems refuses the cut. A `final` chapter's last shot must show its last need.
        shots: Shot ids in edit order; `None` takes the chapter's moments, with their trims and lines unless
            `trims` or `lines` are given.
        needs: Index of the chapter need each shot shows, one per shot; `.chapter.json` keeps them per clip.
        looked: What look_shot showed, as for `plan_song`; clips of shots never looked at get a note.
        trims: Per shot `None` or `[in, out]` source seconds to keep; clips, and their later moves to a
            quiet piece or a line's mouth, stay inside it.
        holds: Per shot `None` or desired seconds on screen; soft, scaled to `duration` when they do not
            add up, and each clip shows the `wanted` hold next to its real one.
        retiming: Sparse overrides in shot order. Omitted clips play at 1x.
        ramps: Optional per-clip entry and exit multipliers of the mean speed.
        speeds: Override planned multipliers in shot order. Clip-bound source dialogue restores normal speed.
        events: One optional source event per clip, targeted in original song seconds. Each aligned clip
            reports its predicted chapter preview frame and signed offset in milliseconds.
        cut_times: Fixed song seconds between consecutive shots, with None for free cuts.
        auto_shift: Allow shifts within the trim to avoid unvoiced speech and edge cuts.
        own_lines: Opt into adding whole lines for unvoiced speech when no new problems arise. The voiced
            attempt is written as a `-voiced` sibling of `output`.

    Returns:
        `status` ("ok" or "problems"), `brief`, `story`, `problems`, `notes` (source order jumps;
        they do not block apply_cut), `plan`, `clips` (each with its `need`), `voices`,
        `source_used` and `sheets`.
    """
    result = _CutAttempt(
        video, shots, audio, output, music_start=music_start, duration=duration, catalog=catalog,
        music=music, lines=lines, previous=previous, chapter=chapter, needs=needs, trims=trims,
        holds=holds, looked=looked, own_lines=own_lines, events=events, speeds=speeds, ramps=ramps, retiming=retiming,
        auto_shift=auto_shift, cut_times=cut_times, word_snapshot={} if include_words else None,
    ).run()
    if include_words and result["plan"]:
        plan = Path(result["plan"])
        path = cut_artifact(plan, ".words.json")
        payload = {k: result[k] for k in ("plan", "transcript_id", "word_time_basis", "voices")}
        write_json_atomic(path, payload, ensure_ascii=False, overwrite=False)
        result["words_path"] = str(path)
    return result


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


@dataclass
class _CutAttempt:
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

    evidence: Optional[_Evidence] = field(default=None, init=False)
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
        self._save()
        return self._with_own_lines() or self._report()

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

    def _read_evidence(self) -> _Evidence:
        """Resolve dialogue and kept source ranges together for timing and review."""
        from clipflow.editing.cut.free_cut import resolve_shot_ids, trim_range
        from clipflow.source.catalog.catalog_cache import fingerprint_source
        from clipflow.source.catalog.catalog_store import SourceCatalog
        from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

        lines, trims = self.lines, self.trims
        source_id = fingerprint_source(self.video)
        with SourceCatalog(Path(self.catalog)) as database:
            pinned = [row["transcript_id"] for row in lines or [] if isinstance(row, dict) and "transcript_id" in row]
            if self.word_snapshot is None and not pinned:
                speech = source_speech(database, source_id)
                transcript = load_transcript(database, source_id)
            else:
                from clipflow.editing.dialogue.dialogue_timing import spoken_spans

                shared = self.word_snapshot if self.word_snapshot is not None else {}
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
            transcript = manual_audio(self.video, lines)
        spans = line_spans(transcript, lines) if lines else []
        picked = resolve_shot_ids(snapshot, self.shots, allow_repeats=True) if snapshot else []
        if trims is not None and len(trims) != len(self.shots):
            raise ValueError(f"give trims: one [in, out] or null per shot; got {len(trims)} for {len(self.shots)} shots")
        kept = [trim_range(s, trims[i] if trims else None) for i, s in enumerate(picked)]
        return _Evidence(speech, transcript, snapshot, spans, picked, kept)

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
                self.evidence = self._read_evidence()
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
            self.evidence = self.evidence or self._read_evidence()
        self.plan_path = Path(self.laid["plan"])
        self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        self.owners = [self._owner(clip) for clip in self.plan["clips"]]

    def _untimed(self, error) -> _Refused:
        """Explain a timing failure with pictures of the shots and any malformed line."""
        # 10 of 18 tries failed with a bare timing error and no picture to fix it from.
        problems = [getattr(error, "diagnosis", None) or str(error)]
        sheets = picked_sheets(self.video, self.shots, self.catalog)
        if self.lines and self.evidence is None:
            # Name a malformed line now, not after every timing problem is solved.
            try:
                self._read_evidence()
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

    def _save(self):
        """Write the final plan with its voices, check result and chapter beside the output."""
        output = Path(self.output)
        if self.voices or self.fixed or self.aligned or self.curves:
            # Keep the final source ranges after event placement and dialogue checks.
            write_json_atomic(self.plan_path, dict(self.plan, clips=self.clips), ensure_ascii=False)
        if self.voices:
            write_json_atomic(output.with_suffix(".voices.json"), dict(voices=self.voices), ensure_ascii=False,
                              overwrite=False)
        write_json_atomic(output.with_suffix(".check.json"),
                          dict(status="problems" if self.problems else "ok", problems=self.problems,
                               range_indices=self.range_indices, dialogue_diagnostics=self.diagnostics),
                          overwrite=False)
        write_json_atomic(output.with_suffix(".chapter.json"),
                          dict(brief=self.brief, story=self.story, needs=self.planned_needs,
                               clip_needs=self.clip_needs, final=self.final, saws=[m["saw"] for m in self.moments],
                               **({"events": list(self.aligned.values())} if self.aligned else {})),
                          ensure_ascii=False, overwrite=False)

    def _with_own_lines(self) -> Optional[Dict[str, Any]]:
        """Return a version whose silent talking clips speak their own lines, if it adds no problem."""
        if not self.own_lines or not self.offers:
            return None

        def again(added, name):
            output = Path(self.output)
            return replace(self, output=output.with_name(f"{output.stem}-{name}.mp4"),
                           lines=[*(self.lines or []), *added], own_lines=False, retiming=None).run()

        tries = [self.offers] + ([[line] for line in self.offers] if len(self.offers) > 1 else [])
        chosen = []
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
        texts = {v["at_clip"]: v["text"] for v in voiced_lines(best)}
        best["notes"] = [f'clip {line["at_clip"]} talked with no voice; it now speaks its own line '
                         f'{line["segments"][0]} ("{texts.get(line["at_clip"], "")}"), whole. If the edit gets '
                         "too talky, pick a quiet shot or trim it to its quiet part" for line in chosen] + best["notes"]
        return best

    def _report(self) -> Dict[str, Any]:
        """Describe the finished cut to the agent."""
        clips, voices = self.clips, self.voices
        sheets = cut_sheets([(c["asset_path"], c["source_start"], c["source_end"]) for c in clips])
        listed_voices = list_voices(voices)
        extra = dict(dialogue_diagnostics=self.diagnostics) if self.diagnostics else {}
        slow = [i for i, clip in enumerate(clips)
                if clip.get("speed", 1) < 1 and not clip.get("time_map")
                and not any(voice_overlap(clip, voice) > 0 for voice in voices)]
        if slow:
            extra["picture_review"] = {
                "constant_slow_clips": slow,
                "review": "Speed alone uses source frames. If continuous motion stutters, compare interpolation='rife' "
                          "in those try_cut retiming entries. Retain other overrides and check speech and cuts.",
            }
        if voices:
            extra["dialogue_intervals"] = speech_review.intervals(clips, voices)
        if self.cut_times is not None:
            extra["cut_report"] = self._cut_offsets()
        if self.word_snapshot is not None:
            from clipflow.editing.dialogue.dialogue_timing import caption_words

            extra.update(word_time_basis="preview_seconds", transcript_id=self.word_snapshot["revision"])
            if voices:
                origin = self.plan.get("music_start", self.music_start)
                stop = self.plan.get("music_end", origin + self.duration)
                timings = caption_words(self.evidence.transcript, self.lines, voices, origin, stop)
                for index, row in enumerate(listed_voices):
                    row.update(timings[index])
        # Chapter 3 spent the story's ending and chapter 4 went back 221 s; show how far the song got.
        end = max((s["candidate"]["source_end"] for s in self.evidence.shots), default=0.0)
        return dict(status="problems" if self.problems else "ok", brief=self.brief, story=self.story,
                    problems=self.problems, notes=self.notes, fixed=self.fixed, plan=str(self.plan_path),
                    clips=self._listed_clips(), voices=listed_voices,
                    source_used=source_used(clips, self.earlier, end), sheets=sheets, **extra)

    def _listed_clips(self) -> List[dict]:
        """List each clip with its shot, times, speed, need and what it shows."""
        starts = {v["at_clip"]: v["line"] for v in self.voices}
        speech, rows = self.evidence.speech, []
        for i, (clip, owner, need) in enumerate(zip(self.clips, self.owners, self.clip_needs)):
            row = dict(scene=i, shot=owner[2][:SHOT_ID_CHARS] if owner else None)
            if self.speeds is not None or self.ramps:
                row.update(requested_speed=self.requested[i], speed=self.rates[i])
            if i in self.curves:
                row["ramp"] = self.curves[i].model_dump()
            row.update(
                at=[round(clip["timeline_start"], 2), round(clip["timeline_end"], 2)],
                source=[round(clip["source_start"], 2), round(clip["source_end"], 2)],
                speech=source_speech_fraction(clip["source_start"], clip["source_end"], speech) if speech else None,
                need=self.planned_needs[need] if need is not None else None)
            if need is not None and need < len(self.moments):
                row["saw"] = self.moments[need]["saw"]
            if self.ideals and owner and owner[3] is not None:
                row["wanted"] = self.ideals[owner[3]]
            if i in self.aligned:
                row["event"] = self.aligned[i]
            if i in starts:
                row["line_starts"] = starts[i]
            rows.append(row)
        return rows

    def _cut_offsets(self) -> List[dict]:
        """Compare each requested cut time with the preview frame it landed on."""
        fps, origin, cuts = self.timing["timing"]["fps"], self.plan["music_start"], []
        for i, target in enumerate(self.cut_times):
            if target is None:
                continue
            at = self.clips[i]["timeline_end"]
            frame = preview_frame(at, origin, fps)
            preview = origin + frame / fps
            cuts.append(dict(after_clip=i, requested_song_time=target, timeline_time=at,
                             preview_frame=frame, fps=fps, preview_song_time=round(preview, 6),
                             offset_ms=round((preview - target) * 1000, 3)))
        return cuts


def list_voices(voices: List[dict]) -> List[dict]:
    """Include exact song and source times alongside legacy display values."""
    listed = []
    for v in voices:
        row = dict(line=v["line"], text=v["text"], at=v["at"] if "at_music" in v else round(v["at"], 2),
                   duration=round(v["duration"], 2), at_clip=v["at_clip"], source_start=v["source_start"],
                   source_end=v["source_end"], song_start=v["at"], song_end=v["at"] + v["duration"])
        row.update({key: v[key] for key in ("at_music", "offset", "relative_clip", "gain", "duck_db", "audio", "word_sync")
                    if key in v})
        listed.append(row)
    return listed


def voiced_lines(result: dict) -> List[dict]:
    """Return a try_cut result's placed voices with their clips."""
    return [v for v in result.get("voices", []) if "at_clip" in v]


FITS_NEED = ("yes", "partly", "no")


def look_marker(plan: Path) -> Path:
    """Return the file that keeps check_cut's progress: the clip on screen and the answers so far."""
    return cut_artifact(plan, ".looked.json")


def clip_sheet(clip: dict, k: int) -> List[bytes]:
    """Return one large row of a clip's start, middle and end frame, headed "clip k START" and so on."""
    from clipflow.source.scenes.cards import create_timed_frame_sheets

    a, b = clip["source_start"], clip["source_end"]
    edge = min(0.05, (b - a) / 4)
    marks = (("START", a + edge), ("MIDDLE", (a + b) / 2), ("END", b - edge))
    if clip.get("time_map"):
        from clipflow.core.contracts.plan import TimelineClip

        item = TimelineClip.model_validate(clip)
        frames = item.time_map.sample_frames(max(1, round(item.clip_duration * 30)))
        marks = (("START", frames[0]), ("MIDDLE", frames[len(frames) // 2]), ("END", frames[-1]))
    return create_timed_frame_sheets(clip["asset_path"], [t for _, t in marks], column_width=512, columns=3,
                                     per_sheet=3, labels=[f"clip {k} {name}" for name, _ in marks])


def voiced_clips(plan: Path) -> Dict[int, int]:
    """Map each clip of a tried cut that a line plays over to that line's index, from `.voices.json`."""
    path = cut_artifact(plan, ".voices.json")
    if not path.is_file():
        return {}
    clips = json.loads(plan.read_text(encoding="utf-8"))["clips"]
    voiced = {}
    for voice in json.loads(path.read_text(encoding="utf-8"))["voices"]:
        a, b = voice["at"], voice["at"] + voice["duration"]
        for k, clip in enumerate(clips):
            if min(b, clip["timeline_end"]) > max(a, clip["timeline_start"]):
                voiced.setdefault(k, voice["line"])
    return voiced


def cut_chapter(plan: Path) -> Optional[dict]:
    """Return the plan chapter a try_cut plan was cut for (`brief`, `story`, `needs`, `clip_needs`, `saws`).

    `None` for a cut made before plans were required.
    """
    path = cut_artifact(plan, ".chapter.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def bad_frame(answer: dict) -> bool:
    """Say whether a clip answer names a bad frame rather than "none"."""
    return answer.get("bad", "none").strip(" .").lower() not in ("none", "no", "")


class _ClipCheck:
    """The clip-by-clip review of one tried cut, with its progress kept beside the plan."""

    def __init__(self, plan: Path, sheets: bool):
        self.plan, self.sheets = plan, sheets
        self.clips = json.loads(plan.read_text(encoding="utf-8"))["clips"]
        self.chapter = chapter = cut_chapter(plan) or {}
        self.clip_needs = chapter.get("clip_needs") or [None] * len(self.clips)
        self.saws, self.needs = chapter.get("saws") or [], chapter.get("needs") or []
        self.voiced = voiced_clips(plan)
        self.marker = look_marker(plan)
        self.revision = speech_review.revision(plan, self.clips)
        self.voices = speech_review.read(plan, ".voices.json").get("voices", [])
        self.state = self._saved_progress()
        self.problems: List[str] = []

    def _saved_progress(self) -> Optional[dict]:
        """Read earlier answers, or nothing when they are finished, outdated or about another cut."""
        state = json.loads(self.marker.read_text(encoding="utf-8")) if self.marker.is_file() else None
        if state and (state.get("revision") != self.revision or state["shown"] >= len(self.clips)
                      or any("isolation" not in row for row in state["answers"].values())):
            return None
        return state

    def need(self, k: int) -> Optional[int]:
        """Return the index of the need clip `k` was picked for."""
        return self.clip_needs[k] if k < len(self.clip_needs) else None

    def show(self, k: int) -> Dict[str, Any]:
        """Show clip `k` and ask about it, repeating what was wrong with the last answer."""
        from clipflow.editing.review.video_inspection import clip_review

        write_json_atomic(self.marker, dict(shown=k, answers=(self.state or {}).get("answers", {}),
                                            revision=self.revision))
        write_json_atomic(cut_artifact(self.plan, ".seen.json"), dict(problems=["speech review in progress"]))
        n, saws, needs = self.need(k), self.saws, self.needs
        planned = saws[n] if n is not None and n < len(saws) else needs[n] if n is not None and n < len(needs) else None
        placed = [v for v in self.voices if voice_overlap(self.clips[k], v) > 0]
        return dict(status="look", clip=k, clips=len(self.clips), planned=planned, line=self.voiced.get(k),
                    ask=self._question(k, planned, placed), picture=self.clips[k], voices=placed,
                    problems=self.problems, brief=self.chapter.get("brief"), story=self.chapter.get("story"),
                    picture_review=clip_review(self.clips[k], k, k in self.voiced),
                    sheets=clip_sheet(self.clips[k], k) if self.sheets else [])

    def _question(self, k: int, planned: Optional[str], placed: List[dict]) -> str:
        count, has_need = len(self.clips), self.need(k) is not None
        ask = (f"clip {k} of {count}" + (f": you planned it as \"{planned}\"" if planned else "")
               + ". What do its FIRST and its LAST frame show: who is in frame, close/medium/wide, a face or a back?"
               + (f" Line {self.voiced[k]} plays over it: who is seen while it plays?" if k in self.voiced else "")
               + (" fits: does it show its need, yes, partly or no?" if has_need else "")
               + " bad: is any frame washed out, a flash, black, or an object instead of a person? Say what, or none."
               + " Add keep=\"why this frame\" only when that frame is deliberate."
               + " Answer with answer={first, last" + (", fits" if has_need else "") + ", bad, speech}."
               + (f" After viewing clips {k} to {count - 1} (inspect_media frames takes many times), send them together as answer=[{{clip, ...}}]."
                  if k + 1 < count else ""))
        ask += " " + speech_review.ASK
        if placed:
            ask += (f' Listen to each original line, including offscreen speech. Add isolation={{"{placed[0]["line"]}":'
                    '"clean"} with one entry per line ID in voices. Use clean only for clear originals, '
                    'noisy for distracting background, compared after listening to the same original and isolated '
                    'passage (try separate_audio and listen_audio), or unknown if unable to listen. '
                    'Noisy or unknown lines need further review. Keep the clearer version.')
        return ask

    def take(self, answer: dict) -> Dict[str, Any]:
        """Record the answer about the clip on screen, then show the next clip or finish."""
        k = self.state["shown"]
        n = self.need(k)
        row = dict(clip=k, first=str(answer.get("first", "")).strip(), last=str(answer.get("last", "")).strip(),
                   bad=str(answer.get("bad", "")).strip(), speech=answer.get("speech"))
        fits = str(answer.get("fits", ""))
        keep = str(answer.get("keep") or "").strip()
        speech = row["speech"]
        issue = speech_review.problem(self.clips[k], self.voices, speech)
        if issue and (speech in speech_review.FAILURES or (isinstance(speech, list) and speech)):
            rejected = dict(status="rejected", problems=[f"clip {k}: {issue}"], clip=k, speech=speech,
                            next="replace voices with revise_dialogue or change picture with try_cut")
            write_json_atomic(cut_artifact(self.plan, ".seen.json"), rejected)
            return rejected
        keep = keep if bad_frame({"bad": row["bad"]}) else ""
        problem = self._missing_detail(row, fits, issue) or self._repeated_reason(k, keep, row["bad"])
        if problem:
            self.problems.append(f"clip {k}: {problem}")
            return self.show(k)
        row["isolation"] = self._isolation(k, answer.get("isolation"))
        if self.problems:
            return self.show(k)
        self.state["answers"][str(k)] = dict(row, **({"fits": fits} if n is not None else {}),
                                             **({"keep": keep} if keep else {}))
        return self.show(k + 1) if k + 1 < len(self.clips) else self._finish()

    def _missing_detail(self, row: dict, fits: str, issue: Optional[str]) -> Optional[str]:
        """Name the first detail an answer still needs."""
        n = self.need(row["clip"])
        if not row["first"] or not row["last"]:
            return "write what its first and its last frame show"
        if not row["bad"]:
            return "write bad: a washed-out, flash or black frame, or an object instead of a person, or none"
        if n is not None and fits not in FITS_NEED:
            return f'say whether it shows its need "{self.needs[n]}": fits yes, partly or no'
        return issue

    def _repeated_reason(self, k: int, keep: str, bad: str) -> Optional[str]:
        # One sentence sent as keep for all 24 clips would have passed any bad frame.
        same = [i for i, item in self.state["answers"].items()
                if keep and int(i) != k and item.get("keep", "").lower() == keep.lower()]
        return f"keep repeats clip {same[0]}'s reason; say why this clip's {bad} stays, or trim it off" if same else None

    def _isolation(self, k: int, reported) -> Dict[str, str]:
        """Collect how clean each line over clip `k` sounds, noting lines that still need a listen."""
        isolation = {}
        for voice in self.voices:
            if voice_overlap(self.clips[k], voice) <= 0:
                continue
            line = str(voice["line"])
            status = reported.get(line) if isinstance(reported, dict) else None
            if status not in ("clean", "noisy", "compared"):
                self.problems.append(f"clip {k}, line {line}: listen and report isolation for this line")
            elif requires_isolation_review(has_dialogue=True, has_background_noise=status != "clean",
                                           isolation_compared=status == "compared"):
                self.problems.append(f"clip {k}, line {line}: compare the original and isolated dialogue before accepting this clip")
            else:
                isolation[line] = status
        return isolation

    def _finish(self) -> Dict[str, Any]:
        """Judge the whole cut from its answers and save the finished check."""
        count, answers, chapter, problems = len(self.clips), self.state["answers"], self.chapter, self.problems
        seen = [answers[str(i)] for i in range(count) if str(i) in answers]
        for item in seen:
            if item.get("fits") in ("partly", "no"):
                i = item["clip"]
                ends = " ends the edit and" if chapter.get("final") and i == count - 1 else ""
                problems.append(f'clip {i}{ends} should show "{self.needs[self.clip_needs[i]]}" but shows {item["first"]} ... '
                                f"{item['last']}; pick a shot that does, or change the plan with plan_song")
            # A washed-out frame and a closed gate passed as fits yes; the agent had seen both.
            # Three edits called 16 deliberate inserts bad and then kept every one, in extra calls.
            if bad_frame(item) and not item.get("keep"):
                problems.append(f"clip {item['clip']} has a bad frame: {item['bad']}; trim it off or pick another shot")
        write_json_atomic(self.marker, dict(shown=count, answers=answers), ensure_ascii=False)
        result = dict(status="problems" if problems else "ok", problems=problems, brief=chapter.get("brief"),
                      story=chapter.get("story"))
        if not problems:
            # An ok with no next step read as the end; two runs stopped before rendering.
            result["next"] = NEXT_RENDER
        write_json_atomic(cut_artifact(self.plan, ".seen.json"),
                          dict(result, seen=seen, speech_revision=self.revision), ensure_ascii=False)
        return dict(result, seen=seen)


def check_cut(plan: PathLike, answer: Optional[dict] = None, *, sheets: bool = True) -> Dict[str, Any]:
    """Show a tried cut one clip at a time; each answer is about the clip just shown, then the next one shows.

    Shown 4 clips per sheet with 8 questions, the agent answered in 4 s from the lines' text
    and called a back, a white flash and a ceiling "face"; asked about one frame next to it, it was right.

    Args:
        plan: The `.edit_plan.json` try_cut returned; `.looked.json` keeps the progress and `.seen.json`
            the finished check.
        answer: `{first, last, fits, bad, speech}` plus `isolation` keyed by line ID for placed voices,
            for a clip with a planned need whether it shows it ("yes", "partly" or "no"), and a bad frame or
            "none". `keep` says why a bad frame is deliberate, so it is no problem; two clips cannot share a
            reason. `None` shows the clip on screen again, or clip 0 at the start.
        sheets: Draw the next clip's frames.

    Returns:
        While clips are left: `status` "look", `clip`, `clips`, `planned` (the moment's saw or need),
        `line`, `ask`, `problems` with the last answer and `sheets`. After the last clip: `status`
        ("ok" or "problems"), `problems`, `seen`, `brief`, `story` and, when ok, `next`.
    """
    check = _ClipCheck(Path(plan), sheets)
    if answer is not None and check.state is not None:
        return check.take(answer)
    if answer is not None:
        check.problems.append("answer the clip check_cut shows: start with only the plan")
    check.state = check.state or dict(shown=0, answers={})
    return check.show(check.state["shown"])


def check_clips(plan: PathLike, answers: List[dict]) -> Dict[str, Any]:
    """Record consecutive clip answers and stop at the first one that is not accepted.

    Args:
        answers: `check_cut` answers, each with the `clip` it is about, from the clip on screen onwards.

    Returns:
        The last `check_cut` result, with frames only for a clip that still needs an answer.

    Raises:
        ValueError: An answer is about another clip than the one that is next.
    """
    plan = Path(plan)
    if not answers:
        raise ValueError("answer list is empty")
    marker = look_marker(plan)
    expected = json.loads(marker.read_text(encoding="utf-8"))["shown"] if marker.is_file() else 0
    if [answer.get("clip") for answer in answers] != list(range(expected, expected + len(answers))):
        raise ValueError(f"answers must name consecutive clips starting at clip {expected}")
    if not marker.is_file():
        check_cut(plan, sheets=False)
    for answer in answers:
        result = check_cut(plan, answer, sheets=False)
        if result["status"] != "look" or result["problems"]:
            break
    if result["status"] == "look":
        result["sheets"] = check_cut(plan)["sheets"]
    return result


NEXT_RENDER = ("apply_cut this plan, call apply_cut again every ~20 s until state is done, then look_final: "
               "the edit is not finished until you looked at it")
FINAL_LOOK_SECONDS = 0.3  # frames this far either side of a cut, and after a line starts
FINAL_ASK = ("for each line, what the viewer sees as it starts; the worst cut and why; redo: true if you will "
             "change the cut, or keep: why it stays. Answer with answer={lines, worst, redo, keep}.")


def final_marks(final_plan: dict) -> List[Tuple[float, str]]:
    """Mark cuts and line starts in preview seconds, sampling the shot when neither exists."""
    clips = final_plan["clips"]
    origin, end = clips[0]["timeline_start"], clips[-1]["timeline_end"]
    marks = []
    for i, clip in enumerate(clips[:-1]):
        t = clip["timeline_end"] - origin
        marks += [(t - FINAL_LOOK_SECONDS, f"cut {i}|{i + 1} before"), (t + FINAL_LOOK_SECONDS, f"cut {i}|{i + 1} after")]
    for j, line in enumerate(final_plan.get("dialogue_overlays") or []):
        marks.append((line["timeline_start"] - origin + FINAL_LOOK_SECONDS, f"line {j} starts"))
    length = end - origin
    if not marks:
        labels = ("start", "middle", "end")
        return list(zip(shot_frame_times(0.0, length, len(labels)), labels))
    return sorted((min(max(t, 0.0), length - 0.05), label) for t, label in marks)


def look_final(final_plan: PathLike, video: PathLike, answer: Optional[dict] = None, *,
               expected_speech: Optional[List[str]] = None) -> Dict[str, Any]:
    """Show frames of a rendered edit around every cut and at every line's start, and record what was seen.

    The rendered video, not the plan, is what the viewer gets: VIVID-style review of the output.

    Args:
        final_plan: The `.final.edit_plan.json` apply_cut wrote; `.final.look.json` keeps the answer.
        video: The rendered video.
        answer: Include one speech verdict per clip in playback order before accepting the render.

    Returns:
        "look" for frames, "answer" for missing details, "rejected" for speech conflicts, or "done" with the
        recorded answer and explicit acceptance state.
    """
    from clipflow.source.scenes.cards import create_timed_frame_sheets

    final_plan = Path(final_plan)
    record = cut_artifact(final_plan, ".look.json")
    data = json.loads(final_plan.read_bytes())
    if answer is not None:
        issue = speech_review.final_problem(data, answer.get("speech"), expected_speech)
        if issue and (not answer.get("redo") or answer.get("speech") is not None):
            rejected = dict(status="rejected", problems=[issue], answer=answer, next="review and revise the cut")
            write_json_atomic(record, rejected)
            return rejected
        # The agent named its worst cut, then kept it with redo false and no reason.
        if str(answer.get("worst", "")).strip() and not answer.get("redo") and not str(answer.get("keep", "")).strip():
            return dict(status="answer", problems=[
                f"you named {answer['worst']} as the worst: fix it (redo: true), or say in keep why it stays"])
        write_json_atomic(record, dict(answer=answer, accepted=not answer.get("redo")), ensure_ascii=False)
        redo = bool(answer.get("redo"))
        return dict(status="done", accepted=not redo, answer=answer, next=(
            "change the moments with plan_song or the cut with try_cut, then check_cut and apply_cut again"
            if redo else "the edit is done"))
    marks = final_marks(data)
    sheets = create_timed_frame_sheets(str(video), [t for t, _ in marks], column_width=384, columns=4, per_sheet=16,
                                       labels=[label for _, label in marks])
    ask = (FINAL_ASK + "\nReview full playback with audio. Return speech per clip in order: "
           "none, synced, silent, wrong_speaker, desync or unknown.")
    origin = data.get("music_start", data["clips"][0]["timeline_start"])
    intervals = [[c["timeline_start"] - origin, c["timeline_end"] - origin] for c in data["clips"]]
    return dict(status="look", marks=[dict(time=round(t, 2), label=label) for t, label in marks],
                picture_review="Check the worst cut at speed. Fix a rushed action in try_cut before grading. "
                               "For distracting changes in brightness or color, compare analyze_color on both sides. "
                               "Use add_adjustment on the preview for a grade, optionally limited by segment_mask. "
                               "Review the resulting composition separately.",
                ask=ask, preview=str(video), preview_intervals=intervals, sheets=sheets)


def voiced_plan(plan: Path, catalog: PathLike) -> Tuple[Any, List[dict], List[str]]:
    """Return a try_cut plan with its lines isolated and placed, its voices and its open problems."""
    from clipflow.core.contracts.plan import DialogueOverlay, EditPlan
    from clipflow.core.contracts.sound.speech import DialogueOption
    from clipflow.editing.dialogue.voice_selection import prepare_assets
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog

    edit = EditPlan.model_validate_json(plan.read_text(encoding="utf-8"))
    voices_path = cut_artifact(plan, ".voices.json")
    voices = json.loads(voices_path.read_text(encoding="utf-8"))["voices"] if voices_path.is_file() else []
    if voices:
        video = edit.clips[0].asset_path
        source_id = fingerprint_source(video)
        with SourceCatalog(Path(catalog)) as database:
            analysis = load_transcript(database, source_id)
        options = [DialogueOption(
            cue_id=f"agent_{source_id[:16]}_{v['source_start']:.9f}_{v['source_end']:.9f}_{v.get('audio', 'isolated')}",
            source_id=source_id,
            text=v["text"], source_start=v["source_start"], source_end=v["source_end"], source_video_path=video,
            source_duration=analysis.duration if analysis is not None else v["source_end"], confidence=1.0,
        ) for v in voices]
        stems = prepare_assets(options, voices, plan.parent)
        edit = edit.model_copy(update={"dialogue_overlays": [
            DialogueOverlay(asset_path=stems[o.cue_id]["asset_path"], source_start=stems[o.cue_id]["source_start"],
                            source_end=stems[o.cue_id]["source_end"], timeline_start=v["at"], gain=v.get("gain", 0.75))
            for v, o in zip(voices, options)]})
        speech_review.check_stems(plan, voices, edit.dialogue_overlays)
    return edit, voices, open_cut_problems(plan)


def _cut_issues(plan: Path) -> List[Tuple[str, bool]]:
    """Pair each open issue with whether it requires a source range change."""
    check_path, seen_path = cut_artifact(plan, ".check.json"), cut_artifact(plan, ".seen.json")
    check = json.loads(check_path.read_text(encoding="utf-8")) if check_path.is_file() else {}
    seen = (json.loads(seen_path.read_text(encoding="utf-8"))["problems"] if seen_path.is_file()
            else ["not checked: call check_cut and answer it clip by clip"])
    problems = check.get("problems", [])
    if "range_indices" in check:
        required = set(check["range_indices"])
    else:
        # Saved checks predating range indices only have the original English diagnostic.
        required = {i for i, text in enumerate(problems) if "outside this chapter's planned range" in text}
    return [(text, i in required) for i, text in enumerate(problems)] + [(text, False) for text in seen]


def open_cut_problems(plan: Path) -> List[str]:
    """Return outstanding timing and review messages in their original order."""
    return [text for text, _ in _cut_issues(plan)]


def unresolved(plans: Sequence[Path], keep: Sequence[dict] = ()) -> List[str]:
    """Return chapter-numbered open problems of plans, minus those kept on purpose with a reason.

    Args:
        keep: `{"chapter", "problem", "why"}` items; `problem` is the exact text and `why` must not be
            empty. A source range violation cannot be waived.
    """
    kept = {(int(k.get("chapter", 0)), k.get("problem")) for k in keep if str(k.get("why", "")).strip()}
    left = []
    for n, plan in enumerate(plans):
        left.extend(f"chapter {n}: {message}" for message in speech_review.blockers(plan))
        for problem, fixed_only in _cut_issues(plan):
            if (n, problem) not in kept or fixed_only:
                left.append(f"chapter {n}: {problem}" + (
                    " (cannot be kept: widen the chapter's source with plan_song)" if fixed_only else ""))
    return left


def _final_paths(plans: List[Path], output_dir: Optional[PathLike]) -> Tuple[Path, Path, Path]:
    """Return where the final video, its plan and the source effects go.

    Raises:
        ValueError: Joined chapters have no output directory.
    """
    if len(plans) == 1:
        target = plans[0] if output_dir is None else Path(output_dir) / plans[0].name
        return (cut_artifact(target, ".final.mp4"), cut_artifact(target, ".final.edit_plan.json"),
                target.parent / "effects")
    if output_dir is None:
        raise ValueError("Joining chapters needs an output directory")
    folder = Path(output_dir)
    return folder / "song.final.mp4", folder / "song.final.edit_plan.json", folder / "effects"


def _join_chapters(voiced: List[Tuple[Any, List[dict], List[str]]]) -> Tuple[Any, List[dict], List[str]]:
    """Join chapters from `voiced_plan` into one edit with its voices and open problems."""
    from clipflow.editing.project.project_join import join_edit_plans, voice_join_problems

    voices = [v for _, chapter_voices, _ in sorted(voiced, key=lambda item: item[0].music_start)
              for v in chapter_voices]
    if len(voiced) == 1:
        return voiced[0][0], voices, list(voiced[0][2])
    edits = [e for e, _, _ in voiced]
    edit = join_edit_plans(edits)
    problems = [f"chapter {k}: {p}" for k, (_, _, found) in enumerate(voiced) for p in found]
    return edit, voices, problems + voice_join_problems(edits)


def _mix_voices(edit, voices: List[dict], duck_db: float) -> Tuple[Any, List[str]]:
    """Set each line's level and music dip, and note lines that stay close to the music."""
    from clipflow.sound.mix.voice_levels import duck_gain, fit_voice_mix

    if not edit.dialogue_overlays:
        return edit, []
    if len(edit.dialogue_overlays) != len(voices):
        raise ValueError("Voice selection count changed while joining chapters")
    edit = edit.model_copy(update={"dialogue_overlays": [
        o.model_copy(update={"music_duck": duck_gain(v.get("duck_db", duck_db))})
        for o, v in zip(edit.dialogue_overlays, voices)]})
    locked = [i for i, v in enumerate(voices) if "gain" in v]
    mix = fit_voice_mix(edit, None if any("duck_db" in v for v in voices) else duck_db,
                        **({"fixed_gains": locked} if locked else {}))
    if mix is None:
        return edit, []
    return edit.model_copy(update={"dialogue_overlays": [
        o.model_copy(update={"gain": g, "music_duck": d})
        for o, g, d in zip(edit.dialogue_overlays, mix["gains"], mix["ducks"])]}), mix["notes"]


def _render_cut(edit, plans: List[Path], voiced, final: Path, video: Optional[dict]) -> Tuple[Path, dict]:
    """Render the preview and review its motion against the events the chapters aimed at."""
    from clipflow.core.contracts.project import ProjectPlan
    from clipflow.editing.review.video_inspection import motion_review
    from clipflow.picture.rendering.renderer import render_preview, render_reviewed_preview

    mapped = any(getattr(c, "time_map", None) is not None for c in edit.clips)
    targets = {}
    if mapped:
        offset = 0
        for path, (part, _, _) in sorted(zip(plans, voiced), key=lambda item: item[1][0].music_start):
            for event in (cut_chapter(path) or {}).get("events", []):
                targets[offset + event["clip"]] = event
            offset += len(part.clips)
    names = dict(width="scale_width", height="scale_height", fps="fps")
    frame = {names[name]: value for name, value in (video or {}).items()}
    # The project default: another rate repeats frames and stops a draft from being compared with its export.
    frame["fps"] = edit.transition_fps or frame.get("fps") or ProjectPlan.model_fields["fps"].default
    with motion_review(edit, frame["fps"], targets=targets) as review_data:
        if mapped:
            preview = render_reviewed_preview(edit, str(final), speech_review.observations(plans), **frame)
        else:
            preview = render_preview(edit, str(final), **frame)
    return Path(preview), review_data


def _add_scene_sound(edit, preview: Path, folder: Path) -> Tuple[Optional[Path], str]:
    """Mix the source's own effects into the preview. A failure keeps the music and voices."""
    import logging
    import subprocess

    from clipflow.sound.bandit import BanditEffectsSeparator
    from clipflow.sound.source_effects import add_source_effects

    try:
        effects = add_source_effects(edit, preview, folder, BanditEffectsSeparator())
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        logging.getLogger(__name__).warning("Source effects skipped: %s", error)
        return None, "failed"
    return effects, "included" if effects is not None else "empty"


def apply_cut(plan: Union[PathLike, List[PathLike]], *, catalog: PathLike, source_effects: bool = True,
              output_dir: Optional[PathLike] = None, duck_db: Optional[float] = None,
              video: Optional[dict] = None) -> Dict[str, Any]:
    """Render tried cuts with their isolated lines and the source's effects; several plans become one song.

    Args:
        plan: The `.edit_plan.json` of a try_cut, or chapter plans in song order; each plan's
            `.voices.json` and `.check.json` sit next to it.
        output_dir: Required for joined songs. A single plan defaults to its own directory.
        duck_db: How far the music dips under each line, 0 to -12 dB; `None` is -4.
        video: Preview `width`, `height` and `fps`; missing ones are 1280, 720 and 30. Transitions keep
            their own rate.

    Returns:
        `preview`, `plan`, `voices`, `source_effects`, `open_problems` from the last tries
        (chapter-numbered when joined), `notes` on lines close to the music, `seconds` per stage and
        `sound_defaults` when lines use the default music dip.

    Raises:
        ValueError: Not a try_cut plan, chapters that do not meet, an existing final video, or a line's voice
            that cannot be isolated.
    """
    import logging
    import time

    from clipflow.sound.mix.voice_levels import DEFAULT_DUCK_DB, duck_gain

    duck_db = DEFAULT_DUCK_DB if duck_db is None else float(duck_db)
    duck_gain(duck_db)  # refuse a bad dip before any work
    plans = [Path(p) for p in plan] if isinstance(plan, (list, tuple)) else [Path(plan)]
    if not plans or any(not p.name.endswith(".edit_plan.json") for p in plans):
        raise ValueError("Give the plan paths that try_cut returned")
    for chapter in plans:
        blocked = speech_review.blockers(chapter)
        if blocked:
            raise ValueError("; ".join(blocked))
    final, final_plan, effects_dir = _final_paths(plans, output_dir)
    if final.exists():
        raise ValueError(f"{final.name} exists; run try_cut again for a new cut")

    # Seconds per stage: live cut-3386 took ~3.5 min in the server against 80 s offline.
    seconds, clock = {}, time.monotonic()
    voiced = [voiced_plan(p, catalog) for p in plans]
    edit, voices, problems = _join_chapters(voiced)
    edit, notes = _mix_voices(edit, voices, duck_db)
    seconds["voices"], clock = round(time.monotonic() - clock, 1), time.monotonic()

    final.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(final_plan, edit.model_dump(mode="json"), ensure_ascii=False, overwrite=False)
    preview, review_data = _render_cut(edit, plans, voiced, final, video)
    seconds["render"], clock = round(time.monotonic() - clock, 1), time.monotonic()

    effects, scene_status = _add_scene_sound(edit, preview, effects_dir) if source_effects else (None, "disabled")
    seconds["effects"] = round(time.monotonic() - clock, 1)
    logging.getLogger(__name__).info("apply_cut seconds: %s", seconds)
    usual = [str(i) for i, v in enumerate(voices) if "duck_db" not in v] if duck_db == DEFAULT_DUCK_DB else []
    if usual:
        review_data = dict(review_data, sound_defaults=(
            f"Music dips {-DEFAULT_DUCK_DB:g} dB under line {', '.join(usual)} by default, not by your choice. Listen, then "
            "keep it, pass duck_db (0 to -12) or shape the music with mix_audio."))
    return dict(preview=str(preview), plan=str(final_plan), voices=[v["text"] for v in voices],
                scene_audio=dict(
                    status=scene_status,
                    path=str(effects) if effects is not None else None,
                    warning="Source effects failed and are missing from the preview."
                    if scene_status == "failed" else None,
                ),
                source_effects=effects is not None, open_problems=problems, notes=notes, seconds=seconds, **review_data)
