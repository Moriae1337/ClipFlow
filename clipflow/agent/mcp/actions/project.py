"""Song and picture cues, spoken lines and the full project render."""

from typing import Optional

from pydantic import StrictInt


def _register_timing(server, jobs, read):
    """Bind music and picture cues."""
    from typing import Literal, Optional

    import anyio

    from clipflow.source.music.placement import PictureTiming

    @server.tool(annotations=read)
    async def music_cues(audio: str, start: float, end: float, adaptive: bool = False,
                         view: Literal["legacy", "context", "summary"] = "legacy",
                         window_seconds: Optional[float] = None,
                         pulse_tolerance_ms: Optional[Literal[20, 40, 80]] = None,
                         music_interpretation_path: Optional[str] = None,
                         picture: Optional[PictureTiming] = None) -> dict:
        """Inspect up to 120 song seconds. Set adaptive for local attack and buildup thresholds.

        Use context for a song-aligned 20 ms grid with neighboring evidence. Points belong
        to [start, end). Pauses retain overlapping bounds. Compare sample within the same
        recording and detector. Thresholds and ranks may change across requests.
        Summary selects one example per type. Optional alternative_at points to another change
        in the same direction, without assuming a repeated section. Context lists close peaks.
        level_trends lists continuous RMS changes (positive delta rises, negative fades).
        These intervals may cross the request and do not imply an impact.
        Band shares are low, middle and high power fractions. Optional window_seconds compares
        placements in summary or context. A full quiet span may overlap a change window.
        Check cuts_preparation and cuts_recovery. Low mid-band power cannot verify speech.
        For up to 30 s, pulse_tolerance_ms also runs look_song (may analyze the whole file).
        Match stereo attacks to beat and onset rows in this range. Null means no unique match.
        Counts cover all attacks, summary gives offsets for the strongest one only.
        Optional music_interpretation_path uses an existing verified workspace cache for this
        audio and range. It flags possible vocal overlap without returning lyrics or running
        a model. Unmarked intervals remain unknown.
        With window_seconds set to the fixed playback duration, pass picture={"peak":11.178}
        to compare song windows without moving the trim. Optional preparation_start and
        reaction_end use the same playback clock. For source seconds supply source_start
        and speed, or time_map alone. Optional accents are measured song times to compare.
        line_seconds searches for a full pause after each accent. Inspect windows.picture
        before choosing a start. Fits is a timing prediction, not a rendered frame check.
        """
        from clipflow.sound.sfx.sound_cues import music_cues as inspect

        return await anyio.to_thread.run_sync(inspect, jobs.workspace, audio, start, end, adaptive,
                                              view, window_seconds, pulse_tolerance_ms,
                                              jobs.look_song if pulse_tolerance_ms is not None else None,
                                              music_interpretation_path, picture)

    @server.tool(annotations=read)
    async def shot_cues(
        video: str, start: float, end: float, mouth: Optional[list[float]] = None, adaptive: bool = False
    ) -> dict:
        """Inspect up to 10 source seconds for motion, possible impacts and interpolation risk.

        For a fleeting action, check its boundaries in inspect_frames before trying render_time_map.
        For a distracting background around a moving subject, check list_masks before segment_mask.
        Optional fixed mouth rectangle [left,top,right,bottom] in 0–1. Activity cannot identify speech.
        Adaptive mode checks shot motion and compares the rectangle with its surroundings.
        """
        from clipflow.sound.sfx.sound_cues import shot_cues as inspect

        return await anyio.to_thread.run_sync(inspect, jobs.workspace, video, start, end, mouth, adaptive)


def _register_dialogue(server, jobs, read, write):
    """Bind source audio, spoken lines and their placement."""
    import anyio

    from clipflow.core.contracts.plan import EditPlan
    from clipflow.editing.dialogue.sync import DialogueBinding

    @server.tool(annotations=write, structured_output=False, meta={
        "clipflow/category": "dialogue",
        "clipflow/related": ["prepare_source", "find_lines", "separate_audio", "mix_audio"],
        "clipflow/examples": [{"video": "scene.mkv"}, {"video": "scene.mkv", "audio_index": 1}],
    })
    async def select_source_audio(video: str, audio_index: Optional[StrictInt] = None,
                                  language: Optional[str] = None, source_id: Optional[str] = None) -> dict:
        """List audio streams before preparation, or create a single-track working video.

        With video alone, inspect zero-based audio_index, language tags, roles and default flags.
        Pass one audio_index or an unambiguous language tag, and source_id to reject a changed file.
        This copies the video stream and encodes selected audio as FLAC. Allow disk space for a copy.
        Reuse the returned video path for prepare_source, dialogue, edits and mixes.
        """
        from clipflow.source.inventory import select_source_audio as select_audio

        return await anyio.to_thread.run_sync(
            lambda: select_audio(jobs.workspace, video, audio_index, language, source_id)
        )

    @server.tool(annotations=read, structured_output=False)
    async def find_lines(video: str, start: float = 0, end: float = 1e9, catalog_path: Optional[str] = None,
                         include_details: bool = False, selections: Optional[list[dict]] = None,
                         inspect_audio: bool = False) -> dict:
        """List the source's spoken lines in a range: line index, spoken time, text and reliable.

        Optional selections measure exact source spans before timing a cut. Use [{"segments":[0,2]}]
        or a single segment with word_range=[first,stop) and optional padding=[before,after] in seconds.
        inspect_audio=true measures 1-4 selections up to 30 seconds each with local Silero VAD.
        delivery reports source-time speech spans, gaps and word levels in the source mix. Verify by ear.
        These estimates do not move words, identify emotion or prove a clean cut.
        Set include_details=true for word timestamps, transcript_id, timing_basis, unreliable_reason and single_line
        (padded source_start, source_end and duration in seconds for that segment alone in try_cut).
        Never add durations for a merged range. Compare transcript_id with try_cut(include_words=true).
        Use line indexes in try_cut lines; reliable=false lines have doubtful timing. A line's own shot may
        show the speaker's back or a wide view: look_shot it before using it, and lay the line over another
        shot of the speaker when that shows them better, best from the same scene and with no one else
        talking there.
        """
        return await anyio.to_thread.run_sync(
            lambda: jobs.find_lines(video, start, end, catalog_path, include_details=include_details,
                                    selections=selections, inspect_audio=inspect_audio)
        )

    @server.tool(annotations=write, structured_output=False)
    async def revise_dialogue(plan: str, lines: list[dict], catalog_path: Optional[str] = None,
                              include_words: bool = False):
        """Replace all voices in a new copy of a single-source try_cut chapter with picture timing locked.

        Use try_cut line fields, including transcript_id with word_sync to place a word at a cue.
        at_music is absolute song time. Here at_clip defaults to offset=0
        and never moves picture or voice for lip sync. Use [] for silence. Example:
        [{"segments":[0],"at_clip":1,"offset":-0.21,"gain":1.2,"duck_db":-8}].
        Returns the new plan, exact placements and review diagnostics. Run check_cut again.
        """
        return await anyio.to_thread.run_sync(lambda: jobs.revise_dialogue(plan, lines, catalog_path, include_words))

    @server.tool(annotations=read)
    async def align_dialogue(plan: EditPlan, bindings: list[DialogueBinding], fps: int,
                             apply: bool = False) -> dict:
        """Check explicit sync anchors and optionally return a revised plan without writing files.

        Each binding has zero-based clip and overlay, stem_origin (video seconds at stem zero),
        optional earliest/latest permitted video seconds and words [[start,end],...] in stem seconds.
        Use ordinary 1x clips only. Review changed shot handles. This cannot infer speaker or mouth motion.
        """
        from clipflow.editing.dialogue.sync import align_dialogue as align

        return await anyio.to_thread.run_sync(align, jobs.workspace, plan, bindings, fps, apply)


def _register_project(server, jobs, write):
    """Bind project renders, review reels and stem separation."""
    from typing import Literal, Optional, Union

    import anyio

    from clipflow.core.contracts.project import ProjectPlan, ReviewPolicy
    from clipflow.core.contracts.sound.audio_timeline import AudioLock
    from clipflow.editing.review.review_reel import ReviewRange

    @server.tool(annotations=write)
    async def render_project(
        plan: Union[ProjectPlan, str],
        render: bool = False,
        start: int = 0,
        end: Optional[int] = None,
        reuse: bool = True,
        qa_policy: Optional[ReviewPolicy] = None,
        audio_lock: Optional[AudioLock] = None,
    ) -> dict:
        """Preflight an editable project. Inspect compatibility before setting render=true.

        Pass an object or workspace JSON path. Start and end are output frames, end exclusive.
        Optional layers stack above the implicit base in project frames. Preflight checks
        sources and masks. Render pins mask versions and ignores layer audio.
        Audio replaces legacy audio. Optional qa_policy changes advisory image thresholds only.
        Pass mix_audio.audio_lock to pin the checked plan and verify the WAV before encoding.
        Repeat it for render=true. The rendered project JSON retains this lock on reopen.
        Order: edit, animation effects, LUT, adjustments, layers, ASS. Reuse independent picture segments.
        """
        from clipflow.agent import edit_defaults
        from clipflow.editing.project.project_render import render_project as make

        plan, notes = await anyio.to_thread.run_sync(edit_defaults.fill_project, jobs.workspace, plan)
        start, end = edit_defaults.output_range(notes, start, end)
        report = await anyio.to_thread.run_sync(
            make, jobs.workspace, plan, render, start, end, reuse, qa_policy, audio_lock
        )
        return dict(report, **notes)

    @server.tool(
        annotations=write,
        meta={
            "clipflow/category": "review",
            "clipflow/related": ["inspect_frames"],
            "clipflow/examples": [
                {
                    "ranges": [
                        {"video": "media/a.mp4", "start": 1, "end": 2.5},
                        {"video": "media/b.mp4", "start": 0, "end": 1.5},
                    ]
                }
            ],
        },
    )
    async def review_reel(
        ranges: list[ReviewRange], height: int = 360, fps: int = 24, reuse: bool = True
    ) -> dict:
        """Create a cached MP4 of ordered video ranges with original audio when present.

        Give video, start, end in source seconds and optional label per range. Use one range for
        a proxy or cut context, several for candidate or version review. Convert reel time t to
        approximate source time start + t - preview_start. Check has_audio before judging sound.
        """
        from clipflow.editing.review.review_reel import review_reel as make

        return await anyio.to_thread.run_sync(make, jobs.workspace, ranges, height, fps, reuse)

    @server.tool(annotations=write)
    async def separate_audio(
        path: str, start: float, end: float, model: Literal["bandit", "demucs", "both"] = "bandit"
    ) -> dict:
        """Separate source seconds into aligned stereo WAVs using local weights.

        BandIt returns speech, effects and music. Demucs returns demucs_vocals.
        Use "both" to run them sequentially. Every mode includes original. Compare the same
        file-relative range with listen_audio, then use the chosen path in mix_audio.
        File zero corresponds to stem_origin in the source.
        """
        from clipflow.sound.sound_timeline import separate_audio as separate

        return await anyio.to_thread.run_sync(separate, jobs.workspace, path, start, end, model)


def register_project(server, jobs, read, write):
    """Bind cues, spoken lines and project renders."""
    _register_timing(server, jobs, read)
    _register_dialogue(server, jobs, read, write)
    _register_project(server, jobs, write)
