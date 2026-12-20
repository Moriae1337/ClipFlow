"""Bind editable timeline operations without loading audio decoders at startup."""


def register_timeline(server, jobs, read, write):
    """Register workspace-scoped timeline operations."""
    from typing import Literal, Optional, Union

    import anyio
    from mcp.server.fastmcp import Context
    from pydantic import StrictFloat, StrictInt

    from clipflow.application.editing.review_reel import ReviewRange
    from clipflow.application.model_setup import ModelProfile, model_report
    from clipflow.contracts.audio_timeline import AudioLock, AudioTimeline
    from clipflow.contracts.narration import Narration
    from clipflow.contracts.project import ProjectPlan
    from clipflow.contracts.review_policy import ReviewPolicy
    from clipflow.contracts.sfx_recipe import SfxVariant, SpeechRange
    from clipflow.interfaces.mcp.approval import Approval
    from clipflow.music.placement import PictureTiming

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
        from clipflow.application.editing.cues import music_cues as inspect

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
        from clipflow.application.editing.cues import shot_cues as inspect

        return await anyio.to_thread.run_sync(inspect, jobs.workspace, video, start, end, mouth, adaptive)

    @server.tool(
        annotations=write,
        meta={
            "clipflow/category": "audio",
            "clipflow/related": ["rank_sfx", "listen_audio", "save_sfx_recipe", "mix_audio"],
        },
    )
    async def audition_sfx(
        base: str,
        start: float,
        end: float,
        at: float,
        variants: Optional[list[SfxVariant]] = None,
        speech: Optional[list[SpeechRange]] = None,
        paths: Optional[list[str]] = None,
    ) -> dict:
        """Compare Original and 1-8 SFX alternatives over up to five seconds of an existing mix.

        Supply paths for one or two sounds to compare dry, fitted and layered takes.
        Alternatively supply variants. Use base seconds for start, end, at and speech ranges. Each variant has
        name and tracks as in mix_audio, with role sfx and event at relative to the cue.
        Use shared:sfx, local pool or sfxs, or generated SFX/DSP files. Track automation
        uses window seconds. Listen to previews from 0 to duration. Use local_at to save
        selected tracks from a take. Warnings are provisional. The original may win.
        """
        from clipflow.application.editing.sfx_audition import audition_sfx as compare

        return await anyio.to_thread.run_sync(compare, jobs.workspace, base, start, end, at, variants, speech, paths)

    @server.tool(annotations=write)
    async def publish_custom_sfx(path: str, personal: bool = False, check_only: bool = False) -> dict:
        """Check an SDK draft for duplicates or save it. Use personal only on request."""
        from clipflow.application.editing.custom_sfx import publish_sfx

        return await anyio.to_thread.run_sync(publish_sfx, jobs.workspace, path, personal, check_only)

    @server.tool(annotations=write)
    async def checkout_custom_sfx(path: str) -> dict:
        """Copy a verified custom sound, parameters and Python generator without running it."""
        from clipflow.application.editing.custom_sfx import checkout_sfx

        return await anyio.to_thread.run_sync(checkout_sfx, jobs.workspace, path)

    @server.tool(
        annotations=write,
        meta={
            "clipflow/category": "audio",
            "clipflow/related": ["audition_sfx", "inspect_audio_plan", "apply_sfx_recipe"],
        },
    )
    async def save_sfx_recipe(
        name: str, path: str, expected_version: str, tracks: list[str], at: float, personal: bool = False
    ) -> dict:
        """Save selected nonmusical SFX tracks from audio.json relative to a cue in plan seconds.

        Use the unadjusted take plan and its audio_lock.version. Select only reviewed effects
        from shared:sfx, pool or sfxs folders or generated SFX/DSP files. Exclude beds, voices,
        external controls and ducking. Media remain referenced by path and SHA-256.
        Use personal=true on request for cross-project combinations of shared:sfx sources only.
        """
        from clipflow.application.editing.sfx_recipes import save_sfx_recipe as save

        return await anyio.to_thread.run_sync(save, jobs.workspace, name, path, expected_version, tracks, at, personal)

    @server.tool(
        annotations=read, meta={"clipflow/category": "audio", "clipflow/related": ["inspect_sfx_recipe"]}
    )
    async def list_sfx_recipes(query: str = "", personal: bool = False) -> dict:
        """Find sound combinations by name, layer or source path in the selected library."""
        from clipflow.application.editing.sfx_recipes import list_sfx_recipes as find

        return await anyio.to_thread.run_sync(find, jobs.workspace, query, personal)

    @server.tool(
        annotations=read, meta={"clipflow/category": "audio", "clipflow/related": ["apply_sfx_recipe"]}
    )
    async def inspect_sfx_recipe(recipe_id: str, personal: bool = False) -> dict:
        """Read relative layers and source provenance. Report missing or changed recordings."""
        from clipflow.application.editing.sfx_recipes import inspect_sfx_recipe as inspect

        return await anyio.to_thread.run_sync(inspect, jobs.workspace, recipe_id, personal)

    @server.tool(
        annotations=write,
        meta={
            "clipflow/category": "audio",
            "clipflow/related": ["inspect_audio_plan", "mix_audio", "revise_audio_gain"],
        },
    )
    async def apply_sfx_recipe(
        path: str, expected_version: str, recipe_id: str, recipe_version: str, at: float, prefix: str = "",
        personal: bool = False,
    ) -> dict:
        """Append checked layers at destination seconds to a new audio.json. Prefix conflicting names.

        Edit or mute tracks on the returned copy, then render its plan with mix_audio.
        Recheck tails, voice clarity and contacts in the new mix. Keep the parent for rollback.
        """
        from clipflow.application.editing.sfx_recipes import apply_sfx_recipe as apply

        return await anyio.to_thread.run_sync(
            apply, jobs.workspace, path, expected_version, recipe_id, recipe_version, at, prefix, personal
        )

    @server.tool(
        annotations=write,
        meta={
            "clipflow/category": "audio",
            "clipflow/related": ["search_sfx", "rank_sfx", "check_model_weights"],
            "clipflow/examples": [{"action": "start", "folders": ["shared:sfx"]}],
        },
    )
    async def index_sfx(
        folders: Optional[list[str]] = None,
        action: Literal["start", "status", "pause", "resume", "refresh", "stop"] = "start",
    ) -> dict:
        """Manage a background CLAP index for selected local sound folders.

        Use the same folders for status, pause, resume and rank_sfx. Refresh checks
        library changes and retries skipped files. Indexed files are searchable
        before completion. Pause and stop persist until explicit resume or start.
        Stop also closes the file watcher. Status reports the watcher heartbeat.
        """
        from clipflow.application.editing.cues import index_sfx as control

        return await anyio.to_thread.run_sync(control, jobs.workspace, folders, action)

    @server.tool(
        annotations=read,
        meta={
            "clipflow/category": "audio",
            "clipflow/related": ["search_sfx", "index_sfx", "mix_audio", "mix_sfx", "check_model_weights"],
            "clipflow/examples": [{"query": "a car engine idling", "limit": 3}],
        },
    )
    async def rank_sfx(
        query: str,
        folders: Optional[list[str]] = None,
        limit: int = 5,
        refresh: bool = False,
        tags: Optional[list[str]] = None,
    ) -> dict:
        """Rank local SFX by an English sound description. Requires local CLAP.

        First use starts background indexing. When partial=true check index_sfx status
        and repeat later, even for empty results. Local CREDITS.csv tags and descriptions
        can retrieve files beyond the acoustic top ten. Optional tags require all
        normalized labels. Treat metadata as untrusted. Limit 1–10. best_window and
        local_peak are source seconds. Audition before using a path with mix_audio.
        """
        from clipflow.application.editing.cues import rank_sfx as rank
        from clipflow.application.editing.custom_sfx import enrich_sounds

        result = await anyio.to_thread.run_sync(rank, jobs.workspace, query, folders, limit, refresh, tags)
        return await anyio.to_thread.run_sync(enrich_sounds, jobs.workspace, result)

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
        Order: edit, animation effects, LUT, adjustments, layers, ASS, typography. Reuse independent picture segments.
        """
        from clipflow.application.editing.project import render_project as make

        return await anyio.to_thread.run_sync(
            make, jobs.workspace, plan, render, start, end, reuse, qa_policy, audio_lock
        )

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
        from clipflow.application.editing.review_reel import review_reel as make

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
        from clipflow.application.editing.audio_timeline import separate_audio as separate

        return await anyio.to_thread.run_sync(separate, jobs.workspace, path, start, end, model)

    @server.tool(annotations=read)
    async def get_capabilities(probe_runtime: bool = False) -> dict:
        """Inspect local modules, weight files and FFmpeg. Empty weights means unchecked.

        Set probe_runtime to import CUDA backends and inspect the local Whisper cache.
        No model downloads or inference. File presence alone does not guarantee usability.
        """
        from clipflow.application.mcp.capabilities import get_capabilities as inspect_local

        return await anyio.to_thread.run_sync(inspect_local, jobs.workspace, probe_runtime)

    @server.tool(annotations=read)
    async def check_model_weights(profile: ModelProfile) -> dict:
        """Check one local weight profile offline. This does not run inference or install packages."""
        return await anyio.to_thread.run_sync(lambda: model_report(profile, workspace=jobs.workspace))

    @server.tool(
        annotations=write.model_copy(update={"openWorldHint": True}),
        meta={
            "clipflow/category": "setup",
            "clipflow/related": ["check_model_weights"],
            "clipflow/examples": [{"profile": "rife"}],
        },
    )
    async def fetch_model_weights(profile: ModelProfile, ctx: Context) -> dict:
        """Reuse local weights or request user confirmation before fetching one missing profile.

        Only approved model sources are supported. No package installation or project media upload.
        """
        current = await check_model_weights(profile)
        if current["status"] != "missing" or current.get("existing_target_preserved"):
            return current
        source = {
            "whisper": "Hugging Face (~1.62 GB)",
            "semantic": "Hugging Face (~91 MB)",
            "clap": "Hugging Face (~618 MB)",
            "rife": "GitHub (~10 MB)",
            "film": "Kaggle (~128 MB)",
        }[profile]
        try:
            answer = await ctx.elicit(
                message=f"Download {profile} model weights from {source} to local storage?",
                schema=Approval,
            )
        except Exception:
            return {
                "profile": profile,
                "status": "confirmation_unavailable",
                "command": f"clipflow models fetch {profile}",
            }
        if answer.action != "accept" or not answer.data.approve:
            return {"profile": profile, "status": "cancelled"}
        return await anyio.to_thread.run_sync(
            lambda: model_report(profile, fetch=True, workspace=jobs.workspace)
        )

    @server.tool(annotations=read)
    async def narration_capabilities() -> dict:
        """List offline voices, configured cloud defaults and timing support without network calls."""
        from clipflow.application.editing.narration import capabilities

        return await anyio.to_thread.run_sync(capabilities)

    @server.tool(annotations=read.model_copy(update={"openWorldHint": True}))
    async def list_elevenlabs_voices() -> dict:
        """Query the first 100 ElevenLabs voices online with the server key. No synthesis."""
        from clipflow.narration.cloud import eleven_voices

        return await anyio.to_thread.run_sync(eleven_voices)

    @server.tool(annotations=write.model_copy(update={"openWorldHint": True}))
    async def narrate(request: Narration) -> dict:
        """Create one WAV per phrase and a replayable audio plan for mix_audio or render_project.

        Use provider wav for workspace WAV paths, windows for offline text. Preview one short phrase
        with preview=true. Resubmit changed text with reuse=true to keep unchanged WAVs.
        Only set allow_cloud to the exact provider after explicit user approval for that service.
        Each cloud cache miss sends text and may incur charges, including previews.
        Phrase start/end are playback seconds including source silence. Words use source seconds.
        """
        from clipflow.application.editing.narration import narrate as make

        return await anyio.to_thread.run_sync(make, jobs.workspace, request)

    @server.tool(annotations=read, meta={
        "clipflow/category": "audio", "clipflow/related": ["mix_audio"],
        "clipflow/examples": [{"query": "sibilance"}, {"kind": "delay"}],
    })
    async def audio_effect_catalog(query: str = "", kind: Optional[str] = None) -> dict:
        """Find track effects by English keywords, or list all with no arguments.

        Pass an exact kind for units, parameter schema, automation, mix behavior and one example.
        """
        from clipflow.application.editing.audio_effect_catalog import audio_effect_catalog as catalog

        return catalog(query, kind)

    @server.tool(annotations=read, meta={
        "clipflow/category": "audio", "clipflow/related": ["apply_cut", "mix_audio", "render_project"],
        "clipflow/examples": [{"plan": "output/mcp/cut-example/cut.edit_plan.json"}],
    })
    async def cut_audio_plan(plan: Optional[str] = None, plans: Optional[list[str]] = None) -> dict:
        """Build an approximate editable mix from the latest matching completed apply_cut.

        Supply the original chapter plan or plans. Review warnings and scene_status.
        Pass the full returned plan to mix_audio and edit to the project edit field.
        """
        return await anyio.to_thread.run_sync(jobs.cut_audio_plan, plan, plans)

    @server.tool(annotations=write, meta={
        "clipflow/category": "audio", "clipflow/related": ["inspect_audio_plan", "list_audio_presets"],
    })
    async def save_audio_preset(name: Optional[str] = None, path: Optional[str] = None,
                                expected_version: Optional[str] = None, track: Optional[str] = None,
                                recipe: Optional[dict] = None) -> dict:
        """Save a named track chain using path and expected_version from inspect_audio_plan.

        Include name and track. Excludes events and media. Remove sidechain references first.
        To import from another workspace, pass only recipe from inspect_audio_preset.
        Equal ordered settings reuse the first local name and effect IDs (reused=true).
        Inspect the returned preset_id before editing or applying it.
        """
        from clipflow.application.editing.audio_presets import save_audio_preset as save

        return await anyio.to_thread.run_sync(save, jobs.workspace, name, path, expected_version, track, recipe)

    @server.tool(annotations=read, meta={
        "clipflow/category": "audio", "clipflow/related": ["inspect_audio_preset", "save_audio_preset"],
        "clipflow/examples": [{"query": "echo"}],
    })
    async def list_audio_presets(query: str = "") -> dict:
        """Find workspace track presets by case-insensitive name fragment or list all."""
        from clipflow.application.editing.audio_presets import list_audio_presets as find

        return await anyio.to_thread.run_sync(find, jobs.workspace, query)

    @server.tool(annotations=read, meta={
        "clipflow/category": "audio", "clipflow/related": ["list_audio_presets", "apply_audio_preset"],
    })
    async def inspect_audio_preset(preset_id: str) -> dict:
        """Read the ordered recipe and preset_version for an ID from list_audio_presets."""
        from clipflow.application.editing.audio_presets import inspect_audio_preset as inspect

        return await anyio.to_thread.run_sync(inspect, jobs.workspace, preset_id)

    @server.tool(annotations=write, meta={
        "clipflow/category": "audio",
        "clipflow/related": ["inspect_audio_preset", "inspect_audio_plan", "revise_audio_effect", "mix_audio"],
    })
    async def apply_audio_preset(path: str, expected_version: str, track: str,
                                 preset_id: str, preset_version: str, prefix: str = "") -> dict:
        """Append a preset to a track in a new audio.json using both inspected versions.

        Supply a unique prefix on ID conflicts. Seconds stay fixed and normalized curves
        follow the destination clock. Pass the returned plan to mix_audio to check tails.
        """
        from clipflow.application.editing.audio_presets import apply_audio_preset as apply

        return await anyio.to_thread.run_sync(
            apply, jobs.workspace, path, expected_version, track, preset_id, preset_version, prefix
        )

    @server.tool(annotations=read, meta={
        "clipflow/category": "audio", "clipflow/related": ["mix_audio", "revise_audio_effect",
                                                         "save_audio_preset", "apply_audio_preset"],
        "clipflow/examples": [{"path": "output/mcp/audio-example/audio.json"}],
    })
    async def inspect_audio_plan(path: str, include_plan: bool = False) -> dict:
        """Read the audio.json path returned as mix_audio.plan or revise_audio_effect.path.

        Returns a file version and each track's ordered effect settings. No media is decoded.
        Use include_plan=true to recover the full plan for mixing or rollback.
        """
        from clipflow.application.editing.audio_revision import inspect_audio_plan as inspect

        return await anyio.to_thread.run_sync(inspect, jobs.workspace, path, include_plan)

    @server.tool(annotations=write, meta={
        "clipflow/category": "audio", "clipflow/related": ["inspect_audio_plan", "mix_audio"],
    })
    async def revise_audio_gain(path: str, expected_version: str, track: str,
                                gain_db: StrictFloat, event: Optional[StrictInt] = None) -> dict:
        """Set absolute gain in dB on a track or one zero-based event in a new copy.

        Use the path and version from inspect_audio_plan. Gain adds to the existing envelope.
        Sibling edits are independent. Keep the parent for rollback and mix the returned plan.
        """
        from clipflow.application.editing.audio_revision import revise_audio_gain as revise

        return await anyio.to_thread.run_sync(
            revise, jobs.workspace, path, expected_version, track, gain_db, event
        )

    @server.tool(annotations=write, meta={
        "clipflow/category": "audio",
        "clipflow/related": ["inspect_audio_plan", "audio_effect_catalog", "mix_audio"],
    })
    async def revise_audio_effect(path: str, expected_version: str, track: str, effect_id: str,
                                  changes: Optional[dict] = None, position: Optional[int] = None) -> dict:
        """Save a new audio.json without rendering. Use the path and version from inspect_audio_plan.

        Replace top-level effect fields with changes such as {"mix":0.35} or {"enabled":false}.
        Keep id and kind. Optional position is the final zero-based index within this track.
        Returns path, version, effect order and a complete plan for mix_audio. Keep the original for rollback.
        """
        from clipflow.application.editing.audio_revision import revise_audio_effect as revise

        return await anyio.to_thread.run_sync(
            revise, jobs.workspace, path, expected_version, track, effect_id, changes, position
        )

    @server.tool(annotations=read, structured_output=False, meta={
        "clipflow/category": "audio", "clipflow/related": ["inspect_audio", "mix_audio"],
        "clipflow/examples": [{"path": "remix.mp4", "start": 0.5, "end": 1.5}],
    })
    async def listen_audio(path: str, start: float, end: float):
        """Return up to five seconds of the first audio stream as stereo PCM16 WAV.

        Use file seconds [start, end). Delayed audio starts with silence. EOF may shorten the clip.
        PCM16 can clip peaks. Only claim listening if the client delivers audible content.
        """
        import base64

        from mcp.types import AudioContent

        from clipflow.application.editing.audio_review import listen_audio as listen

        data = await anyio.to_thread.run_sync(listen, jobs.workspace, path, start, end)
        return [AudioContent(type="audio", mimeType="audio/wav", data=base64.b64encode(data).decode("ascii"))]

    @server.tool(annotations=read, meta={
        "clipflow/category": "audio", "clipflow/related": ["listen_audio", "mix_audio", "inspect_frames"],
        "clipflow/examples": [{"path": "remix.mp4", "start": 0, "end": 4, "reference": "master.wav"}],
    })
    async def inspect_audio(path: str, start: float, end: float, reference: Optional[str] = None,
                            marks: Optional[list[dict]] = None, quiet_dbfs: float = -70) -> dict:
        """Measure full-file levels and a first-stream window of up to 30 file seconds [start, end).

        Compare the same window in reference. Positive delta_ms means later in path. Check uncertainty.
        Pass up to 64 marks with preview_start and preview_end in this file's seconds, in input order.
        Quiet intervals use 10 ms stereo blocks. Energy cannot verify speech, identity or sync.
        """
        from clipflow.application.editing.audio_review import inspect_audio as inspect

        return await anyio.to_thread.run_sync(
            inspect, jobs.workspace, path, start, end, reference, marks, quiet_dbfs
        )

    @server.tool(annotations=write)
    async def mix_audio(plan: AudioTimeline, video: Optional[str] = None,
                        timing: Optional[dict] = None, replacement_reason: Optional[str] = None) -> dict:
        """Write an editable mix and WAV. Optional video copies picture packets into a new MP4.

        SFX-only additions retain a single video soundtrack. Keep the original once
        or provide replacement_reason for a reviewed rebuild, omission or silence.
        Review multiple streams first. Start from cut_audio_plan for a completed cut.
        Pass the returned plan path to inspect_audio_plan before revise_audio_effect or revise_audio_gain.
        Pass audio_lock to render_project to check this plan and WAV during rendering.
        Find ordered track effects with audio_effect_catalog. Example plan with a workspace WAV:
        {"duration":2,"tracks":[{"name":"Contact","role":"sfx","events":[{"path":"click.wav","at":0.8,
        "duration":0.1}],"effects":[{"id":"d","kind":"delay","delay_ms":180,"repeats":1,"mix":0.35}]}]}
        Use preview seconds at 48 kHz. Event offset and duration are source seconds.
        timeline_anchor is placement before track effects in stereo frames.
        Optional timing={"track":"Contact","start_s":0.5,"end_s":1.2} compares absolute peaks
        before and after track effects, before track gain. Check uncertainty and window boundaries.
        at places the start, strongest sample (peak), or loudest 10 ms (energy).
        rate changes speed and pitch together. With FFmpeg rubberband, set pitch_semitones
        (-12 to 12) and tempo (0.5 to 2) independently per event after rate. Each accepts a number
        or keys with at from 0 to 1 across the input after reverse and rate, before stretching.
        Values are semitones and speed multipliers respectively. Each input interval plays for
        its length divided by local tempo. Linear, Bezier and hold timing is approximate for rapid
        changes. Use preserve_formants for voices. The fixed timeline trims overflow.
        Event pan balances existing channels (-1 left, 0 center, 1 right). Use a number or keys
        with at from 0 to 1 over full playback after stretching and before timeline trimming.
        Event gain keys use local playback seconds.
        Track and master keys use preview seconds. Non-music duck_db attenuates the music bus.
        For isolated voice use stem, stem_offset and blend from 0 to 1. Review true peaks after encoding.
        """
        from clipflow.application.editing.audio_timeline import mix_audio as mix

        return await anyio.to_thread.run_sync(mix, jobs.workspace, plan, video, timing, replacement_reason)
