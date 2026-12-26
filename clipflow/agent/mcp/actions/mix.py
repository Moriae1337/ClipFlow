"""Mix the tracks of an edit: plans, presets, voice-over and separated voices."""



def _register_mix(server, jobs, read, write):
    """Bind audio plans: build, revise, measure, listen and mix."""
    from typing import Optional

    import anyio
    from pydantic import StrictFloat, StrictInt

    from clipflow.core.contracts.sound.audio_timeline import AudioTimeline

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

    @server.tool(annotations=read, meta={
        "clipflow/category": "audio", "clipflow/related": ["mix_audio", "revise_audio_effect"],
        "clipflow/examples": [{"path": "output/mcp/audio-example/audio.json"}],
    })
    async def inspect_audio_plan(path: str, include_plan: bool = False) -> dict:
        """Read the audio.json path returned as mix_audio.plan or revise_audio_effect.path.

        Returns a file version and each track's ordered effect settings. No media is decoded.
        Use include_plan=true to recover the full plan for mixing or rollback.
        """
        from clipflow.sound.mix_revision import inspect_audio_plan as inspect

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
        from clipflow.sound.mix_revision import revise_audio_gain as revise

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
        from clipflow.sound.mix_revision import revise_audio_effect as revise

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

        from clipflow.sound.sound_review import listen_audio as listen

        data = await anyio.to_thread.run_sync(listen, jobs.workspace, path, start, end)
        return [AudioContent.model_validate(dict(type="audio", mimeType="audio/wav", data=base64.b64encode(data).decode("ascii"),
                                                 _meta={"clipflow/start": start}))]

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
        from clipflow.sound.sound_review import inspect_audio as inspect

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
        from clipflow.sound.sound_timeline import mix_audio as mix

        return await anyio.to_thread.run_sync(mix, jobs.workspace, plan, video, timing, replacement_reason)


def _register_effect_catalog(server, read):
    """Bind the effect catalog."""
    from typing import Optional

    @server.tool(annotations=read, meta={
        "clipflow/category": "audio", "clipflow/related": ["mix_audio"],
        "clipflow/examples": [{"query": "sibilance"}, {"kind": "delay"}],
    })
    async def audio_effect_catalog(query: str = "", kind: Optional[str] = None) -> dict:
        """Find track effects by English keywords, or list all with no arguments.

        Pass an exact kind for units, parameter schema, automation, mix behavior and one example.
        """
        from clipflow.sound.effect_catalog import audio_effect_catalog as catalog

        return catalog(query, kind)


def _register_narration(server, jobs, read, write):
    """Bind local and online voice-over."""
    import anyio

    from clipflow.core.contracts.sound.speech import Narration

    @server.tool(annotations=read)
    async def narration_capabilities() -> dict:
        """List offline voices, configured cloud defaults and timing support without network calls."""
        from clipflow.setup import api_keys
        from clipflow.sound.narration import capabilities

        services = await anyio.to_thread.run_sync(api_keys.refresh)
        return dict(await anyio.to_thread.run_sync(capabilities), services=services)

    @server.tool(annotations=read.model_copy(update={"openWorldHint": True}))
    async def fish_status() -> dict:
        """Check Fish Audio account access without synthesis or returning account details."""
        from clipflow.sound.cloud_voices import check_fish

        return await anyio.to_thread.run_sync(check_fish)

    @server.tool(annotations=write)
    async def narrate_local(request: Narration) -> dict:
        """Create one WAV per phrase on this computer and a replayable audio plan for mix_audio.

        Use provider wav for workspace WAV paths or windows for offline text. Preview one short phrase
        with preview=true. Resubmit changed text with reuse=true to keep unchanged WAVs.
        Phrase start/end are playback seconds including source silence. Words use source seconds.
        """
        if request.provider not in ("wav", "windows"):
            raise ValueError("Use search_online(action='narrate') for cloud voices, after the user approves "
                             "that service.")
        from clipflow.sound.narration import narrate as make

        return await anyio.to_thread.run_sync(make, jobs.workspace, request)

    @server.tool(annotations=write.model_copy(update={"openWorldHint": True}))
    async def narrate(request: Narration) -> dict:
        """Create one WAV per phrase with a cloud voice and a replayable audio plan for mix_audio.

        Only set allow_cloud to the exact provider after explicit user approval for that service.
        Fish reference_wav and reference_text send an approved workspace voice sample and transcript.
        Each cloud cache miss sends text and may incur charges, including previews. Preview one short
        phrase with preview=true. Resubmit changed text with reuse=true to keep unchanged WAVs.
        Phrase start/end are playback seconds including source silence. Words use source seconds.
        """
        from clipflow.sound.narration import narrate as make

        return await anyio.to_thread.run_sync(make, jobs.workspace, request)

    @server.tool(annotations=read.model_copy(update={"openWorldHint": True}))
    async def list_elevenlabs_voices() -> dict:
        """Query the first 100 ElevenLabs voices online with the server key. No synthesis."""
        from clipflow.sound.cloud_voices import eleven_voices

        return await anyio.to_thread.run_sync(eleven_voices)


def register_mix(server, jobs, read, write):
    """Bind the mix, its effect catalog and voice-over."""
    _register_mix(server, jobs, read, write)
    _register_effect_catalog(server, read)
    _register_narration(server, jobs, read, write)
