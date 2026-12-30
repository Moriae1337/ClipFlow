"""Bind local narration and cloud voice services."""


def register_narration(server, workspace, read, write):
    """Register narration and voice discovery operations."""
    from anyio.to_thread import run_sync

    from clipflow.core.contracts.sound.speech import Narration

    @server.tool(annotations=read.model_copy(update={"openWorldHint": True}))
    async def fish_status() -> dict:
        """Check Fish Audio account access without synthesis or returning account details."""
        from clipflow.sound.cloud_voices import check_fish

        return await run_sync(check_fish)

    @server.tool(annotations=write)
    async def narrate_local(request: Narration) -> dict:
        """Create one WAV per phrase on this computer and a replayable audio plan.

        Use provider wav for workspace WAV paths or windows for offline text. Preview one short phrase
        with preview=true. Resubmit changed text with reuse=true to keep unchanged WAVs.
        Phrase start/end are playback seconds including source silence. Words use source seconds.
        """
        if request.provider not in ("wav", "windows"):
            raise ValueError("Use search_online(action='narrate') for cloud voices, after the user approves "
                             "that service.")
        return await narrate(request)

    @server.tool(annotations=write.model_copy(update={"openWorldHint": True}))
    async def narrate(request: Narration) -> dict:
        """Create one WAV per phrase with a cloud voice and a replayable audio plan.

        Only set allow_cloud to the exact provider after explicit user approval for that service.
        Fish reference_wav and reference_text send an approved workspace voice sample and transcript.
        Each cloud cache miss sends text and may incur charges, including previews. Preview one short
        phrase with preview=true. Resubmit changed text with reuse=true to keep unchanged WAVs.
        Phrase start/end are playback seconds including source silence. Words use source seconds.
        """
        from clipflow.sound.narration import narrate as make

        return await run_sync(make, workspace, request)

    @server.tool(annotations=read.model_copy(update={"openWorldHint": True}))
    async def list_elevenlabs_voices() -> dict:
        """Query the first 100 ElevenLabs voices online with the server key. No synthesis."""
        from clipflow.sound.cloud_voices import eleven_voices

        return await run_sync(eleven_voices)
