"""Bind editable timeline operations without loading audio decoders at startup."""


def register_timeline(server, jobs, read, write):
    """Register workspace-scoped timeline operations."""
    from typing import Optional

    import anyio

    from clipflow.contracts.audio_timeline import AudioTimeline

    @server.tool(annotations=write)
    async def separate_audio(path: str, start: float, end: float) -> dict:
        """Separate a source interval in seconds into co-timed stereo WAV stems using local BandIt."""
        from clipflow.application.editing.audio_timeline import separate_audio as separate

        return await anyio.to_thread.run_sync(separate, jobs.workspace, path, start, end)

    @server.tool(annotations=write)
    async def mix_audio(plan: AudioTimeline, video: Optional[str] = None) -> dict:
        """Write an editable mix and WAV. Optional video copies picture packets into a new MP4.

        Use preview seconds at 48 kHz. Event offset and duration are source seconds.
        at places the start, strongest sample (peak), or loudest 10 ms (energy).
        rate changes speed and pitch together. Event gain keys use local playback seconds.
        Track and master keys use preview seconds. Non-music duck_db attenuates the music bus.
        For isolated voice use stem, stem_offset and blend from 0 to 1. Review true peaks after encoding.
        """
        from clipflow.application.editing.audio_timeline import mix_audio as mix

        return await anyio.to_thread.run_sync(mix, jobs.workspace, plan, video)
