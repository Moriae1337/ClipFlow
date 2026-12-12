"""Bind editable timeline operations without loading audio decoders at startup."""


def register_timeline(server, jobs, read, write):
    """Register workspace-scoped timeline operations."""
    from typing import Optional

    import anyio

    from clipflow.application.editing.review_reel import ReviewRange
    from clipflow.contracts.audio_timeline import AudioTimeline
    from clipflow.contracts.project import ProjectPlan

    @server.tool(annotations=write)
    async def render_project(
        plan: ProjectPlan, render: bool = False, start: int = 0, end: Optional[int] = None, reuse: bool = True
    ) -> dict:
        """Preflight an editable project. Inspect compatibility before setting render=true.

        Start and end are zero-based output frames, end exclusive. Audio replaces legacy audio.
        Order: edit, LUT, adjustments, ASS, typography. Reuse independent picture segments.
        """
        from clipflow.application.editing.project import render_project as make

        return await anyio.to_thread.run_sync(make, jobs.workspace, plan, render, start, end, reuse)

    @server.tool(annotations=write)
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
