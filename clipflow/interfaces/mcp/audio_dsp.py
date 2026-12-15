"""Register bounded workspace DSP operations."""


def register_audio_dsp(server, jobs, read, write):
    from typing import Optional

    import anyio
    from pydantic import StrictBool

    from clipflow.contracts.audio_dsp import AudioDSP

    example = {
        "format": "clipflow.audio-dsp/1",
        "nodes": [
            {"op": "abs", "source": 0},
            {"op": "mean", "source": 1, "frames": 32},
            {"op": "multiply", "source": 0, "other": 2},
        ],
    }

    @server.tool(
        annotations=write,
        meta={
            "clipflow/category": "audio",
            "clipflow/related": ["apply_audio_dsp", "inspect_audio_dsp"],
            "clipflow/examples": [{"recipe": example}],
        },
    )
    def save_audio_dsp(recipe: AudioDSP) -> dict:
        """Save a validated input-driven signal graph. Reuse its recipe_id with apply_audio_dsp."""
        from clipflow.application.editing.audio_dsp import save_audio_dsp as save

        return save(jobs.workspace, recipe)

    @server.tool(
        annotations=read,
        meta={
            "clipflow/category": "audio",
            "clipflow/related": ["save_audio_dsp", "apply_audio_dsp"],
        },
    )
    def inspect_audio_dsp(recipe_id: str) -> dict:
        """Read and verify a saved signal graph. Edit the returned recipe and save for a new ID."""
        from clipflow.application.editing.audio_dsp import inspect_audio_dsp as inspect

        return {"recipe": inspect(jobs.workspace, recipe_id).model_dump()}

    @server.tool(
        annotations=write,
        meta={
            "clipflow/category": "audio",
            "clipflow/related": ["save_audio_dsp", "inspect_audio_dsp", "mix_audio"],
            "clipflow/examples": [{"audio": "noise.wav", "recipe": example, "measure_only": True}],
        },
    )
    async def apply_audio_dsp(
        audio: str,
        recipe: Optional[AudioDSP] = None,
        recipe_id: Optional[str] = None,
        measure_only: StrictBool = False,
    ) -> dict:
        """Test or render one inline recipe or saved recipe_id on a workspace PCM16 WAV.

        Up to 3 s, 1 MiB, mono/stereo, 8–48 kHz. Node 0 is input. Nodes 1–16 read earlier
        signals per channel. Use abs, scale, add, multiply, causal mean or zero-filled delay
        in frames. Last node wins. Length stays fixed. Peaks above 64 fail. Final gain limits
        sample peak to about 0.95. Returns linear levels and hashes. measure_only skips writing
        the new WAV. Use the returned output as a mix_audio source and check timing separately.
        """
        from clipflow.application.editing.audio_dsp import apply_audio_dsp as apply

        return await anyio.to_thread.run_sync(apply, jobs.workspace, audio, recipe, recipe_id, measure_only)
