"""Publish a local sound effect and its replayable recipe."""

from hashlib import sha256
from math import log10
from uuid import uuid4

import soundfile as sf

from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.sfx_synthesis import SfxRecipe
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.rendering.sfx import RATE
from clipflow.rendering.sfx_synthesis import render_sfx


def synthesize_sfx(workspace: Workspace, recipe: SfxRecipe) -> dict:
    """Save a fresh WAV and return a start-aligned event in preview seconds."""
    pcm = render_sfx(recipe)
    folder = workspace.create_run("sfx-" + uuid4().hex)
    target = folder / f"{recipe.kind}.wav"
    snapshot = folder / "recipe.json"
    args = recipe.model_dump(mode="json")
    sf.write(target, pcm, RATE, subtype="PCM_16")
    write_json_atomic(snapshot, args, overwrite=False)
    path = target.relative_to(workspace.root).as_posix()
    duration = len(pcm) / RATE
    return dict(
        path=path, recipe=args, recipe_path=snapshot.relative_to(workspace.root).as_posix(),
        sha256=sha256(target.read_bytes()).hexdigest(), sample_rate=RATE, samples=len(pcm),
        duration=duration, sample_peak_dbfs=20 * log10(abs(pcm).max() / 32768),
        event=dict(path=path, at=0, duration=duration),
    )
