"""Prepare just the original or isolated excerpts requested by the editor."""

from pathlib import Path
from uuid import uuid4

from clipflow.dialogue.reviews import export_moment_audio


def prepare_assets(options, voices, directory: Path) -> dict:
    """Reuse identical excerpts within an attempt and preserve the selected source clock."""
    original, isolated = {}, {}
    if len(options) != len(voices):
        raise ValueError("Every voice needs one source selection")
    for option, voice in zip(options, voices):
        target = original if voice.get("audio") == "original" else isolated
        target[option.cue_id] = option

    assets = {}
    if isolated:
        from clipflow.application.editing.dialogue_generation import isolate_verified_dialogue_stems

        assets.update(isolate_verified_dialogue_stems(
            list(isolated.values()), directory, joint_sha256="agent-cut"
        )["stems"])
    if original:
        folder = directory / f"original-{uuid4().hex}"
        folder.mkdir()
        for key, option in original.items():
            destination = folder / f"{key}.wav"
            export_moment_audio(Path(option.source_video_path), option.source_start, option.source_end, destination)
            assets[key] = dict(asset_path=str(destination), source_start=0,
                               source_end=option.source_end - option.source_start)
    return assets
