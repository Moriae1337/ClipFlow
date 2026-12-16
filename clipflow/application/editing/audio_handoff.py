"""Prepare complete editable audio candidates from finished cuts."""

from math import log10
from pathlib import Path

from clipflow.application.editing.audio_timeline import _media, audio_digest
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.contracts.plan import EditPlan
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.rendering.commands import MUSIC_DUCK_GAIN


def cut_audio_plan(ws, result):
    """Keep prepared voice offsets and convert song seconds to preview seconds."""
    scene = result.get("scene_audio") or {}
    if scene.get("status") not in {"included", "disabled", "empty"}:
        raise ValueError("Scene audio is missing or unverified. Keep the preview and review the cut.")
    if bool(result.get("source_effects")) != (scene["status"] == "included"):
        raise ValueError("Inconsistent scene audio status.")
    source = ws.contained(ws.root / result["plan"])
    edit = EditPlan.model_validate_json(source.read_bytes())
    audio, warnings = build_edit_audio(edit, scene)
    for track in audio.tracks:
        for event in track.events:
            _media(ws, event.path)
    return dict(plan=audio.model_dump(mode="json"), warnings=warnings,
                preview=result["preview"], edit_plan=result["plan"],
                edit=edit.model_dump(mode="json"), scene_status=scene["status"])


def build_edit_audio(edit: EditPlan, scene: dict) -> tuple[AudioTimeline, list[str]]:
    """Convert the music clock to one editable preview timeline without decoding media."""
    if scene.get("status") not in {"included", "disabled", "empty", "not_prepared"}:
        raise ValueError("Scene audio is missing or unverified.")
    duration = edit.music_end - edit.music_start
    warnings = [
        "Approximate mix. Legacy voice processing, ducking, final fade and limiting differ.",
        "Use the preview alone for a flattened mix. Do not add it to these tracks.",
    ]
    tracks = [dict(name="Music", role="music", events=[
        dict(path=edit.music_path, offset=edit.music_start, at=0, duration=duration)
    ])]
    voices = []
    for i, line in enumerate(edit.dialogue_overlays):
        at = line.timeline_start - edit.music_start
        length = line.source_end - line.source_start
        if at < 0 or at + length > duration:
            warnings.append(f"Voice event {i} crosses the preview boundary. Check placement and trims.")
        voices.append(dict(
            path=line.asset_path, offset=line.source_start, at=max(0, at), duration=length,
            gain_db=20 * log10(line.gain), duck_db=20 * log10(line.music_duck or MUSIC_DUCK_GAIN),
            fade_in=.035, fade_out=.06, highpass=90, lowpass=10000,
        ))
    if voices:
        tracks.append(dict(name="Dialogue", role="voice", events=voices))
    if scene["status"] == "included":
        if not scene.get("path"):
            raise ValueError("Missing scene WAV path.")
        tracks.append(dict(name="Scene", role="scene", events=[
            dict(path=scene["path"], at=0, duration=duration)
        ]))
        warnings.append("The scene WAV can omit quiet or short clips and nonlinear or accelerated time maps. Uniform slow motion lowers the pitch of scene effects.")
    else:
        warnings.append(f"No separate scene track. Scene audio was {scene['status']}.")
    return AudioTimeline(duration=duration, tracks=tracks), warnings


def save_edit_audio(ws, edit: EditPlan, folder: Path) -> dict:
    """Save a full-length editable candidate for a legacy preview, never a checked master."""
    try:
        audio, warnings = build_edit_audio(edit, {"status": "not_prepared"})
    except ValueError as error:
        return dict(state="unavailable", error=str(error))
    snapshot = folder / "audio.json"
    write_json_atomic(snapshot, audio.model_dump(mode="json"), overwrite=False)
    return dict(state="candidate", path=snapshot.relative_to(ws.root).as_posix(),
                version=audio_digest(snapshot), warnings=warnings,
                roles=[t.role for t in audio.tracks], scene_status="not_prepared")
