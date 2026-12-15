"""Inspect immutable audio snapshots and publish one validated effect revision."""

import json
from hashlib import sha256
from typing import Optional
from uuid import uuid4

from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.infrastructure.json_io import write_json_atomic


def _read(workspace, path):
    """Read one workspace audio.json snapshot for hashing and validation."""
    source = workspace.contained(workspace.root / path)
    if source.name != "audio.json" or not source.is_file():
        raise ValueError("Expected a workspace audio.json file.")
    return source, source.read_bytes()


def inspect_audio_plan(workspace: Workspace, path: str) -> dict:
    """List effect positions and settings without opening source media."""
    source, raw = _read(workspace, path)
    plan = AudioTimeline.model_validate_json(raw)
    return dict(path=source.relative_to(workspace.root).as_posix(), version=sha256(raw).hexdigest(),
                tracks=[dict(name=t.name, effects=[e.model_dump(mode="json") for e in t.effects])
                        for t in plan.tracks])


def read_audio_track(workspace: Workspace, path: str, expected_version: str,
                     track: str) -> tuple[dict, AudioTimeline, int]:
    """Return the original JSON, validated timeline and track index from one checked read."""
    _, raw = _read(workspace, path)
    if sha256(raw).hexdigest() != expected_version:
        raise ValueError("Audio plan version conflict.")
    data = json.loads(raw)
    original = AudioTimeline.model_validate(data)
    track_index = next((i for i, t in enumerate(original.tracks) if t.name == track), None)
    if track_index is None:
        raise ValueError("Unknown audio track.")
    return data, original, track_index


def revise_audio_effect(workspace: Workspace, path: str, expected_version: str, track: str,
                        effect_id: str, changes: Optional[dict] = None, position: Optional[int] = None) -> dict:
    """Update one effect in a fresh snapshot without rendering or rewriting the parent.

    :param position: Final zero-based index within the named track.
    :param expected_version: SHA-256 of the exact parent file bytes.
    """
    data, original, track_index = read_audio_track(workspace, path, expected_version, track)
    chain = original.tracks[track_index].effects
    index = next((i for i, e in enumerate(chain) if e.id == effect_id), None)
    if index is None:
        raise ValueError("Unknown effect ID on this track.")
    changes = {} if changes is None else changes
    if not changes and position is None:
        raise ValueError("Supply effect changes or a position.")
    if {"id", "kind"} & changes.keys():
        raise ValueError("Effect identity cannot change.")
    effects = data["tracks"][track_index]["effects"]
    effect = effects[index]
    effect.update(changes)
    if position is not None:
        if type(position) is not int or not 0 <= position < len(effects):
            raise ValueError("Position must be a zero-based index within the track.")
        effects.insert(position, effects.pop(index))
    return publish_audio_revision(workspace, data, track_index)


def publish_audio_revision(workspace: Workspace, data: dict, track_index: int) -> dict:
    """Validate the whole timeline before publishing a separate editable snapshot."""
    plan = AudioTimeline.model_validate(data)
    snapshot = workspace.create_run("audio-" + uuid4().hex) / "audio.json"
    write_json_atomic(snapshot, data, overwrite=False)
    return dict(path=snapshot.relative_to(workspace.root).as_posix(),
                version=sha256(snapshot.read_bytes()).hexdigest(), plan=data,
                order=[e.id for e in plan.tracks[track_index].effects])
