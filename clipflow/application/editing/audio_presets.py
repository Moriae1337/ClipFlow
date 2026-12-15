"""Store independent track effect chains in a workspace library."""

import json
import os
import re
from hashlib import sha256
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.application.editing.audio_revision import publish_audio_revision, read_audio_track
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.audio_effects import AudioEffect, Compressor
from clipflow.infrastructure.json_io import digest_json, write_json_atomic

_LIMIT = 8 * 1024 * 1024
_ID = re.compile("[0-9a-f]{64}")


class AudioPreset(BaseModel):
    """Keep an ordered, editable chain independent of events and bus routing."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    format: Literal["clipflow.audio-preset/1"]
    name: str = Field(min_length=1, max_length=100)
    effects: list[AudioEffect] = Field(min_length=1)

    @model_validator(mode="after")
    def independent(self):
        if len({e.id for e in self.effects}) != len(self.effects):
            raise ValueError("Use distinct effect IDs in the preset.")
        if any(isinstance(e, Compressor) and e.sidechain_track is not None for e in self.effects):
            raise ValueError("Audio presets cannot reference other tracks.")
        return self

    def content_id(self) -> str:
        """Compare ordered settings including defaults, independent of local labels."""
        # Revalidate explicit defaults so integer defaults in float fields compare equally.
        normalized = AudioPreset.model_validate(self.model_dump())
        return digest_json(normalized.model_dump(mode="json", exclude={
            "name": True, "effects": {"__all__": {"id"}},
        }))


def _library(ws: Workspace) -> Path:
    """Reject redirected library directories, including aliases inside the workspace."""
    folder = ws.root / ".clipflow-library" / "audio-presets"
    if ws.contained(folder) != folder or folder.resolve() != folder:
        raise ValueError("Audio preset library must not be redirected.")
    return folder


def _load(ws: Workspace, preset_id: str, expected: Optional[str] = None) -> tuple[AudioPreset, str]:
    """Validate the exact bytes used for the revision check."""
    if not _ID.fullmatch(preset_id):
        raise ValueError("Expected an audio preset ID from list_audio_presets.")
    path = _library(ws) / f"{preset_id}.json"
    if ws.contained(path) != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Expected a regular workspace audio preset file.")
    with path.open("rb") as stream:
        raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError("Audio preset exceeds 8 MiB.")
    version = sha256(raw).hexdigest()
    if expected is not None and version != expected:
        raise ValueError("Audio preset version conflict.")
    preset = AudioPreset.model_validate_json(raw)
    if preset.content_id() != preset_id:
        raise ValueError("Audio preset content does not match its ID.")
    return preset, version


def save_audio_preset(ws: Workspace, name: Optional[str] = None, path: Optional[str] = None,
                      expected_version: Optional[str] = None, track: Optional[str] = None,
                      recipe: Optional[dict] = None) -> dict:
    """Save or reuse a checked track or an explicitly imported recipe."""
    source = (name, path, expected_version, track)
    if recipe is not None:
        if any(value is not None for value in source):
            raise ValueError("Supply recipe alone to import an audio preset.")
        preset = AudioPreset.model_validate(recipe)
    else:
        if None in source:
            raise ValueError("Supply name, path, expected_version and track, or recipe alone.")
        _, plan, index = read_audio_track(ws, path, expected_version, track)
        preset = AudioPreset(format="clipflow.audio-preset/1", name=name, effects=plan.tracks[index].effects)
    preset_id = preset.content_id()
    target = _library(ws) / f"{preset_id}.json"
    reused = True
    if not target.exists():
        data = preset.model_dump(mode="json")
        if len(json.dumps(data, indent=2, allow_nan=False).replace("\n", os.linesep)) > _LIMIT:
            raise ValueError("Audio preset exceeds 8 MiB.")
        try:
            write_json_atomic(target, data, overwrite=False)
            reused = False
        except FileExistsError:
            # A concurrent save won publication. Validate the winner before reporting reuse.
            pass
    stored, version = _load(ws, preset_id)
    return dict(preset_id=preset_id, name=stored.name, preset_version=version, reused=reused)


def list_audio_presets(ws: Workspace, query: str = "") -> dict:
    """Find local names in stable order and identify unreadable records separately."""
    folder = _library(ws)
    presets, invalid = [], []
    if folder.exists():
        for path in sorted(folder.iterdir()):
            if not _ID.fullmatch(path.stem) or path.suffix != ".json":
                continue
            try:
                preset, version = _load(ws, path.stem)
            except (ValueError, OSError):
                invalid.append(path.stem)
                continue
            if query.casefold() in preset.name.casefold():
                presets.append(dict(preset_id=path.stem, name=preset.name, preset_version=version,
                                    kinds=[e.kind for e in preset.effects]))
    return dict(presets=presets, invalid_ids=invalid)


def inspect_audio_preset(ws: Workspace, preset_id: str) -> dict:
    """Return a portable recipe and its file version without opening media."""
    preset, version = _load(ws, preset_id)
    return dict(preset_id=preset_id, preset_version=version, recipe=preset.model_dump(mode="json"))


def apply_audio_preset(ws: Workspace, path: str, expected_version: str, track: str,
                       preset_id: str, preset_version: str, prefix: str = "") -> dict:
    """Append a checked chain, preserving absolute seconds and normalized curve keys."""
    data, plan, index = read_audio_track(ws, path, expected_version, track)
    preset, version = _load(ws, preset_id, preset_version)
    existing = {e.id for e in plan.tracks[index].effects}
    chain = data["tracks"][index].setdefault("effects", [])
    for effect in preset.effects:
        identity = (prefix + effect.id).strip()
        if identity in existing:
            raise ValueError(f"Effect ID conflict: {identity!r}. Supply a unique prefix.")
        chain.append({**effect.model_dump(mode="json"), "id": identity})
    return dict(publish_audio_revision(ws, data, index), preset_id=preset_id, preset_version=version)
