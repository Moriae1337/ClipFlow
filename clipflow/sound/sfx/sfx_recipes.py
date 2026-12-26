"""Save and place selected SFX tracks as source-checked, relative recipes."""

import json
import math
import os
import re
from copy import deepcopy
from hashlib import sha256
from pathlib import PureWindowsPath

from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
from clipflow.core.contracts.sound.sfx import SfxRecipe, SfxVariant
from clipflow.core.files import digest_json, file_digest, write_json_atomic
from clipflow.core.project_folder import PREFIX
from clipflow.sound.mix.accents import RATE, decode_excerpt
from clipflow.sound.mix.mix_render import render_event
from clipflow.sound.mix_revision import publish_audio_revision, read_audio_version
from clipflow.sound.sfx.metadata import credits
from clipflow.sound.sfx.registry import LocalSFX

_LIMIT = 8 * 1024 * 1024
_FORMAT = "clipflow.sfx-recipe/1"


def check_portable(path, shared=False):
    local = path.partition("/")[2] if shared else path
    if (
        PureWindowsPath(local).drive
        or "\\" in local
        or ":" in local
        or any(part in ("", ".", "..") or part.endswith((" ", ".")) for part in local.split("/"))
    ):
        raise ValueError("Use portable relative paths without traversal or drive names.")


def _noise(path):
    """Check the adjacent deterministic recipe against the actual PCM16 samples."""
    import numpy as np
    import soundfile as sf

    from clipflow.sound.sfx.sfx_synthesis import render_sfx

    sidecar = path.with_name("recipe.json")
    if sidecar.resolve() != sidecar or not sidecar.is_file() or sidecar.stat().st_size > 8192:
        raise ValueError("Missing or unsafe procedural sound recipe.")
    recipe = SfxRecipe.model_validate_json(sidecar.read_bytes())
    samples, rate = sf.read(path, dtype="int16", frames=RATE * 10 + 1)
    if rate != RATE or not np.array_equal(samples, render_sfx(recipe)):
        raise ValueError("Procedural source does not match its noise recipe.")
    return recipe.model_dump(mode="json")


def _dsp(ws, path, expected):
    """Verify the local DSP graph against the original bounded input and rendered bytes."""
    from clipflow.core.contracts.sound.audio_effects import AudioDSP
    from clipflow.sound.dsp_library import render_wav

    sidecar = path.with_name("provenance.json")
    if sidecar.resolve() != sidecar or not sidecar.is_file() or sidecar.stat().st_size > 16384:
        raise ValueError("Missing or unsafe DSP provenance. Render the sound again.")
    data = json.loads(sidecar.read_bytes())
    if not isinstance(data, dict) or not isinstance(data.get("source"), str):
        raise ValueError("Malformed DSP provenance.")
    check_portable(data["source"])
    source = ws.audio(data["source"])
    if source != ws.root / data["source"] or source.suffix.lower() != ".wav":
        raise ValueError("Invalid DSP source.")
    with source.open("rb") as stream:
        raw = stream.read(1048577)
    if len(raw) > 1048576 or sha256(raw).hexdigest() != data.get("input_sha256"):
        raise ValueError("DSP input changed.")
    rendered, _ = render_wav(raw, AudioDSP.model_validate(data.get("recipe")))
    if sha256(rendered).hexdigest() != expected or data.get("output_sha256") != expected:
        raise ValueError("DSP replay differs from its recording.")
    return dict(
        source=data["source"],
        input_sha256=data["input_sha256"],
        output_sha256=expected,
        recipe=data["recipe"],
    )


def source_record(ws, reference):
    """Pin an explicit library recording, local effect or rendered noise by content."""
    shared = reference.startswith(("shared:sfx/", PREFIX))
    check_portable(reference, shared)
    parts = reference.split("/")
    noise = bool(re.fullmatch(r"output/mcp/sfx-[0-9a-f]{32}/[a-z_]+\.wav", reference))
    dsp = bool(re.fullmatch(r"output/mcp/dsp_[0-9a-f]{32}/sound\.wav", reference))
    stem = bool(re.fullmatch(r"output/mcp/stems-[0-9a-f]{32}/[a-z_]+\.wav", reference))
    if not shared and not (noise or dsp or stem or {"sfxs", "pool"}.intersection(parts[:-1])):
        raise ValueError("Use shared:sfx, the project folder, a workspace sfxs or pool folder, a separated stem, or a generated SFX/DSP WAV.")
    path = ws.sound_effect(reference)
    if not shared and path != ws.root / reference:
        raise ValueError("Redirected sound source.")
    origin = "project" if reference.startswith(PREFIX) else "shared" if shared else "noise" if noise else "dsp" if dsp else "stem" if stem else "workspace"
    record = dict(sha256=file_digest(path), origin=origin)
    if noise:
        record["recipe"] = _noise(path)
    elif dsp:
        record["processing"] = _dsp(ws, path, record["sha256"])
    elif not stem:
        library = LocalSFX(ws, [reference.partition("/")[0] if shared else "."])
        item = credits(library, (reference,)).get(0)
        if item:
            record["credit"] = item.fields
    return record


def _check_events(ws, tracks, duration):
    """Check realized spans including processing and pre-roll even for muted layers."""
    for track in tracks:
        for event in track.events:
            path = ws.sound_effect(event.path)
            pcm, anchor, short = render_event(event, lambda _, start, length, src=path: decode_excerpt(src, start, length))
            first = round(event.at * RATE) - anchor
            if short:
                raise ValueError(f"Short SFX source on {track.name}.")
            if first < 0 or first + len(pcm) > round(duration * RATE):
                raise ValueError(f"SFX event exceeds timeline on {track.name}.")


def shift_tracks(tracks, at, duration, *, saving):
    """Move preview-clock fields only, preserving source offsets and event-local curves."""
    delta = -at if saving else at
    layers = deepcopy(tracks)
    for track in layers:
        for value in [*track["events"], *track["envelope"]]:
            value["at"] = round(value["at"] + delta, 12)
        for effect in track["effects"]:
            for field in ("at_s", "start_s", "resume_s", "peak_at_s"):
                if field in effect:
                    effect[field] = round(effect[field] + delta, 12)
            for curve in effect.values():
                if not isinstance(curve, dict) or "keys" not in curve:
                    continue
                keys = curve["keys"]
                for key in keys:
                    key["at"] = round(
                        key["at"] * duration - at if saving else (key["at"] + at) / duration, 12
                    )
                if not saving:
                    if keys[0]["at"] < 0 or keys[-1]["at"] > 1:
                        raise ValueError("Track automation exceeds destination. Adjust the cue or curve.")
                    if keys[0]["at"] > 0:
                        keys.insert(0, dict(at=0.0, value=keys[0]["value"], hold=True))
                    if keys[-1]["at"] < 1:
                        keys.append(dict(at=1.0, value=keys[-1]["value"]))
    return layers


def _folder(ws, personal=False):
    if personal:
        from clipflow.core.paths import asset_directory

        root = asset_directory("sfx")
        if root is None or (root / "recipes").resolve() != root / "recipes":
            raise ValueError("Configure a direct shared SFX library first.")
        return root / "recipes"
    return ws.direct(ws.root / ".clipflow-library" / "sfx-recipes")


def _load(ws, recipe_id, expected=None, personal=False):
    if not re.fullmatch("[a-f0-9]{64}", recipe_id):
        raise ValueError("Invalid sound recipe ID.")
    path = _folder(ws, personal) / (recipe_id + ".json")
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Expected a regular workspace sound recipe.")
    with path.open("rb") as f:
        raw = f.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError("Sound recipe exceeds 8 MiB.")
    version = sha256(raw).hexdigest()
    if expected is not None and version != expected:
        raise ValueError("Sound recipe version conflict.")
    data = json.loads(raw)
    if not isinstance(data, dict) or digest_json(data) != recipe_id or data.get("format") != _FORMAT:
        raise ValueError("Invalid sound recipe content.")
    if (
        not isinstance(data.get("name"), str)
        or not isinstance(data.get("sources"), dict)
        or not isinstance(data.get("tracks"), list)
    ):
        raise ValueError("Malformed sound recipe.")
    if personal and any(not key.startswith("shared:sfx/") for key in data["sources"]):
        raise ValueError("Personal recipes require shared SFX sources.")
    return dict(recipe_id=recipe_id, recipe_version=version, recipe=data)


def _anchor(at, duration):
    if not math.isfinite(at) or not 0 <= at < duration:
        raise ValueError("Choose a cue inside the timeline.")


def _sources(ws, tracks):
    return {path: source_record(ws, path) for path in sorted({e.path for t in tracks for e in t.events})}


def _check_preview(ws, path, version, sources):
    """Reject changes since an audition without requiring previews for ordinary mixes."""
    receipt = (ws.root / path).with_name("audition-sources.json")
    if not receipt.exists():
        return
    if receipt.resolve() != receipt or receipt.stat().st_size > _LIMIT:
        raise ValueError("Invalid audition receipt.")
    data = json.loads(receipt.read_bytes())
    if data.get("version") != version or any(
        data.get("sources", {}).get(key) != value for key, value in sources.items()
    ):
        raise ValueError("Sound source or plan changed since audition. Compare again.")


def save_sfx_recipe(ws, name, path, expected_version, tracks, at, personal=False):
    """Save selected tracks relative to a preview-second anchor, excluding the base."""
    check_portable(path)
    _, plan = read_audio_version(ws, path, expected_version)
    _anchor(at, plan.duration)
    selected = [t for t in plan.tracks if t.name in tracks]
    if len(selected) != len(tracks):
        raise ValueError("Select existing tracks once each.")
    variant = SfxVariant(name=name.strip(), tracks=selected)
    sources = _sources(ws, selected)
    if personal and any(not key.startswith("shared:sfx/") for key in sources):
        raise ValueError("Personal recipes require shared SFX sources. Publish custom drafts first.")
    protected = {e.path for t in plan.tracks if t.role != "sfx" for e in t.events}
    if protected.intersection(sources) or any(
        record.get("processing", {}).get("source") in protected for record in sources.values()
    ):
        raise ValueError("A selected source is also used by a non-SFX track.")
    _check_preview(ws, path, expected_version, sources)
    _check_events(ws, selected, plan.duration)
    data = dict(
        format=_FORMAT,
        name=variant.name,
        sources=sources,
        tracks=shift_tracks(variant.model_dump(mode="json")["tracks"], at, plan.duration, saving=True),
    )
    identity = digest_json(data)
    target = _folder(ws, personal) / (identity + ".json")
    if len(json.dumps(data, indent=2).replace("\n", os.linesep)) > _LIMIT:
        raise ValueError("Sound recipe exceeds 8 MiB.")
    try:
        write_json_atomic(target, data, overwrite=False)
        reused = False
    except FileExistsError:
        reused = True
    result = _load(ws, identity, personal=personal)
    return dict(recipe_id=identity, recipe_version=result["recipe_version"], name=variant.name, reused=reused)


def list_sfx_recipes(ws, query="", personal=False):
    """Search local names, layer names and source paths without decoding recordings."""
    recipes, invalid = [], []
    for path in sorted(_folder(ws, personal).glob("*.json")):
        try:
            entry = _load(ws, path.stem, personal=personal)
            data = entry.pop("recipe")
            layers = [t["name"] for t in data["tracks"]]
            if query.casefold() in " ".join([data["name"], *layers, *data["sources"]]).casefold():
                recipes.append(dict(entry, name=data["name"], layers=layers))
        except (OSError, ValueError, KeyError, TypeError):
            invalid.append(path.stem)
    return dict(recipes=recipes, invalid_ids=invalid)


def inspect_sfx_recipe(ws, recipe_id, personal=False):
    """Read the persisted recipe and check referenced source identities."""
    entry = _load(ws, recipe_id, personal=personal)
    issues = []
    for path, record in entry["recipe"]["sources"].items():
        try:
            if source_record(ws, path) != record:
                issues.append(dict(path=path, reason="changed"))
        except (OSError, ValueError):
            issues.append(dict(path=path, reason="missing or invalid"))
    return dict(entry, source_issues=issues)


def portable_recipe(ws, recipe_id, *, publish_version=None):
    """Check or promote a local recipe whose recordings are already shared."""
    entry = inspect_sfx_recipe(ws, recipe_id)
    data = entry["recipe"]
    if entry["source_issues"] or any(not key.startswith("shared:sfx/") for key in data["sources"]):
        raise ValueError("Sound recipe requires intact shared sources")
    target = _folder(ws, True) / (recipe_id + ".json")
    if target.exists():
        raise FileExistsError("Sound recipe already in Library")
    if publish_version is not None:
        if publish_version != entry["recipe_version"]:
            raise ValueError("Sound recipe changed since review")
        write_json_atomic(target, data, overwrite=False)
    return data["name"], entry["recipe_version"]


def apply_sfx_recipe(ws, path, expected_version, recipe_id, recipe_version, at, prefix="", personal=False):
    """Append verified sound layers to a separately published destination timeline."""
    check_portable(path)
    data, plan = read_audio_version(ws, path, expected_version)
    _anchor(at, plan.duration)
    recipe = _load(ws, recipe_id, recipe_version, personal)["recipe"]
    layers = shift_tracks(recipe["tracks"], at, plan.duration, saving=False)
    for layer in layers:
        layer["name"] = prefix + layer["name"]
        if any(key["at"] > plan.duration for key in layer["envelope"]):
            raise ValueError("Track gain exceeds destination timeline.")
    variant = SfxVariant(name=recipe["name"], tracks=layers)
    data["tracks"].extend(layers)
    AudioTimeline.model_validate(data)
    if _sources(ws, variant.tracks) != recipe["sources"]:
        raise ValueError("Sound source content or provenance changed.")
    _check_events(ws, variant.tracks, plan.duration)
    result = publish_audio_revision(ws, data, len(plan.tracks))
    return dict(
        result, recipe_id=recipe_id, recipe_version=recipe_version, added=[t.name for t in variant.tracks]
    )
