"""Match host-provided scene grants to immutable render inputs."""

import json
import re

from clipflow.infrastructure.json_io import digest_json


def load_grants(raw: str) -> tuple:
    """Ignore invalid configuration and fall back to interactive approval."""
    try:
        entries = json.loads(raw)
        if isinstance(entries, list) and all(
            isinstance(entry, dict) and set(entry) == {"digest", "controls"}
            and isinstance(entry["digest"], str) and isinstance(entry["controls"], dict)
            for entry in entries
        ):
            return tuple(entries)
    except (ValueError, RecursionError):
        pass
    return ()


def scene_grant(entrypoint: str, files: list, parameters: dict, controls: dict) -> dict:
    """Pin the entrypoint, declared files, control types and all fixed values."""
    for key, kind in controls.items():
        value = parameters.get(key)
        if isinstance(value, str):
            if kind == "color" and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                continue
            if kind == "text" and 0 < len(value) <= 128 and all(
                c.isalnum() or c in " -_!?,." for c in value
            ):
                continue
        raise ValueError(f"Invalid or missing scene control: {key}")
    fixed = {k: v for k, v in parameters.items() if k not in controls}
    digest = digest_json(["clipflow.scene/1", entrypoint, files, fixed, controls])
    return {"digest": digest, "controls": controls}


def matches_grant(grants: tuple, entrypoint: str, files: list, parameters: dict) -> bool:
    """Evaluate the same file hashes used to verify the staged render."""
    for grant in grants:
        try:
            if grant == scene_grant(entrypoint, files, parameters, grant["controls"]):
                return True
        except ValueError:
            continue
    return False
