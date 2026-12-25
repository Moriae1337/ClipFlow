"""Store explicitly selected effect snapshots and their immutable sound assets."""

import base64
import re
from hashlib import sha256
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from clipflow.core.files import direct, write_json_atomic
from clipflow.core.paths import library_root

Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)]


class Publication(BaseModel):
    """Save a local recipe to the personal library only at the user's request."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    recipe_id: str = Field(pattern=r"^(custom:)?[0-9a-f]{64}$")
    description: str = Field(min_length=1, max_length=400)
    tags: list[Tag] = Field(default_factory=list, max_length=16)

    def metadata(self):
        """Expose searchable annotations separately from the immutable recipe."""
        return dict(scope="personal", description=self.description, tags=self.tags)


class SoundPublication(Publication):
    """Collect selected SFX recordings with a pinned recipe version."""

    recipe_version: str = Field(pattern=r"^[0-9a-f]{64}$")


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["clipflow.personal/1"]
    request: SoundPublication | Publication
    snapshot: str
    checksum: str


def _folder(kind):
    root = library_root()
    if root is None:
        raise ValueError("Set CLIPFLOW_DATA_DIR or CLIPFLOW_LIBRARY_DIR for personal recipes.")
    if kind not in {"vfx", "sfx", "assets"}:
        raise ValueError("Invalid library folder.")
    return direct(root / "effects" / kind)


def keys(kind):
    """Discover personal entries without creating a library."""
    if library_root() is None:
        return []
    folder = _folder(kind)
    roots = [folder]
    if kind == "vfx":
        roots.append(direct(folder / "recipes"))
    return sorted({p.stem for root in roots for p in root.glob("*.json")})


def _path(kind, key):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid personal recipe ID.")
    folder = _folder(kind)
    if kind == "vfx":
        current = direct(folder / "recipes" / (key + ".json"))
        if current.exists():
            return current
        legacy = direct(folder / (key + ".json"))
        return legacy if legacy.exists() else current
    return direct(folder / (key + ".json"))


def read(kind, key):
    """Verify a portable snapshot and preserve its exact original byte revision."""
    path = _path(kind, key)
    if not path.is_file() or path.stat().st_size > 12 * 1024 * 1024:
        raise ValueError("Missing or oversized personal recipe.")
    entry = _Entry.model_validate_json(path.read_bytes())
    request = entry.request
    audio = kind == "sfx"
    raw = base64.b64decode(entry.snapshot, validate=True)
    if (
        isinstance(request, SoundPublication) != audio
        or request.recipe_id != (key if audio else "custom:" + key)
        or sha256(raw).hexdigest() != (request.recipe_version if audio else key)
        or entry.checksum != _checksum(request, raw)
    ):
        raise ValueError("Modified personal recipe.")
    return raw, request.metadata()


def _checksum(request, raw):
    return sha256(request.model_dump_json().encode() + raw).hexdigest()


def publish(request, raw):
    """Commit the entry last so partial media copies never appear in discovery."""
    audio = isinstance(request, SoundPublication)
    kind = "sfx" if audio else "vfx"
    key = request.recipe_id.removeprefix("custom:")
    path = _path(kind, key)
    if sha256(raw).hexdigest() != (request.recipe_version if audio else key):
        raise ValueError("Recipe changed during publication.")
    entry = _Entry(
        format="clipflow.personal/1",
        request=request,
        snapshot=base64.b64encode(raw).decode(),
        checksum=_checksum(request, raw),
    )
    try:
        write_json_atomic(path, entry.model_dump(), overwrite=False)
        reused = False
    except FileExistsError:
        if read(kind, key) != (raw, request.metadata()):
            raise ValueError("Personal recipe already exists with different metadata.") from None
        reused = True
    return dict(**request.model_dump(), scope="personal", reused=reused)
