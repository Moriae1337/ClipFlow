"""Store explicitly selected effect snapshots and their immutable sound assets."""

import base64
import os
import re
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from clipflow.infrastructure.data_paths import library_root
from clipflow.infrastructure.json_io import write_json_atomic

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


def _safe(path):
    if path.resolve() != path:
        raise ValueError("Redirected personal library path.")
    return path


def _folder(kind):
    root = library_root()
    if root is None:
        raise ValueError("Set CLIPFLOW_DATA_DIR or CLIPFLOW_LIBRARY_DIR for personal recipes.")
    if kind not in {"vfx", "sfx", "assets"}:
        raise ValueError("Invalid library folder.")
    return _safe(root / "effects" / kind)


def keys(kind):
    """Discover personal entries without creating a library."""
    if library_root() is None:
        return []
    folder = _folder(kind)
    roots = [folder]
    if kind == "vfx":
        roots.append(_safe(folder / "recipes"))
    return sorted({p.stem for root in roots for p in root.glob("*.json")})


def _path(kind, key):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid personal recipe ID.")
    folder = _folder(kind)
    if kind == "vfx":
        current = _safe(folder / "recipes" / (key + ".json"))
        if current.exists():
            return current
        legacy = _safe(folder / (key + ".json"))
        return legacy if legacy.exists() else current
    return _safe(folder / (key + ".json"))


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


def asset(reference, digest):
    """Address a collected effect by content, never by a project-relative directory."""
    suffix = Path(reference).suffix.lower()
    if not re.fullmatch("[0-9a-f]{64}", digest) or not re.fullmatch(r"\.[a-z0-9]+", suffix):
        raise ValueError("Invalid personal sound asset.")
    return _safe(_folder("assets") / (digest + suffix))


def verify(path, digest):
    """Check the entire recording before using it."""
    check = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            check.update(block)
    if check.hexdigest() != digest:
        raise ValueError("Personal sound asset changed.")


def collect(source, target, digest):
    """Install a verified independent copy without replacing any existing recording."""
    _safe(target)
    if target.exists():
        verify(target, digest)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=target.parent, delete=False)
    path = Path(temp.name)
    try:
        with temp, source.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                temp.write(block)
        verify(path, digest)
        try:
            os.link(path, target)
        except FileExistsError:
            verify(target, digest)
    finally:
        path.unlink(missing_ok=True)
