"""Store visual recipes explicitly published to the personal library."""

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


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["clipflow.personal/1"]
    request: Publication
    snapshot: str
    checksum: str


def _folder():
    root = library_root()
    return direct(root / "effects" / "vfx" / "recipes") if root else None


def keys():
    """Discover personal recipes without creating a library."""
    folder = _folder()
    return sorted(path.stem for path in folder.glob("*.json")) if folder else []


def _path(key):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid personal recipe ID.")
    folder = _folder()
    if folder is None:
        raise ValueError("Set CLIPFLOW_DATA_DIR or CLIPFLOW_LIBRARY_DIR for personal recipes.")
    return direct(folder / (key + ".json"))


def read(key):
    """Verify a portable snapshot and preserve its exact original byte revision."""
    path = _path(key)
    if not path.is_file() or path.stat().st_size > 12 * 1024 * 1024:
        raise ValueError("Missing or oversized personal recipe.")
    entry = _Entry.model_validate_json(path.read_bytes())
    request = entry.request
    raw = base64.b64decode(entry.snapshot, validate=True)
    if (
        request.recipe_id != "custom:" + key
        or sha256(raw).hexdigest() != key
        or entry.checksum != _checksum(request, raw)
    ):
        raise ValueError("Modified personal recipe.")
    return raw, request.metadata()


def _checksum(request, raw):
    return sha256(request.model_dump_json().encode() + raw).hexdigest()


def publish(request: Publication, raw: bytes):
    """Save the snapshot atomically and reuse an identical publication."""
    key = request.recipe_id.removeprefix("custom:")
    path = _path(key)
    if request.recipe_id != "custom:" + key or sha256(raw).hexdigest() != key:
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
        if read(key) != (raw, request.metadata()):
            raise ValueError("Personal recipe already exists with different metadata.") from None
        reused = True
    return dict(**request.model_dump(), scope="personal", reused=reused)
