"""Archive explicitly supplied edit sources without executing project code."""

import ast
import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel, ConfigDict, Field

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.files import digest_json, file_digest, publish_new, write_json_atomic


class Cue(BaseModel):
    """Describe an authored effect on the output frame clock."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=120)
    start_frame: int = Field(ge=0)
    duration_frames: int = Field(gt=0)
    stack: EffectStack | None = None


def _root(ws):
    return ws.direct(ws.root / ".clipflow-library" / "edit-sources")


def _object(ws, digest, suffix):
    if (
        len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or suffix not in (".py", ".json")
    ):
        raise ValueError("Invalid source identity.")
    return ws.direct(_root(ws) / "objects" / (digest + suffix))


def _store(ws, name, kind):
    path = ws.direct(ws.root / name)
    suffix = ".py" if kind == "script" else ".json"
    if path.suffix.lower() != suffix or not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Expected a workspace source up to 16 MiB.")
    data = path.read_bytes()
    if kind == "script":
        try:
            tree = ast.parse(data)
        except SyntaxError as exc:
            raise ValueError("Expected a valid Python source file.") from exc
        if not tree.body:
            raise ValueError("Empty script.")
    elif kind == "project":
        from clipflow.core.contracts.project import ProjectPlan

        ProjectPlan.model_validate_json(data)
    else:
        from clipflow.core.contracts.composition import Composition

        Composition.model_validate_json(data)
    return _archive(ws, data, kind, suffix, path.relative_to(ws.root).as_posix())


def snapshot_effect(ws, data):
    """Preserve verified Python package bytes without accepting an external file path."""
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("Expected an effect source up to 16 MiB.")
    return _archive(ws, data, "script", ".py", "effect.py")


def _archive(ws, data, kind, suffix, original):
    digest = sha256(data).hexdigest()
    dest = _object(ws, digest, suffix)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = NamedTemporaryFile(dir=dest.parent, delete=False)
        try:
            with temp:
                temp.write(data)
            try:
                publish_new(temp.name, dest)
            except FileExistsError:
                pass
        finally:
            Path(temp.name).unlink(missing_ok=True)
    if file_digest(dest) != digest:
        raise ValueError("Damaged edit source archive.")
    return dict(
        kind=kind,
        original=original,
        snapshot=dest.relative_to(ws.root).as_posix(),
        sha256=digest,
    )


def snapshot_scripts(ws, scripts):
    """Capture the current bytes of explicitly named scripts."""
    return [_store(ws, name, "script") for name in dict.fromkeys(scripts)]


def _folder(ws, video, digest):
    return ws.direct(_root(ws) / "renders" / digest_json([video, digest]))


def bind(ws, video, digest, files, fps=None, effects=()):
    """Bind a source set to one workspace path and exact render content."""
    if not files or (effects and not fps):
        raise ValueError("Provide sources and an output fps for timed effects.")
    record = dict(
        format="clipflow.sources/1",
        video=video,
        sha256=digest,
        sources=files,
        fps=fps,
        effects=[cue.model_dump(mode="json", exclude_none=True) for cue in effects],
    )
    path = ws.direct(_folder(ws, video, digest) / (digest_json(record) + ".json"))
    try:
        write_json_atomic(path, record, overwrite=False)
    except FileExistsError:
        if json.loads(path.read_bytes()) != record:
            raise ValueError("Damaged render manifest.") from None
    return path.relative_to(ws.root).as_posix()
