"""Archive explicitly supplied edit sources without executing project code."""

import ast
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel, ConfigDict, Field

from clipflow.application.mcp import review_memory as memory
from clipflow.contracts.effect_stack import EffectStack
from clipflow.infrastructure.json_io import digest_json, write_json_atomic


class Cue(BaseModel):
    """Describe an authored effect on the output frame clock."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=120)
    start_frame: int = Field(ge=0)
    duration_frames: int = Field(gt=0)
    stack: EffectStack | None = None


class Sources(BaseModel):
    """Inspect a video or archive its explicitly named workspace Python scripts."""

    model_config = ConfigDict(extra="forbid", strict=True)
    video: str = Field(min_length=1)
    scripts: list[str] | None = Field(default=None, min_length=1)
    fps: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    effects: list[Cue] = Field(default_factory=list)


def _safe(ws, path):
    if path.resolve() != path or ws.contained(path) != path:
        raise ValueError("Expected an unredirected workspace path.")
    return path


def _root(ws):
    return _safe(ws, ws.root / ".clipflow-library" / "edit-sources")


def _object(ws, digest, suffix):
    if (
        len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or suffix not in (".py", ".json")
    ):
        raise ValueError("Invalid source identity.")
    return _safe(ws, _root(ws) / "objects" / (digest + suffix))


def _store(ws, name, kind):
    path = _safe(ws, ws.root / name)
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
        from clipflow.contracts.project import ProjectPlan

        ProjectPlan.model_validate_json(data)
    else:
        from clipflow.contracts.composition import Composition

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
                os.link(temp.name, dest)
            except FileExistsError:
                pass
        finally:
            Path(temp.name).unlink(missing_ok=True)
    if memory._digest(dest) != digest:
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
    return _safe(ws, _root(ws) / "renders" / digest_json([video, digest]))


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
    path = _safe(ws, _folder(ws, video, digest) / (digest_json(record) + ".json"))
    try:
        write_json_atomic(path, record, overwrite=False)
    except FileExistsError:
        if json.loads(path.read_bytes()) != record:
            raise ValueError("Damaged render manifest.") from None
    return path.relative_to(ws.root).as_posix()


def inspect_sources(ws, video, digest):
    """Validate the lookup key, manifest and archived bytes, independently of working copies."""
    manifests = []
    damaged = False
    try:
        for path in sorted(_folder(ws, video, digest).glob("*.json")):
            try:
                row = json.loads(_safe(ws, path).read_bytes())
                if (
                    not isinstance(row, dict)
                    or digest_json(row) != path.stem
                    or row["format"] != "clipflow.sources/1"
                    or row["video"] != video
                    or row["sha256"] != digest
                    or not row["sources"]
                ):
                    raise ValueError("Invalid source manifest.")
                for item in row["sources"]:
                    suffix = ".py" if item["kind"] == "script" else ".json"
                    obj = _object(ws, item["sha256"], suffix)
                    if (
                        obj.relative_to(ws.root).as_posix() != item["snapshot"]
                        or memory._digest(obj) != item["sha256"]
                    ):
                        raise ValueError("Invalid source snapshot.")
                manifests.append(path.relative_to(ws.root).as_posix())
            except (OSError, ValueError, KeyError, TypeError):
                damaged = True
    except (OSError, ValueError):
        damaged = True
    return dict(status="ready" if manifests else "damaged" if damaged else "missing", manifests=manifests)


def sources(ws, request):
    """Inspect an export, optionally collecting the scripts the editor identifies."""
    path = ws.video(request.video, allow_generated=True)
    video = path.relative_to(ws.root).as_posix()
    digest = memory._digest(path)
    if request.scripts:
        bind(ws, video, digest, snapshot_scripts(ws, request.scripts), request.fps, request.effects)
    elif request.effects or request.fps:
        raise ValueError("Only supply effects or fps with scripts.")
    return inspect_sources(ws, video, digest)


def collect_render(ws, video, report, digest=None):
    """Capture only the plan pinned by a native renderer."""
    path = ws.video(video, allow_generated=True)
    for field, filename, kind in (
        ("plan", "project.json", "project"),
        ("composition", "pinned.composition.json", "composition"),
    ):
        if report.get(field) and ws.root / report[field] == path.with_name(filename):
            files = [_store(ws, report[field], kind)]
            return bind(ws, path.relative_to(ws.root).as_posix(), digest or memory._digest(path), files)
    return None
