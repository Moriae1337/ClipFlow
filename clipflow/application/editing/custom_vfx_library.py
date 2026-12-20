"""Store trusted authoring artifacts without importing or invoking saved Python code."""

import ast
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from clipflow.application.editing.personal_effects import Tag
from clipflow.infrastructure.data_paths import library_root
from clipflow.infrastructure.json_io import digest_json

_SOURCE = "effect.py"
_PREVIEW = "preview.mp4"
_MANIFEST = "manifest.json"


class _Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    format: Literal["clipflow.python-vfx/1"]
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=400)
    tags: list[Tag] = Field(max_length=16)
    source_sha256: str
    preview_sha256: str
    revision: str


def _safe(path: Path) -> Path:
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Use unredirected VFX package paths.")
    return path


def _slug(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", value) or re.fullmatch(
        r"con|prn|aux|nul|(?:com|lpt)[1-9]", value
    ):
        raise ValueError("Use a portable lowercase VFX folder name.")
    return value


def _read(path: Path) -> bytes:
    if not _safe(path).is_file():
        raise ValueError(f"Missing VFX file: {path.name}")
    return path.read_bytes()


def canonical_source(source: bytes) -> bytes:
    """Normalize LF and CRLF only, preserving all other bytes and the final newline."""
    normalized = source.replace(b"\r\n", b"\n")
    return source if b"\r" in normalized else normalized


def _source_versions(source: bytes):
    """Try original bytes first, then legacy editor conversions including a mixed final EOL."""
    yield source
    lf = canonical_source(source)
    if b"\r" in lf:
        return
    if lf != source:
        yield lf
    crlf = lf.replace(b"\n", b"\r\n")
    yield crlf
    if lf.endswith(b"\n"):
        yield lf[:-1] + b"\r\n"
        yield crlf[:-2] + b"\n"


def _validate_media(source: bytes, preview: bytes) -> None:
    import av

    tree = ast.parse(source, filename=_SOURCE)
    compile(tree, _SOURCE, "exec", dont_inherit=True)
    if not any(isinstance(node, ast.FunctionDef) and node.name == "render" for node in tree.body):
        raise ValueError("Expected a top-level render function in effect.py.")
    with av.open(BytesIO(preview), format="mp4") as media:
        if len(media.streams.video) != 1 or media.streams.audio or next(media.decode(video=0), None) is None:
            raise ValueError("Expected one silent preview video.")


def _metadata(folder: Path) -> _Manifest:
    _safe(folder)
    manifest = _Manifest.model_validate_json(_read(folder / _MANIFEST))
    if manifest.revision != digest_json(manifest.model_dump(exclude={"revision"})):
        raise ValueError("VFX metadata changed.")
    return manifest


def _load(folder: Path):
    manifest = _metadata(folder)
    source = _read(folder / _SOURCE)
    preview = _read(folder / _PREVIEW)
    if sha256(preview).hexdigest() == manifest.preview_sha256:
        for version in _source_versions(source):
            if sha256(version).hexdigest() == manifest.source_sha256:
                return manifest, version, preview
    raise ValueError("VFX package changed. Check the manifest, source and preview.")


def _store(folder: Path, manifest: _Manifest, source: bytes, preview: bytes) -> dict:
    """Expose all three files together and never replace an existing version."""
    _safe(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    reused = folder.exists()
    if not reused:
        with TemporaryDirectory(prefix=".pending-", dir=folder.parent) as tmp:
            stage = Path(tmp)
            (stage / _SOURCE).write_bytes(source)
            (stage / _PREVIEW).write_bytes(preview)
            (stage / _MANIFEST).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            try:
                stage.rename(folder)
            except OSError:
                if not folder.exists():
                    raise
                reused = True
    if reused and _load(folder)[0] != manifest:
        raise ValueError("VFX folder already holds another revision. Choose a new slug.")
    return dict(slug=folder.name, path=str(folder), revision=manifest.revision, reused=reused)


class CustomVFXLibrary:
    """Keep single-file Python effects local until an explicit personal publication."""

    def __init__(self, workspace):
        self.root = Path(workspace).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Expected a workspace directory.")

    def _folder(self, personal: bool) -> Path:
        if personal:
            root = library_root()
            if root is None:
                raise ValueError("Set CLIPFLOW_LIBRARY_DIR or CLIPFLOW_DATA_DIR for personal effects.")
            return _safe(root / "effects" / "vfx" / "custom")
        return _safe(self.root / ".clipflow-library" / "vfx" / "custom")

    def _input(self, name) -> bytes:
        path = _safe(self.root / name)
        if not path.is_relative_to(self.root):
            raise ValueError("VFX inputs must belong to the workspace.")
        return _read(path)

    def save(
        self,
        slug: str,
        *,
        source,
        preview,
        name: str,
        description: str,
        tags=(),
        render=None,
        params=None,
        keep_variant: bool = False,
    ) -> dict:
        """Snapshot a workspace script and silent MP4 without executing the script."""
        folder = self._folder(False) / _slug(slug)
        if isinstance(tags, str):
            raise ValueError("Pass tags as a sequence of strings.")
        code, movie = canonical_source(self._input(source)), self._input(preview)
        _validate_media(code, movie)
        metadata = _Manifest(
            format="clipflow.python-vfx/1",
            name=name,
            description=description,
            tags=list(tags),
            source_sha256=sha256(code).hexdigest(),
            preview_sha256=sha256(movie).hexdigest(),
            revision="",
        )
        # Re-saving an older snapshot must retain its pinned ID and source digest.
        package_source = code
        if folder.exists():
            old, stored, _ = _load(folder)
            if canonical_source(stored) == code:
                package_source = stored
                metadata = metadata.model_copy(update={"source_sha256": old.source_sha256})
        revision = digest_json(metadata.model_dump(exclude={"revision"}))
        from clipflow.application.mcp.visual_checks import python_check

        if (render is None) != (params is None):
            raise ValueError("Pass trusted render and params together.")
        matches = []
        source_hashes = {sha256(v).hexdigest() for v in _source_versions(code)}
        for personal in (False, True):
            for existing in self.list_packages(personal=personal):
                if not personal and existing == slug:
                    continue
                try:
                    candidate = self.metadata(existing, personal=personal)
                    if candidate["source_sha256"] not in source_hashes:
                        continue
                    entry = self.inspect(existing, personal=personal)
                except (OSError, ValueError):
                    continue
                key = "python:" + entry["revision"]
                matches.append(key)
                if (
                    not keep_variant
                    and not folder.exists()
                    and entry["preview_sha256"] == metadata.preview_sha256
                ):
                    local = self._folder(False) / existing
                    if personal and local.exists():
                        continue
                    if personal:
                        manifest, code, movie = _load(self._folder(True) / existing)
                        _store(local, manifest, code, movie)
                    return dict(
                        slug=existing,
                        path=str(local),
                        revision=entry["revision"],
                        reused=True,
                        duplicate_check=dict(status="reused", id=key, reason="Identical source and preview."),
                    )
        report = python_check(self.root, revision, code, render, params)
        if matches:
            report["same_source"] = sorted(set(matches))
        receipt = _store(folder, metadata.model_copy(update={"revision": revision}), package_source, movie)
        return dict(receipt, duplicate_check=report)

    def publish(self, slug: str, *, revision: str) -> dict:
        """Copy an explicitly selected project revision into the personal library."""
        manifest, code, movie = _load(self._folder(False) / _slug(slug))
        if revision != manifest.revision:
            raise ValueError("VFX revision mismatch.")
        _validate_media(code, movie)
        return _store(self._folder(True) / slug, manifest, code, movie)

    def metadata(self, slug: str, *, personal: bool = False) -> dict:
        """Read only the manifest for ranking. Verify assets separately on use."""
        return _metadata(self._folder(personal) / _slug(slug)).model_dump()

    def verified_source(self, slug: str, revision: str, *, personal: bool = False) -> bytes:
        """Read the exact source bytes matching a verified package revision."""
        manifest, code, _ = _load(self._folder(personal) / _slug(slug))
        if manifest.revision != revision:
            raise ValueError("VFX revision mismatch.")
        return code

    def preview(self, slug: str, revision: str, *, personal: bool = False) -> bytes:
        """Read a pinned, integrity-checked demonstration without importing the script."""
        manifest, _, movie = _load(self._folder(personal) / _slug(slug))
        if manifest.revision != revision:
            raise ValueError("VFX revision mismatch.")
        return movie

    def inspect(self, slug: str, *, personal: bool = False) -> dict:
        """Check file integrity and return metadata without importing Python."""
        folder = self._folder(personal) / _slug(slug)
        manifest, _, _ = _load(folder)
        return dict(slug=slug, path=str(folder), **manifest.model_dump())

    def list_packages(self, *, personal: bool = False) -> list[str]:
        """List complete package folders without loading their contents."""
        if personal and library_root() is None:
            return []
        root = self._folder(personal)
        names = []
        for folder in root.glob("[a-z0-9]*"):
            try:
                slug = _slug(folder.name)
                if _safe(folder).is_dir() and all(
                    _safe(folder / name).is_file() for name in (_MANIFEST, _SOURCE, _PREVIEW)
                ):
                    names.append(slug)
            except (OSError, ValueError):
                continue
        return sorted(names)
