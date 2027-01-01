"""Store Python visual effects without importing or running their code."""

import ast
import re
from collections.abc import Sequence
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from clipflow.core.files import StagingDirectory, digest_json, direct
from clipflow.core.paths import library_root

Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)]

_SOURCE = "effect.py"
_MANIFEST = "manifest.json"
_FORMAT = "clipflow.python-vfx/1"


class _Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    format: str
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=400)
    tags: list[Tag] = Field(max_length=16)
    source_sha256: str
    preview_sha256: str
    revision: str


def _slug(value: str) -> str:
    """Require a folder name that is valid on every system."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", value) or re.fullmatch(
        r"con|prn|aux|nul|(?:com|lpt)[1-9]", value
    ):
        raise ValueError("Use a portable lowercase effect folder name.")
    return value


def _read(path: Path) -> bytes:
    if not direct(path).is_file():
        raise ValueError(f"Missing effect file: {path.name}")
    return path.read_bytes()


def _canonical_source(source: bytes) -> bytes:
    """Normalize LF and CRLF only, preserving all other bytes and the final newline."""
    normalized = source.replace(b"\r\n", b"\n")
    return source if b"\r" in normalized else normalized


class CustomVFXLibrary:
    """Keep each Python effect and its silent preview as one immutable revision, local until published."""

    key_prefix = "python:"
    preview_file = "preview.mp4"

    def __init__(self, workspace: str | Path = ".") -> None:
        self.root = Path(workspace).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Expected a workspace directory.")

    @staticmethod
    def _check_media(source: bytes, preview: bytes) -> None:
        """Require a `render` function and one silent video, without running the source."""
        tree = ast.parse(source, filename=_SOURCE)
        compile(tree, _SOURCE, "exec", dont_inherit=True)
        if not any(isinstance(node, ast.FunctionDef) and node.name == "render" for node in tree.body):
            raise ValueError("Expected a top-level render function in effect.py.")
        import av  # Workers and the Library list import this module without decoding video.

        with av.open(BytesIO(preview), format="mp4") as media:
            if len(media.streams.video) != 1 or media.streams.audio or next(media.decode(video=0), None) is None:
                raise ValueError("Expected one silent preview video.")

    def _metadata(self, folder: Path) -> _Manifest:
        """Read a manifest that still matches its own revision."""
        direct(folder)
        manifest = _Manifest.model_validate_json(_read(folder / _MANIFEST))
        if manifest.format != _FORMAT:
            raise ValueError("Unexpected effect package format.")
        if manifest.revision != digest_json(manifest.model_dump(exclude={"revision"})):
            raise ValueError("Effect metadata changed.")
        return manifest

    def _load(self, folder: Path) -> tuple[_Manifest, bytes, bytes]:
        """Read the manifest, source and preview, checking both files against it."""
        manifest = self._metadata(folder)
        source = _read(folder / _SOURCE)
        preview = _read(folder / self.preview_file)
        if (
            sha256(preview).hexdigest() != manifest.preview_sha256
            or sha256(source).hexdigest() != manifest.source_sha256
        ):
            raise ValueError("Effect package changed. Check the manifest, source and preview.")
        return manifest, source, preview

    def _store(self, folder: Path, manifest: _Manifest, source: bytes, preview: bytes) -> dict:
        """Expose all three files together and never replace an existing version."""
        direct(folder)
        folder.parent.mkdir(parents=True, exist_ok=True)
        reused = folder.exists()
        if not reused:
            with StagingDirectory(prefix=".pending-", dir=folder.parent) as tmp:
                stage = Path(tmp)
                (stage / _SOURCE).write_bytes(source)
                (stage / self.preview_file).write_bytes(preview)
                (stage / _MANIFEST).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
                try:
                    stage.rename(folder)
                except OSError:
                    if not folder.exists():
                        raise
                    reused = True
        if reused and self._load(folder)[0] != manifest:
            raise ValueError("Effect folder already holds another revision. Choose a new slug.")
        return dict(slug=folder.name, path=str(folder), revision=manifest.revision, reused=reused)

    def _folder(self, personal: bool) -> Path:
        if personal:
            root = library_root()
            if root is None:
                raise ValueError("Set CLIPFLOW_LIBRARY_DIR or CLIPFLOW_DATA_DIR for personal effects.")
            return direct(root / "effects/vfx/custom")
        return direct(self.root / ".clipflow-library/vfx/custom")

    def _input(self, name: str | Path) -> bytes:
        """Read a file of the workspace."""
        path = direct(self.root / name)
        if not path.is_relative_to(self.root):
            raise ValueError("Effect inputs must belong to the workspace.")
        return _read(path)

    def save(
        self, slug: str, *, source: str | Path, preview: str | Path, name: str, description: str,
        tags: Sequence[str] = (), keep_variant: bool = False,
    ) -> dict:
        """Snapshot a workspace script and preview without executing the script.

        Args:
            slug: Folder name of the package.
            source: Script with a top-level `render` function, inside the workspace.
            preview: Silent MP4 inside the workspace.
            keep_variant: Save another package even when the same script and preview already exist.

        Returns:
            The `slug`, `path`, `revision`, whether it was `reused` and, if any, other packages with the
            `same_source`.
        """
        folder = self._folder(False) / _slug(slug)
        if isinstance(tags, str):
            raise ValueError("Pass tags as a sequence of strings.")
        code, media = _canonical_source(self._input(source)), self._input(preview)
        self._check_media(code, media)
        metadata = _Manifest(
            format=_FORMAT,
            name=name,
            description=description,
            tags=list(tags),
            source_sha256=sha256(code).hexdigest(),
            preview_sha256=sha256(media).hexdigest(),
            revision="",
        )
        revision = digest_json(metadata.model_dump(exclude={"revision"}))
        matches = []
        for personal in (False, True):
            for existing in self.list_packages(personal=personal):
                if not personal and existing == slug:
                    continue
                try:
                    candidate = self.metadata(existing, personal=personal)
                    if candidate["source_sha256"] != metadata.source_sha256:
                        continue
                    entry, source_bytes, preview_bytes = self._pinned(existing, candidate["revision"], personal=personal)
                except (OSError, ValueError):
                    continue
                key = self.key_prefix + entry.revision
                matches.append(key)
                if (
                    not keep_variant
                    and not folder.exists()
                    and entry.preview_sha256 == metadata.preview_sha256
                ):
                    local = self._folder(False) / existing
                    if personal and local.exists():
                        continue
                    if personal:
                        self._store(local, entry, source_bytes, preview_bytes)
                    return dict(
                        slug=existing,
                        path=str(local),
                        revision=entry.revision,
                        reused=True,
                    )
        receipt = self._store(folder, metadata.model_copy(update={"revision": revision}), code, media)
        return dict(receipt, same_source=sorted(set(matches))) if matches else receipt

    def publish(self, slug: str, *, revision: str) -> dict:
        """Copy an explicitly selected project revision into the personal library."""
        manifest, code, media = self._pinned(slug, revision, personal=False)
        self._check_media(code, media)
        return self._store(self._folder(True) / slug, manifest, code, media)

    def metadata(self, slug: str, *, personal: bool = False) -> dict:
        """Read only the manifest for ranking. Verify assets separately on use."""
        return self._metadata(self._folder(personal) / _slug(slug)).model_dump()

    def _pinned(self, slug: str, revision: str, *, personal: bool) -> tuple[_Manifest, bytes, bytes]:
        """Load a package only if it still holds the expected revision."""
        package = self._load(self._folder(personal) / _slug(slug))
        if package[0].revision != revision:
            raise ValueError("Effect revision mismatch.")
        return package

    def effects(self) -> tuple[dict[str, dict], int]:
        """Return saved effects by revision and the number of damaged packages.

        A project copy hides the personal copy of the same revision.
        """
        found: dict[str, dict] = {}
        damaged = 0
        for personal in (False, True):
            for slug in self.list_packages(personal=personal):
                try:
                    row = self.metadata(slug, personal=personal)
                except (ValueError, OSError):
                    damaged += 1
                    continue
                found.setdefault(self.key_prefix + row["revision"],
                                 dict(row, slug=slug, scope="personal" if personal else "project"))
        return found, damaged

    def effect_source(self, effect_id: str) -> bytes:
        """Read the verified source of a revision ID."""
        row = self.effects()[0].get(effect_id)
        if row is None:
            raise ValueError("Unknown Python effect revision.")
        return self.verified_source(row["slug"], row["revision"], personal=row["scope"] == "personal")

    def verified_source(self, slug: str, revision: str, *, personal: bool = False) -> bytes:
        """Read the exact source bytes matching a verified package revision."""
        return self._pinned(slug, revision, personal=personal)[1]

    def inspect(self, slug: str, *, personal: bool = False) -> dict:
        """Check file integrity and return metadata without importing Python."""
        folder = self._folder(personal) / _slug(slug)
        manifest, _, _ = self._load(folder)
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
                if direct(folder).is_dir() and all(
                    direct(folder / name).is_file() for name in (_MANIFEST, _SOURCE, self.preview_file)
                ):
                    names.append(slug)
            except (OSError, ValueError):
                continue
        return sorted(names)
