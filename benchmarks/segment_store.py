"""Experimental, single-writer Live history. Only use in a new disposable benchmark root."""

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

from clipflow.core.files import StagingDirectory, file_digest, publish_new, write_json_atomic
from clipflow.live.edits.segments import assemble, packet_groups
from clipflow.live.edits.versions import VERSIONS, publish


class TrialStore:
    """Separate encoded tracks and keep their original interleaving recipe per Live version."""

    def __init__(self, root: Path, capacity: int = 2) -> None:
        if capacity < 1:
            raise ValueError("At least one playback file is required")
        root.mkdir()  # Refuse every existing directory, especially a user's Live folder.
        self.live = root / "output/live"
        self.blocks = root / "blocks"
        self.blocks.mkdir()
        self.capacity = capacity
        self.hot: OrderedDict[Path, tuple[int, int, int]] = OrderedDict()
        self.files: dict[str, Path] = {}
        self.recipes: dict[Path, Path] = {}

    @staticmethod
    def _identity(path: Path) -> tuple[int, int, int]:
        info = path.lstat()
        return info.st_ino, info.st_size, info.st_mtime_ns

    def _put(self, data: bytearray) -> str:
        key = hashlib.sha256(data).hexdigest()
        path = self.blocks / key
        if path.exists():
            if file_digest(path) != key:
                raise ValueError("Damaged shared block")
        else:
            with path.open("xb") as out:
                out.write(data)
        return key

    def add(self, source: Path, why: str, *, defer: bool = False) -> Path:
        """Publish a private snapshot, then index it without re-encoding any packets."""
        path = publish(source, self.live, why=why)
        row = json.loads((self.live / VERSIONS).read_text(encoding="utf8"))[path.name]
        self.files[row["id"]] = path
        self.hot[path] = self._identity(path)
        if not defer:
            self.trim()
        return path

    def _archive(self, path: Path) -> None:
        """Archive only the older snapshots that would otherwise leave the playback cache."""
        row = json.loads((self.live / VERSIONS).read_text(encoding="utf8"))[path.name]
        digest = hashlib.sha256()
        groups = []
        with path.open("rb") as reader:
            for runs in packet_groups(path):
                tracks: dict[int, bytearray] = {}
                for stream, length in runs:
                    data = reader.read(length)
                    if len(data) != length:
                        raise ValueError("Truncated MP4")
                    digest.update(data)
                    tracks.setdefault(stream, bytearray()).extend(data)
                groups.append(dict(runs=runs, keys={str(i): self._put(data) for i, data in tracks.items()}))
        recipe = self.blocks / (path.stem + ".json")
        write_json_atomic(recipe, dict(groups=groups, sha256=digest.hexdigest(), row=row), overwrite=False)
        self.recipes[path] = recipe

    def trim(self) -> None:
        """Evict only unchanged disposable copies registered by this run. Skip busy files."""
        for path in list(self.hot)[:-self.capacity]:
            if self._identity(path) != self.hot[path]:
                raise ValueError("Playback file changed outside the trial")
            if path not in self.recipes:
                self._archive(path)
            if self._identity(path) != self.hot[path]:
                raise ValueError("Playback file changed during archival")
            try:
                path.unlink()
            except PermissionError:
                continue
            del self.hot[path]

    def open(self, path: Path, *, defer: bool = False) -> Path:
        """Restore a byte-identical Live MP4 and keep its original revision and note keys."""
        if path in self.hot:
            if self._identity(path) != self.hot[path]:
                raise ValueError("Playback file changed outside the trial")
            self.hot.move_to_end(path)
            return path
        with StagingDirectory(self.live, ".restore-") as tmp:
            staged = Path(tmp) / "video.part"
            recipe = assemble(self.recipes[path], staged)
            ledger = json.loads((self.live / VERSIONS).read_text(encoding="utf8"))
            inode, size, modified = self._identity(staged)
            ledger[path.name] = dict(recipe["row"], inode=inode, size=size, modified=modified)
            publish_new(staged, path)
            try:
                write_json_atomic(self.live / VERSIONS, ledger)
            except Exception:
                os.rename(path, staged)
                raise
        self.hot[path] = self._identity(path)
        if not defer:
            self.trim()
        return path
