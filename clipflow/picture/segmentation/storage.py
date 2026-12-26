"""Store mask tracks and their revisions."""

import hashlib
import json
import re
import struct
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import cv2
import numpy as np

from clipflow.core.contracts.mask import MaskTrack
from clipflow.core.files import publish_new


def check_mask(mask: np.ndarray) -> None:
    """Reject anything but a nonempty two-dimensional uint8 picture."""
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty 2D uint8 mask.")


def _snapshot(mask: np.ndarray, shape: tuple[int, ...] | None) -> np.ndarray:
    """Store pixels in immutable bytes so callers cannot re-enable writes."""
    check_mask(mask)
    if shape is not None and mask.shape != shape:
        raise ValueError("Mask resolution mismatch.")
    return np.ndarray(mask.shape, dtype=np.uint8, buffer=mask.tobytes())


@dataclass(frozen=True, eq=False)
class MaskRevision:
    """Snapshot a nonempty shot. Retain this revision to undo later edits."""

    masks: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        frozen: list[np.ndarray] = []
        for mask in self.masks:
            frozen.append(_snapshot(mask, frozen[0].shape if frozen else None))
        if not frozen:
            raise ValueError("Expected at least one mask.")
        object.__setattr__(self, "masks", tuple(frozen))

    def replace_tail(self, start_frame: int, masks: Iterable[tuple[int, np.ndarray]]) -> "MaskRevision":
        """Share earlier masks and snapshot a complete replacement from start_frame.

        Raises:
            ValueError: If indices, length or resolution do not match the shot.
        """
        count = len(self.masks)
        if type(start_frame) is not int or not 0 <= start_frame < count:
            raise ValueError("Invalid start_frame.")
        updated = list(self.masks[:start_frame])
        for index, mask in masks:
            if type(index) is not int or index != len(updated) or index >= count:
                raise ValueError(f"Unexpected replacement frame {index}.")
            updated.append(_snapshot(mask, self.masks[0].shape))
        if len(updated) != count:
            raise ValueError("Incomplete replacement.")
        # All pixels are already frozen. Re-running the constructor would copy the prefix.
        result = object.__new__(MaskRevision)
        object.__setattr__(result, "masks", tuple(updated))
        return result


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest(track: MaskTrack, hashes: list[str]) -> bytes:
    """Hash decoded pixels and timing independently of PNG encoder settings."""
    metadata = track.model_dump(exclude={"id", "asset_path"})
    data = {"version": 1, "track": metadata, "sha256": hashes}
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def _member(archive: ZipFile, name: str, limit: int) -> bytes:
    entry = archive.getinfo(name)
    if entry.file_size > limit or entry.compress_type != ZIP_STORED:
        raise ValueError(f"Invalid mask entry: {name}")
    return archive.read(entry)


def _decode(archive: ZipFile, track: MaskTrack, index: int, digest: str) -> np.ndarray:
    data = _member(archive, f"{index:06}.png", 4 * track.width * track.height + 4096)
    header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">IIBB", track.width, track.height, 8, 0)
    if not data.startswith(header):
        raise ValueError(f"Invalid mask header at frame {index}.")
    mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != (track.height, track.width) or _digest(mask.tobytes()) != digest:
        raise ValueError(f"Invalid mask pixels at frame {index}.")
    return mask


class MaskStorage:
    """Keep immutable ZIP assets under the project's masks directory."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, track: MaskTrack) -> Path:
        if not re.fullmatch("[0-9a-f]{64}", track.id) or track.asset_path != f"masks/{track.id}.zip":
            raise ValueError("Invalid mask asset path.")
        path = self.root / track.asset_path
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Mask asset outside project.")
        return path

    def save(self, revision: MaskRevision, *, source_id: str, start_frame: int, fps: Fraction) -> MaskTrack:
        """Publish one revision and return its project-relative output timeline reference."""
        height, width = revision.masks[0].shape
        track = MaskTrack(
            id="pending",
            asset_path="pending",
            source_id=source_id,
            width=width,
            height=height,
            start_frame=start_frame,
            frame_count=len(revision.masks),
            fps_num=fps.numerator,
            fps_den=fps.denominator,
            channel="luma",
        )
        manifest = _manifest(track, [_digest(m.tobytes()) for m in revision.masks])
        key = _digest(manifest)
        track = track.model_copy(update={"id": key, "asset_path": f"masks/{key}.zip"})
        path = self._path(track)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            self.load(track)
            return track
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp, ZipFile(tmp, "w") as archive:
                archive.writestr("manifest.json", manifest)
                for i, mask in enumerate(revision.masks):
                    ok, png = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    if not ok:
                        raise ValueError(f"Could not encode mask {i}.")
                    archive.writestr(f"{i:06}.png", png.tobytes())
            # Concurrent writers may publish the same key. Never overwrite a published revision.
            try:
                publish_new(tmp.name, path)
            except FileExistsError:
                self.load(track)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return track

    @contextmanager
    def _open(self, track: MaskTrack):
        try:
            with ZipFile(self._path(track)) as archive:
                if len(archive.infolist()) != track.frame_count + 1:
                    raise ValueError("Invalid mask frame count.")
                limit = len(_manifest(track, [])) + 67 * track.frame_count
                raw = _member(archive, "manifest.json", limit)
                if _digest(raw) != track.id:
                    raise ValueError("Invalid mask manifest checksum.")
                hashes = json.loads(raw)["sha256"]
                if len(hashes) != track.frame_count or raw != _manifest(track, hashes):
                    raise ValueError("Mask metadata mismatch.")
                yield archive, hashes
        except (BadZipFile, KeyError, cv2.error) as exc:
            raise ValueError("Damaged mask archive.") from exc

    def load(self, track: MaskTrack) -> MaskRevision:
        """Verify every frame and restore a read-only revision."""
        with self._open(track) as (archive, hashes):
            return MaskRevision(tuple(_decode(archive, track, i, h) for i, h in enumerate(hashes)))

    def iter_frames(self, track: MaskTrack):
        """Verify and stream one frame at a time from a single open archive."""
        with self._open(track) as (archive, hashes):
            for index, digest in enumerate(hashes):
                yield _decode(archive, track, index, digest)

    def read_frame(self, track: MaskTrack, frame: int) -> np.ndarray:
        """Read only the requested mask using the absolute output frame number."""
        if type(frame) is not int:
            raise ValueError("Expected an integer output frame.")
        index = track.frame_at(frame)
        with self._open(track) as (archive, hashes):
            return _decode(archive, track, index, hashes[index])
