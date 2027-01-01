"""Save named mask tracks in the project and read them back frame by frame."""

import hashlib
import json
import re
import struct
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import cv2
import numpy as np

from clipflow.core.contracts.mask import MaskRegistry, MaskTrack, ProjectMask
from clipflow.core.files import canonical_json_dumps, file_lock, publish_new, write_json_atomic


def _check_mask(mask: np.ndarray) -> None:
    """Reject anything but a nonempty two-dimensional uint8 picture."""
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty 2D uint8 mask.")


def _digest(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest(track: MaskTrack, hashes: list[str]) -> bytes:
    """Hash decoded pixels and timing independently of PNG encoder settings."""
    metadata = track.model_dump(exclude={"id", "asset_path"})
    data = {"version": 1, "track": metadata, "sha256": hashes}
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def _member(archive: ZipFile, name: str, limit: int) -> bytes:
    """Read one uncompressed entry of at most `limit` bytes."""
    entry = archive.getinfo(name)
    if entry.file_size > limit or entry.compress_type != ZIP_STORED:
        raise ValueError(f"Invalid mask entry: {name}")
    return archive.read(entry)


def _decode(archive: ZipFile, track: MaskTrack, index: int, digest: str) -> np.ndarray:
    """Read one mask, checking its size and pixels against the manifest."""
    data = _member(archive, f"{index:06}.png", 4 * track.width * track.height + 4096)
    header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">IIBB", track.width, track.height, 8, 0)
    if not data.startswith(header):
        raise ValueError(f"Invalid mask header at frame {index}.")
    mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != (track.height, track.width) or _digest(memoryview(mask)) != digest:
        raise ValueError(f"Invalid mask pixels at frame {index}.")
    return mask


class MaskStore:
    """Keep each track as an immutable ZIP in `masks` and the names in one registry file beside them."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.path = self.root / "masks" / "registry.json"

    def snapshot(self) -> MaskRegistry:
        """Read one validated registry without decoding mask archives."""
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return MaskRegistry()
        return MaskRegistry.model_validate_json(data)

    def require_new(self, mask_id: str) -> None:
        """Reject invalid or occupied IDs before running inference or encoding frames."""
        if not isinstance(mask_id, str) or not mask_id.strip():
            raise ValueError("Expected a nonempty mask ID.")
        if any(mask.id == mask_id for mask in self.snapshot().masks):
            raise ValueError(f"Duplicate mask ID: {mask_id}. Choose a new ID.")

    def resolve(self, mask_id: str) -> MaskTrack:
        """Return the track saved under this name."""
        return self.snapshot().get(mask_id).track

    def save(
        self, mask_id: str, masks: Iterable[np.ndarray], generator: str, recipe: dict, *,
        frame_count: int, source_id: str, start_frame: int, fps: Fraction,
    ) -> ProjectMask:
        """Save generated masks under a new name without decoding freshly encoded pixels again.

        Args:
            masks: Exactly `frame_count` uint8 masks of one size, 255 inside the object.
            recipe: The settings that produced the masks.
            source_id: Video the masks belong to, relative to the project.
            start_frame: Absolute video frame of the first mask.
        """
        self.require_new(mask_id)
        # Point and box tuples from SAM must round-trip as JSON arrays.
        recipe = json.loads(canonical_json_dumps(recipe))
        with self._stage(
            masks, frame_count=frame_count, source_id=source_id, start_frame=start_frame, fps=fps
        ) as (track, staged):
            entry = ProjectMask(id=mask_id, track=track, generator=generator, recipe=recipe)
            with file_lock(self.path, "masks", wait_seconds=2):
                # Check for an ID claimed during tracking before publishing the ZIP.
                registry = MaskRegistry(masks=(*self.snapshot().masks, entry))
                self._publish(track, staged)
                write_json_atomic(self.path, registry.model_dump(mode="json"))
        return entry

    def _path(self, track: MaskTrack) -> Path:
        if not re.fullmatch("[0-9a-f]{64}", track.id) or track.asset_path != f"masks/{track.id}.zip":
            raise ValueError("Invalid mask asset path.")
        path = self.root / track.asset_path
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Mask asset outside project.")
        return path

    @contextmanager
    def _stage(
        self, masks: Iterable[np.ndarray], *, frame_count: int, source_id: str, start_frame: int, fps: Fraction
    ) -> Iterator[tuple[MaskTrack, Path]]:
        """Encode before advancing the iterator and discard unpublished files on exit."""
        folder = self.root / "masks"
        if not folder.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Mask asset outside project.")
        folder.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(dir=folder, delete=False)
        try:
            with tmp, ZipFile(tmp, "w") as archive:
                hashes = []
                shape = None
                for i, mask in enumerate(masks):
                    if i >= frame_count:
                        raise ValueError("Invalid mask frame count.")
                    _check_mask(mask)
                    if shape is None:
                        shape = mask.shape
                    elif mask.shape != shape:
                        raise ValueError("Mask resolution mismatch.")
                    mask = np.ascontiguousarray(mask)
                    hashes.append(_digest(memoryview(mask)))
                    ok, png = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    if not ok:
                        raise ValueError(f"Could not encode mask {i}.")
                    archive.writestr(f"{i:06}.png", png.tobytes())
                if shape is None or len(hashes) != frame_count:
                    raise ValueError("Invalid mask frame count.")
                track = MaskTrack(
                    id="pending", asset_path="pending", source_id=source_id, width=shape[1], height=shape[0],
                    start_frame=start_frame, frame_count=frame_count, fps_num=fps.numerator, fps_den=fps.denominator,
                    channel="luma",
                )
                manifest = _manifest(track, hashes)
                archive.writestr("manifest.json", manifest)
            key = _digest(manifest)
            track = track.model_copy(update={"id": key, "asset_path": f"masks/{key}.zip"})
            yield track, Path(tmp.name)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def _publish(self, track: MaskTrack, staged: Path) -> None:
        """Publish the staged ZIP or verify the archive already stored under this hash."""
        try:
            publish_new(staged, self._path(track))
        except FileExistsError:
            for _ in self.iter_frames(track):
                pass

    @contextmanager
    def _open(self, track: MaskTrack) -> Iterator[tuple[ZipFile, list[str]]]:
        """Open an archive whose manifest matches the track and yield it with the hash of every frame."""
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

    def iter_frames(self, track: MaskTrack, frames: Iterable[int] | None = None) -> Iterator[np.ndarray]:
        """Verify all masks or selected absolute frames in request order with one open archive."""
        with self._open(track) as (archive, hashes):
            indices = range(track.frame_count) if frames is None else map(track.frame_at, frames)
            for index in indices:
                yield _decode(archive, track, index, hashes[index])
