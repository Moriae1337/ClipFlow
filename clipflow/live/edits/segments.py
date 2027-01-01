"""Store exact MP4 bytes in self-contained version folders sharing immutable track blocks."""

import hashlib
import json
import os
import re
import stat
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

from clipflow.core.files import StagingDirectory, publish_new

LIMIT = 8 * 1024 * 1024


def _ranges(path: Path, check: Callable[[], None], timeline: Optional[dict]) -> Iterator[tuple[int, int, bool]]:
    """Yield packet boundaries in file order, preserving MP4 headers and padding as raw bytes."""
    import av

    offset = 0
    with av.open(str(path)) as movie:
        video = movie.streams.video[0].index
        packets = []
        stream = movie.streams.video[0]
        if timeline is not None:
            timeline.update(pts=[], keys=[], origin=stream.start_time or 0,
                            unit=[stream.time_base.numerator, stream.time_base.denominator])
        for packet in movie.demux():
            check()
            if (timeline is not None and packet.stream.index == video and packet.pts is not None
                    and packet.pts >= timeline["origin"]):
                timeline["pts"].append(packet.pts)
                if packet.is_keyframe:
                    timeline["keys"].append(packet.pts)
            if packet.size and packet.pos is not None and packet.pos >= 0:
                packets.append((packet.pos, packet.size, packet.stream.index, packet.is_keyframe))
        packets.sort()
    for pos, size, stream, key in packets:
        if pos < offset:
            raise ValueError("Overlapping MP4 packets")
        if pos > offset:
            yield -1, pos - offset, True
        yield stream, size, stream == video and key
        offset = pos + size
    if path.stat().st_size > offset:
        yield -1, path.stat().st_size - offset, True


def packet_groups(path: Path, check: Callable[[], None] = lambda: None,
                  timeline: Optional[dict] = None) -> Iterator[list[tuple[int, int]]]:
    """Group packets at video keyframes, with a cap for large or sparse tracks."""
    group: list[tuple[int, int]] = []
    total = 0
    for stream, size, cut in _ranges(path, check, timeline):
        while size:
            if group and (cut or total == LIMIT):
                yield group
                group, total = [], 0
            length = min(size, LIMIT - total)
            if group and group[-1][0] == stream:
                group[-1] = stream, group[-1][1] + length
            else:
                group.append((stream, length))
            total += length
            size -= length
    if group:
        yield group


def _block(folder: Path, key: str) -> bytes:
    """Reject unexpected paths and unbounded reads, including redirected blocks."""
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid block id")
    path = folder / key
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > LIMIT:
        raise ValueError("Invalid archive block")
    return path.read_bytes()


class ArchiveStream:
    """Seek over the original MP4 byte offsets with at most three recent track blocks in memory."""

    def __init__(self, manifest: Path, name: str, row: dict) -> None:
        if manifest.resolve() != manifest.absolute():
            raise ValueError("Redirected archive manifest")
        recipe = json.loads(manifest.read_text(encoding="utf8"))
        if recipe["name"] != name or recipe["row"]["key"] != row["key"] or recipe["row"]["id"] != row["id"]:
            raise ValueError("Archive identity mismatch")
        self.timeline = recipe.get("timeline")
        self.folder = manifest.parent
        self.pos = 0
        self.ends: list[int] = []
        self.runs: list[tuple[str, int]] = []
        self.blocks: OrderedDict[str, bytes] = OrderedDict()
        total = 0
        for group in recipe["groups"]:
            offsets: dict[int, int] = {}
            for stream, size in group["runs"]:
                start = offsets.get(stream, 0)
                if not 0 < size <= LIMIT - start:
                    raise ValueError("Invalid packet range")
                self.runs.append((group["keys"][str(stream)], start))
                total += size
                self.ends.append(total)
                offsets[stream] = start + size
        if total != row["size"] or not self.ends:
            raise ValueError("Archive size mismatch")

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self.pos, os.SEEK_END: self.ends[-1]}[whence]
        if base + offset < 0:
            raise ValueError("Negative offset")
        self.pos = base + offset
        return self.pos

    def read(self, size: int) -> bytes:
        end = min(self.pos + size, self.ends[-1])
        i = bisect_right(self.ends, self.pos)
        result = bytearray()
        while self.pos < end:
            key, start = self.runs[i]
            if key not in self.blocks:
                data = _block(self.folder, key)
                if hashlib.sha256(data).hexdigest() != key:
                    raise ValueError("Archive block checksum mismatch")
                if len(self.blocks) >= 3:
                    self.blocks.popitem(last=False)
                self.blocks[key] = data
            self.blocks.move_to_end(key)
            offset = start + self.pos - (self.ends[i - 1] if i else 0)
            count = min(end, self.ends[i]) - self.pos
            if offset + count > len(self.blocks[key]):
                raise ValueError("Truncated archive block")
            result.extend(memoryview(self.blocks[key])[offset:offset + count])
            self.pos += count
            i += 1
        return bytes(result)


def assemble(manifest: Path, staged: Optional[Path], check: Callable[[], None] = lambda: None) -> dict:
    """Reassemble tracks and verify the entire MP4 before exposing the file."""
    if manifest.resolve() != manifest.absolute():
        raise ValueError("Redirected archive manifest")
    recipe = json.loads(manifest.read_text(encoding="utf8"))
    digest = hashlib.sha256()
    with (staged.open("xb") if staged is not None else nullcontext()) as writer:
        for group in recipe["groups"]:
            check()
            tracks = {}
            for stream, key in group["keys"].items():
                tracks[int(stream)] = memoryview(_block(manifest.parent, key))
            for index, size in group["runs"]:
                if not 0 < size <= len(tracks[index]):
                    raise ValueError("Invalid packet range")
                data = tracks[index][:size]
                tracks[index] = tracks[index][size:]
                digest.update(data)
                if writer is not None:
                    writer.write(data)
    if digest.hexdigest() != recipe["sha256"]:
        raise ValueError("Playback checksum mismatch")
    return recipe


def restore_copy(manifest: Path, target: Path) -> None:
    """Recover one version from its recipe and adjacent blocks without an active store."""
    with StagingDirectory(target.parent, ".recover-") as tmp:
        staged = Path(tmp) / "output.part"
        assemble(manifest, staged)
        publish_new(staged, target)


MANIFEST = "recipe.json"


def archive_path(folder: Path, row: dict) -> Path:
    """Use the immutable revision key rather than the mutable project title."""
    if not re.fullmatch("[0-9a-f]{64}", row["key"]):
        raise ValueError("Invalid version key")
    return folder / (".cfv-" + row["key"])


def available(folder: Path, row: dict) -> bool:
    """Reject redirected and half-created version folders."""
    path = archive_path(folder, row)
    try:
        return (stat.S_ISDIR(path.lstat().st_mode) and path.resolve() == path.absolute()
                and stat.S_ISREG((path / MANIFEST).lstat().st_mode))
    except OSError:
        return False


def _cost(size: int) -> int:
    return 4096 * ((size + 4095) // 4096)


def _encode(path: Path, row: dict, target: Path, blocks: dict[str, Path], check: Callable[[], None]) -> int:
    """Write one recipe, linking identical blocks and charging only new allocations."""
    target.mkdir()
    digest = hashlib.sha256()
    groups = []
    timeline: dict = {}
    cost = 4096
    with path.open("rb") as reader:
        for runs in packet_groups(path, check, timeline):
            check()
            tracks: dict[int, bytearray] = {}
            for index, size in runs:
                data = reader.read(size)
                if len(data) != size:
                    raise ValueError("Truncated MP4")
                digest.update(data)
                tracks.setdefault(index, bytearray()).extend(data)
            keys = {}
            for stream, payload in tracks.items():
                key = hashlib.sha256(payload).hexdigest()
                keys[str(stream)] = key
                dest = target / key
                if dest.exists():
                    continue
                if key in blocks:
                    original = blocks[key]
                    if not stat.S_ISREG(original.lstat().st_mode) or original.resolve() != original.absolute():
                        raise ValueError("Redirected video block")
                    os.link(original, dest)
                else:
                    with dest.open("xb") as writer:
                        writer.write(payload)
                        writer.flush()
                        os.fsync(writer.fileno())
                    cost += _cost(len(payload))
                    blocks[key] = dest
                cost += 256
            groups.append(dict(runs=runs, keys=keys))
        if reader.tell() != row["size"]:
            raise ValueError("Incomplete archive")
    manifest = target / MANIFEST
    recipe = dict(groups=groups, sha256=digest.hexdigest(), row=row, name=path.name, timeline=timeline)
    with manifest.open("x", encoding="utf8") as output:
        json.dump(recipe, output, separators=(",", ":"))
        output.flush()
        os.fsync(output.fileno())
    if assemble(manifest, None, check)["sha256"] != recipe["sha256"]:
        raise ValueError("Archive validation failed")
    return cost + _cost(manifest.stat().st_size)


def prepare(batch: dict[Path, dict], stage: Path, blocks: dict[str, Path],
            check: Callable[[], None]) -> bool:
    """Only retain a batch saving at least 20 percent including file overhead."""
    local = blocks.copy()
    total = sum(row["size"] for row in batch.values())
    cost = sum(_encode(p, row, archive_path(stage, row), local, check) for p, row in batch.items())
    return cost * 5 <= total * 4


def retire(path: Path, row: dict, check: Callable[[], None], *, verified: bool = False) -> bool:
    """Release one verified managed MP4 only while the exact same data can be restored."""
    archive = archive_path(path.parent, row)
    manifest = archive / MANIFEST
    recipe = json.loads(manifest.read_text(encoding="utf8")) if verified else assemble(manifest, None, check)
    if (recipe["row"]["key"] != row["key"] or recipe["name"] != path.name
            or recipe["row"]["id"] != row["id"]):
        raise ValueError("Archive does not match this revision")
    check()
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        while chunk := reader.read(1024 * 1024):
            check()
            digest.update(chunk)
    if digest.hexdigest() != recipe["sha256"]:
        return False
    check()
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_ino != row["inode"]
            or info.st_mtime_ns != row["modified"] or info.st_size != row["size"]):
        return False
    path.unlink()
    return True
