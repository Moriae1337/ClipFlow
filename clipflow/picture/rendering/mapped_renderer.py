"""Select source frames for time remapping and feed them to the preview encoder."""

import json
import subprocess
from contextlib import closing
from math import isclose
from typing import BinaryIO, Generator, Mapping, Optional

from clipflow.core.contracts.plan import EditPlan, TimelineClip
from clipflow.core.contracts.time_map import TimeMap, reaches_frame
from clipflow.picture.rendering.enhance.interpolation import InterpolationSession
from clipflow.picture.rendering.frame_decoder import DecodedFrame, decode_frames, encode_preview, write_frames
from clipflow.picture.rendering.frame_timeline import SourceVideoClock, VideoPart
from clipflow.picture.rendering.stream_info import has_rotation, is_sdr_yuv420p, probe_layout

REVERSE_WINDOW = 0.5  # Source seconds held decoded, which bounds memory on large frames.


def _forward_pairs(path, targets, start, end, clock):
    """Yield the frame on screen and the next one for targets that never go back, decoding once."""
    with closing(decode_frames(path, start, end, clock)) as frames:
        current = next(frames, None)
        if current is None:
            raise ValueError("No source frames available.")
        following = next(frames, None)
        for target in targets:
            while following is not None and following.timestamp < end and reaches_frame(target, following.timestamp):
                current = following
                following = next(frames, None)
            yield target, current, following


def _turning_pairs(path, targets, start, end, clock):
    """Yield the same pairs for targets that also go back, decoding short windows in the travel direction."""
    low, high, held = 0.0, -1.0, []
    for i, target in enumerate(targets):
        if not low <= target <= high:
            j = i + 1
            while j < len(targets) and targets[j] == target:
                j += 1
            if j < len(targets) and targets[j] > target and target < end:
                low, high = target, min(end, target + REVERSE_WINDOW)
            else:
                low, high = max(start, min(target, end) - REVERSE_WINDOW), min(end, target + 1e-6)
            with closing(decode_frames(path, low, high, clock)) as frames:
                held = list(frames)
            if not held:
                raise ValueError("No source frames available.")
        k = 0
        while k + 1 < len(held) and held[k + 1].timestamp < end and reaches_frame(target, held[k + 1].timestamp):
            k += 1
        yield target, held[k], held[k + 1] if k + 1 < len(held) else None


def select_mapped_frames(
    path: str,
    time_map: TimeMap,
    frame_count: int,
    clock: SourceVideoClock,
    *,
    interpolation: str = "off",
    session: Optional[InterpolationSession] = None,
) -> Generator[DecodedFrame, None, None]:
    """Stream source frames selected by a time map that may hold or reverse."""
    targets = time_map.sample_frames(frame_count)
    if interpolation != "off" and session is None:
        session = InterpolationSession()

    start, end = time_map.source_range
    if start == end:
        end = start + 1e-3  # A held frame still needs an interval to decode.
    pairs = _forward_pairs if time_map.forward else _turning_pairs
    with closing(pairs(path, targets, start, end, clock)) as selected:
        for target, current, following in selected:
            if session is None:
                yield current
            else:
                yield session.select(interpolation, current, following, target, start, end)


def has_unit_speed(clip: TimelineClip) -> bool:
    """Check both key positions and Bézier slopes for continuous 1× playback."""
    if clip.time_map is None:
        return clip.speed == 1.0
    keys = clip.time_map.keyframes
    for left, right in zip(keys, keys[1:]):
        if not isclose(right.source - left.source, right.at - left.at, rel_tol=0, abs_tol=1e-9):
            return False
        if any(h is not None and h.speed != 1.0 for h in (left.outgoing, right.incoming)):
            return False
    return True


def validate_dialogue(plan: EditPlan) -> None:
    """Protect overlapping dialogue while the plan lacks speaker ownership."""
    for clip in plan.clips:
        if has_unit_speed(clip):
            continue
        for line in plan.dialogue_overlays:
            start = max(plan.music_start, line.timeline_start)
            end = start + (line.source_end - line.source_start)
            if min(clip.timeline_end, end) - max(clip.timeline_start, start) > 1e-9:
                raise ValueError("Clips overlapping dialogue must play at 1.0x.")


def mapped_size(plan: EditPlan) -> tuple[int, int]:
    """Require a common SDR YUV420P layout for the single raw stream."""
    sizes = set()
    for path in dict.fromkeys(c.asset_path for c in plan.clips if c.time_map is not None):
        probe = probe_layout(path, "width,height,pix_fmt,color_transfer")
        if probe.returncode:
            raise RuntimeError(f"Could not probe mapped video {path}: {probe.stderr.strip()}")
        info = json.loads(probe.stdout)["streams"][0]
        if not is_sdr_yuv420p(info):
            raise ValueError("Mapped clips require SDR YUV420P video.")
        if has_rotation(info):
            raise ValueError("Mapped clips require upright video without rotation metadata.")
        sizes.add((info["width"], info["height"]))
    if len(sizes) != 1:
        raise ValueError("Mapped clips must share the same source dimensions.")
    return sizes.pop()


def render_mapped_preview(
    cmd: list[str],
    plan: EditPlan,
    parts: list[VideoPart],
    clocks: Mapping[str, SourceVideoClock],
    size: tuple[int, int],
) -> subprocess.CompletedProcess:
    """Send mapped frames in timeline order and reap FFmpeg on producer failure."""
    session = InterpolationSession()

    def write(stream: BinaryIO) -> None:
        cursor = 0
        for part in parts:
            first = cursor
            cursor += part.frame_count
            if part.input_index is None:
                continue
            clip = plan.clips[part.input_index]
            if clip.time_map is None:
                continue
            session.begin_clip(part.input_index, first)
            with closing(
                select_mapped_frames(
                    clip.asset_path,
                    clip.time_map,
                    part.frame_count,
                    clocks[clip.asset_path],
                    interpolation=clip.interpolation,
                    session=session,
                )
            ) as frames:
                written = write_frames(stream, (session.observe(f) for f in frames), *size)
                if written != part.frame_count:
                    raise RuntimeError("Frame count mismatch.")

    return encode_preview(cmd, write, mapped=True)
