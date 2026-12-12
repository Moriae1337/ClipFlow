"""Feed time-mapped clips to the preview encoder through a private pipe."""

import json
import subprocess
import tempfile
from contextlib import closing
from math import isclose
from typing import Mapping

from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.rendering.frame_pipe import write_frames
from clipflow.rendering.frame_selector import select_mapped_frames
from clipflow.rendering.interpolation import InterpolationSession
from clipflow.rendering.source_clock import SourceVideoClock
from clipflow.rendering.timeline import _VideoPart


def _unit_speed(clip: TimelineClip) -> bool:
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


def _validate_dialogue(plan: EditPlan, reviewed_clips=()) -> None:
    """Protect overlapping dialogue while the plan lacks speaker ownership."""
    for index, clip in enumerate(plan.clips):
        if index in reviewed_clips or _unit_speed(clip):
            continue
        for line in plan.dialogue_overlays:
            start = max(plan.music_start, line.timeline_start)
            end = start + (line.source_end - line.source_start)
            if min(clip.timeline_end, end) - max(clip.timeline_start, start) > 1e-9:
                raise ValueError("Clips overlapping dialogue must play at 1.0x.")


def _mapped_size(plan: EditPlan) -> tuple[int, int]:
    """Require a common SDR YUV420P layout for the single raw stream."""
    sizes = set()
    for path in dict.fromkeys(c.asset_path for c in plan.clips if c.time_map is not None):
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,pix_fmt,color_transfer:stream_side_data=rotation",
                "-of",
                "json",
                path,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if probe.returncode:
            raise RuntimeError(f"Could not probe mapped video {path}: {probe.stderr.strip()}")
        info = json.loads(probe.stdout)["streams"][0]
        if info.get("pix_fmt") != "yuv420p" or info.get("color_transfer") in {"smpte2084", "arib-std-b67"}:
            raise ValueError("Mapped clips require SDR YUV420P video.")
        if any(side.get("rotation", 0) % 360 for side in info.get("side_data_list", [])):
            raise ValueError("Mapped clips require upright video without rotation metadata.")
        sizes.add((info["width"], info["height"]))
    if len(sizes) != 1:
        raise ValueError("Mapped clips must share the same source dimensions.")
    return sizes.pop()


def _render_mapped_preview(
    cmd: list[str],
    plan: EditPlan,
    parts: list[_VideoPart],
    clocks: Mapping[str, SourceVideoClock],
    size: tuple[int, int],
) -> subprocess.CompletedProcess:
    """Send mapped frames in timeline order and reap FFmpeg on producer failure."""
    session = InterpolationSession()
    # A file drains diagnostics even while FFmpeg is waiting for more input.
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log) as process,
    ):
        try:
            with process.stdin as stream:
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
            code = process.wait()
        except BaseException as exc:
            process.kill()
            process.wait()
            if isinstance(exc, OSError):
                log.seek(0)
                detail = log.read().decode(errors="replace").strip()
                raise RuntimeError(f"Mapped preview failed: {detail or exc}") from exc
            raise
        log.seek(0)
        return subprocess.CompletedProcess(cmd, code, stderr=log.read().decode(errors="replace"))
