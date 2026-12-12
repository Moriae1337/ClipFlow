"""Collect source timestamps carried to the encoder on independent 1x blocks."""

import subprocess
from fractions import Fraction

from clipflow.rendering.commands import build_preview_command
from clipflow.rendering.renderer import render_preview
from clipflow.rendering.source_clock import SourceVideoClock


def _first(path, clock, requested):
    """Convert encoder provenance to the source's video-relative presentation clock."""
    try:
        with path.open(encoding="ascii") as stats:
            first, index, ticks, unit = stats.readline().split()
        step = Fraction(unit)
        # FFmpeg parses -ss in microseconds and rescales the input offset to stream ticks.
        micros = int(Fraction(clock.seek_timestamp(requested)) * 1_000_000)
        shift = int(abs(micros) / (1_000_000 * step) + Fraction(1, 2))
        absolute = int(ticks) + (shift if micros >= 0 else -shift)
        relative = absolute * step - clock.start_timestamp
        if first != "0" or int(index) < 0 or step <= 0 or relative < 0:
            raise ValueError
    except (OSError, ValueError, ZeroDivisionError):
        return {"status": "unavailable"}
    return {
        "status": "encoder_input",
        "source_pts": float(relative),
        "seek_relative_ticks": int(ticks),
        "absolute_ticks": absolute,
        "time_base": unit,
        "delta_ms": 1000 * (float(relative) - requested),
    }


def trace_block(cut, picture, width, height, fps):
    """Render one ordinary clip and record the input PTS at its first encoded frame."""
    clip = cut.clips[0]
    clock = SourceVideoClock.from_source(clip.asset_path)
    cmd = build_preview_command(cut, str(picture), {clip.asset_path: clock}, width, height, fps)
    stats = picture.with_suffix(".pts")
    cmd.insert(1, "-nostdin")
    cmd[-1:-1] = ["-stats_enc_pre:v", str(stats), "-stats_enc_pre_fmt:v", "{n} {ni} {ptsi} {tbi}"]
    proc = subprocess.run(cmd, capture_output=True, timeout=1800)
    if proc.returncode:
        if b"stats_enc_pre" not in proc.stderr:
            raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
        render_preview(cut, str(picture), width, height, fps)
        return {"status": "unavailable"}
    return _first(stats, clock, clip.source_start)
