"""Prepare a reusable review proxy with explicit source and preview time axes."""

import json
from pathlib import Path
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from clipflow.core import processes
from clipflow.core.files import digest_json, source_signature, write_json_atomic
from clipflow.core.workspace import Workspace


class ReviewRange(BaseModel):
    """A half-open interval on a video's own presentation clock in seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    video: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    label: str = ""


def _probe(path: Path):
    result = processes.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,start_time,duration,width,height,nb_frames:format=duration,start_time",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )
    data = json.loads(result.stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if not video:
        raise ValueError("Expected a video track.")
    sound = any(s["codec_type"] == "audio" for s in data["streams"])
    offset = float(video.get("start_time", 0)) - float(data["format"].get("start_time", 0))
    return video, sound, offset, float(video.get("duration") or data["format"]["duration"])


def review_reel(
    workspace: Workspace, ranges: list[ReviewRange], height: int = 360, fps: int = 24, reuse: bool = True
) -> dict:
    """Concatenate requested ranges in order, padding missing audio with reported silence.

    Returns:
        Source and preview bounds in seconds and zero-based end-exclusive output frames.
    """
    if not ranges or not 2 <= height <= 2160 or height % 2 or not 1 <= fps <= 120:
        raise ValueError("Supply ranges, even height 2–2160 and 1–120 fps.")
    paths = {r.video: workspace.video(r.video, allow_generated=True) for r in ranges}
    identities = {k: source_signature(v) for k, v in paths.items()}
    key = digest_json([1, identities, [r.model_dump() for r in ranges], height, fps])
    cache = workspace.cache_path("review-reels", key + ".json")
    if reuse and (entry := _cached_reel(workspace, cache, key)):
        return entry
    inputs, graph, table = _reel_graph(ranges, paths, height, fps)
    frames = table[-1]["end_exclusive"]
    folder = workspace.create_run("review-" + uuid4().hex)
    output = _encode_reel(folder, inputs, graph, frames / fps)
    video, audio, _, _ = _probe(output)
    if int(video.get("nb_frames", -1)) != frames or not audio:
        raise ValueError("Review output does not match requested frames or audio.")
    if identities != {k: source_signature(v) for k, v in paths.items()}:
        raise ValueError("Review source changed during rendering.")
    report = dict(
        key=key,
        output=output.relative_to(workspace.root).as_posix(),
        signature=source_signature(output),
        fps=fps,
        frames=frames,
        duration=frames / fps,
        ranges=table,
    )
    write_json_atomic(folder / "map.json", report, overwrite=False)
    if reuse:
        write_json_atomic(cache, report)
    return {**report, "cached": False}


def _cached_reel(workspace: Workspace, cache: Path, key: str) -> Optional[dict]:
    """Return the saved report while its video is still the one it describes."""
    if not cache.is_file():
        return None
    try:
        entry = json.loads(cache.read_bytes())
        output = workspace.video(entry["output"], allow_generated=True)
        if entry["key"] == key and source_signature(output) == entry["signature"]:
            return {**entry, "cached": True}
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def _reel_graph(ranges: list[ReviewRange], paths: dict[str, Path], height: int, fps: int) -> tuple[list, str, list]:
    """Plan the ffmpeg inputs, the filter graph and the time map of every range."""
    meta = {k: _probe(v) for k, v in paths.items()}
    w = meta[ranges[0].video][0]
    width = max(2, 2 * round(height * w["width"] / w["height"] / 2))
    inputs, filters, labels, table = [], [], [], []
    cursor = 0
    for i, r in enumerate(ranges):
        _, sound, offset, length = meta[r.video]
        count = round((r.end - r.start) * fps)
        if count < 1 or r.end > length + 0.001:
            raise ValueError(f"Review range {i} must fit the video and cover a frame.")
        seconds = count / fps
        inputs.extend(
            [
                "-ss",
                f"{r.start + offset:.9f}",
                "-t",
                f"{max(seconds, r.end - r.start) + 0.1:.9f}",
                "-i",
                str(paths[r.video]),
            ]
        )
        filters.append(
            f"[{i}:v:0]fps={fps}:start_time=0,scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
            f"tpad=stop_mode=clone:stop_duration={seconds:.9f},trim=end_frame={count},"
            f"setpts=N/({fps}*TB)[v{i}]"
        )
        prefix = f"[{i}:a:0]aresample=48000:async=1:first_pts=0" if sound else "anullsrc=r=48000:cl=stereo"
        samples = round((cursor + count) * 48000 / fps) - round(cursor * 48000 / fps)
        filters.append(
            f"{prefix},aformat=sample_fmts=fltp:channel_layouts=stereo,apad,"
            f"atrim=end_sample={samples},asetpts=N/SR/TB[a{i}]"
        )
        labels.append(f"[v{i}][a{i}]")
        table.append(
            {
                **r.model_dump(),
                "first": cursor,
                "end_exclusive": cursor + count,
                "preview_start": cursor / fps,
                "preview_end": (cursor + count) / fps,
                "has_audio": sound,
            }
        )
        cursor += count
    filters.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=1[v][a]")
    return inputs, ";".join(filters), table


def _encode_reel(folder: Path, inputs: list, filters: str, seconds: float) -> Path:
    graph = folder / "graph.txt"
    graph.write_text(filters, encoding="utf-8")
    output = folder / "reel.mp4"
    processes.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-nostdin",
            *inputs,
            "-/filter_complex",
            str(graph),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(output),
        ],
        capture_output=True,
        check=True,
        timeout=max(120, seconds * 4),
    )
    return output
