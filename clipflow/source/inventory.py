"""Read the streams of local videos and bind one audio track to a source."""

import json
import math
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

from clipflow.core import processes
from clipflow.core.files import StagingDirectory, write_json_atomic
from clipflow.source.catalog.catalog_cache import fingerprint_source


def _probe_json(path: Path, entries: str) -> str:
    """Read selected FFprobe fields without changing the caller's parsing errors."""
    result = processes.run(
        ["ffprobe", "-v", "error", "-show_entries", entries, "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return result.stdout


def probe_audio_streams(path: Path) -> list[dict]:
    """List audio streams in FFmpeg audio-selection order."""
    raw = _probe_json(
        path,
        "stream=index,codec_type,codec_name,channels,sample_rate:"
        "stream_tags=language,title:"
        "stream_disposition=default,original,dub,comment,"
        "hearing_impaired,visual_impaired,descriptions",
    )
    result: list[dict] = []
    for stream in json.loads(raw)["streams"]:
        if stream["codec_type"] != "audio":
            continue
        tags = stream.get("tags", {})
        flags = stream.get("disposition", {})
        result.append({
            "audio_index": len(result),
            "stream_index": stream["index"],
            "language": tags.get("language"),
            "title": tags.get("title"),
            "codec": stream.get("codec_name"),
            "channels": stream.get("channels"),
            "sample_rate": (
                int(stream["sample_rate"])
                if stream.get("sample_rate") else None
            ),
            "default": bool(flags.get("default")),
            "roles": [
                name for name in (
                    "original", "dub", "comment",
                    "hearing_impaired", "visual_impaired",
                    "descriptions",
                )
                if flags.get(name)
            ],
        })
    return result


def _first_video_stream(data: dict) -> dict:
    """Select the first video stream that is not an attached cover."""
    return next(s for s in data["streams"] if s["codec_type"] == "video"
                and not s.get("disposition", {}).get("attached_pic", 0))


def probe_color_metadata(path: Path) -> dict:
    """Return reported stream color tags and raw sample depth, leaving unknowns as None."""
    raw = _probe_json(
        path,
        "stream=codec_type,index,pix_fmt,bits_per_raw_sample,color_space,color_primaries,"
        "color_transfer,color_range:stream_disposition=attached_pic",
    )
    try:
        video = _first_video_stream(json.loads(raw))
        index = video["index"]
    except (KeyError, TypeError, ValueError, StopIteration) as error:
        raise ValueError("Missing or invalid video stream") from error

    def tag(key):
        value = video.get(key)
        return None if value in (None, "", "unknown", "unspecified", "N/A") else value

    depth = str(video.get("bits_per_raw_sample", ""))
    return {
        "stream_index": index,
        "pixel_format": tag("pix_fmt"),
        "bit_depth": int(depth) if depth.isdecimal() and int(depth) > 0 else None,
        "color_space": tag("color_space"),
        "color_primaries": tag("color_primaries"),
        "color_transfer": tag("color_transfer"),
        "color_range": tag("color_range"),
    }


def probe_video(path: Path) -> dict:
    """Return video duration, dimensions, frame rate and audio presence."""
    raw = _probe_json(
        path,
        "stream=codec_type,width,height,avg_frame_rate,duration:stream_disposition=attached_pic:format=duration",
    )
    try:
        data = json.loads(raw)
        video = _first_video_stream(data)
        duration = video.get("duration")
        if duration in (None, "N/A"):
            duration = data.get("format", {}).get("duration")
        duration = float(duration)
        rate = Fraction(video["avg_frame_rate"])
        width, height = int(video["width"]), int(video["height"])
        if not math.isfinite(duration) or duration <= 0 or rate <= 0 or min(width, height) <= 0:
            raise ValueError("Invalid video metadata")
        return {"duration_seconds": duration, "fps": f"{rate.numerator}/{rate.denominator}", "width": width, "height": height,
                "has_audio": any(s["codec_type"] == "audio" for s in data["streams"])}
    except (KeyError, TypeError, ValueError, ZeroDivisionError, StopIteration) as error:
        raise ValueError("Missing or invalid video duration, FPS or dimensions") from error


def _choose(streams, audio_index, language):
    if audio_index is not None:
        if type(audio_index) is not int or not 0 <= audio_index < len(streams):
            raise ValueError("Choose an audio_index from the listed audio streams")
        return streams[audio_index]
    tag = language.strip().casefold()
    matches = [s for s in streams if tag and (s["language"] or "").casefold() == tag]
    if len(matches) != 1:
        raise ValueError(f"Language matched {len(matches)} streams. Choose audio_index explicitly.")
    return matches[0]


def _video_start(path: Path) -> float:
    raw = processes.check_output([
        "ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries", "stream=start_time",
        "-of", "json", str(path),
    ], timeout=30)
    rows = json.loads(raw)["streams"]
    if not rows or "start_time" not in rows[0]:
        raise ValueError("Cannot establish the video clock for audio selection")
    return float(rows[0]["start_time"])


def select_source_audio(workspace, video: str, audio_index=None, language=None, source_id=None) -> dict:
    """Inspect tracks or publish a single-track source, keeping the video clock.

    Args:
        audio_index: Zero-based ordinal among audio streams, excluding video and subtitles.
        language: Exact container language tag, accepted only for one match.
        source_id: Optional fingerprint from a previous inventory.
    """
    if audio_index is not None and language is not None:
        raise ValueError("Choose audio_index or language, not both")
    path = workspace.video(video)
    digest = fingerprint_source(path)
    if source_id is not None and digest != source_id:
        raise ValueError("Source changed. Refresh the audio stream list.")
    streams = probe_audio_streams(path)
    origin = dict(source=path.relative_to(workspace.root).as_posix(), source_id=digest)
    if audio_index is None and language is None:
        return dict(**origin, streams=streams)

    selected = _choose(streams, audio_index, language)
    start = _video_start(path)
    duration = probe_video(path)["duration_seconds"]
    folder = workspace.create_run("audio-source-" + uuid4().hex)
    target = folder / "source.mkv"
    manifest = folder / "selection.json"
    # Force a distinct content fingerprint even when two tracks have identical samples.
    identity = f"{digest}:{selected['stream_index']}"
    with StagingDirectory(dir=folder) as temporary:
        partial = Path(temporary) / "copy.mkv"
        command = [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-abort_on", "empty_output_stream",
            "-copyts", "-itsoffset", str(-start),
            "-i", str(path), "-map", "0:V:0", "-map", f"0:{selected['stream_index']}",
            "-map_chapters", "-1", "-map_metadata", "-1", "-c:v", "copy",
            "-af", "aresample=async=1:first_pts=0", "-c:a", "flac", "-t", str(duration),
            "-metadata", f"CLIPFLOW_AUDIO_SOURCE={identity}", "-fflags", "+bitexact",
            "-avoid_negative_ts", "disabled", str(partial),
        ]
        run = processes.run(command, capture_output=True, timeout=1800)
        if run.returncode:
            raise ValueError("Audio selection failed: " + run.stderr.decode(errors="replace")[-600:])
        if abs(_video_start(partial)) > 0.001 or len(probe_audio_streams(partial)) != 1:
            raise ValueError("Could not preserve the video clock and selected audio stream")
        if fingerprint_source(path) != digest:
            raise ValueError("Source changed during audio selection")
        report = dict(**origin, selected=selected, video=target.relative_to(workspace.root).as_posix(),
                      video_id=fingerprint_source(partial), manifest=manifest.relative_to(workspace.root).as_posix())
        partial.rename(target)
    write_json_atomic(manifest, report, overwrite=False)
    return report
