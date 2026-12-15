"""Inventory local video files without decoding scenes or calling AI models."""

import json
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path

from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.cache import source_signature as _signature

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def _probe_json(path: Path, entries: str) -> str:
    """Read selected FFprobe fields without changing the caller's parsing errors."""
    result = subprocess.run(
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
    result = []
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


def _probe_video(path):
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


def probe_video(path: Path) -> dict:
    """Return video duration, dimensions, frame rate and audio presence."""
    return _probe_video(path)


def import_videos(folder: Path, catalog_path: Path):
    """Commit each successful file independently and retry failed files on rerun.

    Unchanged means the filesystem identity, size, mtime and ctime still match.
    Only new or changed files are probed and fully hashed. Symlinks are excluded.
    A successful probe validates metadata, not the decodability of every frame.
    """
    folder, catalog_path = Path(folder).resolve(), Path(catalog_path).resolve()
    if not folder.is_dir():
        raise ValueError("Video folder must be an existing directory")
    if catalog_path.suffix.lower() in VIDEO_SUFFIXES and catalog_path.is_relative_to(folder):
        raise ValueError("Catalog destination must not be a video inside the import folder")
    report = {"catalog": str(catalog_path), "folder": str(folder),
              "counts": {"added": 0, "skipped": 0, "errors": 0}, "files": []}

    def walk_error(error):
        # Directory access failures must not silently masquerade as an empty folder.
        raise error

    with SourceCatalog(catalog_path) as catalog:
        for root, dirs, files in os.walk(folder, followlinks=False, onerror=walk_error):
            dirs[:] = sorted(d for d in dirs if not (Path(root) / d).is_symlink())
            for name in sorted(files):
                path = Path(root) / name
                if path.suffix.lower() not in VIDEO_SUFFIXES or path.is_symlink():
                    continue
                entry = {"path": str(path)}
                try:
                    before = _signature(path)
                    existing = catalog.get_media_file(path)
                    if existing and existing["signature"] == before:
                        entry.update(status="skipped", source_id=existing["source_id"])
                    else:
                        metadata = _probe_video(path)
                        digest = fingerprint_source(path)
                        if _signature(path) != before:
                            raise ValueError("Source changed during import; retry when writing has finished")
                        catalog.save_media_file(path, digest, before, metadata)
                        entry.update(status="added", source_id=digest, **metadata)
                    report["counts"][entry["status"]] += 1
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    detail = error.stderr.strip() if isinstance(error, subprocess.CalledProcessError) else str(error)
                    entry.update(status="error", error=detail)
                    report["counts"]["errors"] += 1
                report["files"].append(entry)
    return report
