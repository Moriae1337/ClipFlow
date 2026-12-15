"""Bind one audio stream to a self-contained editing source."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from clipflow.application.sources.inventory import probe_audio_streams, probe_video
from clipflow.catalog import fingerprint_source
from clipflow.infrastructure.json_io import write_json_atomic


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
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries", "stream=start_time",
        "-of", "json", str(path),
    ], timeout=30)
    rows = json.loads(raw)["streams"]
    if not rows or "start_time" not in rows[0]:
        raise ValueError("Cannot establish the video clock for audio selection")
    return float(rows[0]["start_time"])


def select_source_audio(workspace, video: str, audio_index=None, language=None, source_id=None) -> dict:
    """Inspect tracks or publish a single-track source, keeping the video clock.

    :param audio_index: Zero-based ordinal among audio streams, excluding video and subtitles.
    :param language: Exact container language tag, accepted only for one match.
    :param source_id: Optional fingerprint from a previous inventory.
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
    with TemporaryDirectory(dir=folder) as temporary:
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
        run = subprocess.run(command, capture_output=True, timeout=1800)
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
