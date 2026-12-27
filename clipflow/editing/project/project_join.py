"""Join chapters into one plan and rendered blocks into one video."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile
from typing import List, Sequence

from clipflow.core import processes
from clipflow.core.contracts.plan import EditPlan, PlanTransition
from clipflow.core.files import StagingDirectory

# Same tolerance as TimelineClip source/timeline duration checks.
JOIN_TOLERANCE_SECONDS = 1e-3


def voice_join_problems(plans: Sequence[EditPlan]) -> List[str]:
    """Name voice lines that run past their chapter or over another line; empty when clean."""
    problems, ordered = [], sorted(plans, key=lambda p: p.music_start)
    for i, plan in enumerate(ordered):
        for d in plan.dialogue_overlays:
            end = d.timeline_start + d.source_end - d.source_start
            if end > plan.music_end + JOIN_TOLERANCE_SECONDS:
                problems.append(f"Chapter {i}: a line ends at {end:.2f} s, past the chapter end {plan.music_end:g} s")
    lines = sorted((d.timeline_start, d.timeline_start + d.source_end - d.source_start)
                   for p in ordered for d in p.dialogue_overlays)
    for (s1, e1), (s2, _) in zip(lines, lines[1:]):
        if s2 < e1 - JOIN_TOLERANCE_SECONDS:
            problems.append(f"Lines at {s1:.2f} s and {s2:.2f} s overlap")
    return problems


def join_edit_plans(plans: Sequence[EditPlan]) -> EditPlan:
    """Concatenate chapter plans ordered by `music_start`; neighbours must meet without gap or overlap.

    Raises:
        ValueError: Fewer than two plans, different music files, a clip outside its chapter window, or a gap
            or overlap between chapters.
    """
    if len(plans) < 2:
        raise ValueError("Join at least two chapter plans")
    music = {Path(p.music_path).resolve() for p in plans}
    if len(music) != 1:
        raise ValueError("Chapter plans must use the same music file")
    ordered = sorted(plans, key=lambda p: p.music_start)
    for i, plan in enumerate(ordered):
        if any(
            c.timeline_start < plan.music_start - JOIN_TOLERANCE_SECONDS
            or c.timeline_end > plan.music_end + JOIN_TOLERANCE_SECONDS
            for c in plan.clips
        ):
            raise ValueError(f"Chapter {i} has clips outside its {plan.music_start:g}-{plan.music_end:g} s window")
    for i, (a, b) in enumerate(zip(ordered, ordered[1:])):
        if abs(b.music_start - a.music_end) > JOIN_TOLERANCE_SECONDS:
            kind = "gap" if b.music_start > a.music_end else "overlap"
            raise ValueError(f"Chapters {i} and {i + 1} have a {kind}: {a.music_end:g} s then {b.music_start:g} s")
    rates = {plan.transition_fps for plan in ordered if plan.transition_fps is not None}
    if len(rates) > 1:
        raise ValueError("Joined chapters must use the same transition_fps.")
    transitions: list[PlanTransition] = []
    offset = 0
    for chapter in ordered:
        transitions.extend(
            step.model_copy(update={"after_clip": step.after_clip + offset}) for step in chapter.transitions
        )
        offset += len(chapter.clips)
    return EditPlan(
        music_path=ordered[0].music_path,
        music_start=ordered[0].music_start,
        music_end=ordered[-1].music_end,
        clips=[c for p in ordered for c in p.clips],
        dialogue_overlays=[d for p in ordered for d in p.dialogue_overlays],
        transition_fps=next(iter(rates), None),
        transitions=tuple(transitions),
    )


def tagged_bt709(paths) -> bool:
    """Check for consistently tagged, limited-range BT.709 YUV sources."""
    import av

    unique = set(paths)
    for path in unique:
        with av.open(str(path)) as media:
            video = media.streams.video[0]
            # FFmpeg assigns value 1 to BT.709 in all three enums and to MPEG range.
            if video.pix_fmt != "yuv420p" or (
                video.colorspace, video.color_primaries, video.color_trc, video.color_range
            ) != (1, 1, 1, 1):
                return False
    return bool(unique)


def input_args(path: Path) -> list[str]:
    """FFmpeg input arguments for one shot or for a list written by `project_inputs`."""
    # A shot with other color tags would rebuild the filters midway, restarting frame numbers and converting pixels.
    listed = ["-reinit_filter", "0", "-f", "concat", "-safe", "0"] if path.suffix == ".ffconcat" else []
    return [*listed, "-i", str(path)]


def copy_pieces(pieces: list[Path], output: Path, fps: int | Fraction) -> bool:
    """Join finished pictures without encoding them again.

    Every piece starts with a keyframe. Timestamps are renumbered from the project frame grid.

    Returns:
        `False` without an output when the pieces need one common encode.
    """
    import av

    def packets(path):
        with av.open(str(path)) as source:
            video = source.streams.video[0]
            found = [packet for packet in source.demux(video) if packet.size]
            header = (bytes(video.codec_context.extradata or b""), video.width, video.height, video.pix_fmt)
            origin = min(packet.pts for packet in found)
            order = [round((packet.pts - origin) * packet.time_base * fps) for packet in found]
            return header, found, order

    def check(path):
        """Return the codec header and decode delay for a copyable piece."""
        header, found, order = packets(path)
        if not header[0] or sorted(order) != list(range(len(order))) or not found[0].is_keyframe:
            return None
        return header, max(position - shown for position, shown in enumerate(order))

    with ThreadPoolExecutor(6, thread_name_prefix="join") as pool:
        checked = list(pool.map(check, dict.fromkeys(pieces)))
    if not checked or None in checked:
        return False
    headers, delays = zip(*checked)
    if len(set(headers)) != 1:
        return False
    delay = max(0, *delays)
    unit = Fraction(1, fps)
    with av.open(str(pieces[0])) as template, av.open(str(output), "w") as target:
        stream = target.add_stream_from_template(template.streams.video[0])
        stream.time_base = unit
        cursor = 0
        for piece in pieces:
            _, found, order = packets(piece)
            for position, (packet, shown) in enumerate(zip(found, order)):
                packet.stream, packet.time_base, packet.duration = stream, unit, 1
                packet.pts, packet.dts = cursor + shown, cursor + position - delay
                target.mux(packet)
            cursor += len(found)
    return True


@contextmanager
def project_inputs(folder: Path, pieces: list[Path]):
    """Yield picture inputs in timeline order, releasing the scratch list on exit.

    Large concat graphs allocate a decoder and frame queues for every shot. FFmpeg's concat demuxer
    reads a list with one decoder open at a time, so nothing is encoded in between. Graphs number the
    frames themselves, because timestamps at shot boundaries are only approximate.
    """
    if len(pieces) <= 8:
        yield pieces
        return

    import av

    expected = None
    for piece in dict.fromkeys(pieces):
        with av.open(str(piece)) as source:
            video = source.streams.video[0]
            if not video.frames:
                raise ValueError(f"Empty project picture in {piece.name}")
            current = video.width, video.height, video.pix_fmt
            if expected is not None and current != expected:
                raise ValueError(f"Inconsistent project picture format in {piece.name}")
            expected = current
    with StagingDirectory(dir=folder) as tmp:
        path = Path(tmp) / "joined.ffconcat"
        quoted = (piece.resolve().as_posix().replace("'", r"'\''") for piece in pieces)
        path.write_text("ffconcat version 1.0\n" + "".join(f"file '{name}'\n" for name in quoted), encoding="utf-8")
        yield [path]


@contextmanager
def _pipe(folder, args, *, decode):
    """Stop the child even if the other pipe or a layer reader fails."""
    streams = {"stdout": subprocess.PIPE} if decode else {"stdin": subprocess.PIPE}
    command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", *args]
    with TemporaryFile() as log, processes.popen(command, cwd=folder, stderr=log, **streams) as proc:
        try:
            with (proc.stdout if decode else proc.stdin) as stream:
                yield stream
            if proc.wait(timeout=120):
                raise RuntimeError("FFmpeg exited with an error")
        except (BrokenPipeError, EOFError, RuntimeError) as exc:
            log.seek(0)
            detail = log.read(1600).decode(errors="replace")
            if detail:
                raise RuntimeError(f"Project layer pipeline failed: {detail}") from exc
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def render_project_layers(folder: Path, binding, start: int, end: int, inputs, graph, output) -> list[str]:
    """Process exactly [start, end) and publish the final MP4 only after both pipes succeed."""
    import numpy as np

    from clipflow.picture.rendering.animation_video import in_order
    from clipflow.picture.rendering.composition_renderer import rgb24_lookup
    from clipflow.picture.rendering.overlay_sources import frame_workers, layer_processor

    scene, paths, read_mask = binding
    size = scene.width * scene.height * 3
    # Keep 4:2:0 chroma samples aligned through the full-range RGB round trip.
    convert = "scale=flags=neighbor+accurate_rnd+full_chroma_int:in_color_matrix=bt709:out_range=full"
    decode = [
        *inputs, "-filter_complex", ",".join([*graph, convert, "format=rgb24[v]"]),
        "-map", "[v]", "-fps_mode", "passthrough", "-frames:v", str(end - start), "-f", "rawvideo", "pipe:1",
    ]
    temporary = folder / "layered.partial.mp4"
    encode = [
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{scene.width}x{scene.height}",
        "-framerate", str(scene.fps), "-i", "pipe:0", *output, str(temporary),
    ]
    try:
        with layer_processor(scene, paths, start, end - start, read_mask) as (process, warnings):
            with _pipe(folder, decode, decode=True) as reader, _pipe(folder, encode, decode=False) as writer:
                lookup = rgb24_lookup(scene, start, end - start)

                def decoded():
                    for offset in range(end - start):
                        raw = reader.read(size)
                        if len(raw) != size:
                            raise EOFError(f"Missing project frame {start + offset}")
                        yield raw, offset

                def rendered(item):
                    raw, offset = item
                    packed = lookup(raw, offset) if lookup else None
                    if packed is None:
                        packed = process.packed(raw, offset)
                    if packed is not None:
                        return packed
                    rgb = np.frombuffer(raw, np.uint8).reshape(scene.height, scene.width, 3)
                    image = process(rgb.astype(np.float32) / 255, offset)
                    return np.rint(image * 255).clip(0, 255).astype(np.uint8).tobytes()

                for packed in in_order(decoded(), rendered, frame_workers(scene)):
                    writer.write(packed)
        temporary.rename(folder / "preview.mp4")
        return warnings
    finally:
        temporary.unlink(missing_ok=True)
