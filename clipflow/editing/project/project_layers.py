"""Stream graded project frames through the shared layer compositor."""

import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from clipflow.core import processes
from clipflow.picture.rendering.animation_video import in_order
from clipflow.picture.rendering.composition_renderer import rgb24_lookup
from clipflow.picture.rendering.overlay_sources import frame_workers, layer_processor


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
