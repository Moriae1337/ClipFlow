"""Preview file-backed layers on the composition frame clock."""

from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from math import ceil
from pathlib import Path
from queue import Full, Queue
from tempfile import TemporaryFile
from threading import Event, Thread

import numpy as np
from PIL import Image

from clipflow.core import processes
from clipflow.core.contracts.animation import Animation, Rate
from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.layer import VisualLayer
from clipflow.core.hardware import available_memory
from clipflow.picture.rendering.animation_video import (
    frame_count,
    preview_stream,
    probe_stream,
    render_frames,
)
from clipflow.picture.rendering.composition_renderer import (
    grade_opaque_base,
    render_composition_frame,
    rgb24_lookup,
)
from clipflow.picture.rendering.layer_kernels import fast_layers, render_fast
from clipflow.picture.rendering.raster.stack_cpu import render_stack


def base_composition(path: Path, source_id: str, identifier: str) -> Composition:
    """Use the finished video as an immutable bottom layer."""
    meta = preview_stream(path)
    if meta.get("avg_frame_rate") in (None, "0/0") or meta.get("r_frame_rate") in (None, "0/0"):
        raise ValueError("Base video must declare a usable frame rate")
    rate = Fraction(meta["avg_frame_rate"])
    if rate != Fraction(meta["r_frame_rate"]) or not 1 <= rate <= 240:
        raise ValueError("Use a constant-rate base video between 1 and 240 fps")
    count = frame_count(path)
    return Composition(
        id=identifier,
        width=meta["width"],
        height=meta["height"],
        fps_num=rate.numerator,
        fps_den=rate.denominator,
        duration_frames=count,
        layers=(VisualLayer(id="base", source_id=source_id, duration_frames=count),),
    )


def _fit(width: int, height: int, plan: Composition, still: bool) -> tuple[int, int]:
    scale = min(plan.width / width, plan.height / height)
    if still:
        scale = min(scale, 1)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _canvas(pixels: np.ndarray, plan: Composition) -> np.ndarray:
    """Center straight source pixels on a transparent premultiplied canvas."""
    height, width = pixels.shape[:2]
    left, top = (plan.width - width) // 2, (plan.height - height) // 2
    result = np.zeros((plan.height, plan.width, 4), dtype=np.float32)
    region = result[top : top + height, left : left + width]
    np.multiply(pixels, np.float32(1 / 255), out=region)
    region[..., :3] *= region[..., 3:]
    return result


def overlay_metadata(path: Path) -> dict:
    """Reject unhandled orientations and color transfers before a preview."""
    if path.suffix.lower() == ".png":
        with Image.open(path, formats=("PNG",)) as png:
            if getattr(png, "is_animated", False):
                raise ValueError("Use a static PNG or video, not an animated PNG")
            return {"width": png.width, "height": png.height}
    stream = probe_stream(path)
    if stream.get("sample_aspect_ratio", "1:1") not in ("1:1", "0:1", "N/A") or any(
        item.get("rotation", 0) for item in stream.get("side_data_list", [])
    ):
        raise ValueError("Normalize overlay rotation and pixel aspect first")
    if stream.get("color_transfer") not in (None, "unknown", "unspecified", "bt709", "iec61966-2-1"):
        raise ValueError("Expected an SDR overlay; convert the transfer function before preview")
    if any(k.lower() == "alpha_mode" and v == "1" for k, v in stream.get("tags", {}).items()):
        raise ValueError("Convert tagged WebM alpha to a straight-alpha MOV before preview")
    if stream.get("color_primaries") == "bt2020":
        if stream.get("color_space") != "bt2020nc" or stream.get("color_transfer") != "bt709":
            raise ValueError("Expected fully tagged BT.2020 SDR or BT.709")
        if stream["pix_fmt"].startswith(("yuva", "gbrap")):
            raise ValueError("Convert wide-gamut alpha footage to BT.709 first")
    return stream


def source_cycle(layer: VisualLayer, plan: Composition, meta: dict, *, still: bool) -> int | None:
    """Validate source bounds and count output samples in one half-open video cycle."""
    if still:
        if (
            layer.source_start_seconds
            or layer.source_end_seconds is not None
            or layer.speed != 1
            or layer.loop
            or layer.reverse
        ):
            raise ValueError("A static PNG must start at source time zero and use default timing")
        return None
    duration = None
    if meta.get("duration_ts") is not None:
        duration = Fraction(meta["duration_ts"]) * Fraction(meta["time_base"])
    end = (
        duration
        if layer.source_end_seconds is None
        else Fraction(layer.source_end_seconds).limit_denominator(10**9)
    )
    if end is None:
        if layer.loop or layer.reverse:
            raise ValueError("Specify source_end_seconds for looping or reversing an unknown duration")
        return None
    if duration is not None and end > duration:
        raise ValueError(f"Layer {layer.id} exceeds the source duration")
    start = Fraction(layer.source_start_seconds).limit_denominator(10**9)
    samples = ceil((end - start) * plan.fps / Fraction(str(layer.speed)))
    if samples < 1 or (not layer.loop and layer.duration_frames > samples):
        raise ValueError(f"Layer {layer.id} exceeds the source duration or selected interval")
    return samples


def source_mask_index(layer, local, cycle, fps, source_fps, time_base):
    """Sample the same preceding CFR timestamp as the video fps filter."""
    offset = local % cycle if layer.loop else local
    if layer.reverse:
        offset = cycle - 1 - offset
    first = int(Fraction(layer.source_start_seconds).limit_denominator(10**9) / time_base) * time_base
    return int((first + offset * Fraction(str(layer.speed)) / fps) * source_fps)


def fit_mask(mask, plan):
    """Fit a source mask into the same centered video rectangle."""
    h, w = mask.shape
    if (w, h) == (plan.width, plan.height):
        return mask
    w, h = _fit(w, h, plan, False)
    result = np.zeros((plan.height, plan.width), dtype=np.uint8)
    x, y = (plan.width - w) // 2, (plan.height - h) // 2
    result[y : y + h, x : x + w] = np.asarray(Image.fromarray(mask).resize((w, h), Image.Resampling.BILINEAR))
    return result


def _segments(first, count, cycle, reverse, capacity):
    """Bound buffered frames for reverse and loop, even on long 4K sources."""
    while count:
        offset = first % cycle if cycle else first
        if cycle and cycle <= capacity and offset + count > cycle:
            yield 0, cycle, offset, count
            return
        size = min(count, cycle - offset) if cycle else count
        if reverse:
            size = min(size, capacity)
        yield cycle - offset - size if reverse else offset, size, 0, size
        first += size
        count -= size


@contextmanager
def _ahead(items, size: int = 3):
    """Read a generator from a thread that starts now and stays a few items ahead.

    The iterator raises the generator's failure in the place where it happened.
    """
    ready: Queue = Queue(size)
    stop = Event()

    def put(entry):
        while not stop.is_set():
            try:
                return ready.put(entry, timeout=0.1)
            except Full:
                pass

    def work():
        try:
            for item in items:
                put((item, None))
                if stop.is_set():
                    return
            put((None, StopIteration()))
        except BaseException as error:
            put((None, error))
        finally:
            items.close()

    def taken():
        while True:
            item, error = ready.get()
            if isinstance(error, StopIteration):
                return
            if error is not None:
                raise error
            yield item

    thread = Thread(target=work, name="layer-ahead", daemon=True)
    thread.start()
    try:
        yield taken()
    finally:
        stop.set()
        thread.join()


@contextmanager
def _reader(path: Path, layer: VisualLayer, plan: Composition, first: int, count: int, meta: dict):
    """Stream fitted straight uint8 RGBA while keeping source timing independent of effect keys.

    A still returns the same array for every frame.
    """
    still = path.suffix.lower() == ".png"
    cycle = source_cycle(layer, plan, meta, still=still)
    w, h = _fit(meta["width"], meta["height"], plan, still)
    if still:
        with Image.open(path, formats=("PNG",)) as png:
            image = png.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
        pixels = np.asarray(image)
        yield lambda local_frame: pixels
        return

    capacity = max(1, min(32767, (96 * 1024**2) // (w * h * 4)))

    def frames():
        for begin, size, skip, take in _segments(first, count, cycle, layer.reverse, capacity):
            yield from _decode(path, layer, plan, meta, w, h, begin, size, skip, take)

    next_frame = first

    def read(local_frame: int):
        nonlocal next_frame
        if local_frame < next_frame:
            raise ValueError("Overlay reader requires increasing local frames")
        # Invisible intervals still advance the source clock.
        while next_frame <= local_frame:
            raw = next(stream)
            next_frame += 1
        return np.frombuffer(raw, np.uint8).reshape(h, w, 4)

    with _ahead(frames()) as stream:
        yield read


def sample_source_alpha(path: Path, layer: VisualLayer, plan: Composition) -> tuple[int, ...]:
    """Sample minimum source alpha on the layer's local frame grid.

    Returns:
        Minimum alpha per sampled frame, from 0 to 255.
    """
    meta = overlay_metadata(path)
    still = path.suffix.lower() == ".png"
    width, height = _fit(meta["width"], meta["height"], plan, still)
    if still:
        with _reader(path, layer, plan, 0, 1, meta) as read:
            return (int(read(0)[..., 3].min()),)

    cycle = source_cycle(layer, plan, meta, still=False)
    assert cycle is not None  # Only a still picture has no cycle.
    count = min(8, layer.duration_frames)
    indices = np.linspace(0, layer.duration_frames - 1, count, dtype=int).tolist()
    if layer.loop:
        indices = [i % cycle for i in indices]
    if layer.reverse:
        indices = [cycle - 1 - i for i in indices]

    # Decode each selected position once, then restore playback order and repeats.
    selected = sorted(set(indices))
    planes = _decode(
        path, layer, plan, meta, width, height, 0, selected[-1] + 1, 0, len(selected),
        alpha_frames=selected,
    )
    minima = {i: int(np.min(np.frombuffer(raw, np.uint8))) for i, raw in zip(selected, planes, strict=True)}
    return tuple(minima[i] for i in indices)


def _decode(path, layer, plan, meta, w, h, begin, size, skip, take, *, alpha_frames=None):
    """Read selected alpha planes in forward order or fitted RGBA frames in playback order."""
    rate = plan.fps / Fraction(str(layer.speed))
    # Never advance to the next input tick when the trim falls between timestamps.
    filters = [
        f"setpts=PTS-STARTPTS-floor({layer.source_start_seconds:.15g}/TB+1e-8)",
        f"fps={rate}:start_time=0:round=up:eof_action=pass",
        f"trim=start_frame={begin}:end_frame={begin + size}",
        "setpts=PTS-STARTPTS",
    ]
    if alpha_frames is not None:
        filters.append("select='" + "+".join(f"eq(n,{i})" for i in alpha_frames) + "'")
    if meta.get("color_primaries") == "bt2020":
        filters.append("colorspace=all=bt709:format=yuv444p")
    filters += [f"scale={w}:{h}", "format=rgba"]
    frame_bytes = w * h * 4
    if alpha_frames is not None:
        filters.append("alphaextract")
        frame_bytes = w * h
    elif layer.reverse:
        filters.append("reverse")
    if alpha_frames is None and take + skip > size:
        filters += [f"loop=loop=-1:size={size}:start=0", f"trim=start_frame={skip}:end_frame={skip + take}"]
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        "-i",
        str(path),
        "-map",
        "0:V:0",
        "-an",
        "-vf",
        ",".join(filters),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(take),
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with TemporaryFile() as log, processes.popen(command, stdout=subprocess.PIPE, stderr=log) as proc:
        try:
            for _ in range(take):
                raw = proc.stdout.read(frame_bytes)
                if len(raw) != frame_bytes:
                    log.seek(0)
                    raise ValueError(
                        f"Layer {layer.id} ended early or failed to decode: "
                        + log.read(600).decode(errors="replace")
                    )
                yield raw
        finally:
            if proc.poll() is None:
                proc.kill()


def frame_workers(plan: Composition) -> int:
    """Return how many frames to composite at once.

    Overlay files are read in frame order, so only a base with adjustments can overlap.
    """
    for layer in plan.walk():
        if (layer.id != "base" and not layer.adjustment) or layer.children or layer.track_matte:
            return 1
    memory = available_memory()
    # A 1080p frame holds about 0.2 GB of temporary arrays. Leave as much again for the rest of the system.
    fitting = 3 if memory is None else memory // (200 * plan.width * plan.height)
    return max(1, min(3, (os.cpu_count() or 1) // 4, fitting))


def preview_layers(
    plan: Composition,
    paths: dict[str, Path],
    start: int,
    count: int,
    output: Path,
    *,
    read_mask=None,
    profile="preview",
    include_audio=True,
) -> dict:
    """Render a frame range with the first base audio stream, ignoring overlay audio."""
    base = paths["base"]
    clock = Animation(
        video=str(base),
        source_start=float(start / plan.fps),
        frames=count,
        rate=Rate(numerator=plan.fps_num, denominator=plan.fps_den),
    )
    with layer_processor(plan, paths, start, count, read_mask) as (process, warnings):
        lookup = rgb24_lookup(plan, start, count) if profile == "preview" else None

        def packed(data, offset):
            found = lookup(data, offset) if lookup else None
            return process.packed(data, offset) if found is None else found

        result = render_frames(
            base, output, clock, profile, process=process, include_audio=include_audio, process_rgb24=packed,
            workers=frame_workers(plan),
        )
    return {
        **result,
        "warnings": warnings,
        "audio": "first base stream only, if present" if include_audio else "disabled",
    }


class _LayerProcessor:
    """Render composition frames in order from streaming layer readers."""

    def __init__(self, plan, paths, start, count, read_mask, stack):
        self.plan, self.paths, self.start, self.count = plan, paths, start, count
        self.read_mask, self.stack = read_mask, stack
        self.warnings, self.readers, self.stills = [], {}, {}
        self.upcoming = {}  # Layers that start soon, opening in the background.
        stack.callback(self._drop_upcoming)
        self.openers = stack.enter_context(ThreadPoolExecutor(2, thread_name_prefix="layer-open"))

    def _open(self, layer, local_frame, offset):
        """Start decoding a layer that is first read at `local_frame`."""
        path = self.paths[layer.id]
        meta = overlay_metadata(path)
        remaining = min(layer.duration_frames - local_frame, self.count - offset)
        lifetime = ExitStack()
        read = lifetime.enter_context(_reader(path, layer, self.plan, local_frame, remaining, meta))
        return lifetime, read, meta.get("color_primaries") == "bt2020"

    def _open_upcoming(self, frame):
        """Start the decoders of layers that begin within half a second, so their first frame does not wait."""
        last = min(frame + 12, self.start + self.count - 1)
        for layer in self.plan.walk():
            if (frame < layer.start_frame <= last and layer.id in self.paths and layer.id not in self.upcoming
                    and not layer.children and not layer.adjustment):
                self.upcoming[layer.id] = self.openers.submit(self._open, layer, 0, layer.start_frame - self.start)

    def _drop_upcoming(self):
        """Close decoders that opened early for layers nobody read."""
        for opening in self.upcoming.values():
            if not opening.cancelled() and opening.exception() is None:
                opening.result()[0].close()

    def _pixels(self, layer, local_frame, offset):
        """Read straight uint8 RGBA, opening the file no later than at the first visible frame."""
        if layer.id not in self.readers:
            opening = self.upcoming.pop(layer.id, None)
            lifetime, read, wide = self._open(layer, local_frame, offset) if opening is None else opening.result()
            self.stack.enter_context(lifetime)
            if wide:
                self.warnings.append(f"{layer.id}: converted BT.2020 SDR to BT.709")
            self.readers[layer.id] = (lifetime, read)
        return self.readers[layer.id][1](local_frame)

    def _close_finished(self, frame):
        for layer in self.plan.walk():
            if layer.id in self.readers and frame + 1 == layer.start_frame + layer.duration_frames:
                self.stills.pop(layer.id, None)
                self.readers.pop(layer.id)[0].close()

    def packed(self, data: bytes, offset: int) -> bytes | None:
        """Render RGB24 bytes in one pass, or return `None` when the frame needs the general compositor."""
        frame = self.start + offset
        self._open_upcoming(frame)
        layers = fast_layers(self.plan, frame)
        if layers is None:
            return None
        result = render_fast(
            data, self.plan, frame, layers, lambda layer, local: self._pixels(layer, local, offset), self.read_mask
        )
        self._close_finished(frame)
        return result

    def __call__(self, rgb: np.ndarray, offset: int) -> np.ndarray:
        frame = self.start + offset
        if not self.readers:
            graded = grade_opaque_base(rgb, self.plan, frame)
            if graded is not None:
                return graded

        def read_source(layer, local_frame):
            if layer.id == "base":
                return np.concatenate((rgb, np.ones_like(rgb[..., :1])), axis=2)
            pixels = self._pixels(layer, local_frame, offset)
            if self.paths[layer.id].suffix.lower() != ".png":
                return _canvas(pixels, self.plan)
            if layer.id not in self.stills:
                self.stills[layer.id] = _canvas(pixels, self.plan)
            return self.stills[layer.id]

        image = render_composition_frame(
            self.plan, frame, read_source, read_mask=self.read_mask, render_stack=render_stack
        )
        self._close_finished(frame)
        return image[..., :3]


@contextmanager
def layer_processor(plan: Composition, paths: dict[str, Path], start: int, count: int, read_mask=None):
    """Bind streaming layer readers to an RGB callback and a live list of warnings.

    Args:
        start: Absolute composition frame corresponding to callback offset zero.
    """
    with ExitStack() as stack:
        process = _LayerProcessor(plan, paths, start, count, read_mask, stack)
        yield process, process.warnings
