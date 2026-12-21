"""Preview file-backed layers on the composition frame clock."""

from __future__ import annotations

import subprocess
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from math import ceil
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from PIL import Image

from clipflow.animation.model import Animation, Rate
from clipflow.contracts.composition import Composition
from clipflow.contracts.layer import VisualLayer
from clipflow.rendering.animation_video import frame_count, preview_stream, probe_video, render_frames
from clipflow.rendering.composition_renderer import grade_opaque_base, render_composition_frame, rgb24_lookup
from clipflow.rendering.stack_cpu import render_stack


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
            if png.is_animated:
                raise ValueError("Use a static PNG or video, not an animated PNG")
            return {"width": png.width, "height": png.height}
    stream = probe_video(path)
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
def _reader(path: Path, layer: VisualLayer, plan: Composition, first: int, count: int, meta: dict):
    """Stream requested frames while keeping source timing independent of effect keys."""
    still = path.suffix.lower() == ".png"
    cycle = source_cycle(layer, plan, meta, still=still)
    w, h = _fit(meta["width"], meta["height"], plan, still)
    if still:
        with Image.open(path, formats=("PNG",)) as png:
            image = png.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
        canvas = _canvas(np.asarray(image), plan)
        yield lambda local_frame: canvas
        return

    capacity = max(1, min(32767, (96 * 1024**2) // (w * h * 4)))

    def frames():
        for begin, size, skip, take in _segments(first, count, cycle, layer.reverse, capacity):
            yield from _decode(path, layer, plan, meta, w, h, begin, size, skip, take)

    stream = frames()
    next_frame = first

    def read(local_frame: int):
        nonlocal next_frame
        if local_frame < next_frame:
            raise ValueError("Overlay reader requires increasing local frames")
        # Invisible intervals still advance the source clock.
        while next_frame <= local_frame:
            raw = next(stream)
            next_frame += 1
        return _canvas(np.frombuffer(raw, np.uint8).reshape(h, w, 4), plan)

    try:
        yield read
    finally:
        stream.close()


def sample_source_alpha(path: Path, layer: VisualLayer, plan: Composition) -> tuple[int, ...]:
    """Sample minimum source alpha on the layer's local frame grid.

    :returns: Minimum alpha per sampled frame, from 0 to 255.
    """
    meta = overlay_metadata(path)
    still = path.suffix.lower() == ".png"
    width, height = _fit(meta["width"], meta["height"], plan, still)
    if still:
        left = (plan.width - width) // 2
        top = (plan.height - height) // 2
        with _reader(path, layer, plan, 0, 1, meta) as read:
            alpha = read(0)[top : top + height, left : left + width, 3]
            return (int(round(float(alpha.min()) * 255)),)

    cycle = source_cycle(layer, plan, meta, still=False)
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
    minima = {i: int(np.frombuffer(raw, np.uint8).min()) for i, raw in zip(selected, planes, strict=True)}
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
    with TemporaryFile() as log, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as proc:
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
        result = render_frames(
            base, output, clock, profile, process=process, include_audio=include_audio,
            process_rgb24=rgb24_lookup(plan, start, count) if profile == "preview" else None,
        )
    return {
        **result,
        "warnings": warnings,
        "audio": "first base stream only, if present" if include_audio else "disabled",
    }


@contextmanager
def layer_processor(plan: Composition, paths: dict[str, Path], start: int, count: int, read_mask=None):
    """Bind streaming layer readers to an RGB callback and a live list of warnings.

    :param start: Absolute composition frame corresponding to callback offset zero.
    """
    readers = {}
    warnings = []
    with ExitStack() as stack:

        def process(rgb, offset):
            def read_source(layer, local_frame):
                if layer.id == "base":
                    return np.concatenate((rgb, np.ones_like(rgb[..., :1])), axis=2)
                if layer.id not in readers:
                    path = paths[layer.id]
                    meta = overlay_metadata(path)
                    if meta.get("color_primaries") == "bt2020":
                        warnings.append(f"{layer.id}: converted BT.2020 SDR to BT.709")
                    remaining = min(layer.duration_frames - local_frame, count - offset)
                    reader = _reader(path, layer, plan, local_frame, remaining, meta)
                    lifetime = stack.enter_context(ExitStack())
                    readers[layer.id] = (lifetime, lifetime.enter_context(reader))
                lifetime, read = readers[layer.id]
                return read(local_frame)

            frame = start + offset
            if not readers:
                graded = grade_opaque_base(rgb, plan, frame)
                if graded is not None:
                    return graded
            image = render_composition_frame(
                plan, frame, read_source, read_mask=read_mask, render_stack=render_stack
            )
            for layer in plan.walk():
                if layer.id in readers and frame + 1 == layer.start_frame + layer.duration_frames:
                    lifetime, _ = readers.pop(layer.id)
                    lifetime.close()
            return image[..., :3]

        yield process, warnings
