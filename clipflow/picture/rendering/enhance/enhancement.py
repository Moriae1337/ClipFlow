"""Optional tiled video enlargement and synchronized detail comparisons."""

from __future__ import annotations

import subprocess
import time
from fractions import Fraction
from itertools import islice
from math import isfinite
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal

import av
import cv2 as cv
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from clipflow.core import processes
from clipflow.core.files import StagingDirectory
from clipflow.core.onnx_runtime import prefer_pytorch
from clipflow.picture.rendering.enhance.enhancement_models import MODELS, model_folder, verified_weights


class Enhancement(BaseModel):
    """Optional final scaling applied after the edit is rendered."""

    model: Literal["lanczos", "general", "anime", "realbasicvsr"]
    scale: Literal[2, 3, 4] = 2
    strength: float = Field(default=0.65, ge=0, le=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    download: bool = Field(default=False, strict=True)
    model_config = ConfigDict(extra="forbid", frozen=True)


def _processor(opt):
    if opt.model == "lanczos" or opt.strength == 0:
        return None, "cpu"
    from clipflow.picture.rendering.enhance.onnx_picture import upscaler

    folder = model_folder()
    exported = None if prefer_pytorch(folder / f"{opt.model}.pth") else upscaler(opt.model, folder)
    if exported is not None:
        return exported, "onnx"
    try:
        import torch

        from clipflow.picture.rendering.enhance.sr_network import network
    except ImportError as exc:
        raise RuntimeError("Download this model in the Live player's Settings, or install PyTorch 2.6 or newer. Lanczos needs neither.") from exc
    if tuple(int(n) for n in torch.__version__.split(".")[:2]) < (2, 6):
        raise RuntimeError("Upgrade PyTorch to 2.6 or newer before loading model weights.")
    device = opt.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select CPU or auto.")
    return network(opt.model, verified_weights(opt.model, opt.download), device), device


def _scale(batch, opt, process):
    h, w = batch[0].shape[:2]
    s = opt.scale
    result = [cv.resize(frame, (w * s, h * s), interpolation=cv.INTER_LANCZOS4) for frame in batch]
    if process is None:
        return result
    if hasattr(process, "tile"):
        return _scale_equal_tiles(batch, result, opt, process)
    # Discard context around each tile so convolution padding stays outside the join.
    tile, pad = (160, 32) if opt.model == "realbasicvsr" else (320, 24)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            top, left = max(y - pad, 0), max(x - pad, 0)
            width, height = min(tile, w - x), min(tile, h - y)
            block = np.stack([a[top : y + height + pad, left : x + width + pad] for a in batch])
            out = process(block)
            dy, dx = 4 * (y - top), 4 * (x - left)
            for dst, src in zip(result, out):
                crop = src[dy : dy + height * 4, dx : dx + width * 4]
                if s != 4:
                    crop = cv.resize(crop, (width * s, height * s), interpolation=cv.INTER_AREA)
                roi = dst[y * s : (y + height) * s, x * s : (x + width) * s]
                cv.addWeighted(roi, 1 - opt.strength, crop, opt.strength, 0, dst=roi)
    return result


def _scale_equal_tiles(batch, result, opt, process):
    """Blend tiles of one size into `result`: a new input size would make an ONNX model compile again."""
    from clipflow.picture.rendering.enhance.onnx_picture import spans

    h, w = batch[0].shape[:2]
    s, side = opt.scale, process.tile
    for top, y, bottom in spans(h, side, process.margin):
        for left, x, right in spans(w, side, process.margin):
            block = np.stack([a[top : top + side, left : left + side] for a in batch])
            down, across = side - block.shape[1], side - block.shape[2]
            if down or across:
                block = np.pad(block, ((0, 0), (0, down), (0, across), (0, 0)), mode="edge")
            for dst, src in zip(result, process(block)):
                crop = src[4 * (y - top) : 4 * (bottom - top), 4 * (x - left) : 4 * (right - left)]
                if s != 4:
                    crop = cv.resize(crop, ((right - x) * s, (bottom - y) * s), interpolation=cv.INTER_AREA)
                roi = dst[y * s : bottom * s, x * s : right * s]
                cv.addWeighted(roi, 1 - opt.strength, crop, opt.strength, 0, dst=roi)
    return result


def _batches(frames, temporal):
    batch = []
    for frame in frames:
        if temporal and batch and cv.absdiff(frame, batch[-1]).mean() > 50:
            yield batch
            batch = []
        batch.append(frame)
        if len(batch) == (6 if temporal else 1):
            yield batch
            batch = []
    if batch:
        yield batch


def _frames(container, stream, rate, start=0):
    # Jump to the preceding keyframe for long previews. Full exports validate every timestamp.
    if start and stream.start_time == 0:
        container.seek(int(start / rate / stream.time_base), stream=stream)
    for offset, frame in enumerate(container.decode(stream)):
        if offset == 0:
            first = round(frame.pts * stream.time_base * rate) if start and frame.pts is not None else 0
            if first > start:
                raise ValueError("Requested frame was not found.")
        i = first + offset
        if (
            frame.pts is None
            or abs(frame.pts * stream.time_base - Fraction(i, 1) / rate) > stream.time_base / 2
        ):
            raise ValueError("Convert to constant frame rate with zero-based timestamps first.")
        if getattr(frame, "rotation", 0):
            raise ValueError("Bake rotation into the video before enhancement.")
        if (frame.width, frame.height) != (stream.width, stream.height):
            raise ValueError("Changing video dimensions are not supported.")
        if i >= start:
            yield frame.to_ndarray(format="bgr24")


def _source(container):
    if len(container.streams.video) != 1:
        raise ValueError("Expected one video stream.")
    v = container.streams.video[0]
    if not v.average_rate or v.average_rate <= 0 or not v.format or v.sample_aspect_ratio not in (None, 1):
        raise ValueError("Expected square pixels and a known frame rate.")
    if (
        v.codec_context.color_trc in (16, 18)
        or v.codec_context.color_primaries == 9
        or any(c.bits > 8 or c.is_alpha for c in v.format.components)
    ):
        raise ValueError("Only opaque 8-bit SDR video is supported.")
    return v, v.average_rate


def _encode(path, frames, size, rate, source=None):
    w, h = size
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        str(rate),
        "-i",
        "pipe:0",
    ]
    if source:
        cmd += ["-i", str(source), "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    count = 0
    with TemporaryFile() as err, processes.popen(cmd, stdin=subprocess.PIPE, stderr=err) as p:
        try:
            with p.stdin:
                for frame in frames:
                    p.stdin.write(frame.tobytes())
                    count += 1
        except BrokenPipeError:
            pass
        if p.wait() or not count:
            err.seek(0)
            raise RuntimeError("Video encoding failed: " + err.read().decode(errors="replace")[-600:])
    with av.open(str(path)) as result:
        stream = result.streams.video[0]
        if (stream.width, stream.height) != size or stream.frames != count or stream.average_rate != rate:
            raise RuntimeError("Output frame count, size or frame rate mismatch.")
    return count


def enhance_video(video, output, enhancement, progress=None):
    """Scale an SDR MP4 and copy its audio streams into an atomically published export."""
    opt = Enhancement.model_validate(enhancement)
    source, target = Path(video).resolve(), Path(output).resolve()
    if source == target or target.suffix.lower() != ".mp4":
        raise ValueError("Choose a separate MP4 output.")
    with av.open(str(source)) as container:
        v, rate = _source(container)
        size = (v.width * opt.scale, v.height * opt.scale)
        if max(size) > 8192 or size[0] * size[1] > 4096 * 2160 or any(d % 2 for d in size):
            raise ValueError("Choose even output dimensions up to 4096 x 2160 pixels in area.")
        process, device = _processor(opt)

        def generate():
            done = 0
            for batch in _batches(
                _frames(container, v, rate), opt.model == "realbasicvsr" and process is not None
            ):
                if progress:
                    progress(done, v.frames)
                yield from _scale(batch, opt, process)
                done += len(batch)
            if v.frames and done != v.frames:
                raise ValueError("Incomplete source decode.")

        target.parent.mkdir(parents=True, exist_ok=True)
        with StagingDirectory(dir=target.parent) as tmp:
            staging = Path(tmp) / "export.mp4"
            count = _encode(staging, generate(), size, rate, source)
            if progress:
                progress(count, count)
            with av.open(str(staging)) as check:
                if len(check.streams.audio) != len(container.streams.audio):
                    raise RuntimeError("Audio stream count mismatch.")
            staging.replace(target)
    return dict(
        output=str(target),
        frames=count,
        width=size[0],
        height=size[1],
        fps=str(rate),
        device=device,
        **opt.model_dump(exclude={"device", "download"}),
    )


def compare_enhancement(
    video, output, models=tuple(MODELS), *, seconds=0, duration=1, x=0.5, y=0.5, **settings
):
    """Compare matching detail crops around a normalized point in a silent MP4 and PNG."""
    if (
        not 1 <= len(models) <= 4
        or len(set(models)) != len(models)
        or not 0 < duration <= 3
        or not isfinite(seconds)
        or seconds < 0
        or not (0 <= x <= 1 and 0 <= y <= 1)
    ):
        raise ValueError("Choose 1-4 unique models, 0-3 seconds and coordinates from 0 to 1.")
    opts = [Enhancement(model=m, **settings) for m in models]
    target = Path(output).resolve()
    source = Path(video).resolve()
    if target == source or target.suffix.lower() != ".mp4":
        raise ValueError("Choose a separate MP4 output.")
    with av.open(str(source)) as container:
        v, rate = _source(container)
        w, h = min(192, v.width // 2 * 2), min(128, v.height // 2 * 2)
        left, top = [
            max(0, min(int(pos * dim) - span // 2, dim - span))
            for pos, dim, span in ((x, v.width, w), (y, v.height, h))
        ]
        frames = list(
            islice(
                (
                    a[top : top + h, left : left + w].copy()
                    for a in _frames(container, v, rate, round(seconds * rate))
                ),
                min(96, max(1, round(duration * rate))),
            )
        )
    if not frames:
        raise ValueError("No frames at the selected time.")
    cols = min(len(opts), 2)
    sw, sh = max(320, w * opts[0].scale), h * opts[0].scale + 36
    size = (cols * sw, ((len(opts) + 1) // 2) * sh)
    target.parent.mkdir(parents=True, exist_ok=True)
    timings = {}
    with StagingDirectory(dir=target.parent) as tmp:
        # Store individual tiles on disk instead of buffering four long 4x clips in RAM.
        for k, opt in enumerate(opts):
            process, device = _processor(opt)
            started = time.perf_counter()
            i = 0
            for batch in _batches(frames, opt.model == "realbasicvsr" and process is not None):
                for pic in _scale(batch, opt, process):
                    np.save(Path(tmp) / f"{k}-{i}.npy", pic)
                    i += 1
            timings[opt.model] = dict(
                device=device, ms_per_crop=round((time.perf_counter() - started) * 1000 / i, 2)
            )
            del process

        def grid():
            for i in range(len(frames)):
                canvas = np.full((size[1], size[0], 3), 22, np.uint8)
                for k, opt in enumerate(opts):
                    a, b = (k % cols) * sw, (k // cols) * sh
                    pic = np.load(Path(tmp) / f"{k}-{i}.npy")
                    margin = (sw - pic.shape[1]) // 2
                    canvas[b + 36 : b + sh, a + margin : a + margin + pic.shape[1]] = pic
                    cv.putText(
                        canvas,
                        MODELS[opt.model][0],
                        (a + 9, b + 24),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (204, 242, 221),
                        1,
                        cv.LINE_AA,
                    )
                if i == 0:
                    (Path(tmp) / "still.png").write_bytes(cv.imencode(".png", canvas)[1].tobytes())
                yield canvas

        staging = Path(tmp) / "compare.mp4"
        count = _encode(staging, grid(), size, rate)
        (Path(tmp) / "still.png").replace(target.with_suffix(".png"))
        staging.replace(target)
    return dict(
        output=str(target),
        still=str(target.with_suffix(".png")),
        frames=count,
        crop=[left, top, w, h],
        timings=timings,
    )
