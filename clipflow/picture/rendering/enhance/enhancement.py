"""Enlarge video with optional pinned models and compare them on a detail."""

import hashlib
import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from fractions import Fraction
from itertools import islice
from math import isfinite
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.request import urlopen

import av
import cv2 as cv
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from clipflow.core import processes
from clipflow.core.files import StagingDirectory
from clipflow.core.onnx_runtime import prefer_pytorch
from clipflow.core.paths import model_directory
from clipflow.picture.rendering.enhance.models_onnx import (
    CompactOnnx,
    RealBasicVsrOnnx,
    files,
    spans,
    upscaler,
)

_Process = Callable[[np.ndarray], np.ndarray]  # Enlarges N×H×W×3 uint8 BGR pictures four times.
_RELEASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
WEIGHTS = {
    "general": (
        _RELEASE + "realesr-general-x4v3.pth",
        4885111,
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    ),
    "anime": (
        _RELEASE + "realesr-animevideov3.pth",
        2504012,
        "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
    ),
    "realbasicvsr": (
        "https://download.openmmlab.com/mmediting/restorers/real_basicvsr/realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth",
        148239017,
        "52f77c2c835aaa3fe675b3959b2f85010a6c6f63f77f7e279394646e55a4e376",
    ),
}
MODELS = {
    "lanczos": "Lanczos",
    "general": "Real-ESRGAN General x4v3",
    "anime": "AnimeVideo v3",
    "realbasicvsr": "RealBasicVSR",
}


def model_folder() -> Path:
    """Return the folder of the enlarging models' weights and exports."""
    return model_directory(os.getenv("CLIPFLOW_ENHANCEMENT_DIR"), Path(".clipflow-models/enhancement"))


def enhancement_installed(key: str) -> bool:
    """Check one model for a complete ONNX export or expected PyTorch file size."""
    if key not in WEIGHTS:
        return key == "lanczos"
    if all(path.is_file() for path in files(key, model_folder())):
        return True
    path = model_folder() / f"{key}.pth"
    return path.is_file() and path.stat().st_size == WEIGHTS[key][1]


def verified_weights(key: str, fetch: bool = False, *,
                     read_response: Optional[Callable[[Any, int], bytes]] = None) -> bytes:
    """Read pinned PyTorch weights, checking their size and SHA-256.

    Args:
        fetch: Download a missing file from its pinned address.
        read_response: Reads the response of the given size, for example to report progress.
    """
    url, size, digest = WEIGHTS[key]
    target = model_folder() / f"{key}.pth"
    missing = not target.is_file()
    if missing:
        if not fetch:
            raise FileNotFoundError(f"Install {key} first or explicitly enable download.")
        with urlopen(url, timeout=60) as response:
            data = read_response(response, size) if read_response else response.read(size + 1)
    else:
        with target.open("rb") as f:
            data = f.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid {key} weights. Check {target}.")
    if missing:
        target.parent.mkdir(parents=True, exist_ok=True)
        with StagingDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            staged.write_bytes(data)
            os.replace(staged, target)
    return data


class Enhancement(BaseModel):
    """Optional final scaling applied after the edit is rendered."""

    model: Literal["lanczos", "general", "anime", "realbasicvsr"]
    scale: Literal[2, 3, 4] = 2
    strength: float = Field(default=0.65, ge=0, le=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    download: bool = Field(default=False, strict=True)
    model_config = ConfigDict(extra="forbid", frozen=True)


def _processor(opt: Enhancement) -> tuple[Optional[_Process], str]:
    """Load the chosen model and name the device it runs on. Lanczos needs none."""
    if opt.model == "lanczos" or opt.strength == 0:
        return None, "cpu"
    folder = model_folder()
    exported = None if prefer_pytorch(folder / f"{opt.model}.pth") else upscaler(opt.model, folder)
    if exported is not None:
        return exported, "onnx"
    try:
        import torch

        from clipflow.picture.rendering.enhance.models_torch import network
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


def _tile_spans(length: int, model: str, process: _Process) -> list[tuple[int, int, int, int]]:
    """Return input and retained bounds on one axis, discarding context at tile joins."""
    if isinstance(process, (CompactOnnx, RealBasicVsrOnnx)):
        side = process.tile
        return [(top, top + side, y, bottom) for top, y, bottom in spans(length, side, process.margin)]
    tile, pad = (160, 32) if model == "realbasicvsr" else (320, 24)
    return [(max(y - pad, 0), y + tile + pad, y, min(y + tile, length)) for y in range(0, length, tile)]


def _scale(batch: Sequence[np.ndarray], opt: Enhancement, process: Optional[_Process]) -> list[np.ndarray]:
    """Enlarge consecutive BGR frames, blending the model into the Lanczos picture by its strength."""
    h, w = batch[0].shape[:2]
    s = opt.scale
    result = [cv.resize(frame, (w * s, h * s), interpolation=cv.INTER_LANCZOS4) for frame in batch]
    if process is None:
        return result
    side = getattr(process, "tile", None)
    rows, columns = (_tile_spans(size, opt.model, process) for size in (h, w))
    for top, end_y, y, bottom in rows:
        for left, end_x, x, right in columns:
            block = np.stack([a[top:end_y, left:end_x] for a in batch])
            # A new input size would make an ONNX model compile again.
            if side is not None and block.shape[1:3] != (side, side):
                down, across = side - block.shape[1], side - block.shape[2]
                block = np.pad(block, ((0, 0), (0, down), (0, across), (0, 0)), mode="edge")
            for dst, src in zip(result, process(block)):
                crop = src[4 * (y - top) : 4 * (bottom - top), 4 * (x - left) : 4 * (right - left)]
                if s != 4:
                    crop = cv.resize(crop, ((right - x) * s, (bottom - y) * s), interpolation=cv.INTER_AREA)
                roi = dst[y * s : bottom * s, x * s : right * s]
                cv.addWeighted(roi, 1 - opt.strength, crop, opt.strength, 0, dst=roi)
    return result


def _batches(frames: Iterable[np.ndarray], temporal: bool) -> Iterator[list[np.ndarray]]:
    """Group up to six similar neighbors for a temporal model, otherwise yield single frames."""
    batch: list[np.ndarray] = []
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


def _frames(container: av.container.InputContainer, stream: Any, rate: Fraction,
            start: int = 0) -> Iterator[np.ndarray]:
    """Yield BGR frames from frame number `start`, requiring a constant rate from time zero."""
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


def _source(container: av.container.InputContainer) -> tuple[Any, Fraction]:
    """Return the only video stream and its rate, refusing formats that would change color or shape."""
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


def _encode(path: Path, frames: Iterable[np.ndarray], size: tuple[int, int], rate: Fraction,
            source: Optional[Path] = None) -> int:
    """Encode BGR frames, copying the audio of `source`, and return how many the checked file holds."""
    w, h = size
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "bgr24",
           "-video_size", f"{w}x{h}", "-framerate", str(rate), "-i", "pipe:0"]
    if source:
        cmd += ["-i", str(source), "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    count = 0
    with processes.feed(cmd, "Video encoding failed") as stream:
        for frame in frames:
            stream.write(frame.tobytes())
            count += 1
    if not count:
        raise RuntimeError("Video encoding failed: the source has no frames.")
    with av.open(str(path)) as result:
        stream = result.streams.video[0]
        if (stream.width, stream.height) != size or stream.frames != count or stream.average_rate != rate:
            raise RuntimeError("Output frame count, size or frame rate mismatch.")
    return count


def enhance_video(video: str | Path, output: str | Path, enhancement: Enhancement | dict) -> dict:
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

        def generate() -> Iterator[np.ndarray]:
            done = 0
            for batch in _batches(
                _frames(container, v, rate), opt.model == "realbasicvsr" and process is not None
            ):
                yield from _scale(batch, opt, process)
                done += len(batch)
            if v.frames and done != v.frames:
                raise ValueError("Incomplete source decode.")

        target.parent.mkdir(parents=True, exist_ok=True)
        with StagingDirectory(dir=target.parent) as tmp:
            staging = Path(tmp) / "export.mp4"
            count = _encode(staging, generate(), size, rate, source)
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


def _comparison(folder: Path, names: Sequence[str], count: int, cell: tuple[int, int]) -> Iterator[np.ndarray]:
    """Yield frames with the saved `<model>-<frame>.npy` tiles side by side, and save the first as `still.png`."""
    width, height = cell
    cols = min(len(names), 2)
    for i in range(count):
        canvas = np.full((((len(names) + 1) // 2) * height, cols * width, 3), 22, np.uint8)
        for k, name in enumerate(names):
            left, top = (k % cols) * width, (k // cols) * height
            tile = np.load(folder / f"{k}-{i}.npy")
            start = left + (width - tile.shape[1]) // 2
            canvas[top + 36 : top + height, start : start + tile.shape[1]] = tile
            cv.putText(canvas, name, (left + 9, top + 24), cv.FONT_HERSHEY_SIMPLEX, 0.55, (204, 242, 221), 1, cv.LINE_AA)
        if i == 0:
            (folder / "still.png").write_bytes(cv.imencode(".png", canvas)[1].tobytes())
        yield canvas


def compare_enhancement(
    video: str | Path, output: str | Path, models: Sequence[str] = tuple(MODELS), *, seconds: float = 0,
    duration: float = 1, x: float = 0.5, y: float = 0.5, **settings: Any
) -> dict:
    """Compare models on one detail in a silent MP4 and a PNG of its first frame.

    Args:
        seconds: Start of the compared part. `duration` is its length, at most 3 seconds.
        x: Center of the detail as a fraction of the picture width. `y` is a fraction of the height.
        settings: Fields of `Enhancement` shared by all models.
    """
    if (
        not 1 <= len(models) <= 4
        or len(set(models)) != len(models)
        or not 0 < duration <= 3
        or not isfinite(seconds)
        or seconds < 0
        or not (0 <= x <= 1 and 0 <= y <= 1)
    ):
        raise ValueError("Choose 1-4 unique models, 0-3 seconds and coordinates from 0 to 1.")
    opts = [Enhancement.model_validate(dict(settings, model=m)) for m in models]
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

        staging = Path(tmp) / "compare.mp4"
        count = _encode(staging, _comparison(Path(tmp), [MODELS[o.model] for o in opts], len(frames), (sw, sh)), size, rate)
        (Path(tmp) / "still.png").replace(target.with_suffix(".png"))
        staging.replace(target)
    return dict(
        output=str(target),
        still=str(target.with_suffix(".png")),
        frames=count,
        crop=[left, top, w, h],
        timings=timings,
    )
