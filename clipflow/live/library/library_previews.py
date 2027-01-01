"""Draw and play the library's previews: thumbnails, waveforms and an item on the built-in clip."""

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from clipflow.core.workspace import VIDEO_SUFFIXES
from clipflow.live.library.library_data import Library, audition
from clipflow.live.media import decoded

if TYPE_CHECKING:
    import numpy as np


def _name(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]


def _write_png(pixels: "np.ndarray", target: Path) -> Path:
    import cv2

    ok, data = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError("Preview could not be encoded.")
    staging = target.with_suffix(".part")
    staging.write_bytes(data.tobytes())
    staging.replace(target)
    return target


def thumbnail(video: Path, folder: Path, width: int) -> Path:
    """Write a PNG of the frame about a third in, reusing it while the file is unchanged."""
    import av
    import cv2

    info = video.stat()
    target = folder / f"{_name(video.resolve(), info.st_size, info.st_mtime_ns, width)}.png"
    if target.is_file():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    with av.open(str(video)) as movie:
        stream = movie.streams.video[0]
        if movie.duration:
            movie.seek(int(movie.duration / 3), backward=True)
        frame = next(movie.decode(stream))
        pixels = frame.to_ndarray(format="bgra" if "a" in frame.format.name else "bgr24")
    if pixels.shape[2] == 4:  # Graphics often carry alpha; show them over a dark checker.
        import numpy as np

        alpha = pixels[:, :, 3:] / 255.0
        checker = np.indices(pixels.shape[:2]).sum(0) // 16 % 2
        ground = np.where(checker[..., None], 34, 22).astype(np.float64)
        pixels = (pixels[:, :, :3] * alpha + ground * (1 - alpha)).astype(np.uint8)
    height = max(1, round(pixels.shape[0] * width / pixels.shape[1]))
    return _write_png(cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA), target)


def waveform(sound: Path, folder: Path) -> Path:
    """Draw a peak waveform of the whole sound (up to 20 minutes), so x maps to the playback position."""
    import cv2
    import numpy as np

    width, height = 448, 120
    info = sound.stat()
    target = folder / f"{_name(sound.resolve(), info.st_size, info.st_mtime_ns)}.png"
    if target.is_file():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    chunks = []
    for data, _ in decoded(sound):
        peaks = np.abs(data).max(axis=0)
        blocks = -(-len(peaks) // 256)  # Keep one peak per 256 samples: songs stay small in memory.
        chunks.append(np.pad(peaks, (0, blocks * 256 - len(peaks))).reshape(blocks, 256).max(axis=1))
    samples = np.concatenate(chunks) if chunks else np.zeros(1)
    if samples.size < width:  # A short hit still fills the picture instead of leaving gaps.
        samples = np.interp(np.linspace(0, samples.size - 1, width), np.arange(samples.size), samples)
    peak = float(np.max(samples)) or 1.0
    columns = np.array_split(samples / peak, width)
    image = np.full((height, width, 3), (26, 23, 21), np.uint8)
    middle = height // 2
    for x, column in enumerate(columns):
        level = int(np.max(column) * (middle - 6))
        cv2.line(image, (x, middle - level), (x, middle + level), (159, 224, 104), 1)
    return _write_png(image, target)


def preview(library: Library, category: str, key: str, folder: Path) -> dict:
    """Render the detail picture for one listed item and say how it plays.

    `play` is `audio` or `video` with the file in `media`; `motion` asks for the item on the preview clip.
    """
    item = library.find(category, key)
    result = dict(item, play=None, media=None, motion=False)
    image: Optional[Path] = None
    path = Path(item["path"]) if item.get("path") else None
    present = path is not None and path.is_file()
    if key.startswith("afx:"):
        media = audition(key[4:], folder)
        image = waveform(media, folder)
        result.update(play="audio", media=str(media))
    elif item["kind"] == "python":
        from clipflow.picture.effects.custom_library import CustomVFXLibrary

        api = CustomVFXLibrary(library.base)
        try:
            package = api.inspect(item["slug"], personal=item["scope"] == "personal")
            if key != api.key_prefix + package["revision"]:
                raise ValueError("The selected effect changed. Refresh the library.")
            media = Path(package["path"]) / api.preview_file
            image = thumbnail(media, folder, width=448)
            result.update(play="video", media=str(media), path=str(media))
        except (OSError, ValueError) as error:
            result["problem"] = str(error)[:240]
    elif category == "effects":
        target = folder / f"{_name('vfx', key)}.png"
        if not target.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            _write_png(motion(key, [_sample(0, 0, 480, 270)])[1][0][..., ::-1], target)
        image, result["motion"] = target, True
    elif path is None or not present:
        result["missing"] = path is not None
    elif item["kind"] == "sound":
        image, result["play"], result["media"] = waveform(path, folder), "audio", str(path)
    elif category == "overlays":
        result["motion"] = True
        if item["kind"] == "image":
            image = path
        elif item["kind"] == "video":
            image = thumbnail(path, folder, width=448)
    result["image"] = str(image) if image else None
    return result


@lru_cache(maxsize=4)
def _background(side: int, width: int, height: int) -> "np.ndarray":
    import cv2
    import numpy as np

    k = width / 224
    y, x = np.mgrid[:height, :width]
    a = np.array([10, 16, 40] if not side else [48, 9, 47])
    b = np.array([26, 132, 159] if not side else [196, 57, 60])
    im = (a + (b - a) * (x / width * 0.52 + y / height * 0.48)[..., None]).astype("uint8")
    thin = max(1, round(k))
    for i in range(-100, 300, 19):
        cv2.line(im, (round(i * k), height), (round((i + 58) * k), 0),
                (38, 62, 100) if not side else (126, 42, 68), thin, cv2.LINE_AA)
    cv2.putText(im, "02" if side else "01", (round(10 * k), round(91 * k)), cv2.FONT_HERSHEY_DUPLEX, 2.55 * k,
               (246, 244, 211), round(4 * k), cv2.LINE_AA)
    return im


def _sample(side: int, frame: int, width: int, height: int) -> "np.ndarray":
    """Draw one RGB uint8 frame of a repeatable scene with a moving shape. Each side has its own colors."""
    import cv2
    import numpy as np

    im = _background(side, width, height).copy()
    k = width / 224
    cx = round((110 + 40 * np.sin(frame * 0.31)) * k)
    cy = round((58 + 14 * np.cos(frame * 0.35)) * k)
    thin = max(1, round(k))
    tint = (255, 98, 39) if not side else (74, 235, 211)
    cv2.circle(im, (cx, cy), round(34 * k), (9, 15, 30), -1, cv2.LINE_AA)
    cv2.circle(im, (cx, cy), round(31 * k), tint, -1, cv2.LINE_AA)
    cv2.circle(im, (cx + round(9 * k), cy - round(11 * k)), round(10 * k), (255, 255, 250), -1, cv2.LINE_AA)
    for j in range(6):
        row = round((92 + j * 4) * k)
        cv2.line(im, (round(163 * k), row), (round(215 * k), row), (253, 247, 240), thin)
    return im


SAMPLE_FRAMES = 72  # Three seconds at 24 fps: long enough to see motion, quick to render.
SAMPLE_SIZE = 320, 180


def sample_source() -> tuple[list, float]:
    """Return shared RGB uint8 frames and the fps of the built-in clip, which cuts halfway."""
    half = SAMPLE_FRAMES // 2
    return [_sample(int(i >= half), i, *SAMPLE_SIZE) for i in range(SAMPLE_FRAMES)], 24.0


def motion(key: str, source: list, cancelled: Optional[Callable[[], bool]] = None) -> tuple[list, list]:
    """Play the library example of a basic effect; returns plain and treated RGB uint8 frames of equal length."""
    from clipflow.picture.effects.basic import EXAMPLES

    draw = EXAMPLES[key.removeprefix("fx:")]
    treated = []
    for index, frame in enumerate(source):
        if cancelled and cancelled():
            raise InterruptedError("Preview cancelled.")
        treated.append(draw(frame[..., ::-1].copy(), index)[..., ::-1].copy())
    return source, treated


def overlay_motion(path: Path, source: list) -> tuple[list, list]:
    """Lay an overlay over the preview clip; returns plain and composited RGB uint8 frames.

    Transparent PNGs and videos use their alpha. Opaque videos use screen blending, the usual mode
    for light leaks and dust: light parts brighten the shot and black disappears.
    """
    import numpy as np

    height, width = source[0].shape[:2]
    layers = _overlay_frames(path, len(source), width, height)
    treated = []
    for index, shot in enumerate(source):
        layer = layers[index % len(layers)]
        base = shot.astype(np.float32) / 255
        if layer.shape[2] == 4:
            alpha = layer[:, :, 3:]
            mixed = layer[:, :, :3] * alpha + base * (1 - alpha)
        else:
            mixed = 1 - (1 - base) * (1 - layer)
        treated.append((mixed.clip(0, 1) * 255).round().astype(np.uint8))
    return source, treated


def _overlay_frames(path: Path, count: int, width: int, height: int) -> list:
    """RGB or RGBA float frames covering `width` x `height`; a still repeats."""
    import cv2
    import numpy as np

    def cover(image):
        scale = max(width / image.shape[1], height / image.shape[0])
        size = (max(width, round(image.shape[1] * scale)), max(height, round(image.shape[0] * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        top, left = (image.shape[0] - height) // 2, (image.shape[1] - width) // 2
        return image[top : top + height, left : left + width].astype(np.float32) / 255

    if path.suffix.lower() in VIDEO_SUFFIXES:
        import av

        frames = []
        try:
            with av.open(str(path)) as movie:
                stream = movie.streams.video[0]
                for frame in movie.decode(stream):
                    alpha = "a" in frame.format.name
                    frames.append(cover(frame.to_ndarray(format="rgba" if alpha else "rgb24")))
                    if len(frames) >= count:
                        break
        except (av.FFmpegError, OSError, IndexError) as error:
            raise ValueError(f"Cannot read this overlay: {error}") from error
        if not frames:
            raise ValueError("This overlay video has no frames.")
        return frames
    from clipflow.picture.overlays.files import still

    try:
        image = np.asarray(still(path))
    except OSError as error:
        raise ValueError("Cannot read this overlay image.") from error
    return [cover(image)]
