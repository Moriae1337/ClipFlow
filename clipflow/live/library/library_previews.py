"""Draw and play the library's previews: thumbnails, waveforms and an item on the built-in clip."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Callable, Optional

from clipflow.core.workspace import VIDEO_SUFFIXES, Workspace
from clipflow.live.library.library_data import Library
from clipflow.live.soundtrack import decoded


def _name(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]


def _write_png(pixels, target: Path) -> Path:
    import cv2

    ok, data = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError("Preview could not be encoded.")
    staging = target.with_suffix(".part")
    staging.write_bytes(data.tobytes())
    staging.replace(target)
    return target


def thumbnail(video: Path, folder: Path, width: int = 224, at: Optional[float] = None) -> Path:
    """Write a PNG of the frame at `at` seconds, or about a third in, reusing it while the file is unchanged."""
    import av
    import cv2

    info = video.stat()
    target = folder / f"{_name(video.resolve(), info.st_size, info.st_mtime_ns, width, at)}.png"
    if target.is_file():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    with av.open(str(video)) as movie:
        stream = movie.streams.video[0]
        if at is not None:
            stream.thread_type = "AUTO"
            movie.seek(int(at * 1_000_000) + (movie.start_time or 0), backward=True)
            begin = float((stream.start_time or 0) * stream.time_base)
            for frame in movie.decode(stream):  # A seek lands on an earlier keyframe, often in another shot.
                if (frame.time or 0) - begin >= at:
                    break
        else:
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
    scale = "wave-full"
    target = folder / f"{_name(sound.resolve(), info.st_size, info.st_mtime_ns, scale)}.png"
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
    import cv2

    item = library.find(category, key)
    result = dict(item, play=None, media=None, motion=False)
    image: Optional[Path] = None
    path = Path(item["path"]) if item.get("path") else None
    present = path is not None and path.is_file()
    if item["kind"] == "python":
        from clipflow.picture.effects.python.python_library import CustomVFXLibrary

        try:
            package = CustomVFXLibrary(library.base).inspect(item["slug"], personal=item["scope"] == "personal")
            if key != "python:" + package["revision"]:
                raise ValueError("The selected effect changed. Refresh the library.")
            movie = Path(package["path"]) / "preview.mp4"
            image = thumbnail(movie, folder, width=448)
            result.update(play="video", media=str(movie), path=str(movie))
        except (OSError, ValueError) as error:
            result["problem"] = str(error)[:240]
    elif category in ("effects", "transitions"):
        from clipflow.picture.trials import visual_catalog as vfx

        target = folder / f"{_name('vfx', key)}.png"
        if not target.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            if key.startswith("fx:"):
                from clipflow.picture.effects.preview import sample_rgb

                _write_png(_basic(key, [sample_rgb(0, 0)])[0][..., ::-1], target)
            else:
                _write_png(cv2.cvtColor(vfx.preview(Workspace(library.base), key), cv2.COLOR_RGB2BGR), target)
        image, result["motion"] = target, True
    elif item["kind"] == "recipe" and path is not None:
        data = json.loads(path.read_text(encoding="utf8"))
        result["layers"] = [Path(k.split(":", 1)[-1]).name for k in data.get("sources", {})][:12]
        try:
            media = _recipe_audio(library.base, path, data, folder)
            image, result["play"], result["media"] = waveform(media, folder), "audio", str(media)
        except (OSError, ValueError, KeyError) as error:
            result["problem"] = str(error)[:240]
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


SAMPLE_FRAMES = 72  # Three seconds at 24 fps: long enough to see motion, quick to render.


def sample_source(compact: bool = False) -> tuple[list, int, float]:
    """Return shared RGB uint8 frames, the cut frame and the fps of the built-in clip."""
    from clipflow.picture.effects.preview import sample_rgb

    half = SAMPLE_FRAMES // 2
    size = (320, 180) if compact else ()
    return [sample_rgb(int(i >= half), i, *size) for i in range(SAMPLE_FRAMES)], half, 24.0


def _basic(key: str, source: list, cancelled: Optional[Callable[[], bool]] = None) -> list:
    """Render the library example of one basic effect as RGB uint8 frames."""
    from clipflow.picture.effects.basic import EXAMPLES

    draw = EXAMPLES[key.removeprefix("fx:")]
    frames = []
    for index, frame in enumerate(source):
        if cancelled and cancelled():
            raise InterruptedError("Preview cancelled.")
        frames.append(draw(frame[..., ::-1].copy(), index)[..., ::-1].copy())
    return frames


class _FloatFrames:
    """Expand only the frames the renderer reads, including slices for short effects."""

    def __init__(self, frames: list):
        self.frames = frames

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        from clipflow.picture.effects.preview import rgba

        if isinstance(index, slice):
            return _FloatFrames(self.frames[index])
        return rgba(self.frames[index])


def motion(base: Path, key: str, source: list, cut: int, *, shot: bool = False,
           cancelled: Optional[Callable[[], bool]] = None) -> tuple[list, list]:
    """Render `key` over the preview clip; returns plain and treated RGB uint8 frames of equal length."""
    from clipflow.picture.trials import visual_catalog as vfx

    if key.startswith("fx:"):
        return source, _basic(key, source, cancelled)
    treated = list(source)
    for index, image in vfx.motion(Workspace(base), key, _FloatFrames(source), cut, shot=shot):
        if cancelled and cancelled():
            raise InterruptedError("Preview cancelled.")
        if 0 <= index < len(treated):
            treated[index] = image
    return source, treated


# Playback for every listed kind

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
    from clipflow.picture.overlays.assets import still

    try:
        image = np.asarray(still(path))
    except OSError as error:
        raise ValueError("Cannot read this overlay image.") from error
    return [cover(image)]


def _recipe_audio(base: Path, recipe: Path, data: dict, folder: Path) -> Path:
    """Render a layered sound recipe the way an edit would play it, to a cached WAV.

    Raises:
        ValueError: When a layer's sound is missing or the recipe is malformed.
    """
    target = folder / f"{_name('recipe', recipe.resolve(), recipe.stat().st_mtime_ns)}.wav"
    if target.is_file():
        return target

    from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
    from clipflow.sound.mix.mix_render import render_mix
    from clipflow.sound.sound_timeline import audio_media

    events = [event for track in data.get("tracks", []) for event in track.get("events", [])]
    if not events:
        raise ValueError("This recipe has no sounds.")
    lead = max(0.0, -min(float(e["at"]) for e in events)) + 0.25
    tail = max(float(e["at"]) + float(e.get("duration") or 1) * 2 for e in events)
    duration = round(max(1.0, lead + tail + 0.75), 3)
    tracks = deepcopy(data["tracks"])
    for track in tracks:
        for point in [*track["events"], *track["envelope"]]:
            point["at"] = round(point["at"] + lead, 12)
    plan = AudioTimeline.model_validate(dict(duration=duration, tracks=tracks))
    workspace = Workspace(base)
    try:
        sources = {event.path: audio_media(workspace, event.path, sfx=True)
                   for track in plan.tracks for event in track.events}
    except (OSError, ValueError) as error:
        raise ValueError(f"A layer of this recipe is missing: {error}") from error
    folder.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(target.stem + "-part.wav")
    staging.unlink(missing_ok=True)
    render_mix(plan, sources, staging)
    staging.replace(target)
    return target
