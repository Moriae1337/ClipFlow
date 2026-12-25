"""Select an overlay in-point and stream its frames through the composition renderer."""

from functools import lru_cache
from itertools import islice
from pathlib import Path

import av
import numpy as np

from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.effects.layer_effects import Opacity
from clipflow.core.contracts.layer import VisualLayer
from clipflow.picture.rendering.overlay_sources import layer_processor


def _samples(container, stream, duration):
    """Decode short bursts exactly and sample long sources across their timeline."""
    if duration * float(stream.average_rate or 30) <= 240:
        yield from islice(container.decode(stream), 240)
        return
    origin = stream.start_time or 0
    for target in np.linspace(0, duration, 48, endpoint=False):
        tick = origin + int(target / float(stream.time_base))
        container.seek(tick, stream=stream)
        for frame in container.decode(stream):
            if frame.pts is not None and frame.pts >= tick:
                yield frame
                break


@lru_cache(maxsize=128)
def _profile(path, size, modified, mode):
    """Cache timing and scalar scores only, invalidated by file size and mtime."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if not stream.duration or not stream.time_base:
            return 0.0, 0.0
        duration = float(stream.duration * stream.time_base)
        scores = []
        for frame in _samples(container, stream, duration):
            if frame.pts is None:
                continue
            time = float((frame.pts - (stream.start_time or 0)) * stream.time_base)
            image = frame.reformat(width=160, height=90, format="rgba", interpolation="AREA")
            rgba = image.to_ndarray().astype(np.float32) / 255
            strength = rgba[..., 3]
            if mode != "normal":
                light = rgba[..., :3].mean(axis=2)
                if mode in ("multiply", "darken"):
                    light = 1 - light
                elif mode in ("overlay", "soft_light"):
                    light = abs(light - 0.5)
                strength = strength * light
            scores.append((time, float(strength.mean())))
        if not scores:
            return 0.0, duration
        peak, high = max(scores, key=lambda pair: pair[1])
        if high - min(score for _, score in scores) < 1e-5:
            return 0.0, duration
        return peak, duration


def source_offset(path: Path, mode, rate, frames, target):
    """Center the strongest sample on a local output frame while keeping the window in bounds."""
    if path.suffix.lower() == ".png":
        return 0.0
    stat = path.stat()
    try:
        peak, duration = _profile(path, stat.st_size, stat.st_mtime_ns, mode)
    except (av.error.FFmpegError, IndexError):
        return 0.0
    return max(0.0, min(peak - float(target / rate), duration - float(frames / rate)))


def overlay_plan(path, reference, video, rate, width, height, start, count, mode, overlay, effects=None):
    """Use identical source timing, opacity and compositing in Python and Audition."""
    position = overlay.source_start_seconds
    target = overlay.peak_frame
    if target is not None and not start <= target < start + count:
        raise ValueError("peak_frame must be inside the overlay window.")
    if "source_start_seconds" not in overlay.model_fields_set and (
        target is not None or overlay.path.replace("\\", "/").startswith(("shared:overlays/", "project:", "overlays/"))
    ):
        local = count // 2 if target is None else target - start
        position = source_offset(path, mode, rate, count, local)
    layer = VisualLayer(
        id="blend_trial", source_id=reference, duration_frames=count,
        source_start_seconds=position, opacity=Opacity(value=overlay.opacity), blend_mode=mode,
        **({"effects": effects} if effects is not None else {}),
    )
    base = VisualLayer(id="base", source_id=video, duration_frames=count)
    plan = Composition(
        id="trial", width=width, height=height, fps_num=rate.numerator, fps_den=rate.denominator,
        duration_frames=count, layers=(base, layer),
    )
    return layer, layer_processor(plan, {layer.id: path}, 0, count)
