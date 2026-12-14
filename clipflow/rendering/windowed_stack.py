"""Apply per-operation intervals without separating a shared shutter group."""

import numpy as np

from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.effect_window import WindowedStack
from clipflow.contracts.layer_effects import Opacity
from clipflow.rendering.stack_cpu import apply_sample, mask_coverage


def render_windowed(
    layer: np.ndarray, stack: WindowedStack, frame: int, frames: int, *, maps=None
) -> np.ndarray:
    """Sample local curves and maps, mixing premultiplied results at each shutter pose."""
    height, width = layer.shape[:2]
    windows = {w.index: w for w in stack.windows}
    active = []
    for index, effect in enumerate(stack.effects):
        window = windows.get(index)
        if window and not window.active(frame, frames):
            continue
        start = window.start if window else 0
        count = ((window.end or frames) if window else frames) - start
        local = frame - start
        progress = local / count
        weight = Opacity(value=window.mix).sample(progress) if window else 1.0
        if not weight:
            continue
        mask = None
        if window and window.mask:
            mask = window.mask.sample(progress, width=width, height=height)

        # Sample each operation with the same clock rules as an ordinary stack.
        single = EffectStack.model_construct(effects=(effect,), motion_blur=stack.motion_blur)
        poses = stack.motion_blur.sample_frames(local, frame_count=count)
        active.append((effect, single, progress, local, count, poses, weight, mask))
    if not active:
        return layer
    samples = len(active[0][5])
    total = None
    for k in range(samples):
        image = layer
        for effect, single, progress, local, count, poses, weight, mask in active:
            if mask is not None:
                weight = weight * mask_coverage(mask, width, height)[..., None]
            (op,) = single.sample(
                progress, width=width, height=height, transform_progress=poses[k] / count, frame_count=count
            )
            result = apply_sample(image, op, frame=local, scope=id(effect), maps=maps, rgb_luma=True)
            image = result if np.isscalar(weight) and weight == 1 else (1 - weight) * image + weight * result
        if samples == 1:
            return image
        total = image if total is None else total + image
    return total / samples
