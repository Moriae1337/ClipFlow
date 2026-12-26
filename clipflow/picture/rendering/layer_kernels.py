"""Composite layers over an opaque RGB24 picture in one pass per band of rows."""

from functools import lru_cache
from threading import Lock
from types import SimpleNamespace

import cv2
import numpy as np

from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.effects.compositing import sample_strength
from clipflow.core.contracts.layer import LayerGrade, VisualLayer
from clipflow.picture.rendering.composition_renderer import layer_coverage, mask_at, mask_coverage
from clipflow.picture.rendering.pixel.engine import adjust_rgb24, adjusts, style_rgba
from clipflow.picture.rendering.raster.blend import encode_rgb, straight_rgb
from clipflow.picture.rendering.raster.rows import by_rows
from clipflow.picture.rendering.raster.stack_cpu import apply_sample

MODES = ("normal", "screen", "add", "multiply", "overlay", "soft_light", "difference", "lighten", "darken")
_STEPS = 4096
_compiling = Lock()


@lru_cache(maxsize=1)
def _compile():
    """Return the compiled per-pixel loops, or `None` without Numba."""
    try:
        from numba import njit
    except ImportError:
        return None
    F = np.float32
    options = dict(nogil=True, error_model="numpy")

    @njit(**options)
    def blend(base, top, mode):
        if mode == 1:
            return base + top - base * top
        if mode == 2:
            return min(base + top, F(1))
        if mode == 3:
            return base * top
        if mode == 4:
            return F(2) * base * top if base <= F(0.5) else F(1) - F(2) * (F(1) - base) * (F(1) - top)
        if mode == 5:
            if top <= F(0.5):
                return base - (F(1) - F(2) * top) * base * (F(1) - base)
            light = ((F(16) * base - F(12)) * base + F(4)) * base if base <= F(0.25) else np.sqrt(base)
            return base + (F(2) * top - F(1)) * (light - base)
        if mode == 6:
            return abs(base - top)
        if mode == 7:
            return max(base, top)
        if mode == 8:
            return min(base, top)
        return top

    @njit(**options)
    def merge(band, top, pixels, left, above, mode, strength, opacity, coverage):
        """Blend straight RGBA over opaque RGB. `above` is the canvas row of the first source row."""
        unit = F(1 / 255)
        height, width = pixels.shape[:2]
        for row in range(max(top, above), min(top + band.shape[0], above + height)):
            for column in range(width):
                x = left + column
                alpha = pixels[row - above, column, 3] * unit * opacity
                if coverage.size:
                    alpha *= coverage[row, x]
                if alpha <= 0:
                    continue
                for i in range(3):
                    base = band[row - top, x, i]
                    color = pixels[row - above, column, i] * unit
                    if mode:
                        color += strength * (blend(base, color, mode) - color)
                    band[row - top, x, i] = base + alpha * (color - base)

    @njit(**options)
    def look_up(table, value):
        at = min(max(value, F(0)), F(1)) * F(_STEPS)
        i = min(int(at), _STEPS - 1)
        return table[i] + (at - F(i)) * (table[i + 1] - table[i])

    @njit(**options)
    def grade(band, top, tone, saturation, curves, weight, coverage):
        for row in range(band.shape[0]):
            for x in range(band.shape[1]):
                amount = weight * coverage[top + row, x] if coverage.size else weight
                if amount <= 0:
                    continue
                r, g, b = band[row, x, 0], band[row, x, 1], band[row, x, 2]
                p, q, s = look_up(tone, r), look_up(tone, g), look_up(tone, b)
                luma = F(0.2126) * p + F(0.7152) * q + F(0.0722) * s
                p = look_up(curves[0], luma + saturation * (p - luma))
                q = look_up(curves[1], luma + saturation * (q - luma))
                s = look_up(curves[2], luma + saturation * (s - luma))
                band[row, x, 0] = r + amount * (p - r)
                band[row, x, 1] = g + amount * (q - g)
                band[row, x, 2] = b + amount * (s - b)

    @njit(**options)
    def pack(band, out):
        for row in range(band.shape[0]):
            for x in range(band.shape[1]):
                for i in range(3):
                    out[row, x, i] = np.uint8(min(max(band[row, x, i], F(0)), F(1)) * F(255) + F(0.5))

    @njit(**options)
    def stack(band, top, pixels, left, above, mode, strength, opacity, coverage):
        """Blend straight RGBA into a premultiplied RGBA group that starts out transparent."""
        unit = F(1 / 255)
        height, width = pixels.shape[:2]
        for row in range(max(top, above), min(top + band.shape[0], above + height)):
            for column in range(width):
                x = left + column
                alpha = pixels[row - above, column, 3] * unit * opacity
                if coverage.size:
                    alpha *= coverage[row, x]
                if alpha <= 0:
                    continue
                below = band[row - top, x, 3]
                for i in range(3):
                    under = band[row - top, x, i]
                    color = pixels[row - above, column, i] * unit
                    if mode and below > 0:
                        color += strength * below * (blend(min(under / below, F(1)), color, mode) - color)
                    band[row - top, x, i] = under * (F(1) - alpha) + alpha * color
                band[row - top, x, 3] = below * (F(1) - alpha) + alpha

    @njit(**options)
    def flatten(band, out):
        for row in range(band.shape[0]):
            for x in range(band.shape[1]):
                alpha = band[row, x, 3]
                scale = F(1) / alpha if alpha > 0 else F(0)
                for i in range(3):
                    out[row, x, i] = np.uint8(min(band[row, x, i] * scale, F(1)) * F(255) + F(0.5))
                out[row, x, 3] = np.uint8(min(alpha, F(1)) * F(255) + F(0.5))

    @njit(**options)
    def signal(top, out, pixels, left, above, opacity, coverage, luma, inverted):
        """Write the coverage that a matte layer gives to another one."""
        unit = F(1 / 255)
        height, width = pixels.shape[:2]
        for row in range(out.shape[0]):
            y = top + row - above
            for x in range(out.shape[1]):
                column = x - left
                value = F(0)
                if 0 <= y < height and 0 <= column < width:
                    value = pixels[y, column, 3] * unit * opacity
                    if coverage.size:
                        value *= coverage[top + row, x]
                    if luma:
                        value *= (pixels[y, column, 0] * F(0.2126) + pixels[y, column, 1] * F(0.7152)
                                  + pixels[y, column, 2] * F(0.0722)) * unit
                out[row, x] = F(1) - value if inverted else value

    @njit(**options)
    def despill(top, out, pixels, left, above, target, other, strength, edge, protection):
        for row in range(out.shape[0]):
            y = top + row
            for column in range(out.shape[1]):
                amount = strength
                if edge.size and not edge[y + above, column + left]:
                    amount = F(0)
                if protection.size:
                    amount *= F(1) - protection[y + above, column + left]
                for i in range(4):
                    out[row, column, i] = pixels[y, column, i]
                excess = F(pixels[y, column, target]) - F(max(pixels[y, column, 0], pixels[y, column, other]))
                if excess > 0:
                    out[row, column, target] = np.uint8(F(pixels[y, column, target]) - excess * amount + F(0.5))

    return SimpleNamespace(merge=merge, grade=grade, pack=pack, stack=stack, flatten=flatten, signal=signal, despill=despill)


def _plain(layer: VisualLayer) -> bool:
    return not (layer.children or layer.effects.effects or layer.track_matte or layer.matte_only or layer.despill)


def _ready(layer: VisualLayer, composition: Composition, frame: int, *, grouped: bool = False) -> bool:
    """Check that the one-pass code covers a layer with everything inside it at this frame."""
    if layer.blend_mode not in MODES or (layer.adjustment and grouped):
        return False
    # Sharpening overshoots white, which 8-bit titles would clip before their opacity applies.
    if not layer.adjustment and any(op.kind == "sharpen" for op in layer.effects.effects):
        return False
    if layer.effects.effects and not adjusts(
            layer.effects, composition.width, composition.height, frame - layer.start_frame, layer.duration_frames):
        return False
    return all(_ready(child, composition, frame, grouped=True) for child in layer.children if child.is_active(frame))


def fast_layers(composition: Composition, frame: int) -> tuple[VisualLayer, ...] | None:
    """Return the layers above an opaque base when `render_fast` can composite all of them, otherwise `None`.

    Effects without a fast version, sharpened titles, adjustments inside a group and mattes taken from the base need the general compositor.
    """
    base, *layers = composition.active_layers(frame) or (None,)
    if base is None or base.id != "base" or base.adjustment or not _plain(base) or base.blend_mode != "normal":
        return None
    if base.mask or base.include_mask or base.exclude_mask:
        return None
    if base.opacity.sample((frame - base.start_frame) / base.duration_frames) != 1:
        return None
    if any(layer.track_matte and layer.track_matte.layer_id == "base" for layer in layers):
        return None
    with _compiling:
        if _compile() is None:
            return None
    if not all(_ready(layer, composition, frame) for layer in layers):
        return None
    return tuple(layers)


@lru_cache(maxsize=16)
def _tables(recipe: str) -> tuple[np.ndarray, np.float32, np.ndarray]:
    """Sample the channel curves on both sides of the saturation step."""
    settings = LayerGrade.model_validate_json(recipe)
    axis = np.linspace(0, 1, _STEPS + 1)
    tone = axis
    if settings.exposure:
        linear = np.where(tone < 0.081, tone / 4.5, ((tone + 0.099) / 1.099) ** (1 / 0.45)) * 2**settings.exposure
        tone = np.where(linear < 0.018, linear * 4.5, 1.099 * linear**0.45 - 0.099)
    tone = (tone - 0.5) * settings.contrast + 0.5
    curves = settings.curves or {}
    master = np.interp(axis, *np.asarray(curves["master"]).T) if "master" in curves else axis
    channels = [np.interp(master, *np.asarray(curves[name]).T) if name in curves else master
                for name in ("red", "green", "blue")]
    return tone.astype(np.float32), np.float32(settings.saturation), np.asarray(channels, np.float32)


def render_fast(
    data: bytes, composition: Composition, frame: int, layers: tuple[VisualLayer, ...], read_pixels, read_mask
) -> bytes:
    """Composite the layers selected by `fast_layers`, matching the general compositor within 1/255.

    Args:
        read_pixels: Supply fitted straight uint8 RGBA for a layer at its local frame.
    """
    code = _compile()
    width, height = composition.width, composition.height
    picture = _Layers(composition, frame, layers, read_pixels, read_mask)
    steps = []
    for layer in layers:
        if layer.matte_only:
            continue
        local = frame - layer.start_frame
        progress = local / layer.duration_frames
        if layer.adjustment:
            opacity = np.float32(layer.opacity.sample(progress))
            visible, coverage = picture.coverage(layer)
            if not visible or not opacity or (layer.grade is None and not layer.effects.effects):
                continue
            tables = None if layer.grade is None else _tables(layer.grade.model_dump_json())
            if tables is not None and not layer.effects.effects:
                steps.append((code.grade, (*tables, opacity, coverage)))
                continue
            # Effects read neighboring pixels, so everything below is finished first.
            data = _merge(data, width, height, steps)
            steps = []
            graded = data if tables is None else _merge(data, width, height, [(code.grade, (*tables, np.float32(1), _EMPTY))])
            data = adjust_rgb24(
                graded, data, width, height, layer.effects, local, layer.duration_frames, opacity=float(opacity),
                coverage=coverage if coverage.size else None, fallback=_in_rgb(layer, local),
            )
            continue
        step = picture.step(layer)
        if step is not None:
            steps.append((code.merge, step))
    return _merge(data, width, height, steps)


_EMPTY = np.empty((0, 0), np.float32)


class _Layers:
    """Prepare sibling layers of one frame, reading every file once even when a matte and the picture share it."""

    def __init__(self, composition, frame, layers, read_pixels, read_mask):
        self.composition, self.frame, self.read_pixels, self.read_mask = composition, frame, read_pixels, read_mask
        self.shape = composition.height, composition.width
        self.active = {layer.id: layer for layer in layers}
        self.referenced = {layer.track_matte.layer_id for layer in layers if layer.track_matte}
        self.prepared = {}

    def _mask(self, layer):
        visible, coverage = layer_coverage(layer, self.frame, self.shape, self.read_mask)
        return visible, _EMPTY if coverage is None else np.ascontiguousarray(coverage, np.float32)

    def coverage(self, layer):
        """Combine the layer's masks with the matte that another layer gives it."""
        visible, coverage = self._mask(layer)
        return self._matted(layer, coverage) if visible else (False, coverage)

    def _matted(self, layer, coverage):
        matte = layer.track_matte
        if matte is None:
            return True, coverage
        strength = sample_strength(matte.strength, (self.frame - layer.start_frame) / layer.duration_frames)
        if not strength:
            return True, coverage
        source = self.active.get(matte.layer_id)
        step = None if source is None else self.step(source)
        if step is None:
            # A hidden matte covers nothing. One that has faded out still counts, for inverted mattes.
            faded = source is not None and matte.layer_id in self.prepared and self.prepared[matte.layer_id] == "faded"
            if not faded:
                return strength < 1, _scaled(coverage, self.shape, 1 - strength)
            value = float(matte.mode.endswith("_inverted"))
            return True, _scaled(coverage, self.shape, 1 - strength + strength * value)
        pixels, left, above, _, _, opacity, cut = step
        found, code = np.empty(self.shape, np.float32), _compile()
        by_rows(lambda rows: code.signal(rows.start, found[rows], pixels, left, above, opacity, cut,
                                         matte.mode.startswith("luma"), matte.mode.endswith("_inverted")), self.shape[0])
        if strength != 1:
            found = (1 - strength) + np.float32(strength) * found
        return True, found if not coverage.size else found * coverage

    def step(self, layer):
        """Return the arguments that blend this layer, or `None` when it is not visible."""
        if layer.id not in self.prepared:
            self.prepared[layer.id] = self._prepare(layer)
        found = self.prepared[layer.id]
        return None if found == "faded" else found

    def _prepare(self, layer):
        height, width = self.shape
        local = self.frame - layer.start_frame
        progress = local / layer.duration_frames
        opacity = np.float32(layer.opacity.sample(progress))
        visible, coverage = self._mask(layer)
        if not visible:
            return None
        if not opacity:
            return "faded" if layer.id in self.referenced else None
        pixels = self._group(layer) if layer.children else self.read_pixels(layer, local)
        inside = layer.mask_space == "layer"
        if inside:
            if layer.despill:
                pixels = self._clean(layer, pixels, coverage, progress)
            if layer.effects.effects:
                pixels = self._styled(layer, pixels, local, coverage if coverage.size else None)
                coverage = _EMPTY
        elif layer.effects.effects:
            pixels = self._styled(layer, pixels, local, None)
        shown, coverage = self._matted(layer, coverage)
        if not shown:
            return None
        if layer.despill and not inside:
            pixels = self._clean(layer, pixels, coverage, progress)
        mode = MODES.index(layer.blend_mode)
        strength = np.float32(sample_strength(layer.blend_strength, progress) if mode else 0)
        return pixels, (width - pixels.shape[1]) // 2, (height - pixels.shape[0]) // 2, mode, strength, opacity, coverage

    def _styled(self, layer, pixels, local, coverage):
        height, width = self.shape
        return style_rgba(pixels, width, height, layer.effects, local, layer.duration_frames,
                          fallback=_in_rgb(layer, local), coverage=coverage)

    def _group(self, layer):
        """Composite the children of a group on a transparent canvas."""
        code, (height, width) = _compile(), self.shape
        inner = self.composition.model_copy(update={"layers": layer.children})
        children = inner.active_layers(self.frame)
        picture = _Layers(inner, self.frame, children, self.read_pixels, self.read_mask)
        steps = [step for child in children if not child.matte_only and (step := picture.step(child)) is not None]
        out = np.empty((height, width, 4), np.uint8)

        def work(rows):
            band = np.zeros((rows.stop - rows.start, width, 4), np.float32)
            for step in steps:
                code.stack(band, rows.start, *step)
            code.flatten(band, out[rows])

        by_rows(work, height)
        return out

    def _clean(self, layer, pixels, coverage, progress):
        """Remove screen color from straight pixels, near the edge of the visible object or everywhere."""
        spill = layer.despill
        strength = np.float32(sample_strength(spill.strength, progress))
        if not strength:
            return pixels
        height, width = pixels.shape[:2]
        left, above = (self.shape[1] - width) // 2, (self.shape[0] - height) // 2
        edge, protection = np.empty((0, 0), np.uint8), _EMPTY
        if spill.scope == "edge":
            solid = np.zeros(self.shape, np.uint8)
            solid[above:above + height, left:left + width] = pixels[..., 3] == 255
            if coverage.size:
                solid &= coverage >= 1
            size = 2 * spill.edge_width_px + 1
            edge = 1 - cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        if spill.protection_mask is not None:
            raw = mask_at(self.read_mask, spill.protection_mask, self.frame, layer)
            if raw is not None:
                protection = np.ascontiguousarray(mask_coverage(raw, self.shape, spill.protection_mask.invert), np.float32)
        target, other = (1, 2) if spill.screen == "green" else (2, 1)
        out, code = np.empty((height, width, 4), np.uint8), _compile()
        by_rows(lambda rows: code.despill(rows.start, out[rows], pixels, left, above, target, other, strength, edge, protection),
                height)
        return out


def _scaled(coverage, shape, factor):
    return coverage * np.float32(factor) if coverage.size else np.full(shape, factor, np.float32)


def _in_rgb(layer: VisualLayer, local: int):
    """Run one OpenCV effect on RGB pixels, as the general compositor does, inside a YUV stack."""
    def apply(image, op):
        alpha = image[..., 3:]
        rgb = np.concatenate((straight_rgb(image, "bt601") * alpha, alpha), axis=2)
        rgb = apply_sample(rgb, op, frame=local, scope=id(layer.effects), progress=local / layer.duration_frames)
        alpha = rgb[..., 3:]
        return np.concatenate((encode_rgb(straight_rgb(rgb, "rgb"), "bt601") * alpha, alpha), axis=2)

    return apply


def _merge(data: bytes, width: int, height: int, steps: list) -> bytes:
    """Run per-pixel steps over an RGB24 picture in one pass."""
    if not steps:
        return data
    pack = _compile().pack
    source = np.frombuffer(data, np.uint8).reshape(height, width, 3)
    out = np.empty_like(source)

    def work(rows):
        band = source[rows].astype(np.float32)
        band *= np.float32(1 / 255)
        for step, arguments in steps:
            step(band, rows.start, *arguments)
        pack(band, out[rows])

    by_rows(work, height)
    return out.tobytes()
