"""Evaluate causal effects using independent, bounded input histories."""

from math import cos, radians, sin
from tempfile import TemporaryFile

import numpy as np

from clipflow.contracts.temporal import TemporalEffect


class FrameHistory:
    """Retain one program's pre-effect layers in output order, spilling large rings to disk."""

    def __init__(self, program, frames=None, *, memory_bytes=64 * 1024 * 1024):
        self.memory_bytes = memory_bytes
        self._rings = {}
        self._files = {}
        self._outputs = {}
        self.required = None if frames is None else set(frames)
        if self.required is not None:
            # Work backwards so a shifted input sees the upstream stack at its own time.
            for step in reversed(program.steps):
                if not isinstance(step, TemporalEffect) or not step.enabled:
                    continue
                self._outputs[step.id] = self.required.copy()
                for f in self._outputs[step.id]:
                    if step.active(f, program.frames):
                        self.required.update(step.dependencies(f))

    def close(self):
        for stream in self._files.values():
            stream.close()
        self._files.clear()
        self._rings.clear()

    def _put(self, key, slot, frame, image):
        ring = self._rings.setdefault(key, {})
        old = ring.get(slot)
        if old is not None and old[1] is not None:
            self.memory_bytes += old[1].nbytes
        if image.nbytes <= self.memory_bytes:
            ring[slot] = (frame, image.copy())
            self.memory_bytes -= image.nbytes
        else:
            if key not in self._files:
                self._files[key] = TemporaryFile()
            stream = self._files[key]
            stream.seek(slot * image.nbytes)
            stream.write(np.ascontiguousarray(image))
            ring[slot] = (frame, None)

    def apply(self, image, step, frame, frames):
        """Return None when only the input of this step is needed for sparse review."""
        hold = step.kind == "posterize_time"
        capacity = 1 if hold else max(1, step.lookback())

        def read(index):
            if index == frame:
                return image
            slot = index % capacity
            saved, pixels = self._rings.get(step.id, {}).get(slot, (None, None))
            if saved != index:
                raise ValueError(f"Missing input frame {index} for {step.id}. Render in order.")
            if pixels is not None:
                return pixels
            stream = self._files[step.id]
            stream.seek(slot * image.nbytes)
            return np.frombuffer(stream.read(image.nbytes), np.float32).reshape(image.shape)

        needed = self.required is None or frame in self._outputs[step.id]
        result = _process(image, step, frame, frames, read) if needed else None
        end = step.end or frames
        if frame + 1 < end and step.lookback() and (not hold or step.earliest(frame) == frame):
            self._put(step.id, frame % capacity, frame, image)
        if frame + 1 == end:
            for _, pixels in self._rings.pop(step.id, {}).values():
                if pixels is not None:
                    self.memory_bytes += pixels.nbytes
            if step.id in self._files:
                self._files.pop(step.id).close()
        return result


def _process(image, step, frame, frames, read):
    local = frame - step.start
    progress = local / ((step.end or frames) - step.start)
    mix = step.value("mix", progress)
    if not mix:
        return image
    if step.kind == "strobe_light":
        if (local + step.count("phase")) % step.count("period") >= step.count("on"):
            return image
        tint = np.frombuffer(bytes.fromhex((step.tint or "#FFFFFF")[1:]), np.uint8).astype(np.float32) / 255
        result = image.copy()
        result[..., :3] += (image[..., 3:] * tint - image[..., :3]) * step.value("intensity", progress)
    elif step.kind == "pixel_motion_blur":
        from clipflow.rendering.pixel_motion import pixel_motion_blur

        if not local:
            return image
        result = pixel_motion_blur(
            image, read(frame - 1), step.value("shutter", progress), step.value("limit", progress),
            step.value("cut_threshold", progress), step.count("samples"),
        )
    elif step.kind == "posterize_time":
        result = read(step.earliest(frame))
    elif step.kind == "time_displacement":
        lag = step.count("lag")
        if not lag or not local:
            return image
        h, w = image.shape[:2]
        if step.field == "luma":
            alpha = image[..., 3]
            light = image[..., :3] @ np.float32([0.2126, 0.7152, 0.0722])
            field = np.divide(light, alpha, out=np.zeros_like(light), where=alpha > 0).clip(0, 1)
        else:
            angle = radians(step.value("angle_deg", progress) % 360)
            nx, ny = round(cos(angle), 15), round(sin(angle), 15)
            x = (np.arange(w) - (w - 1) / 2) * nx
            y = (np.arange(h) - (h - 1) / 2) * ny
            field = 0.5 + (x + y[:, None]) / max(1e-12, abs(nx) * (w - 1) + abs(ny) * (h - 1))
        ages = np.minimum(np.rint(field * lag).astype(np.int32), local)
        result = image.copy()
        for age in range(1, min(lag, local) + 1):
            select = ages == age
            if select.any():
                result[select] = read(frame - age)[select]
    else:
        delay = step.count("delay")
        count = min(step.count("copies"), local // delay)
        decay = step.value("decay", progress)
        if not count or not decay:
            return image
        result = image.copy()
        total = 1.0
        for n in range(1, count + 1):
            weight = decay**n
            previous = read(frame - n * delay)
            if step.kind == "echo":
                result += previous * weight
                total += weight
            else:
                np.maximum(result, previous * weight, out=result)
        if step.kind == "echo":
            result /= total
    if result is image or mix == 1:
        return result
    return image * (1 - mix) + result * mix


def temporal_frame(image, step, frame, frames, history):
    """Use a shared history for sequences or a standalone frame with no dependencies."""
    if history is not None:
        return history.apply(image, step, frame, frames)

    def missing(index):
        raise ValueError(f"Use FrameHistory for {step.id}, missing frame {index}.")

    return _process(image, step, frame, frames, lambda i: image if i == frame else missing(i))
