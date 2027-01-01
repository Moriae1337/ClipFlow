"""Interpolate and enlarge frames with optional PyTorch models, loaded only on demand.

FILM architecture reference: google-research/frame-interpolation (Google LLC,
Apache-2.0). RIFE graph layout: nihui/rife-ncnn-vulkan release 20221029.
SRVGGNetCompact and RealBasicVSR run from their EMA checkpoints. Weights are installed separately.
"""

import hashlib
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from clipflow.picture.rendering.enhance.models_onnx import FilmInterpolator


class Rife:
    """Run the 4.6 NCNN graph using PyTorch tensors and residual flow updates."""

    def __init__(self, path: str | Path, device: str = "cuda") -> None:
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != (
            "f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958"
        ):
            raise ValueError("Expected the 20221029 NCNN RIFE 4.6 flownet.bin")
        self.device = device
        self._grid: Any = None
        self.blocks: list[list[tuple[Tensor, Tensor]]] = []
        with Path(path).open("rb") as src:

            def layer(o: int, i: int, k: int) -> tuple[Tensor, Tensor]:
                if src.read(4) != b"Gk0\x01":
                    raise ValueError("Expected RIFE 4.6 fp16 kernels")
                w = np.fromfile(src, dtype="<f2", count=o * i * k * k).reshape(o, i, k, k)
                b = np.fromfile(src, dtype="<f4", count=o)
                return torch.tensor(w, device=device, dtype=torch.float32), torch.tensor(b, device=device)

            for n, c in enumerate((192, 128, 96, 64)):
                layers = [layer(c // 2, 7 if not n else 12, 3), layer(c, c // 2, 3)]
                layers.extend(layer(c, c, 3) for _ in range(8))
                w, b = layer(24, c, 4)
                layers.append((w.transpose(0, 1).contiguous(), b))
                self.blocks.append(layers)
            if src.read(1):
                raise ValueError("Unexpected RIFE weights")

    @torch.inference_mode()
    def interpolate(self, left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
        """Draw the BGR uint8 picture at the fraction `alpha` of the way from left to right."""
        h, w = left.shape[:2]

        def encode(picture: np.ndarray) -> Tensor:
            x = torch.as_tensor(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), device=self.device)
            return F.pad(x.permute(2, 0, 1)[None].float() / 255, (0, (-w) % 32, 0, (-h) % 32))

        first, last = encode(left), encode(right)
        H, W = first.shape[-2:]
        if self._grid is None or self._grid[0].shape[:2] != (H, W):
            y, x = torch.meshgrid(
                torch.arange(H, device=self.device), torch.arange(W, device=self.device), indexing="ij"
            )
            self._grid = torch.stack([x, y], -1).float(), first.new_tensor([2 / (W - 1), 2 / (H - 1)])
        grid, factor = self._grid

        def warp(frame: Tensor, d: Tensor) -> Tensor:
            return F.grid_sample(
                frame, (grid + d.permute(0, 2, 3, 1)) * factor - 1, padding_mode="border", align_corners=True
            )

        def scale(x: Tensor, k: float) -> Tensor:
            return F.interpolate(x, scale_factor=k, mode="bilinear", align_corners=False) if k != 1 else x

        time = first.new_full((1, 1, H, W), alpha)
        flow: Any = None
        mask: Any = None
        warped_left, warped_right = first, last
        # Each scale predicts a residual for both backward flows and the blend mask.
        for k, block in zip((8, 4, 2, 1), self.blocks):
            inputs = [warped_left, warped_right, time]
            if flow is not None:
                inputs.extend([mask, flow / k])
            z = scale(torch.cat(inputs, 1), 1 / k)
            for weight, bias in block[:2]:
                z = F.leaky_relu(F.conv2d(z, weight, bias, stride=2, padding=1), 0.2)
            for weight, bias in block[2:-1]:
                z = F.leaky_relu(z + F.conv2d(z, weight, bias, padding=1), 0.2)
            z = F.conv_transpose2d(z, *block[-1], stride=2, padding=1)
            z = scale(F.pixel_shuffle(z, 2), k)
            flow = z[:, :4] * k if flow is None else flow + z[:, :4] * k
            mask = z[:, 4:5] if mask is None else mask + z[:, 4:5]
            warped_left, warped_right = warp(first, flow[:, :2]), warp(last, flow[:, 2:])
        out = torch.lerp(warped_right, warped_left, mask.sigmoid())
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite RIFE prediction")
        rgb = (
            out[0, :, :h, :w]
            .permute(1, 2, 0)
            .mul(255)
            .round()
            .clamp(0, 255)
            .byte()
            .contiguous()
            .cpu()
            .numpy()
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class Film(FilmInterpolator):
    """Evaluate the Google FILM v1 pyramid with the exported 82-tensor layout."""

    def __init__(self, path: str | Path, device: str = "cuda") -> None:
        self.device = device
        self.dtype = torch.float32
        self.layers: list[tuple[Tensor, Tensor]] = []
        with np.load(path, allow_pickle=False) as weights:
            for j in range(0, 82, 2):
                kernel = torch.as_tensor(weights[str(j)], device=self.device, dtype=self.dtype)
                bias = torch.as_tensor(weights[str(j + 1)], device=self.device, dtype=self.dtype)
                self.layers.append((kernel.permute(3, 2, 0, 1), bias))

    def conv(self, x: Tensor, index: int, activate: bool = True) -> Tensor:
        """Apply one exported convolution."""
        w, b = self.layers[index]
        if w.shape[2] == 2:
            x = F.pad(x, (0, 1, 0, 1))
        y = F.conv2d(x, w, b, padding=int(w.shape[2] == 3))
        return F.leaky_relu_(y, 0.2) if activate else y

    def pyramid(self, x: Tensor) -> tuple[list[Tensor], list[Tensor]]:
        """Return seven sizes of a picture and the features of each size."""
        images: list[Tensor] = []
        levels: list[list[Tensor]] = [[] for _ in range(7)]
        for start in range(7):
            images.append(x)
            state = x
            for depth in range(min(4, 7 - start)):
                if depth:
                    state = F.avg_pool2d(state, 2)
                state = self.conv(self.conv(state, depth * 2), depth * 2 + 1)
                levels[start + depth].append(state)
            if start < 6:
                x = F.avg_pool2d(x, 2)
        return images, [torch.cat(pieces[::-1], 1) for pieces in levels]

    @staticmethod
    def warp(x: Tensor, flow: Tensor) -> Tensor:
        """Sample `x` at positions moved by a flow in pixels."""
        h, w = x.shape[-2:]
        grid = flow.float().clone()
        grid[:, 0] += torch.arange(w, device=x.device)
        grid[:, 1] += torch.arange(h, device=x.device)[:, None]
        grid[:, 0] = grid[:, 0] * (2 / (w - 1)) - 1
        grid[:, 1] = grid[:, 1] * (2 / (h - 1)) - 1
        return F.grid_sample(
            x.float(), grid.permute(0, 2, 3, 1), align_corners=True, padding_mode="border"
        ).to(x.dtype)

    def flow(self, src: list[Tensor], dst: list[Tensor]) -> list[Tensor]:
        """Estimate the motion between two feature pyramids, largest of five sizes first."""
        flows: list[Tensor] = []
        for level in range(6, -1, -1):
            up = None
            y = dst[level]
            if flows:
                up = F.interpolate(flows[-1] * 2, size=y.shape[-2:], mode="bilinear", align_corners=False)
                y = self.warp(y, up)
            x = torch.cat([src[level], y], 1)
            start = 8 + 5 * min(level, 3)
            for j in range(5):
                x = self.conv(x, start + j, j != 4)
            flows.append(x if up is None else x + up)
        return flows[::-1][:5]

    @torch.inference_mode()
    def predict(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Predict a single midpoint in BGR uint8."""
        t = 0.5
        height, width = left.shape[:2]
        dy, dx = (-height) % 64, (-width) % 64
        y, x = dy // 2, dx // 2

        def encode(im: np.ndarray) -> tuple[list[Tensor], list[Tensor]]:
            rgb = torch.as_tensor(np.ascontiguousarray(im[:, :, ::-1]), device=self.device, dtype=self.dtype)
            rgb = rgb.permute(2, 0, 1)[None] / 255
            return self.pyramid(F.pad(rgb, (x, dx - x, y, dy - y)))

        first, f0 = encode(left)
        last, f1 = encode(right)
        back = self.flow(f1, f0)
        forward = self.flow(f0, f1)
        out: Any = None
        for level in range(4, -1, -1):
            u, v = back[level] * t, forward[level] * (1 - t)
            merged = [
                self.warp(torch.cat([first[level], f0[level]], 1), u),
                self.warp(torch.cat([last[level], f1[level]], 1), v),
                u,
                v,
            ]
            if out is None:
                out = torch.cat(merged, 1)
            else:
                j = 28 + 3 * level
                up = self.conv(F.interpolate(out, scale_factor=2, mode="nearest"), j, False)
                out = self.conv(self.conv(torch.cat([*merged, up], 1), j + 1), j + 2)
        image = self.conv(out, 40, False)[0, :, y : y + height, x : x + width].permute(1, 2, 0)
        if not torch.isfinite(image).all():
            raise ValueError("nonfinite FILM output")
        return (image.float() * 255.5).clamp(0, 255).byte().cpu().numpy()[:, :, ::-1].copy()


class _Weights:
    """Apply convolutions whose weights are looked up by checkpoint name."""

    def __init__(self, weights: dict[str, Tensor]) -> None:
        self.weights = weights

    def conv(self, x: Tensor, name: str) -> Tensor:
        """Apply one same-size convolution."""
        weight = self.weights[name + ".weight"]
        return F.conv2d(x, weight, self.weights[name + ".bias"], padding=weight.size(-1) // 2)


class _CompactUpscaler(_Weights):
    """Enlarge single frames four times with SRVGGNetCompact."""

    def __call__(self, x: Tensor) -> Tensor:
        features = x
        for i in range(0, len(self.weights) // 3 * 2 + 1, 2):
            features = self.conv(features, f"body.{i}")
            slope = self.weights.get(f"body.{i + 1}.weight")
            if slope is not None:
                features = F.prelu(features, slope)
        return F.pixel_shuffle(features, 4) + F.interpolate(x, scale_factor=4)


class _HalfPrecision:
    """Compute in half precision until a result overflows, then stay in full precision."""

    def __init__(self, model: Callable[[Tensor], Tensor]) -> None:
        self.model = model
        self.enabled = True

    def __call__(self, x: Tensor) -> Tensor:
        if self.enabled:
            with torch.autocast("cuda", dtype=torch.float16):
                result = self.model(x)
            if torch.isfinite(result).all():
                return result
            self.enabled = False  # Some cards and weights overflow in half precision and would paint black tiles.
        return self.model(x)


def _leaky(x: Tensor) -> Tensor:
    return F.leaky_relu(x, 0.1)


def _resize(x: Tensor, scale: float, align_corners: bool = False) -> Tensor:
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=align_corners)


def _warp(x: Tensor, flow: Tensor, padding: str = "zeros") -> Tensor:
    """Sample `x` at positions moved by a flow in pixels."""
    height, width = x.shape[-2:]
    rows, columns = torch.meshgrid(
        torch.arange(height, device=x.device), torch.arange(width, device=x.device), indexing="ij"
    )
    grid = torch.stack(
        ((columns + flow[:, 0]) * 2 / (width - 1) - 1, (rows + flow[:, 1]) * 2 / (height - 1) - 1), -1
    )
    return F.grid_sample(x, grid, padding_mode=padding, align_corners=True)


def _pyramid(x: Tensor) -> list[Tensor]:
    """Return six normalized levels, smallest first."""
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    deviation = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    levels = [(x - mean) / deviation]
    for _ in range(5):
        levels.append(F.avg_pool2d(levels[-1], 2))
    return levels[::-1]


class _VideoUpscaler(_Weights):
    """Enlarge consecutive frames four times with RealBasicVSR, sharing detail between them."""

    def __call__(self, x: Tensor) -> Tensor:
        frames = list(self._clean(x).split(1))
        backward = self._propagate(frames[::-1], "backward")[::-1]
        forward = self._propagate(frames, "forward")
        return torch.cat([self._enlarge(*parts) for parts in zip(backward, forward, frames)])

    def _blocks(self, x: Tensor, name: str) -> Tensor:
        x = _leaky(self.conv(x, name + ".main.0"))
        for i in range(20):
            block = f"{name}.main.2.{i}"
            x = x + self.conv(F.relu(self.conv(x, block + ".conv1")), block + ".conv2")
        return x

    def _clean(self, x: Tensor) -> Tensor:
        for _ in range(3):
            residual = self.conv(self._blocks(x, "image_cleaning.0"), "image_cleaning.1")
            x = x + residual
            if residual.abs().mean() < 5 / 255:
                break
        return x

    def _flow(self, target: Tensor, source: Tensor) -> Tensor:
        """Estimate with SPyNet the pixel motion that aligns `source` to `target`."""
        flow: Any = None
        for level, (a, b) in enumerate(zip(_pyramid(target), _pyramid(source))):
            flow = torch.zeros_like(a[:, :2]) if flow is None else _resize(flow, 2, True) * 2
            x = torch.cat([a, _warp(b, flow, "border"), flow], 1)
            for i in range(5):
                x = self.conv(x, f"basicvsr.spynet.basic_module.{level}.basic_module.{i}.conv")
                if i < 4:
                    x = F.relu(x)
            flow = flow + x
        return flow

    def _propagate(self, frames: list[Tensor], direction: str) -> list[Tensor]:
        """Carry features from frame to frame along the estimated motion."""
        batch = torch.cat(frames)
        flows = self._flow(batch[1:], batch[:-1]).split(1) if len(frames) > 1 else []
        features = batch.new_zeros(1, 64, *batch.shape[-2:])
        result = []
        for i, frame in enumerate(frames):
            if i:
                features = _warp(features, flows[i - 1])
            features = self._blocks(torch.cat([frame, features], 1), f"basicvsr.{direction}_resblocks")
            result.append(features)
        return result

    def _enlarge(self, backward: Tensor, forward: Tensor, frame: Tensor) -> Tensor:
        x = _leaky(self.conv(torch.cat([backward, forward], 1), "basicvsr.fusion"))
        for i in (1, 2):
            x = _leaky(F.pixel_shuffle(self.conv(x, f"basicvsr.upsample{i}.upsample_conv"), 2))
        detail = self.conv(_leaky(self.conv(x, "basicvsr.conv_hr")), "basicvsr.conv_last")
        return detail + _resize(frame, 4)


def network(key: str, data: bytes, device: str) -> Callable[[np.ndarray], np.ndarray]:
    """Build a device-local forward pass without global model or precision changes.

    On an NVIDIA card the single-frame models compute in half precision, about twice as fast and
    within a few of 255 levels.
    """
    checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    temporal = key == "realbasicvsr"
    if temporal:
        prefix = "generator_ema."
        params = {k.removeprefix(prefix): v for k, v in checkpoint["state_dict"].items() if k.startswith(prefix)}
    else:
        params = checkpoint["params"]
    weights = {k: v.to(device) for k, v in params.items()}
    model: Callable[[Tensor], Tensor] = _VideoUpscaler(weights) if temporal else _CompactUpscaler(weights)
    if device == "cuda" and not temporal:
        model = _HalfPrecision(model)

    @torch.inference_mode()
    def forward(batch: np.ndarray) -> np.ndarray:
        """Enlarge N×H×W×3 uint8 BGR frames four times."""
        rgb = torch.from_numpy(np.ascontiguousarray(batch[..., ::-1])).to(device)
        x = rgb.permute(0, 3, 1, 2).float() / 255
        height, width = x.shape[-2:]
        if temporal:
            # SPyNet builds six pyramid levels.
            x = F.pad(x, (0, (-width) % 32, 0, (-height) % 32), mode="replicate")
        result = model(x)[:, :, : 4 * height, : 4 * width]
        return (result.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()[..., ::-1]

    return forward
