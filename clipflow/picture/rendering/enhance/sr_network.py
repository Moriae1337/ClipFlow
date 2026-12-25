"""Local inference for SRVGGNetCompact and RealBasicVSR EMA checkpoints."""

import io

import numpy as np
import torch
import torch.nn.functional as F


class _Weights:
    """Apply convolutions whose weights are looked up by checkpoint name."""

    def __init__(self, weights: dict):
        self.weights = weights

    def conv(self, x, name):
        weight = self.weights[name + ".weight"]
        return F.conv2d(x, weight, self.weights[name + ".bias"], padding=weight.size(-1) // 2)


class _CompactUpscaler(_Weights):
    """Enlarge single frames four times with SRVGGNetCompact."""

    def __call__(self, x):
        features = x
        for i in range(0, len(self.weights) // 3 * 2 + 1, 2):
            features = self.conv(features, f"body.{i}")
            slope = self.weights.get(f"body.{i + 1}.weight")
            if slope is not None:
                features = F.prelu(features, slope)
        return F.pixel_shuffle(features, 4) + F.interpolate(x, scale_factor=4)


class _HalfPrecision:
    """Compute in half precision until a result overflows, then stay in full precision."""

    def __init__(self, model):
        self.model = model
        self.enabled = True

    def __call__(self, x):
        if self.enabled:
            with torch.autocast("cuda", dtype=torch.float16):
                result = self.model(x)
            if torch.isfinite(result).all():
                return result
            self.enabled = False  # Some cards and weights overflow in half precision and would paint black tiles.
        return self.model(x)


def _leaky(x):
    return F.leaky_relu(x, 0.1)


def _resize(x, scale, align_corners=False):
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=align_corners)


def _warp(x, flow, padding="zeros"):
    """Sample `x` at positions moved by a flow in pixels."""
    height, width = x.shape[-2:]
    rows, columns = torch.meshgrid(
        torch.arange(height, device=x.device), torch.arange(width, device=x.device), indexing="ij"
    )
    grid = torch.stack(
        ((columns + flow[:, 0]) * 2 / (width - 1) - 1, (rows + flow[:, 1]) * 2 / (height - 1) - 1), -1
    )
    return F.grid_sample(x, grid, padding_mode=padding, align_corners=True)


def _pyramid(x):
    """Return six normalized levels, smallest first."""
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    deviation = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    levels = [(x - mean) / deviation]
    for _ in range(5):
        levels.append(F.avg_pool2d(levels[-1], 2))
    return levels[::-1]


class _VideoUpscaler(_Weights):
    """Enlarge consecutive frames four times with RealBasicVSR, sharing detail between them."""

    def __call__(self, x):
        frames = list(self._clean(x).split(1))
        backward = self._propagate(frames[::-1], "backward")[::-1]
        forward = self._propagate(frames, "forward")
        return torch.cat([self._enlarge(*parts) for parts in zip(backward, forward, frames)])

    def _blocks(self, x, name):
        x = _leaky(self.conv(x, name + ".main.0"))
        for i in range(20):
            block = f"{name}.main.2.{i}"
            x = x + self.conv(F.relu(self.conv(x, block + ".conv1")), block + ".conv2")
        return x

    def _clean(self, x):
        for _ in range(3):
            residual = self.conv(self._blocks(x, "image_cleaning.0"), "image_cleaning.1")
            x = x + residual
            if residual.abs().mean() < 5 / 255:
                break
        return x

    def _flow(self, target, source):
        """Estimate with SPyNet the pixel motion that aligns `source` to `target`."""
        flow = None
        for level, (a, b) in enumerate(zip(_pyramid(target), _pyramid(source))):
            flow = torch.zeros_like(a[:, :2]) if flow is None else _resize(flow, 2, True) * 2
            x = torch.cat([a, _warp(b, flow, "border"), flow], 1)
            for i in range(5):
                x = self.conv(x, f"basicvsr.spynet.basic_module.{level}.basic_module.{i}.conv")
                if i < 4:
                    x = F.relu(x)
            flow = flow + x
        return flow

    def _propagate(self, frames, direction):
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

    def _enlarge(self, backward, forward, frame):
        x = _leaky(self.conv(torch.cat([backward, forward], 1), "basicvsr.fusion"))
        for i in (1, 2):
            x = _leaky(F.pixel_shuffle(self.conv(x, f"basicvsr.upsample{i}.upsample_conv"), 2))
        detail = self.conv(_leaky(self.conv(x, "basicvsr.conv_hr")), "basicvsr.conv_last")
        return detail + _resize(frame, 4)


def network(key, data, device):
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
    model = _VideoUpscaler(weights) if temporal else _CompactUpscaler(weights)
    if device == "cuda" and not temporal:
        model = _HalfPrecision(model)

    @torch.inference_mode()
    def forward(batch):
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
