"""Optional PyTorch inference for RIFE 4.6 and FILM v1, loaded only on demand.

FILM architecture reference: google-research/frame-interpolation (Google LLC,
Apache-2.0). RIFE graph layout: nihui/rife-ncnn-vulkan release 20221029.
Weights are installed separately.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


class Rife:
    """Run the 4.6 NCNN graph using PyTorch tensors and residual flow updates."""

    def __init__(self, path, device="cuda"):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != (
            "f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958"
        ):
            raise ValueError("Expected the 20221029 NCNN RIFE 4.6 flownet.bin")
        self.device = device
        self._grid = None
        self.blocks = []
        with Path(path).open("rb") as src:

            def layer(o, i, k):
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

    def interpolate(self, left, right, alpha: float):
        return self.predict(left, right, alpha)

    @torch.inference_mode()
    def predict(self, a, b, t):
        """Predict a BGR uint8 image at fraction t between two source frames."""
        import cv2

        h, w = a.shape[:2]

        def encode(x):
            x = torch.as_tensor(cv2.cvtColor(x, cv2.COLOR_BGR2RGB), device=self.device)
            return F.pad(x.permute(2, 0, 1)[None].float() / 255, (0, (-w) % 32, 0, (-h) % 32))

        left, right = encode(a), encode(b)
        H, W = left.shape[-2:]
        if self._grid is None or self._grid[0].shape[:2] != (H, W):
            y, x = torch.meshgrid(
                torch.arange(H, device=self.device), torch.arange(W, device=self.device), indexing="ij"
            )
            self._grid = torch.stack([x, y], -1).float(), left.new_tensor([2 / (W - 1), 2 / (H - 1)])
        grid, factor = self._grid

        def warp(frame, d):
            return F.grid_sample(
                frame, (grid + d.permute(0, 2, 3, 1)) * factor - 1, padding_mode="border", align_corners=True
            )

        def scale(x, k):
            return F.interpolate(x, scale_factor=k, mode="bilinear", align_corners=False) if k != 1 else x

        time = left.new_full((1, 1, H, W), t)
        flow = mask = None
        warped_left, warped_right = left, right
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
            warped_left, warped_right = warp(left, flow[:, :2]), warp(right, flow[:, 2:])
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


class Film:
    """Evaluate the Google FILM v1 pyramid with the exported 82-tensor layout."""

    def __init__(self, path, device="cuda"):
        self.device = device
        self.dtype = torch.float32
        self.layers = []
        with np.load(path, allow_pickle=False) as weights:
            for j in range(0, 82, 2):
                kernel = torch.as_tensor(weights[str(j)], device=self.device, dtype=self.dtype)
                bias = torch.as_tensor(weights[str(j + 1)], device=self.device, dtype=self.dtype)
                self.layers.append((kernel.permute(3, 2, 0, 1), bias))

    def conv(self, x, index, activate=True):
        w, b = self.layers[index]
        if w.shape[2] == 2:
            x = F.pad(x, (0, 1, 0, 1))
        y = F.conv2d(x, w, b, padding=int(w.shape[2] == 3))
        return F.leaky_relu_(y, 0.2) if activate else y

    def pyramid(self, x):
        images, levels = [], [[] for _ in range(7)]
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
    def warp(x, flow):
        h, w = x.shape[-2:]
        grid = flow.float().clone()
        grid[:, 0] += torch.arange(w, device=x.device)
        grid[:, 1] += torch.arange(h, device=x.device)[:, None]
        grid[:, 0] = grid[:, 0] * (2 / (w - 1)) - 1
        grid[:, 1] = grid[:, 1] * (2 / (h - 1)) - 1
        return F.grid_sample(
            x.float(), grid.permute(0, 2, 3, 1), align_corners=True, padding_mode="border"
        ).to(x.dtype)

    def flow(self, src, dst):
        flows = []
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
    def predict(self, a, b):
        """Predict a single midpoint in BGR uint8."""
        t = 0.5
        height, width = a.shape[:2]
        dy, dx = (-height) % 64, (-width) % 64
        y, x = dy // 2, dx // 2

        def encode(im):
            rgb = torch.as_tensor(np.ascontiguousarray(im[:, :, ::-1]), device=self.device, dtype=self.dtype)
            rgb = rgb.permute(2, 0, 1)[None] / 255
            return self.pyramid(F.pad(rgb, (x, dx - x, y, dy - y)))

        left, f0 = encode(a)
        right, f1 = encode(b)
        back = self.flow(f1, f0)
        forward = self.flow(f0, f1)
        out = None
        for level in range(4, -1, -1):
            u, v = back[level] * t, forward[level] * (1 - t)
            merged = [
                self.warp(torch.cat([left[level], f0[level]], 1), u),
                self.warp(torch.cat([right[level], f1[level]], 1), v),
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

    def interpolate(self, left, right, alpha: float):
        """Round to eighths, requiring at most three midpoint predictions."""
        return Film.interpolate_pair(self, left, right, alpha, {})

    def interpolate_pair(self, left, right, alpha: float, midpoints: dict):
        """Reuse the three internal nodes of one source pair's subdivision tree."""
        index = round(alpha * 8)
        lo, hi = 0, 8
        while lo < index < hi:
            mid = (lo + hi) // 2
            if mid in midpoints:
                image = midpoints[mid]
            else:
                image = self.predict(left, right)
                if mid % 2 == 0:
                    midpoints[mid] = image
            if index == mid:
                return image
            if index < mid:
                right, hi = image, mid
            else:
                left, lo = image, mid
        return left if index == lo else right
