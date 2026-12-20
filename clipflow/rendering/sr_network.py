"""Local inference for SRVGGNetCompact and RealBasicVSR EMA checkpoints."""

import io

import numpy as np
import torch as t
import torch.nn.functional as f


def network(key, data, device):
    """Build a device-local forward pass without global model or precision changes."""
    ck = t.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    temporal = key == "realbasicvsr"
    params = (
        {
            k.removeprefix("generator_ema."): v
            for k, v in ck["state_dict"].items()
            if k.startswith("generator_ema.")
        }
        if temporal
        else ck["params"]
    )
    d = {k: v.to(device) for k, v in params.items()}

    def conv(x, k):
        w = d[k + ".weight"]
        return f.conv2d(x, w, d[k + ".bias"], padding=w.size(-1) // 2)

    def act(x):
        return f.leaky_relu(x, 0.1)

    def interp(x, n, align=False):
        return f.interpolate(x, scale_factor=n, mode="bilinear", align_corners=align)

    def sr(x):
        z = x
        for i in range(0, len(d) // 3 * 2 + 1, 2):
            z = conv(z, "body." + str(i))
            if "body." + str(i + 1) + ".weight" in d:
                z = f.prelu(z, d["body." + str(i + 1) + ".weight"])
        return f.pixel_shuffle(z, 4) + f.interpolate(x, scale_factor=4)

    def blocks(x, k):
        z = act(conv(x, k + ".main.0"))
        for j in range(20):
            p = k + ".main.2." + str(j)
            z = z + conv(f.relu(conv(z, p + ".conv1")), p + ".conv2")
        return z

    def warp(x, v, pad="zeros"):
        h, w = x.shape[-2:]
        y0, x0 = t.meshgrid(t.arange(h, device=x.device), t.arange(w, device=x.device), indexing="ij")
        g = t.stack(((x0 + v[:, 0]) * 2 / (w - 1) - 1, (y0 + v[:, 1]) * 2 / (h - 1) - 1), -1)
        return f.grid_sample(x, g, padding_mode=pad, align_corners=True)

    def flow(x, y):
        def pyramid(z):
            a = [
                (z - z.new_tensor([0.485, 0.456, 0.406])[None, :, None, None])
                / z.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            ]
            for _ in range(5):
                a.append(f.avg_pool2d(a[-1], 2))
            return a[::-1]

        v = None
        for i, (a, b) in enumerate(zip(pyramid(x), pyramid(y))):
            v = t.zeros_like(a[:, :2]) if v is None else interp(v, 2, True) * 2
            z = t.cat([a, warp(b, v, "border"), v], 1)
            for j in range(5):
                z = conv(z, f"basicvsr.spynet.basic_module.{i}.basic_module.{j}.conv")
                if j < 4:
                    z = f.relu(z)
            v = v + z
        return v

    def vsr(x):
        for _ in range(3):
            r = conv(blocks(x, "image_cleaning.0"), "image_cleaning.1")
            x = x + r
            if r.abs().mean() < 5 / 255:
                break
        views = list(x.split(1))

        def propagate(seq, k):
            a = t.cat(seq)
            flows = flow(a[1:], a[:-1]).split(1) if len(seq) > 1 else []
            z = a.new_zeros(1, 64, *a.shape[-2:])
            result = []
            for i, b in enumerate(seq):
                if i:
                    z = warp(z, flows[i - 1])
                z = blocks(t.cat([b, z], 1), "basicvsr." + k + "_resblocks")
                result.append(z)
            return result

        back = propagate(views[::-1], "backward")[::-1]
        front = propagate(views, "forward")
        outputs = []
        for a, b, c in zip(back, front, views):
            z = act(conv(t.cat([a, b], 1), "basicvsr.fusion"))
            for i in (1, 2):
                z = act(f.pixel_shuffle(conv(z, f"basicvsr.upsample{i}.upsample_conv"), 2))
            outputs.append(conv(act(conv(z, "basicvsr.conv_hr")), "basicvsr.conv_last") + interp(c, 4))
        return t.cat(outputs)

    @t.inference_mode()
    def forward(batch):
        x = t.from_numpy(np.ascontiguousarray(batch[..., ::-1])).to(device).permute(0, 3, 1, 2).float() / 255
        h, w = x.shape[-2:]
        if temporal:
            # SPyNet builds six pyramid levels.
            x = f.pad(x, (0, (-w) % 32, 0, (-h) % 32), mode="replicate")
            result = vsr(x)
        else:
            result = sr(x)
        return (
            (result[:, :, : 4 * h, : 4 * w].clamp(0, 1) * 255)
            .round()
            .byte()
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()[..., ::-1]
        )

    return forward
