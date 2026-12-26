"""Export the picture models to ONNX: RIFE, FILM, Real-ESRGAN and RealBasicVSR.

The graphs accept any frame size through named dimensions. Convolutions of the single-frame models use half
precision, while pixel coordinates stay in full precision: half precision cannot address single pixels past 1024.
Needs `torch`, `onnx` and an NVIDIA card. Users of the exported files need neither.
"""

import argparse
import hashlib
import io
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from clipflow.picture.rendering.enhance.interpolation_models import Film, Rife
from clipflow.picture.rendering.enhance.sr_network import _CompactUpscaler, _VideoUpscaler

FRAME = {0: "height", 1: "width"}


def _grid(x):
    """Pixel coordinates of the last two axes, computed in the graph so that every frame size works."""
    height, width = x.shape[-2], x.shape[-1]
    rows = torch.arange(height, device=x.device).float()[:, None].expand(height, width)
    columns = torch.arange(width, device=x.device).float()[None].expand(height, width)
    return torch.stack([columns, rows], -1)[None], height, width


def warp(x, flow, padding="border"):
    """Sample `x` at positions moved by a flow in pixels, always in full precision."""
    grid, height, width = _grid(x)
    moved = grid + flow.float().permute(0, 2, 3, 1)
    moved = torch.stack([moved[..., 0] * (2 / (width - 1)) - 1, moved[..., 1] * (2 / (height - 1)) - 1], -1)
    return F.grid_sample(x.float(), moved, padding_mode=padding, align_corners=True).to(x.dtype)


def decode(frame, dtype):
    """Turn an H×W×3 uint8 BGR frame into normalized 1×3×H×W RGB."""
    return frame.to(dtype).flip(2).permute(2, 0, 1)[None] / 255


def encode(image, gain=255.0, rounded=True):
    """Turn normalized 1×3×H×W RGB into an H×W×3 uint8 BGR frame."""
    levels = image[0].float() * gain
    levels = (levels.round() if rounded else levels).clamp(0, 255)
    return levels.permute(1, 2, 0).flip(2).to(torch.uint8)


class RifeGraph(nn.Module):
    """Follow `Rife.predict` without its cached grid. Frame sides are multiples of 32."""

    def __init__(self, path, dtype):
        super().__init__()
        self.dtype = dtype
        self.blocks = [[(w.to(dtype), b.to(dtype)) for w, b in block] for block in Rife(path, "cuda").blocks]

    def forward(self, left, right, time):
        a, b = decode(left, self.dtype), decode(right, self.dtype)
        moment = torch.zeros_like(a[:, :1]) + time.to(self.dtype)

        def scale(x, k):
            return F.interpolate(x, scale_factor=k, mode="bilinear", align_corners=False) if k != 1 else x

        flow = mask = None
        moved_a, moved_b = a, b
        for k, block in zip((8, 4, 2, 1), self.blocks):
            inputs = [moved_a, moved_b, moment]
            if flow is not None:
                inputs.extend([mask, flow / k])
            z = scale(torch.cat(inputs, 1), 1 / k)
            for weight, bias in block[:2]:
                z = F.leaky_relu(F.conv2d(z, weight, bias, stride=2, padding=1), 0.2)
            for weight, bias in block[2:-1]:
                z = F.leaky_relu(z + F.conv2d(z, weight, bias, padding=1), 0.2)
            z = scale(F.pixel_shuffle(F.conv_transpose2d(z, *block[-1], stride=2, padding=1), 2), k)
            flow = z[:, :4] * k if flow is None else flow + z[:, :4] * k
            mask = z[:, 4:5] if mask is None else mask + z[:, 4:5]
            moved_a, moved_b = warp(a, flow[:, :2]), warp(b, flow[:, 2:])
        keep = mask.sigmoid()
        return encode(moved_a * keep + moved_b * (1 - keep))


class FilmGraph(nn.Module):
    """Reuse the layers of `Film` with warps that follow the frame size. Frame sides are multiples of 64."""

    def __init__(self, path, dtype):
        super().__init__()
        film = Film(path, "cuda")
        film.layers = [(w.to(dtype).contiguous(), b.to(dtype)) for w, b in film.layers]
        film.warp = warp
        self.film, self.dtype = film, dtype

    def forward(self, left, right):
        film = self.film
        a, features_a = film.pyramid(decode(left, self.dtype))
        b, features_b = film.pyramid(decode(right, self.dtype))
        back, ahead = film.flow(features_b, features_a), film.flow(features_a, features_b)
        out = None
        for level in range(4, -1, -1):
            u, v = back[level] * 0.5, ahead[level] * 0.5
            merged = [warp(torch.cat([a[level], features_a[level]], 1), u),
                      warp(torch.cat([b[level], features_b[level]], 1), v), u, v]
            if out is not None:
                j = 28 + 3 * level
                merged.append(film.conv(F.interpolate(out, scale_factor=2, mode="nearest"), j, False))
                out = film.conv(film.conv(torch.cat(merged, 1), j + 1), j + 2)
            else:
                out = torch.cat(merged, 1)
        return encode(film.conv(out, 40, False), 255.5, rounded=False)


class CompactGraph(nn.Module):
    """Enlarge one frame four times."""

    def __init__(self, weights, dtype):
        super().__init__()
        self.model, self.dtype = _CompactUpscaler({k: v.to("cuda", dtype) for k, v in weights.items()}), dtype

    def forward(self, frame):
        return encode(self.model(decode(frame, self.dtype)))


def share_weights(path: Path) -> None:
    """Store tensors once when tracing copied a layer that the model applies several times."""
    import onnx

    model = onnx.load(str(path))
    graph = model.graph
    first, renamed, kept, nodes = {}, {}, [], []

    def seen(tensor, name):
        key = tensor.data_type, tuple(tensor.dims), hashlib.sha256(onnx.numpy_helper.to_array(tensor).tobytes()).digest()
        renamed[name] = first.setdefault(key, name)
        return renamed[name] != name

    for tensor in graph.initializer:
        if not seen(tensor, tensor.name):
            kept.append(tensor)
    for node in graph.node:
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            if seen(node.attribute[0].t, node.output[0]):
                continue
        nodes.append(node)
    for node in nodes:
        for i, name in enumerate(node.input):
            node.input[i] = renamed.get(name, name)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(kept)
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _reads(node) -> set[str]:
    """Names a node reads, with those its `If` or `Loop` branches take from the outer graph."""
    names = set(node.input) - {""}
    for attribute in node.attribute:
        for graph in (*attribute.graphs, *([attribute.g] if attribute.HasField("g") else [])):
            inside = {name for inner in graph.node for name in inner.output}
            inside |= {tensor.name for tensor in graph.initializer} | {value.name for value in graph.input}
            names |= set().union({output.name for output in graph.output}, *map(_reads, graph.node)) - inside
    return names


def fold_constants(path: Path) -> None:
    """Evaluate the parts of a graph that depend on no input.

    ONNX Runtime 1.24 refuses to fold half precision tensors itself, and folds large graphs for minutes.
    """
    import onnx
    import onnxruntime

    model = onnx.load(str(path))
    graph = model.graph
    known, fixed, kept = {tensor.name for tensor in graph.initializer}, [], []
    for node in graph.node:
        constant = _reads(node) <= known
        (fixed if constant else kept).append(node)
        if constant:
            known.update(node.output)
    used = set().union(*map(_reads, kept)) | {output.name for output in graph.output}
    wanted = [name for node in fixed for name in node.output if name in used]
    if not wanted:
        return
    needed = set().union(*map(_reads, fixed))
    part = onnx.helper.make_graph(fixed, "constants", [], [onnx.ValueInfoProto(name=name) for name in wanted],
                                  [tensor for tensor in graph.initializer if tensor.name in needed])
    part = onnx.helper.make_model(part, opset_imports=model.opset_import, ir_version=model.ir_version)
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(part.SerializeToString(), options, providers=["CPUExecutionProvider"])
    tensors = [tensor for tensor in graph.initializer if tensor.name in used]
    tensors += [onnx.numpy_helper.from_array(value, name) for name, value in zip(wanted, session.run(None, {}))]
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(tensors)
    graph.node.extend(kept)
    onnx.save(model, str(path))


def _export(module, inputs, path, names, axes, output="image"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(module.eval(), inputs, str(path), input_names=names, output_names=[output],
                          dynamic_axes=axes, opset_version=17, dynamo=False)
    fold_constants(path)
    share_weights(path)
    print(f"{path.name}: {path.stat().st_size / 2**20:.1f} MiB", flush=True)


def _frame(side=256):
    return torch.randint(0, 255, (side, side + 64, 3), dtype=torch.uint8, device="cuda")


def export_rife(weights: Path, folder: Path, dtype=torch.float16) -> None:
    _export(RifeGraph(weights, dtype), (_frame(), _frame(), torch.tensor([0.5], device="cuda")),
            folder / "rife46.onnx", ["left", "right", "time"], {"left": FRAME, "right": FRAME})


def export_film(weights: Path, folder: Path, dtype=torch.float16) -> None:
    _export(FilmGraph(weights, dtype), (_frame(), _frame()), folder / "film.onnx", ["left", "right"],
            {"left": FRAME, "right": FRAME})


def export_compact(weights: Path, folder: Path, dtype=torch.float16) -> None:
    params = torch.load(weights, map_location="cpu", weights_only=True)["params"]
    _export(CompactGraph(params, dtype), (_frame(),), folder / f"{weights.stem}.onnx", ["frame"], {"frame": FRAME})


class _Part(nn.Module):
    """Run one stage of RealBasicVSR as its own graph."""

    def __init__(self, stage):
        super().__init__()
        self.stage = stage

    def forward(self, *inputs):
        return self.stage(*inputs)


def export_realbasicvsr(weights: Path, folder: Path) -> None:
    """Write the five stages that the runtime calls frame by frame. Only the motion estimate needs full precision."""
    from clipflow.picture.rendering.enhance import sr_network

    state = torch.load(io.BytesIO(weights.read_bytes()), map_location="cpu", weights_only=True)["state_dict"]
    prefix = "generator_ema."
    model = _VideoUpscaler({k.removeprefix(prefix): v.cuda() for k, v in state.items() if k.startswith(prefix)})
    half = _VideoUpscaler({k: v.half() for k, v in model.weights.items() if ".spynet." not in k})
    sr_network._warp = lambda x, flow, padding="zeros": warp(x, flow, padding)
    # The final frame size is fixed when a session opens; tiles always have the same size.
    frame, features = torch.rand(1, 3, 224, 256, device="cuda"), torch.zeros(1, 64, 224, 256, device="cuda").half()
    motion = torch.zeros(1, 2, 224, 256, device="cuda")

    def clean(x):
        return half.conv(half._blocks(x.half(), "image_cleaning.0"), "image_cleaning.1").float()

    def carry(direction):
        return lambda x, previous, flow: half._blocks(
            torch.cat([x.half(), warp(previous, flow, "zeros")], 1), f"basicvsr.{direction}_resblocks")

    size = {2: "height", 3: "width"}
    for name, stage, inputs in (
        ("clean", clean, dict(frame=frame)),
        ("flow", model._flow, dict(target=frame, source=frame)),
        ("backward", carry("backward"), dict(frame=frame, features=features, flow=motion)),
        ("forward", carry("forward"), dict(frame=frame, features=features, flow=motion)),
        ("enlarge", lambda a, b, x: half._enlarge(a, b, x.half()).float(), dict(backward=features, forward=features, frame=frame)),
    ):
        _export(_Part(stage), tuple(inputs.values()), folder / f"realbasicvsr-{name}.onnx", list(inputs),
                dict.fromkeys(inputs, size), "result")


EXPORTERS = dict(rife=export_rife, film=export_film, anime=export_compact, general=export_compact,
                 realbasicvsr=export_realbasicvsr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(EXPORTERS))
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    EXPORTERS[args.model](args.weights, args.folder)


if __name__ == "__main__":
    main()
