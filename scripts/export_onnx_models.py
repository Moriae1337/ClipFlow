"""Export BandIt, HTDemucs, CLAP and SAM 2.1 to ONNX, or list the exported files for publishing.

Needs `torch`, `onnx`, an NVIDIA card and the original `sam2` or `demucs` package. Users need only ONNX Runtime.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

STEMS = ["speech", "music", "effects"]


def export_bandit_plus(weights_path: Path, output_path: Path) -> None:
    """Export BandIt Plus as a real-valued ONNX graph with single-matmul mask overlap."""
    import numpy as np
    import torch
    from torch import nn

    from clipflow.sound.bandit import CHUNK, MODEL_CONFIG
    from clipflow.sound.bandit_model.bsrnn.wrapper import MultiMaskMultiSourceBandSplitRNNSimple

    torch.set_grad_enabled(False)
    model = MultiMaskMultiSourceBandSplitRNNSimple(**MODEL_CONFIG)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state))
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    class HalfGru(nn.Module):
        """Recurrent layers take most of the time and keep their quality in half precision."""

        def __init__(self, rnn):
            super().__init__()
            self.rnn = rnn.half()

        def forward(self, x):
            out, state = self.rnn(x.half())
            return out.float(), state

    for module in list(model.modules()):
        if isinstance(getattr(module, "rnn", None), nn.GRU):
            module.rnn = HalfGru(module.rnn)
    model.cuda()

    class FastRealBandSplit(nn.Module):
        def __init__(self, core):
            super().__init__()
            self.bs = core.band_split
            self.tf = core.tf_model
            self.masks = nn.ModuleList([core.mask_estim[s] for s in STEMS])
            ref_mem = self.masks[0]
            total_bw = sum(f1 - f0 for f0, f1 in ref_mem.band_specs)
            proj = torch.zeros(total_bw, ref_mem.n_freq, dtype=torch.float32)
            col = 0
            for b, (f0, f1) in enumerate(ref_mem.band_specs):
                bw = f1 - f0
                fw = getattr(ref_mem, f"freq_weights/{b}")
                for k in range(bw):
                    proj[col + k, f0 + k] = fw[k]
                col += bw
            # Single matrix multiply avoids 768 CPU fallback Mul/Add nodes on DirectML.
            self.register_buffer("proj", proj)

        def forward(self, x_ri):
            batch, _, _, n_time = x_ri.shape
            z_list = []
            for idx, (f0, f1) in enumerate(self.bs.band_specs):
                xb = x_ri[:, :, f0:f1, :].permute(0, 3, 1, 2).reshape(batch, n_time, 2 * (f1 - f0))
                mod = self.bs.norm_fc_modules[idx]
                z_list.append(mod.fc(mod.norm(xb)))
            q = self.tf(torch.stack(z_list, dim=1))
            x_re, x_im = x_ri[:, 0], x_ri[:, 1]
            out_stems = []
            for mem in self.masks:
                band_outs = []
                for b, nmlp in enumerate(mem.norm_mlp):
                    h = nmlp.norm(q[:, b])
                    h = torch.tanh(
                        nn.functional.linear(h, getattr(nmlp.hidden, "0").weight, getattr(nmlp.hidden, "0").bias)
                    )
                    out_lin = nn.functional.linear(
                        h, getattr(nmlp.output, "0").weight, getattr(nmlp.output, "0").bias
                    )
                    half = out_lin.shape[-1] // 2
                    mb = out_lin[..., :half] * torch.sigmoid(out_lin[..., half:])
                    band_outs.append(mb.reshape(batch, n_time, nmlp.bandwidth, 2))
                all_b = torch.cat(band_outs, dim=2).permute(0, 3, 1, 2)
                masks = torch.matmul(all_b, self.proj).permute(0, 1, 3, 2)
                m_re, m_im = masks[:, 0], masks[:, 1]
                out_stems.append(torch.stack([x_re * m_re - x_im * m_im, x_re * m_im + x_im * m_re], dim=1))
            return torch.stack(out_stems, dim=0)

    dummy_audio = np.zeros((1, 2, CHUNK), dtype=np.float32)
    with torch.no_grad():
        spec = model.stft(torch.from_numpy(dummy_audio).cuda())
    spec = spec.reshape(2, 1, spec.shape[-2], spec.shape[-1])
    x_ri = torch.cat([spec.real, spec.imag], dim=1).contiguous()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    torch.onnx.export(
        FastRealBandSplit(model.bsrnn).eval().cuda(),
        x_ri,
        str(output_path),
        input_names=["x_ri"],
        output_names=["stems_ri"],
        dynamic_axes={"x_ri": {0: "channels"}, "stems_ri": {1: "channels"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported {output_path} ({output_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s")


def export_htdemucs(output_path: Path) -> None:
    """Export HTDemucs core (without STFT/iSTFT) using DirectML-safe Slice-based GLU."""
    import torch
    import yaml
    from demucs.hf import DEFAULT_NAMESPACE, hf_repo_name, load_safetensors_model
    from huggingface_hub import hf_hub_download
    from torch import nn
    from torch.nn import functional as F

    torch.set_grad_enabled(False)
    torch.backends.mha.set_fastpath_enabled(False)

    def slice_glu(x, dim=-1):
        if dim < 0:
            dim += x.ndim
        half = x.shape[dim] // 2
        if dim == 1:
            return x[:, :half] * torch.sigmoid(x[:, half:])
        raise NotImplementedError(f"Unsupported GLU dim={dim}")

    class SliceGLU(nn.Module):
        def __init__(self, dim=1):
            super().__init__()
            self.dim = dim

        def forward(self, x):
            return slice_glu(x, self.dim)

    # onnxruntime-directml 1.24.x produces corrupted outputs on Split+Sigmoid+Mul along dim=1.
    orig_glu = F.glu
    F.glu = slice_glu
    try:
        repo = f"{DEFAULT_NAMESPACE}/{hf_repo_name('htdemucs')}"
        bag = yaml.safe_load(open(hf_hub_download(repo, "htdemucs.yaml", local_files_only=True)))
        net = load_safetensors_model(
            hf_hub_download(repo, f"{bag['models'][0]}.safetensors", local_files_only=True)
        )
        net.eval()

        def patch_glu(module):
            for name, child in list(module.named_children()):
                if isinstance(child, nn.GLU):
                    setattr(module, name, SliceGLU(child.dim))
                else:
                    patch_glu(child)

        patch_glu(net)
        for param in net.parameters():
            param.requires_grad_(False)

        class HTDemucsCore(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.net = model

            def forward(self, mix, mag):
                x = mag
                batch, _, n_freq, n_time = x.shape
                mean = x.mean(dim=(1, 2, 3), keepdim=True)
                std = x.std(dim=(1, 2, 3), keepdim=True)
                x = (x - mean) / (1e-5 + std)
                xt = mix
                meant = xt.mean(dim=(1, 2), keepdim=True)
                stdt = xt.std(dim=(1, 2), keepdim=True)
                xt = (xt - meant) / (1e-5 + stdt)
                saved, saved_t, lengths, lengths_t = [], [], [], []
                m = self.net
                for idx, encode in enumerate(m.encoder):
                    lengths.append(x.shape[-1])
                    inject = None
                    if idx < len(m.tencoder):
                        lengths_t.append(xt.shape[-1])
                        tenc = m.tencoder[idx]
                        xt = tenc(xt)
                        if not tenc.empty:
                            saved_t.append(xt)
                        else:
                            inject = xt
                    x = encode(x, inject)
                    if idx == 0 and m.freq_emb is not None:
                        frs = torch.arange(x.shape[-2], device=x.device)
                        emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                        x = x + m.freq_emb_scale * emb
                    saved.append(x)
                if m.crosstransformer:
                    if m.bottom_channels:
                        b, c, f, t = x.shape
                        x = m.channel_upsampler(x.reshape(b, c, f * t)).reshape(b, -1, f, t)
                        xt = m.channel_upsampler_t(xt)
                    x, xt = m.crosstransformer(x, xt)
                    if m.bottom_channels:
                        b, c, f, t = x.shape
                        x = m.channel_downsampler(x.reshape(b, c, f * t)).reshape(b, -1, f, t)
                        xt = m.channel_downsampler_t(xt)
                for idx, decode in enumerate(m.decoder):
                    x, pre = decode(x, saved.pop(-1), lengths.pop(-1))
                    offset = m.depth - len(m.tdecoder)
                    if idx >= offset:
                        tdec = m.tdecoder[idx - offset]
                        length_t = lengths_t.pop(-1)
                        if tdec.empty:
                            xt, _ = tdec(pre[:, :, 0], None, length_t)
                        else:
                            xt, _ = tdec(xt, saved_t.pop(-1), length_t)
                n_sources = len(m.sources)
                x = x.view(batch, n_sources, -1, n_freq, n_time) * std[:, None] + mean[:, None]
                xt = xt.view(batch, n_sources, -1, mix.shape[-1]) * stdt[:, None] + meant[:, None]
                return xt, x

        seg_len = int(net.segment * net.samplerate)
        mix_t = torch.zeros(1, 2, seg_len, dtype=torch.float32)
        mag_t = net._magnitude(net._spec(mix_t))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        torch.onnx.export(
            HTDemucsCore(net).eval(),
            (mix_t, mag_t),
            str(output_path),
            input_names=["mix", "mag"],
            output_names=["xt", "x"],
            opset_version=17,
            dynamo=False,
        )
        print(
            f"Exported {output_path} ({output_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s"
        )
    finally:
        F.glu = orig_glu


def export_clap(model_dir: Path, output_dir: Path) -> None:
    """Export CLAP text and audio projection towers as separate ONNX graphs."""
    import torch
    from torch import nn
    from transformers import ClapAudioModelWithProjection, ClapTextModelWithProjection

    torch.set_grad_enabled(False)
    output_dir.mkdir(parents=True, exist_ok=True)

    txt = ClapTextModelWithProjection.from_pretrained(str(model_dir), local_files_only=True, weights_only=True).eval()

    class WrapTxt(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.m = model

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).text_embeds

    torch.onnx.export(
        WrapTxt(txt).eval(),
        (torch.zeros(1, 75, dtype=torch.long), torch.ones(1, 75, dtype=torch.long)),
        str(output_dir / "clap_text.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["emb"],
        opset_version=17,
        dynamo=False,
    )
    del txt

    aud = ClapAudioModelWithProjection.from_pretrained(
        str(model_dir), local_files_only=True, weights_only=True
    ).eval()

    class WrapAud(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.m = model

        def forward(self, input_features):
            return self.m(input_features=input_features).audio_embeds

    torch.onnx.export(
        WrapAud(aud).eval(),
        (torch.zeros(1, 1, 1001, 64, dtype=torch.float32),),
        str(output_dir / "clap_audio.onnx"),
        input_names=["input_features"],
        output_names=["emb"],
        opset_version=17,
        dynamo=False,
    )


def export_sam2_full(
    weights_path: Path, output_dir: Path, *, model_name: str = "tiny", resolution: int = 1024
) -> None:
    """Export all four SAM 2.1 video-tracking ONNX subgraphs and ``constants.npz``.

    Supports ``model_name`` in ``{"tiny", "base_plus"}`` and ``resolution`` in ``{512, 1024}``.
    """
    import copy
    import types

    import numpy as np
    import sam2.modeling.sam.transformer as sam_tf
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    from torch import nn

    configs = {
        "tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
        "base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    }
    feat = resolution // 16
    tokens_n = feat * feat
    overrides = []
    if resolution == 512:
        overrides = [
            "++model.image_size=512",
            "++model.memory_attention.layer.self_attention.feat_sizes=[32,32]",
            "++model.memory_attention.layer.cross_attention.feat_sizes=[32,32]",
        ]

    torch.set_grad_enabled(False)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = build_sam2_video_predictor(
        configs[model_name],
        str(weights_path),
        device="cpu",
        hydra_overrides_extra=overrides,
        apply_postprocessing=False,
    ).eval()

    class ImageEncoderWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.enc = m.image_encoder
            self.conv_s0 = m.sam_mask_decoder.conv_s0
            self.conv_s1 = m.sam_mask_decoder.conv_s1

        def forward(self, img):
            fpn = self.enc(img.half())["backbone_fpn"]
            return self.conv_s0(fpn[0]).float(), self.conv_s1(fpn[1]).float(), fpn[2].float()

    dummy_img = torch.zeros(1, 3, resolution, resolution)
    pos2 = model.image_encoder(dummy_img)["vision_pos_enc"][2].flatten(2).permute(2, 0, 1)
    torch.onnx.export(
        ImageEncoderWrap(copy.deepcopy(model)).eval().half().cuda(),
        dummy_img.cuda(),
        str(output_dir / "image_encoder.onnx"),
        input_names=["img"],
        output_names=["f0", "f1", "f2"],
        opset_version=17,
        dynamo=False,
    )

    class MaskDecoderWrap(nn.Module):
        """Answer point, box and mask prompts with all four masks; the runtime selects one."""

        def __init__(self, m):
            super().__init__()
            self.m = m
            self.register_buffer("pe", m.sam_prompt_encoder.get_dense_pe())

        def forward(self, features, f0, f1, points, labels, mask, has_mask):
            m, prompts = self.m, self.m.sam_prompt_encoder
            sparse = prompts._embed_points(points, labels, pad=True)
            empty = prompts.no_mask_embed.weight.reshape(1, -1, 1, 1)
            dense = prompts._embed_masks(mask) * has_mask + empty * (1 - has_mask)
            masks, quality, tokens, score = m.sam_mask_decoder.predict_masks(
                image_embeddings=features, image_pe=self.pe, sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense, repeat_image=False, high_res_features=[f0, f1])
            return masks, quality, m.obj_ptr_proj(tokens), score

    f0_d = torch.zeros(1, 32, feat * 4, feat * 4)
    f1_d = torch.zeros(1, 64, feat * 2, feat * 2)
    pf_d = torch.zeros(1, 256, feat, feat)
    torch.onnx.export(
        MaskDecoderWrap(model).eval(),
        (pf_d, f0_d, f1_d, torch.zeros(1, 3, 2), torch.tensor([[2.0, 3.0, 1.0]]),
         torch.zeros(1, 1, feat * 4, feat * 4), torch.zeros(1)),
        str(output_dir / "mask_decoder.onnx"),
        input_names=["features", "f0", "f1", "points", "labels", "mask", "has_mask"],
        output_names=["masks", "quality", "pointers", "score"],
        dynamic_axes={"points": {1: "prompts"}, "labels": {1: "prompts"}},
        opset_version=17,
        dynamo=False,
    )

    class MemoryEncoderWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.me = m.memory_encoder

        def forward(self, pix_feat, mask_for_mem):
            out = self.me(pix_feat, mask_for_mem, skip_mask_sigmoid=True)
            return out["vision_features"], out["vision_pos_enc"][0]

    mem_pos_const = model.memory_encoder(
        pf_d, torch.zeros(1, 1, resolution, resolution), skip_mask_sigmoid=True
    )["vision_pos_enc"][0]
    torch.onnx.export(
        MemoryEncoderWrap(model).eval(),
        (pf_d, torch.zeros(1, 1, resolution, resolution)),
        str(output_dir / "memory_encoder.onnx"),
        input_names=["pix_feat", "mask_for_mem"],
        output_names=["maskmem_features", "maskmem_pos_enc"],
        opset_version=17,
        dynamo=False,
    )

    # Replace complex RoPE rotation with real cos/sin arithmetic for ONNX opset 17 compatibility.
    for mod in model.memory_attention.modules():
        if isinstance(mod, sam_tf.RoPEAttention):
            fc = mod.freqs_cis
            mod.register_buffer("cos_buf", fc.real.detach().cpu().clone().float())
            mod.register_buffer("sin_buf", fc.imag.detach().cpu().clone().float())
            is_cross = bool(mod.rope_k_repeat)

            def make_fwd(cross: bool):
                def fwd(self, q, k, v, num_k_exclude_rope=0):
                    q = self._separate_heads(self.q_proj(q), self.num_heads)
                    k = self._separate_heads(self.k_proj(k), self.num_heads)
                    v = self._separate_heads(self.v_proj(v), self.num_heads)
                    cos, sin = self.cos_buf, self.sin_buf

                    def rot(x, c, s):
                        xr = x.reshape(*x.shape[:-1], -1, 2)
                        return torch.stack(
                            [xr[..., 0] * c - xr[..., 1] * s, xr[..., 0] * s + xr[..., 1] * c], dim=-1
                        ).reshape_as(x)

                    q = rot(q, cos, sin)
                    if cross:
                        n_rope = k.shape[-2] - num_k_exclude_rope
                        k_rope, k_tail = k[:, :, :n_rope], k[:, :, n_rope:]
                        rep = n_rope // cos.shape[-2]
                        cos_k = cos.unsqueeze(0).expand(rep, -1, -1).reshape(n_rope, -1)
                        sin_k = sin.unsqueeze(0).expand(rep, -1, -1).reshape(n_rope, -1)
                        k = torch.cat([rot(k_rope, cos_k, sin_k), k_tail], dim=-2)
                    else:
                        k = rot(k, cos, sin)
                    attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (q.shape[-1] ** -0.5), dim=-1)
                    return self.out_proj(self._recombine_heads(torch.matmul(attn, v)))

                return fwd

            mod.forward = types.MethodType(make_fwd(is_cross), mod)

    class MemoryAttentionWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.ma = m.memory_attention

        def forward(self, curr, curr_pos, memory, memory_pos, num_obj_ptr_tokens):
            out = self.ma(
                curr=curr.half(),
                curr_pos=curr_pos.half(),
                memory=memory.half(),
                memory_pos=memory_pos.half(),
                num_obj_ptr_tokens=num_obj_ptr_tokens,
            )
            return out.permute(1, 2, 0).reshape(1, 256, feat, feat).float()

    torch.onnx.export(
        MemoryAttentionWrap(copy.deepcopy(model)).eval().half().cuda(),
        (
            torch.zeros(tokens_n, 1, 256).cuda(),
            pos2.cuda(),
            torch.zeros(tokens_n * 2 + 4, 1, 64).cuda(),
            torch.zeros(tokens_n * 2 + 4, 1, 64).cuda(),
            torch.tensor(4, dtype=torch.int64),
        ),
        str(output_dir / "memory_attention.onnx"),
        input_names=["curr", "curr_pos", "memory", "memory_pos", "num_obj_ptr_tokens"],
        output_names=["pix_feat_with_mem"],
        dynamic_axes={"memory": {0: "mem_len"}, "memory_pos": {0: "mem_len"}},
        opset_version=17,
        dynamo=False,
    )
    np.savez(
        output_dir / "constants.npz",
        vision_pos_enc_2=pos2.numpy().astype(np.float32),
        maskmem_pos_enc=mem_pos_const.flatten(2).permute(2, 0, 1).numpy().astype(np.float32),
        maskmem_tpos_enc=model.maskmem_tpos_enc.detach().numpy().astype(np.float32),
        no_mem_embed=model.no_mem_embed.detach().numpy().astype(np.float32),
        no_mem_pos_enc=model.no_mem_pos_enc.detach().numpy().astype(np.float32),
        no_obj_embed_spatial=model.no_obj_embed_spatial.detach().numpy().astype(np.float32),
        no_obj_ptr=model.no_obj_ptr.detach().numpy().astype(np.float32),
        obj_ptr_tpos_weight=model.obj_ptr_tpos_proj.weight.detach().numpy().astype(np.float32),
        obj_ptr_tpos_bias=model.obj_ptr_tpos_proj.bias.detach().numpy().astype(np.float32),
        mask_downsample_weight=model.mask_downsample.weight.detach().numpy().astype(np.float32),
        mask_downsample_bias=model.mask_downsample.bias.detach().numpy().astype(np.float32),
        image_size=np.array(resolution),
        sigmoid_scale=np.array(model.sigmoid_scale_for_mem_enc, dtype=np.float32),
        sigmoid_bias=np.array(model.sigmoid_bias_for_mem_enc, dtype=np.float32),
    )


def write_manifest(root: Path, output_path: Path) -> None:
    """Write `clipflow/setup/onnx_models.json`, keeping its repository and revision."""
    import hashlib
    import json

    files = {}
    for item in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".onnx", ".npz", ".json", ".txt")):
        if item.resolve() == output_path.resolve():
            continue
        digest = hashlib.sha256()
        with item.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        rel = item.relative_to(root).as_posix()
        files[rel] = {"bytes": item.stat().st_size, "sha256": digest.hexdigest()}
    known = json.loads(output_path.read_text(encoding="utf-8")) if output_path.is_file() else {}
    data = dict(repository=known.get("repository", ""), revision=known.get("revision", ""), files=files)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {output_path} ({len(files)} files)")


def tidy(*paths: Path) -> None:
    """Make exported graphs open faster and store every tensor once."""
    from export_onnx_picture import fold_constants, share_weights

    for path in paths:
        fold_constants(path)
        share_weights(path)
        print(f"{path.name}: {path.stat().st_size / 2**20:.1f} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ClipFlow PyTorch checkpoints to ONNX.")
    sub = parser.add_subparsers(dest="model", required=True)

    p_bandit = sub.add_parser("bandit")
    p_bandit.add_argument("--weights", type=Path, required=True)
    p_bandit.add_argument("--output", type=Path, required=True)

    p_htd = sub.add_parser("htdemucs")
    p_htd.add_argument("--output", type=Path, required=True)

    p_clap = sub.add_parser("clap")
    p_clap.add_argument("--model-dir", type=Path, required=True)
    p_clap.add_argument("--output-dir", type=Path, required=True)

    p_sam = sub.add_parser("sam2")
    p_sam.add_argument("--weights", type=Path, required=True)
    p_sam.add_argument("--output-dir", type=Path, required=True)
    p_sam.add_argument("--model", dest="sam_model", choices=("tiny", "base_plus"), default="tiny")
    p_sam.add_argument("--size", type=int, choices=(512, 1024), default=1024)

    p_man = sub.add_parser("manifest")
    p_man.add_argument("--root", type=Path, required=True)
    p_man.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.model == "bandit":
        export_bandit_plus(args.weights, args.output)
        tidy(args.output)
    elif args.model == "htdemucs":
        export_htdemucs(args.output)
        tidy(args.output)
    elif args.model == "clap":
        export_clap(args.model_dir, args.output_dir)
        tidy(*args.output_dir.glob("clap_*.onnx"))
    elif args.model == "sam2":
        export_sam2_full(args.weights, args.output_dir, model_name=args.sam_model, resolution=args.size)
        tidy(*args.output_dir.glob("*.onnx"))
    elif args.model == "manifest":
        write_manifest(args.root, args.output)


if __name__ == "__main__":
    main()
