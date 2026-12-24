"""Memory-bounded streamed reference forward and greedy generation for Wave 7 checkpoints (and legacy mul1 packs).

Replaces tools/wave7/reader_fwd.py, which materialized all 256 expert pairs per layer (32 GiB BF16 at Ergo scale).
  * one layer at a time; natives read per tensor; previous layer references dropped before the next layer;
  * attention and dense/shared projections decoded one tensor at a time (<= 0.5 GiB BF16 for the L0 dense pair);
  * sparse layers ROUTE FIRST, then decode only experts that received tokens, one (up, down) pair at a time, in the
    builder's expert order (0..E-1) with the builder's per-expert accumulation, releasing each pair immediately;
  * logits only for the rows asked for ("last" for generation), chunked over rows;
  * decode modes:  "canonical_gpu"           tools/wave7b/codec.reconstruct on the GPU (exact-dyadic-fp64-v1)
                   "portable_cpu_decode"     tools/wave7b/reader_np.decode on the CPU (numpy), forward on the GPU
                   (both are bit-identical by construction; the forward itself always runs on one CUDA device)
  * optional hooks(layer, stage, payload) for tracing; per-layer peak CUDA memory recorded.
Layer math is the builder's own (tools/wave7b/ergoq_w7.py) after set_arch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import codebooks as CB  # noqa: E402
import codec as C  # noqa: E402
import ergoq_w7 as WK  # noqa: E402
import reader_np as RN  # noqa: E402

MODES = ("canonical_gpu", "portable_cpu_decode")


class Checkpoint:
    """A Wave 7 checkpoint directory, or a legacy mul1 composite (layer_dir(l) -> directory, top file)."""

    def __init__(self, path: Path, allow_legacy: bool = False, layer_dirs: dict | None = None, top: Path | None = None):
        self.path = Path(path)
        try:
            cc = RN.checkpoint_codec(self.path)
            self.codebook, self.legacy = cc["codebook"], False
        except (RN.FormatError, FileNotFoundError, KeyError):
            if not allow_legacy:
                raise
            qc = json.loads((self.path / "config.json").read_text(encoding="utf-8")).get("quantization_config", {})
            if qc.get("codebook", "mul1") != "mul1":
                raise RN.FormatError("legacy mode only accepts mul1 checkpoints")
            self.codebook, self.legacy = RN.MUL1_NAME, True
        self.layer_dirs = layer_dirs or {}
        self.top = Path(top) if top else self.path / "top.safetensors"

    def layer_file(self, l: int) -> Path:
        return Path(self.layer_dirs.get(l, self.path)) / f"layer-{l:03d}.safetensors"


class Decoder:
    def __init__(self, ck: Checkpoint, mode: str, custom: Callable | None = None):
        if mode not in MODES and custom is None:
            raise ValueError(f"mode must be one of {MODES}")
        self.ck, self.mode, self.custom = ck, mode, custom
        self.luts: dict = {}
        self.decoded = 0

    def io(self, sf_pt, sf_np, name: str) -> torch.Tensor:
        """(in, out) BF16 on the GPU, decoded through the tensor's own marker (must equal the checkpoint codebook)."""
        self.decoded += 1
        if self.custom is not None:
            return self.custom(sf_pt, sf_np, name)
        if self.mode == "portable_cpu_decode":
            w = RN.decode(RN.read_group(sf_np, name), self.ck.codebook)
            return torch.from_numpy(w).to(WK.DEV).to(WK.BF16)
        keys = sf_pt.keys()
        grp = {s: sf_pt.get_tensor(f"{name}.{s}").to(WK.DEV) for s in ("trellis", "suh", "svh", "mul1", "cptc") if f"{name}.{s}" in keys}
        cb, K = C.identify(grp)
        if cb != self.ck.codebook:
            raise C.CodecError(f"{name}: {cb} tensor in a {self.ck.codebook} checkpoint")
        if K not in self.luts:
            self.luts[K] = CB.lut(cb, K, WK.DEV)
        return C.reconstruct(grp, self.luts[K], WK.DEV, out_dtype=torch.float32).to(WK.BF16)


def _hook(hooks, l, stage, **kw):
    if hooks is not None:
        hooks(l, stage, kw)


@torch.inference_mode()
def forward(ck: Checkpoint, ids_list: list[np.ndarray], mode: str = "canonical_gpu", arch: str = "mini", logits: str = "all",
            hooks: Callable | None = None, layers: range | None = None, h_in: list[torch.Tensor] | None = None,
            decoder: Decoder | None = None, logit_chunk: int = 4096) -> dict:
    """Returns {"hidden": [T,H] fp32 per row (cpu), "logits": per row (cpu; all rows or last), "peak_gib": per layer, ...}."""
    WK.set_arch(arch)
    dec = decoder or Decoder(ck, mode)
    rope = WK.RopeCache(WK.DEV)
    layers = layers if layers is not None else range(WK.N_LAYERS)
    if h_in is None:
        with safe_open(str(ck.top), framework="pt", device="cpu") as tf:
            sl = tf.get_slice("tok_embeddings.weight")
            hs = [torch.stack([sl[int(t):int(t) + 1][0] for t in ids]).float().to(WK.DEV).unsqueeze(0) for ids in ids_list]
    else:
        hs = [h.to(WK.DEV).float().unsqueeze(0) for h in h_in]
    peaks = []
    experts_decoded = []
    for l in layers:
        torch.cuda.reset_peak_memory_stats()
        p = f"layers.{l}."
        fn = str(ck.layer_file(l))
        with safe_open(fn, framework="pt", device="cpu") as sf, safe_open(fn, framework="np") as sfn:
            g = lambda k: sf.get_tensor(p + k).to(WK.DEV).float()  # noqa: E731
            w_in, w_pa, w_pf, w_pff = g("attention_norm.weight"), g("post_attention_norm.weight"), g("ffn_norm.weight"), g("post_ffn_norm.weight")
            w_arg, w_frg = g("post_attention_residual.scale"), g("post_ffn_residual.scale")
            w_qn, w_kn = g("attention.q_norm.weight"), g("attention.k_norm.weight")
            w_qkv = dec.io(sf, sfn, p + "attention.wqkv").T.contiguous()
            w_o = dec.io(sf, sfn, p + "attention.wo").T.contiguous()
            sliding = ((l + 1) % 4) != 0
            hs = [WK.attention_forward(h, w_in, w_qkv, w_o, w_qn, w_kn, w_pa, w_arg, sliding, rope) for h in hs]
            del w_qkv, w_o
            _hook(hooks, l, "post_attention", hidden=hs)
            if l == 0:
                w_up = dec.io(sf, sfn, p + "feed_forward.up").T.contiguous()
                w_dn = dec.io(sf, sfn, p + "feed_forward.down").T.contiguous()
                out = []
                for h in hs:
                    x = WK.rms_norm(h, w_pf).to(WK.BF16)
                    y = F.linear(WK.relu2(F.linear(x, w_up)), w_dn)
                    out.append(WK.residual_gate(WK.rms_norm(y.float(), w_pff), h, w_frg))
                hs = out
                del w_up, w_dn
                experts_decoded.append(0)
            else:
                gate_w = g("feed_forward.gate_kernel").T.contiguous()
                rb = g("feed_forward.router_bias")
                en = g("feed_forward.expert_output_norm.scale")
                sn = g("feed_forward.shared_expert_output_norm.scale")
                xs, routes = [], []
                for h in hs:  # route first
                    x = WK.rms_norm(h[0], w_pf).to(WK.BF16)
                    w_, i_ = WK.router_forward(x, gate_w, rb)
                    xs.append(x)
                    routes.append((w_, i_))
                _hook(hooks, l, "routes", routes=routes, xs=xs, gate_w=gate_w, bias=rb)
                used = sorted(set(torch.cat([r[1].reshape(-1) for r in routes]).tolist()))
                accs = [torch.zeros((x.shape[0], WK.H_DIM), dtype=torch.float32, device=WK.DEV) for x in xs]
                for e in used:  # builder order; one decoded pair resident at a time
                    up = dec.io(sf, sfn, f"{p}feed_forward.up_proj.{e}")
                    dn = dec.io(sf, sfn, f"{p}feed_forward.down_proj.{e}")
                    for x, (w_, i_), acc in zip(xs, routes, accs):
                        sel = (i_ == e)
                        rows = sel.any(1).nonzero().squeeze(1)
                        if rows.numel() == 0:
                            continue
                        we = (w_ * sel).sum(1)[rows]
                        y = (WK.relu2(x[rows] @ up) @ dn).float()
                        y = F.rms_norm(y, (WK.H_DIM,), eps=WK.RMS_EPS) * en[e]
                        acc.index_add_(0, rows, y.to(WK.BF16).float() * we.unsqueeze(1))
                    del up, dn
                experts_decoded.append(len(used))
                sh_up = dec.io(sf, sfn, p + "feed_forward.shared_up_proj").T.contiguous()
                sh_dn = dec.io(sf, sfn, p + "feed_forward.shared_down_proj").T.contiguous()
                out = []
                for h, x, acc in zip(hs, xs, accs):
                    sh = WK.rms_norm(F.linear(WK.relu2(F.linear(x, sh_up)), sh_dn), sn)
                    ym = acc.to(WK.BF16) + sh
                    out.append(WK.residual_gate(WK.rms_norm(ym.float(), w_pff), h[0], w_frg).unsqueeze(0))
                hs = out
                del sh_up, sh_dn, xs, accs, routes, gate_w, rb, en, sn
            _hook(hooks, l, "post_layer", hidden=hs)
        rope._cache.clear()
        torch.cuda.empty_cache()
        peaks.append(round(torch.cuda.max_memory_allocated() / 2**30, 3))
    res = {"hidden": [h[0].float().cpu() for h in hs], "peak_gib": peaks, "experts_decoded": experts_decoded}
    if logits != "none" and (layers.stop >= WK.N_LAYERS):
        with safe_open(str(ck.top), framework="pt", device="cpu") as tf:
            nw = tf.get_tensor("norm.weight").to(WK.DEV).float()
            head = tf.get_tensor("output.weight")
        outs = []
        for h in hs:
            rows = h[0][-1:] if logits == "last" else h[0]
            hn = WK.rms_norm(rows.float(), nw).to(WK.BF16)
            parts = []
            for c0 in range(0, head.shape[0], 65536):  # head streamed in vocab chunks (bounded resident head)
                hc = head[c0:c0 + 65536].to(WK.DEV)
                parts.append(torch.cat([torch.mm(hn[r:r + logit_chunk], hc.T, out_dtype=torch.float32) for r in range(0, hn.shape[0], logit_chunk)]).cpu())
                del hc
            outs.append(torch.cat(parts, dim=1))
        res["logits"] = outs
        del head
    torch.cuda.empty_cache()
    return res


def greedy(ck: Checkpoint, prompt: np.ndarray, steps: int, mode: str = "canonical_gpu", arch: str = "mini", decoder: Decoder | None = None,
           record_margins: bool = True) -> dict:
    ids = [int(t) for t in prompt]
    margins, peaks = [], []
    for _ in range(steps):
        r = forward(ck, [np.asarray(ids)], mode, arch, logits="last", decoder=decoder)
        lg = r["logits"][0][-1]
        top2 = torch.topk(lg, 2)
        margins.append(float(top2.values[0] - top2.values[1]))
        peaks.append(max(r["peak_gib"]))
        ids.append(int(top2.indices[0]))
    return {"tokens": ids[len(prompt):], "top1_margins": margins, "peak_gib": max(peaks)}
