#!/usr/bin/env python3
"""eval_w7: codec-aware streamed dev evaluator for Wave 7 checkpoints (mul1 and CPTC).

VERSIONED COPY of tools/eval_pack_v3_dev.py (frozen SHA-256 f92155e7b59b58162819fc6af0029147ad6e2ba293c3cc615d1fb7f7be225a1a); the original is not modified.
W7 changes: every quantized tensor is decoded through the codec named by its own marker (mul1 multiplier or
versioned CPTC tag), which must agree with the checkpoint's config/codec.json; missing, contradictory or unknown
markers abort. Decode arithmetic is FP32 LUT reconstruction (tools/wave7b/codec.reconstruct) cast to BF16 for both
codebooks. A quantized head is refused (Wave 7 uses the exact BF16 head). Scoring code is unchanged.

Original header follows.

Evaluate ANY local EXL3 (ergoq-1 / mul1) checkpoint on v3_supplement/dev against the BF16 teacher.

Computes Claude §5 masked metrics with ZERO shared-tensor bias:
  - Exact KL(BF16_teacher || pack), top-1 disagreement vs BF16, NLL, top-1 accuracy
  - Slices: assistant_all, assistant_prose, tool_call_span (<ctrl3>..<ctrl4>), reasoning_span (<ctrl1>..<ctrl2>)
  - Position bands: 0-2K, 2-4K, 4-8K, 8-16K, 16-32K
  - Per-layer router drift vs BF16 teacher: top-8 overlap, top-1 match, sigmoid-routing KL (all & assistant tokens)
  - Per-family summary array (`family_metrics.npz`) for paired bootstrap CIs across arms!

Run in `venvs/ergo-route`:
  .\\venvs\\ergo-route\\Scripts\\python.exe -u tools\\eval_pack_v3_dev.py --pack models\\Ergo-EXL3-3.25bpw-HawkBearPig --out runs\\v3-dev-eval\\hbp-3.25
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]  # W7: one level deeper than the original
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/ergo_pipeline_v2"))

from bf16_teacher_v3_dev import POS_EDGES, POS_NAMES, REF_TOP_HEAD_PATH, router_forward_with_logits  # noqa: E402
from ergoq_stream import (  # noqa: E402
    BF16,
    DEV,
    H_DIM,
    N_EXPERTS,
    N_LAYERS,
    RMS_EPS,
    TOP_K,
    RopeCache,
    StateMemmap,
    attention_forward,
    log,
    relu2,
    residual_gate,
    rms_norm,
)
from exl3_mul1 import reconstruct  # noqa: E402  (kept for reference; never used to decode W7 tensors)

# W7: codec dispatch
sys.path.insert(0, str(ROOT / "tools/wave7b"))
import codebooks as W7CB  # noqa: E402
import codec as W7C  # noqa: E402

W7_EXPECT: dict[str, Any] = {"codebook": None}
_W7_LUT: dict[tuple[str, int], torch.Tensor] = {}


def w7_configure(pack_dir: Path, allow_legacy_mul1: bool) -> str:
    """Read the checkpoint's declared codec; returns the codebook every tensor must carry."""
    cfg = json.loads((pack_dir / "config.json").read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config", {})
    layout = qc.get("layout")
    if layout == f"{W7C.FORMAT}-{W7C.FORMAT_VERSION}":
        cb = qc["codebook"]
        cj = json.loads((pack_dir / "codec.json").read_text(encoding="utf-8"))
        if cj != qc.get("codec") or cj.get("codebook") != cb:
            raise W7C.CodecError("codec.json disagrees with config.json quantization_config.codec")
        for K, d in cj["rates"].items():
            if d != W7CB.descriptor(cb, int(K)):
                raise W7C.CodecError(f"codec descriptor for K={K} does not match the registered {cb} codebook")
        if qc.get("head_format") != "bf16_exact":
            raise W7C.CodecError("Wave 7 checkpoints must carry the exact BF16 head")
    elif allow_legacy_mul1 and qc.get("codebook") == "mul1":
        cb = W7CB.MUL1_NAME
    else:
        raise W7C.CodecError(f"unsupported checkpoint layout {layout!r} (pass --allow-legacy-mul1 only for legacy mul1 packs)")
    W7_EXPECT["codebook"] = cb
    return cb


def _w7_group(sf: Any, name: str) -> dict[str, torch.Tensor]:
    keys = set(sf.keys())
    grp = {s: sf.get_tensor(f"{name}.{s}").to(DEV) for s in ("trellis", "suh", "svh", "mul1", "cptc") if f"{name}.{s}" in keys}
    extra = {k for k in keys if k.startswith(name + ".") and k[len(name) + 1:] not in ("trellis", "suh", "svh", "mul1", "cptc")
             and "." not in k[len(name) + 1:]}
    if extra:
        raise W7C.CodecError(f"{name}: unknown codec fields {sorted(extra)}")
    return grp


def w7_decode_io(sf: Any, name: str) -> torch.Tensor:
    grp = _w7_group(sf, name)
    cb, K = W7C.identify(grp)
    if cb != W7_EXPECT["codebook"]:
        raise W7C.CodecError(f"{name}: tensor codebook {cb} != checkpoint codebook {W7_EXPECT['codebook']}")
    key = (cb, K)
    if key not in _W7_LUT:
        _W7_LUT[key] = W7CB.lut(cb, K, DEV)
    return W7C.reconstruct(grp, _W7_LUT[key], DEV, out_dtype=torch.float32).to(BF16)


def recon_t(sf: Any, name: str) -> torch.Tensor:
    """EXL3 tensor -> [out, in] BF16 on GPU (for F.linear)."""
    return w7_decode_io(sf, name).T.contiguous()  # W7


def recon_io(sf: Any, name: str) -> torch.Tensor:
    """EXL3 tensor -> [in, out] BF16 on GPU (for x @ w)."""
    return w7_decode_io(sf, name)  # W7


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description="Score an EXL3 ergoq-1 checkpoint against BF16 teacher on v3/dev.")
    ap.add_argument("--pack", type=str, required=True, help="Checkpoint directory with layer-000..063.safetensors + top.safetensors.")
    ap.add_argument("--override-dir", type=str, default=None, help="Optional splice override dir for layers in [override-start, override-end].")
    ap.add_argument("--override-start", type=int, default=0, help="First layer index inclusive to load from --override-dir.")
    ap.add_argument("--override-end", type=int, default=-1, help="Last layer index inclusive to load from --override-dir.")
    ap.add_argument("--teacher", type=str, default="C:/AI-models/ergo-bf16-teacher-v3-dev")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--tmp-dir", type=str, default=None, help="Optional fast NVMe directory for temporary tmp_s_{0,1}.f32 state files.")
    ap.add_argument("--vram-frac", type=float, default=0.85)
    ap.add_argument("--save-hidden", action="store_true", help="Keep final_hidden.safetensors for future pairwise comparisons.")
    ap.add_argument("--top", type=str, default=None,
                    help="File with the final norm.weight + head (default <pack>/top.safetensors). The head may be EXL3 "
                         "(output.trellis/suh/svh) or a plain output.weight [V, H] (e.g. an exact BF16 head).")
    ap.add_argument("--emb", type=str, default=None, help="File with tok_embeddings.weight (default: the --top file).")
    ap.add_argument("--stream-repo", type=str, default=None,
                    help="Stream layer-NNN.safetensors from this public HF repo into --pack: download ahead, delete after use.")
    ap.add_argument("--stream-rev", type=str, default=None, help="Pinned revision for --stream-repo.")
    ap.add_argument("--stream-sums", type=str, default=None, help="SHA256SUMS of the streamed repo (each layer is verified).")
    ap.add_argument("--stream-ahead", type=int, default=3, help="Layers downloaded ahead of the one being evaluated.")
    ap.add_argument("--stream-workers", type=int, default=8, help="Parallel ranged requests per layer file.")
    ap.add_argument("--keep-stream", action="store_true", help="Do not delete streamed layer files after use.")
    ap.add_argument("--allow-legacy-mul1", action="store_true", help="W7: accept a legacy ergoq-1 mul1 pack (markers still required).")
    args = ap.parse_args()

    pack_dir = Path(args.pack)
    log(f"W7 codec: {w7_configure(Path(args.override_dir) if args.override_dir else pack_dir, args.allow_legacy_mul1)}")
    top_path = Path(args.top) if args.top else pack_dir / "top.safetensors"
    emb_path = Path(args.emb) if args.emb else top_path
    override_dir = Path(args.override_dir) if args.override_dir else None
    teacher_dir = Path(args.teacher)
    out_dir = Path(args.out)
    tmp_dir = Path(args.tmp_dir) if args.tmp_dir else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    torch.backends.cuda.matmul.allow_tf32 = False

    panel_doc = json.loads((teacher_dir / "panel.json").read_text(encoding="utf-8"))
    panel = panel_doc["rows"]
    N = int(panel_doc["N"])
    flat_ids = np.load(teacher_dir / "ids.npy")
    flat_flags = np.load(teacher_dir / "flags.npy")
    asst_mask = flat_flags > 0
    ov_tag = f" + override {override_dir.name}[L{args.override_start:02d}..L{args.override_end:02d}]" if (override_dir is not None and args.override_end >= args.override_start) else ""
    log(f"Evaluating {pack_dir.name}{ov_tag} on {len(panel)} rows ({N:,} tok) vs {teacher_dir.name}")

    # Optional layer streaming from a pinned HF revision (verified by SHA-256, deleted after use)
    stream_pool = None
    stream_futs: dict[int, Any] = {}
    if args.stream_repo:
        from concurrent.futures import ThreadPoolExecutor

        from hf_ranged_get import fetch

        assert args.stream_rev, "--stream-rev is required with --stream-repo"
        stream_sums: dict[str, str] = {}
        if args.stream_sums:
            for line in Path(args.stream_sums).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    h_, fn_ = line.split(None, 1)
                    stream_sums[fn_.strip().lstrip("*")] = h_
        pack_dir.mkdir(parents=True, exist_ok=True)
        stream_pool = ThreadPoolExecutor(max(1, args.stream_ahead))

        def get_layer(i: int) -> Path:
            fn = f"layer-{i:03d}.safetensors"
            return fetch(args.stream_repo, args.stream_rev, fn, pack_dir, workers=args.stream_workers, sha256=stream_sums.get(fn))

        for i in range(min(args.stream_ahead, N_LAYERS)):
            stream_futs[i] = stream_pool.submit(get_layer, i)
        log(f"Streaming layers from {args.stream_repo}@{args.stream_rev[:12]} into {pack_dir} ({args.stream_ahead} ahead)")

    states = [StateMemmap(tmp_dir / f"tmp_s_{k}.f32", N) for k in (0, 1)]
    with safe_open(str(emb_path), framework="pt", device="cpu") as f:
        emb_slice = f.get_slice("tok_embeddings.weight")
        uniq, inv = np.unique(flat_ids, return_inverse=True)
        rows_emb = np.empty((len(uniq), H_DIM), dtype=np.float32)
        for j, tid in enumerate(uniq.tolist()):
            rows_emb[j] = emb_slice[tid].float().numpy()
        states[0].mm[:] = rows_emb[inv]
    states[0].flush()

    rope = RopeCache(DEV)
    router_drift: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for idx in range(N_LAYERS):
        t0 = time.perf_counter()
        st_in = states[idx % 2]
        st_out = states[(idx + 1) % 2]
        p = f"layers.{idx}."
        sparse = idx >= 1
        is_sliding = ((idx + 1) % 4) != 0

        layer_dir = override_dir if (override_dir is not None and args.override_start <= idx <= args.override_end) else pack_dir
        streamed = stream_pool is not None and layer_dir == pack_dir
        if stream_pool is not None:
            if idx in stream_futs:
                stream_futs.pop(idx).result()
            nxt = idx + args.stream_ahead
            if nxt < N_LAYERS:
                stream_futs[nxt] = stream_pool.submit(get_layer, nxt)
        with safe_open(str(layer_dir / f"layer-{idx:03d}.safetensors"), framework="pt", device="cpu") as sf:
            g = lambda k: sf.get_tensor(p + k).to(DEV)
            w_in_ln = g("attention_norm.weight").float()
            w_post_attn_ln = g("post_attention_norm.weight").float()
            w_pre_ffn_ln = g("ffn_norm.weight").float()
            w_post_ffn_ln = g("post_ffn_norm.weight").float()
            w_attn_rg = g("post_attention_residual.scale").float()
            w_ffn_rg = g("post_ffn_residual.scale").float()
            w_qn = g("attention.q_norm.weight").float()
            w_kn = g("attention.k_norm.weight").float()
            w_qkv = recon_t(sf, p + "attention.wqkv")
            w_o = recon_t(sf, p + "attention.wo")

            for r in panel:
                a, b = r["offset"], r["offset"] + r["length"]
                h_row = torch.from_numpy(np.array(st_in.mm[a:b])).to(DEV).unsqueeze(0)
                h_mid = attention_forward(
                    h_row, w_in_ln, w_qkv, w_o, w_qn, w_kn, w_post_attn_ln, w_attn_rg, is_sliding, rope
                )
                st_out.mm[a:b] = h_mid.squeeze(0).cpu().numpy()
            st_out.flush()
            del w_qkv, w_o, w_in_ln, w_post_attn_ln, w_attn_rg, w_qn, w_kn
            torch.cuda.empty_cache()

            if not sparse:
                w_up = recon_t(sf, p + "feed_forward.up")
                w_dn = recon_t(sf, p + "feed_forward.down")
                for a in range(0, N, 8192):
                    b = min(N, a + 8192)
                    hb = torch.from_numpy(np.array(st_out.mm[a:b])).to(DEV)
                    xb = rms_norm(hb, w_pre_ffn_ln).to(BF16)
                    yb = F.linear(relu2(F.linear(xb, w_up)), w_dn)
                    yn = rms_norm(yb.float(), w_post_ffn_ln)
                    st_out.mm[a:b] = residual_gate(yn, hb, w_ffn_rg).cpu().numpy()
                st_out.flush()
                del w_up, w_dn
            else:
                gate_w = g("feed_forward.gate_kernel").T.contiguous().float()
                router_bias = g("feed_forward.router_bias").float()
                exp_norm_w = g("feed_forward.expert_output_norm.scale").float()
                sh_norm_w = g("feed_forward.shared_expert_output_norm.scale").float()
                sh_up = recon_t(sf, p + "feed_forward.shared_up_proj")
                sh_dn = recon_t(sf, p + "feed_forward.shared_down_proj")

                X_gpu = torch.empty((N, H_DIM), dtype=BF16, device=DEV)
                all_logits = torch.empty((N, N_EXPERTS), dtype=BF16, device="cpu")
                all_idx = torch.empty((N, TOP_K), dtype=torch.uint8, device="cpu")
                all_w = torch.empty((N, TOP_K), dtype=torch.float32, device="cpu")

                for a in range(0, N, 16384):
                    b = min(N, a + 16384)
                    hb = torch.from_numpy(np.array(st_out.mm[a:b])).to(DEV)
                    xb = rms_norm(hb, w_pre_ffn_ln).to(BF16)
                    X_gpu[a:b].copy_(xb)
                    lg, ww, ii = router_forward_with_logits(xb, gate_w, router_bias)
                    all_logits[a:b].copy_(lg.cpu())
                    all_idx[a:b].copy_(ii.to(torch.uint8).cpu())
                    all_w[a:b].copy_(ww.cpu())

                # Compare router against BF16 teacher
                t_r_path = teacher_dir / "router" / f"layer-{idx:02d}.safetensors"
                if t_r_path.exists():
                    with safe_open(str(t_r_path), framework="pt", device="cpu") as trf:
                        t_idx = trf.get_tensor("idx")      # [N, 8] U8
                        t_lg = trf.get_tensor("logits")    # [N, 256] BF16
                    ov = (all_idx[:, :, None] == t_idx[:, None, :]).any(-1).float().mean(-1).numpy()
                    # Router distribution KL over normalized sigmoid scores (chunked on GPU)
                    kl_r = np.empty(N, dtype=np.float32)
                    for a in range(0, N, 16384):
                        b = min(N, a + 16384)
                        pt = t_lg[a:b].to(DEV, dtype=torch.float32).sigmoid()
                        pt = pt / pt.sum(-1, keepdim=True).clamp(min=1e-12)
                        pq = all_logits[a:b].to(DEV, dtype=torch.float32).sigmoid()
                        pq = pq / pq.sum(-1, keepdim=True).clamp(min=1e-12)
                        kl_r[a:b] = (pt * (pt.clamp(min=1e-12).log() - pq.clamp(min=1e-12).log())).sum(-1).cpu().numpy()
                    router_drift.append({
                        "layer": idx,
                        "top8_overlap_all": round(float(ov.mean()), 6),
                        "top8_overlap_asst": round(float(ov[asst_mask].mean()), 6),
                        "router_kl_all": round(float(kl_r.mean()), 6),
                        "router_kl_asst": round(float(kl_r[asst_mask].mean()), 6),
                    })
                    del t_idx, t_lg

                flat_e = all_idx.reshape(-1).long()
                tok_ids = torch.arange(N, dtype=torch.int64).repeat_interleave(TOP_K)
                order = torch.argsort(flat_e, stable=True)
                counts = torch.bincount(flat_e, minlength=N_EXPERTS)
                starts = torch.cumsum(counts, 0) - counts
                tok_s = tok_ids[order].to(DEV)
                w_s = all_w.reshape(-1)[order].to(DEV)

                moe_acc = torch.zeros((N, H_DIM), dtype=torch.float32, device=DEV)
                for e in range(N_EXPERTS):
                    c = int(counts[e])
                    if c == 0:
                        continue
                    s = int(starts[e])
                    r_e = tok_s[s : s + c]
                    w_e = w_s[s : s + c]
                    up_bf = recon_io(sf, f"{p}feed_forward.up_proj.{e}")
                    dn_bf = recon_io(sf, f"{p}feed_forward.down_proj.{e}")
                    sc_e = exp_norm_w[e]
                    for i0 in range(0, c, 16384):
                        r_sl = r_e[i0 : i0 + 16384]
                        w_sl = w_e[i0 : i0 + 16384]
                        y = (relu2(X_gpu[r_sl] @ up_bf) @ dn_bf).float()
                        y = F.rms_norm(y, (H_DIM,), eps=RMS_EPS) * sc_e
                        moe_acc.index_add_(0, r_sl, y.to(BF16).float() * w_sl.unsqueeze(1))
                    del up_bf, dn_bf

                for a in range(0, N, 8192):
                    b = min(N, a + 8192)
                    hb = torch.from_numpy(np.array(st_out.mm[a:b])).to(DEV)
                    sh_out = rms_norm(F.linear(relu2(F.linear(X_gpu[a:b], sh_up)), sh_dn), sh_norm_w)
                    y_moe = moe_acc[a:b].to(BF16) + sh_out
                    y_norm = rms_norm(y_moe.float(), w_post_ffn_ln)
                    res = residual_gate(y_norm, hb, w_ffn_rg)
                    assert torch.isfinite(res).all(), f"Non-finite at layer {idx}"
                    st_out.mm[a:b] = res.cpu().numpy()
                st_out.flush()
                del X_gpu, moe_acc, tok_s, w_s, all_logits, all_idx, all_w, sh_up, sh_dn, gate_w, router_bias, exp_norm_w, sh_norm_w

        if streamed and not args.keep_stream:
            (layer_dir / f"layer-{idx:03d}.safetensors").unlink(missing_ok=True)
        rope._cache.clear()
        torch.cuda.empty_cache()
        if idx % 8 == 0 or idx == N_LAYERS - 1:
            log(f"Eval L{idx:02d}/63 done ({time.perf_counter() - t0:.1f}s, elapsed {(time.perf_counter() - t_all) / 60:.1f}m)")

    # Final scoring vs exact BF16 teacher
    final_mm = states[N_LAYERS % 2].mm
    if args.save_hidden:
        save_file({"hidden": torch.from_numpy(np.array(final_mm, copy=True))}, str(out_dir / "final_hidden.safetensors"))

    top_head_path = (teacher_dir / "top_head.safetensors") if (teacher_dir / "top_head.safetensors").exists() else REF_TOP_HEAD_PATH
    with safe_open(str(top_head_path), framework="pt", device=str(DEV)) as tf:
        t_norm_w = tf.get_tensor("norm.weight").float()
        t_head_t = tf.get_tensor("output.weight").to(BF16).T.contiguous()
    if stream_pool is not None:
        stream_pool.shutdown()
    with safe_open(str(top_path), framework="pt", device=str(DEV)) as qf:
        q_norm_w = qf.get_tensor("norm.weight").float()
        if "output.trellis" in qf.keys():
            raise W7C.CodecError("W7: quantized head refused (exact BF16 head required)")
            q_head_t = reconstruct(
                qf.get_tensor("output.trellis"), qf.get_tensor("output.suh"), qf.get_tensor("output.svh"), dtype=BF16, col_chunk=8192
            )
        else:  # plain head [V, H], e.g. an exact BF16 head
            q_head_t = qf.get_tensor("output.weight").to(BF16).T.contiguous()
    with safe_open(str(teacher_dir / "final_hidden.safetensors"), framework="pt", device="cpu") as hf:
        h_teacher = hf.get_tensor("hidden")

    # Per-row metrics: [len(panel), 5 pos_bands, 4 flags, 5 stats: count, kl_bf16, dis_bf16, nll, acc]
    row_metrics = np.zeros((len(panel), 5, 4, 5), dtype=np.float64)
    for j, r in enumerate(panel):
        a, ln = r["offset"], r["length"]
        ids = flat_ids[a : a + ln]
        flags = flat_flags[a : a + ln]
        tgt_flags = flags[1:]
        targets = ids[1:]
        sel = np.flatnonzero(tgt_flags)
        if sel.size == 0:
            continue
        pos_bins = np.searchsorted(POS_EDGES, sel + 2)
        for h0 in range(0, len(sel), 384):
            q = sel[h0 : h0 + 384]
            lbl = torch.as_tensor(targets[q], dtype=torch.long, device=DEV)

            xt = h_teacher[a + q].to(DEV)
            t_lp = torch.mm(rms_norm(xt, t_norm_w).to(BF16), t_head_t, out_dtype=torch.float32).log_softmax(-1)
            t_p = t_lp.exp()
            t_pred = t_lp.argmax(1)

            xq = torch.from_numpy(np.array(final_mm[a + q])).to(DEV)
            q_lp = torch.mm(rms_norm(xq, q_norm_w).to(BF16), q_head_t, out_dtype=torch.float32).log_softmax(-1)
            q_pred = q_lp.argmax(1)

            kl = ((t_lp - q_lp) * t_p).sum(-1)
            dis = (t_pred != q_pred).float()
            nll = -q_lp.gather(1, lbl[:, None]).squeeze(1)
            acc = (q_pred == lbl).float()
            st_arr = torch.stack([torch.ones_like(kl), kl, dis, nll, acc], dim=1).cpu().numpy()
            assert np.isfinite(st_arr).all()
            np.add.at(row_metrics[j], (pos_bins[h0 : h0 + len(q)], tgt_flags[q]), st_arr)
            del t_lp, t_p, q_lp, xt, xq

    np.save(out_dir / "row_metrics.npy", row_metrics)

    def agg(v: np.ndarray) -> dict[str, Any]:
        c = float(v[0])
        if c == 0:
            return {"tokens": 0}
        return {
            "tokens": int(c),
            "kl_vs_bf16": round(float(v[1] / c), 6),
            "dis_vs_bf16": round(float(v[2] / c), 6),
            "nll": round(float(v[3] / c), 6),
            "acc": round(float(v[4] / c), 6),
        }

    flag_map = {"assistant_all": [1, 2, 3], "assistant_prose": [1], "tool_call_span": [2], "reasoning_span": [3]}
    report: dict[str, Any] = {
        "pack": str(pack_dir),
        "override_dir": str(override_dir) if override_dir is not None else None,
        "override_range": [args.override_start, args.override_end] if (override_dir is not None and args.override_end >= args.override_start) else None,
        "teacher": str(teacher_dir),
        "top": str(top_path),
        "emb": str(emb_path),
        "stream_repo": f"{args.stream_repo}@{args.stream_rev}" if args.stream_repo else None,
        "overall": {},
        "by_pos_band": {},
        "by_bucket": {},
        "router_drift_summary": {
            "mean_top8_overlap_all": round(float(np.mean([d["top8_overlap_all"] for d in router_drift])), 6),
            "mean_top8_overlap_asst": round(float(np.mean([d["top8_overlap_asst"] for d in router_drift])), 6),
            "mean_router_kl_asst": round(float(np.mean([d["router_kl_asst"] for d in router_drift])), 6),
            "late_32_63_top8_overlap_asst": round(float(np.mean([d["top8_overlap_asst"] for d in router_drift if d["layer"] >= 32])), 6),
        },
        "router_drift_by_layer": router_drift,
    }
    for name, idxs in flag_map.items():
        report["overall"][name] = agg(row_metrics[:, :, idxs, :].sum(axis=(0, 1, 2)))
        report["by_pos_band"][name] = {
            POS_NAMES[pi]: agg(row_metrics[:, pi, idxs, :].sum(axis=(0, 1))) for pi in range(5)
        }
    buckets = sorted({r["bucket"] or "other" for r in panel})
    for bkt in buckets:
        r_ix = [j for j, r in enumerate(panel) if (r["bucket"] or "other") == bkt]
        report["by_bucket"][bkt] = {
            name: agg(row_metrics[r_ix][:, :, idxs, :].sum(axis=(0, 1, 2))) for name, idxs in flag_map.items()
        }

    (out_dir / "v3_dev_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"v3/dev report written: {out_dir / 'v3_dev_report.json'}")
    log(f"  assistant_all: {report['overall']['assistant_all']}")
    log(f"  tool_call:     {report['overall']['tool_call_span']}")
    log(f"  reasoning:     {report['overall']['reasoning_span']}")
    log(f"  8-16K asst:    {report['by_pos_band']['assistant_all']['8-16K']}")
    log(f"  router drift:  {report['router_drift_summary']}")

    del final_mm
    for st in states:
        try:
            st.mm._mmap.close()
        except Exception:
            pass
        del st.mm
        st.path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
