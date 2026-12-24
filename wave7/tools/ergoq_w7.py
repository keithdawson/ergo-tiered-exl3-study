#!/usr/bin/env python3
"""ergoq_w7: Wave 7 full L0-63 builder (mul1 or CPTC, identical FP32 search arithmetic).

VERSIONED COPY of tools/ergoq_stream.py (frozen SHA-256 ff34cd6442efd5991d84166a177af28e166ddf584219b3956594fe322ae21819),
adapted for Wave 7. The original is not modified. Changes (all marked "W7:"):
  * quantization through tools/wave7b/codec.CodecEngine: explicit codebook + backend, guarded per-K closures, backend
    counters checked on every encode, FP32 LUT reconstruction used for propagation, reports and finish;
  * explicit codec marker per tensor (mul1 multiplier or a versioned CPTC tag; a CPTC tensor never carries "mul1");
  * per-layer dense widths (recipe "dense_bits_layer"), any number of (up, down) pairs per layer;
  * no replay/prefix reuse: every build starts at L0 from its own embedding and propagates its own states;
  * frozen arm manifest binding (arm, codebook, recipe, calibration, sources, seeds); progress is atomic, bound to the
    manifest hash and arm, and every committed layer is re-verified on resume; cross-arm or stale state is rejected;
  * explicit embedding/head/config sources (no hard-coded machine paths); exact BF16 head only;
  * pre-layer free-space guard (exit 75) and an exclusive run lock token issued by the orchestrator;
  * a configurable architecture (`--arch mini`) so the identical code path runs on a self-contained miniature fixture.

W7B (Wave 7A repair, tools/wave7b): canonical exact-dyadic FP64 decode; build-time scale-zero source evidence;
native tensor hashes checked at write time; full-state block digests and full committed-prefix re-hash at resume;
--finish-only recovery; approval-scoped layer cap (first chunk L0-1 / bound continuation) enforced in the worker;
content hashes for every bound input re-verified at use; runtime versions bound.

Original header follows.

ergoq_stream: Single-4090 streaming sequential BF16 -> EXL3 (mul1) quantizer for Amazon Ergo 1.1T.

Designed specifically for a single 24 GiB RTX 4090 + 47 GiB RAM + fast NVMe + 2.5 Gbps internet,
producing exact `ergoq-1` checkpoints (compatible with ExLlamaV3, our BF16 eval harness, and Hyperflare).

Key engineering features:
  1. WDDM-safe & 96%-TDP optimized for RTX 4090:
       - Hard 85% VRAM cap (`set_per_process_memory_fraction(0.85)`) so Windows WDDM NEVER silently
         spills GPU allocations to PCIe shared RAM.
       - Non-invasive in-process speedups on `exllamav3.modules.quant.exl3_lib.quantize`:
           * `refit_scales_fast`: caches `HW = H @ W` once (instead of 6x) + Cholesky SPD solve
             (`max|diff| < 1e-6`, ~1.8x faster).
           * `blockwise_had_fast`: single batched GEMM instead of 64-step Python loops (bit-identical).
           * `block_ldl_fast`: single batched `bmm` instead of 512-step Python loop (1.66x faster).
       - Optimal `B=4` `quantize_exl3_batch` (~5.5 GiB peak VRAM, ~473 W / 495 W TDP).
  2. Zero-copy streaming BF16 + zero-redecode inline `q_forward`:
       - Double-buffered background download of `Amazon-FMR/Ergo-bf16 @ 173c7520` one ~35 GB shard
         at a time (prefetching layer L+1 while 4090 quantizes layer L, unlinking finished shards;
         peak temp disk <= 75 GiB). Also supports local `--bf16-dir`.
       - Streams experts in batches of `B=4` directly from NVMe-mmap'd shard (`Peak VRAM <= 12 GiB`).
       - Immediately accumulates each quantized expert's `routed_forward` contribution right after
         `down_install` while `wq_up`/`wq_dn` are hot in VRAM (zero 34 GiB expert cache, zero re-decode!).
  3. Exact FP32 residual stream on NVMe memmap + mixed-length (`2K..32K`) calibration + prompt downweighting:
       - Stores `qs` in exact FP32 NVMe memmap (`work/qs_{0,1}.f32`) for exact Hawk `ergoq.py` parity
         and instant layer-level crash resumability with < 8 GiB host RAM.
       - Supports mixed sequence lengths (`2K, 4K, 8K, 16K, 32K`) with exact block-tiled sliding-window
         (512-tok) + Flash full-attention SDPA and optional per-token Hessian weights `tok_w` (e.g.
         0.05-0.10x on repeated OMP/OpenCode system prompts while preserving full >7.5K RoPE context).
  4. Native per-expert `(63, 256)` widths + arm-testing workflow:
       - Reads `tools/allocate_ergo.py` `.json`/`.npz` manifests, Hawk `recipe.json`, or `3.08v2`/`3.25`.
       - `--stop-after L` (e.g., L=32 for Test 2 early-sell router gates in ~6.5 hrs).
       - `--replay-prefix DIR --first L` (reuses already-quantized identical prefix layers!).
       - `--finish` (quantizes 6-bit `lm_head`, writes `top.safetensors`, `config.json`, `SHA256SUMS`).

Run in `venvs/ergo-quant`:
  .\\venvs\\ergo-quant\\Scripts\\python.exe -u tools\\ergoq_stream.py --help
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Windows has no expandable_segments; cap block splitting BEFORE importing torch so 8 GiB lm_head allocations don't fragment.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]  # W7: one level deeper than the original
sys.path.insert(0, str(ROOT / "tools"))

from fetch_ergo_bf16_experts import REV, Bf16Source  # noqa: E402

DEV = torch.device("cuda:0")
BF16 = torch.bfloat16

# Exact Ergo 1.1T architecture constants (verified against config.json & modeling_ergo.py)
H_DIM = 8192
N_LAYERS = 64
N_HEADS = 64
N_KV_HEADS = 8
HEAD_DIM = 128
N_KV_GROUPS = N_HEADS // N_KV_HEADS  # 8
DENSE_INTER = 32768
SHARED_INTER = 8192
MOE_INTER = 4096
N_EXPERTS = 256
TOP_K = 8
ROUTED_SCALE = math.sqrt(8.0)  # 2.8284271247461903
SLIDING_WINDOW = 512
ROPE_THETA = 1_000_000.0
RMS_EPS = 1e-12
VOCAB_SIZE = 262144

# W7: codec engine + configurable architecture (miniature fixture uses the identical code path)
sys.path.insert(0, str(ROOT / "tools/wave7b"))
import codec as W7C  # noqa: E402
import codebooks as W7CB  # noqa: E402

from arch import ARCHS  # noqa: E402

ARCH_NAME = "ergo"


def set_arch(name: str) -> None:
    """Rebind the architecture constants module-wide (all functions read them at call time)."""
    global ARCH_NAME, N_KV_GROUPS, ROUTED_SCALE
    g = globals()
    for k, v in ARCHS[name].items():
        g[k] = v
    N_KV_GROUPS = g["N_HEADS"] // g["N_KV_HEADS"]
    ROUTED_SCALE = math.sqrt(8.0) if name == "ergo" else math.sqrt(float(g["TOP_K"]))
    ARCH_NAME = name


class W7Abort(SystemExit):
    """Hard stop with a distinct exit code (no retry by the orchestrator)."""


EXIT_DISK, EXIT_INTEGRITY, EXIT_BINDING = 75, 76, 77


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(64 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_digest(st: "FlatStateFile") -> str:
    """Cheap fingerprint of an FP32 state file: SHA-256 of its first and last MiB plus its size."""
    size = st.f.seek(0, 2)
    h = hashlib.sha256(str(size).encode())
    for off in (0, max(0, size - (1 << 20))):
        st.f.seek(off)
        h.update(st.f.read(1 << 20))
    return h.hexdigest()


STATE_BLOCK = 256 << 20
SCALE_EV: dict = {}
NATIVE_SHA: dict = {}


def state_block_digests(st: "FlatStateFile") -> list[str]:
    """SHA-256 of every 256 MiB block of an FP32 state file (detects corruption anywhere, localizes it)."""
    size = st.f.seek(0, 2)
    st.f.seek(0)
    out = []
    left = size
    while left > 0:
        b = st.f.read(min(STATE_BLOCK, left))
        if not b:
            raise IOError("short read while hashing state")
        out.append(hashlib.sha256(b).hexdigest())
        left -= len(b)
    return out


def tensor_sha(t: "torch.Tensor") -> str:
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.uint8 else t.numpy().tobytes()).hexdigest()


def note_scales(name: str, ot: dict, w_in_out: "torch.Tensor") -> None:
    """Build-time source evidence for zero scale entries (FP16 underflow of tiny source rows/columns)."""
    suh, svh = ot["suh"], ot["svh"]
    zs, zv = (suh == 0), (svh == 0)
    if not (bool(zs.any()) or bool(zv.any())):
        return
    w = w_in_out.float().to(suh.device)
    tot = float(w.square().sum().clamp(min=1e-30))
    ev = {"suh_zero": int(zs.sum()), "svh_zero": int(zv.sum())}
    if bool(zs.any()):
        rr = w.square().mean(1).sqrt()
        ev["suh_zero_idx"] = zs.nonzero().squeeze(1).tolist()
        ev["suh_zero_src_energy_frac"] = float(w[zs].square().sum()) / tot
        ev["suh_zero_src_rms_rel_max"] = float(rr[zs].max() / rr.median().clamp(min=1e-30))
    if bool(zv.any()):
        cc = w.square().mean(0).sqrt()
        ev["svh_zero_idx"] = zv.nonzero().squeeze(1).tolist()
        ev["svh_zero_src_energy_frac"] = float(w[:, zv].square().sum()) / tot
        ev["svh_zero_src_rms_rel_max"] = float(cc[zv].max() / cc.median().clamp(min=1e-30))
    SCALE_EV[name] = ev


def shard_header_sha(path: Path) -> str:
    import struct
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return hashlib.sha256(fh.read(n)).hexdigest()


def log(*a: Any) -> None:
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class Timer:
    def __init__(self) -> None:
        self.t: dict[str, float] = {}

    def add(self, name: str, dt: float) -> None:
        self.t[name] = self.t.get(name, 0.0) + dt

    class _Ctx:
        def __init__(self, owner: "Timer", name: str) -> None:
            self.o, self.n = owner, name

        def __enter__(self) -> None:
            torch.cuda.synchronize()
            self.t0 = time.perf_counter()

        def __exit__(self, *exc: Any) -> None:
            torch.cuda.synchronize()
            self.o.add(self.n, time.perf_counter() - self.t0)

    def __call__(self, name: str) -> "_Ctx":
        return Timer._Ctx(self, name)


# ---------------------------------------------------------------------------- 4090 EXL3 fast patches

def install_fast_exl3_patches(q_mod: Any) -> None:
    """In-process, bit-equivalent speedups on exllamav3's quantize module (never edits site-packages)."""
    from exllamav3.util.hadamard import get_hadamard_dt

    orig_refit = q_mod.refit_scales
    orig_block_ldl = q_mod.block_ldl

    def blockwise_had_l_fast_(x: torch.Tensor, had_dim: int) -> None:
        k, n = x.shape
        had = get_hadamard_dt(had_dim, x.device, x.dtype, 1.0 / math.sqrt(had_dim))
        if k * n <= 8192 * 8192:
            x.copy_(torch.matmul(had, x.view(k // had_dim, had_dim, n)).view(k, n))
        else:
            # Size chunk by element count (<= 128M elems = 512 MiB fp32) so both L0 32768^2 and lm_head 8192x262144 stay lean!
            step = max(had_dim, ((1 << 27) // n) // had_dim * had_dim)
            for i in range(0, k, step):
                j = min(k, i + step)
                x[i:j].copy_(torch.matmul(had, x[i:j].view((j - i) // had_dim, had_dim, n)).view(j - i, n))

    def blockwise_had_r_fast_(x: torch.Tensor, had_dim: int) -> None:
        k, n = x.shape
        had = get_hadamard_dt(had_dim, x.device, x.dtype, 1.0 / math.sqrt(had_dim))
        if k * n <= 8192 * 8192:
            x.copy_(torch.matmul(x.view(-1, had_dim), had).view(k, n))
        else:
            step = max(1, (1 << 27) // n)
            for i in range(0, k, step):
                j = min(k, i + step)
                x[i:j].copy_(torch.matmul(x[i:j].view(-1, had_dim), had).view(j - i, n))

    def block_ldl_fast(H: torch.Tensor, b: int, quant_args: dict, verbose: bool, debug_info: dict | None = None):
        n, _ = H.shape
        if n > 8192:
            # Layer-0 32768x32768 dense Hessian: use original memory-frugal path
            return orig_block_ldl(H, b, quant_args, verbose, debug_info=debug_info)
        try:
            m = n // b
            L = torch.linalg.cholesky(H)
            H_cpu = H.clone() if q_mod.NO_SWAP else H.cpu()
            H.copy_(L)
            L = H
            H = H_cpu
            DL = torch.diagonal(L.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
            DL = torch.linalg.inv(DL)
            L_b = L.view(n, m, b).permute(1, 0, 2)
            L = torch.bmm(L_b, DL).permute(1, 0, 2).reshape(n, n).contiguous()
            L_block = L.view(m, b, m, b).permute(0, 2, 1, 3)
            eye = torch.eye(b, device=L.device, dtype=L.dtype)
            idx = torch.arange(m, device=L.device)
            L_block[idx, idx] = eye
            return L, H
        except Exception:
            # Clean fallback to original retry / damping / CPU path
            return orig_block_ldl(H, b, quant_args, verbose, debug_info=debug_info)

    def refit_scales_fast(
        weight: torch.Tensor,
        weight_q: torch.Tensor,
        H: torch.Tensor,
        su: torch.Tensor,
        sv: torch.Tensor,
        rounds: int = 2,
        chunk: int = 16384,
        damping: float = 0.0,
        report_before: bool = True,
    ):
        k, n = weight_q.shape
        if n > chunk:
            # Huge-vocab lm_head (n=262144, k=8192): original chunked path fits easily (<6 GiB)
            return orig_refit(weight, weight_q, H, su, sv, rounds=rounds, chunk=chunk, damping=damping, report_before=report_before)
        dev = weight_q.device
        H = H.to(dev)
        d_off = (damping * H.diagonal().mean().item()) if damping > 0.0 else 0.0
        Q = weight_q
        su = su.float().to(dev).view(k, 1).clone()
        sv = sv.float().to(dev).view(1, n).clone()
        W = weight.to(dev).float() if (weight.device != dev or weight.dtype != torch.float32) else weight
        # NEVER clone H_err (saves 4.00 GiB on Layer 0 32768x32768 dense down_proj!)
        HW = H @ W
        den_err = float((W * (HW - d_off * W)).sum().item()) if d_off > 0.0 else float((W * HW).sum().item())

        def err_fast(Qx: torch.Tensor) -> float:
            E = W - Qx
            HE = (H @ E) - d_off * E if d_off > 0.0 else (H @ E)
            return float((E * HE).sum().item()) / max(den_err, 1e-30)

        e_before = err_fast(Q) if report_before else None
        for _ in range(rounds):
            HQ = H @ Q
            num = (Q * HW).sum(0)
            dn = (Q * HQ).sum(0)
            del HQ
            c = torch.where(dn > 1e-30, num / dn.clamp(min=1e-30), torch.ones_like(num))
            Q *= c.view(1, n)
            sv *= c.view(1, n)

            if k <= 8192:
                A = (Q @ Q.T) * H
                A.diagonal().add_(1e-6 * A.diagonal().mean())
                b_ = (Q * HW).sum(1)
                L_chol, info = torch.linalg.cholesky_ex(A)
                if int(info.item()) == 0:
                    r = torch.cholesky_solve(b_.unsqueeze(1), L_chol).squeeze(1)
                else:
                    r = torch.linalg.solve(A, b_)
                del A, L_chol
            else:
                # Layer 0 32768x32768 dense down_proj: solve 32768 SPD on CPU RAM (4 GiB) to stay well under 16 GiB VRAM!
                b_cpu = (Q * HW).sum(1).cpu()
                A_cpu = torch.empty((k, k), dtype=torch.float32, device="cpu")
                H_cpu = H.cpu()
                for r0 in range(0, k, 4096):
                    r1 = min(k, r0 + 4096)
                    A_cpu[r0:r1] = ((Q[r0:r1] @ Q.T).cpu()) * H_cpu[r0:r1]
                del H_cpu
                A_cpu.diagonal().add_(1e-6 * A_cpu.diagonal().mean())
                L_c, info_c = torch.linalg.cholesky_ex(A_cpu)
                r_cpu = torch.cholesky_solve(b_cpu.unsqueeze(1), L_c).squeeze(1) if int(info_c.item()) == 0 else torch.linalg.solve(A_cpu, b_cpu)
                del A_cpu, L_c
                r = r_cpu.to(dev)
            r = torch.where(torch.isfinite(r) & (r > 0), r, torch.ones_like(r))
            Q *= r.view(k, 1)
            su *= r.view(k, 1)

        e_after = err_fast(Q)
        del HW
        return Q, su, sv, e_before, e_after

    def ldlq_batched_fast(
        weights: torch.Tensor,
        Ls: torch.Tensor,
        quant_args: dict,
        pb: Any = None,
    ):
        """Bit-exact ldlq_batched skipping dead lower rows (i..size_k) in prod_cache.baddbmm_ (50% fewer FLOPs)."""
        devices = quant_args["devices"]
        for device in devices:
            torch.cuda.synchronize(device)
        main_stream = q_mod.get_quant_stream(devices[0])
        with torch.cuda.stream(main_stream):
            device = weights.device
            B, size_k, size_n = weights.shape
            tiles_k = size_k // 16
            tiles_n = size_n // 16
            buf_size_k = max(quant_args.get("buf_size_k", 128), 16)
            p_row = 0
            perm = q_mod.tensor_core_perm(device)
            perm_i = q_mod.tensor_core_perm_i(device)

            prod_cache = torch.zeros((B, size_k, size_n), dtype=torch.float, device=device)
            weight_q = torch.zeros_like(weights)
            encoded = torch.zeros((B, tiles_k, tiles_n, 256), dtype=torch.short, device=device)

            for j in range(size_k, 0, -buf_size_k):
                i = j - buf_size_k
                for bj in range(buf_size_k, 0, -16):
                    bi = bj - 16
                    gi, gj = i + bi, i + bj
                    bb_err = weights[:, gj:j] - weight_q[:, gj:j]
                    bb_L = Ls[:, gj:j, gi:gj]
                    compensation = torch.baddbmm(prod_cache[:, gi:gj], bb_L.transpose(1, 2), bb_err)
                    rows = weights[:, gi:gj] + compensation
                    tiles = rows.reshape(B, 16, tiles_n, 16).permute(0, 2, 1, 3).reshape(B * tiles_n, 256)
                    tiles = tiles[:, perm]
                    quant_w, quant_i = q_mod.quantize_tiles_multigpu(tiles, quant_args)
                    quant_w = quant_w[:, perm_i]
                    quant_w = quant_w.reshape(B, tiles_n, 16, 16).permute(0, 2, 1, 3).reshape(B, 16, size_n)
                    weight_q[:, gi:gj] = quant_w
                    encoded[:, gi // 16] = quant_i.view(B, tiles_n, 256)
                    if pb:
                        p_row += 1
                        pb.update(p_row)
                # Only rows :i are ever read in future iterations (cuts baddbmm_ work in half, bit-identical!)
                if i > 0:
                    b_err = weights[:, i:j] - weight_q[:, i:j]
                    prod_cache[:, :i].baddbmm_(Ls[:, i:j, :i].transpose(1, 2), b_err)

            for device in devices:
                torch.cuda.synchronize(device)
        return weight_q, encoded

    q_mod.blockwise_preapply_had_l_ = blockwise_had_l_fast_
    q_mod.blockwise_preapply_had_r_ = blockwise_had_r_fast_
    q_mod.block_ldl = block_ldl_fast
    q_mod.refit_scales = refit_scales_fast
    q_mod.ldlq_batched = ldlq_batched_fast


# ---------------------------------------------------------------------------- Pure-PyTorch Ergo math
# Matches transformers.models.ergo.modeling_ergo.ErgoDecoderLayer bit-for-bit without needing transformers!

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    out = F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps)
    return out.to(x.dtype)


def residual_gate(branch_out: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    w = weight.float()
    bg = w.sigmoid()
    rg = torch.sqrt(1.0 + bg) * torch.exp(-0.5 * F.softplus(w))
    return bg * branch_out.float() + rg * residual.float()


def relu2(x: torch.Tensor) -> torch.Tensor:
    x = F.relu(x)
    return x * x


class RopeCache:
    """Exact Ergo sliding-window RoPE (float64 phase, interleaved rotate_half)."""

    def __init__(self, device: torch.device = DEV) -> None:
        self.device = device
        # Match transformers ErgoRotaryEmbedding bit-for-bit: inv_freq in float32, angles in float64
        inv_f32 = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=device) / HEAD_DIM))
        self.inv_freq = inv_f32.to(torch.float64)
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def get(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len not in self._cache:
            pos = torch.arange(seq_len, dtype=torch.float64, device=self.device)
            freqs = pos[:, None] * self.inv_freq[None, :]
            emb = torch.repeat_interleave(freqs, 2, dim=-1)
            cos = emb.cos().float().unsqueeze(0).unsqueeze(0)  # [1, 1, T, D]
            sin = emb.sin().float().unsqueeze(0).unsqueeze(0)
            self._cache[seq_len] = (cos, sin)
        return self._cache[seq_len]


def apply_ergo_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    qf, kf = q.float(), k.float()
    q_rot = torch.stack([-qf[..., 1::2], qf[..., ::2]], dim=-1).flatten(-2)
    k_rot = torch.stack([-kf[..., 1::2], kf[..., ::2]], dim=-1).flatten(-2)
    return ((qf * cos) + (q_rot * sin)).to(dtype), ((kf * cos) + (k_rot * sin)).to(dtype)


def sdpa_ergo(
    q: torch.Tensor,      # [B, 64, T, 128] BF16
    k: torch.Tensor,      # [B, 8, T, 128] BF16
    v: torch.Tensor,      # [B, 8, T, 128] BF16
    is_sliding: bool,
    q_block: int = 2048,
) -> torch.Tensor:
    """Exact Memory-Efficient SDPA supporting both full causal (NoPE) and 512-tok sliding window at up to 32K.
    Expands GQA K/V explicitly because Windows PyTorch EFFICIENT_ATTENTION does not support enable_gqa=True
    and otherwise silently falls back to O(T^2) MATH SDPA (which OOMs at T=29,103 on full-attention layers)."""
    B, _, T, D = q.shape
    k = k.repeat_interleave(N_KV_GROUPS, dim=1)
    v = v.repeat_interleave(N_KV_GROUPS, dim=1)
    if not is_sliding:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # Exact block-tiled causal sliding window (window = 512: attends to keys j with i - 511 <= j <= i)
    out = torch.empty_like(q)
    for q0 in range(0, T, q_block):
        q1 = min(T, q0 + q_block)
        k0 = max(0, q0 - (SLIDING_WINDOW - 1))
        k1 = q1
        qi = torch.arange(q0, q1, device=q.device)[:, None]
        kj = torch.arange(k0, k1, device=q.device)[None, :]
        mask = (kj <= qi) & (kj >= qi - (SLIDING_WINDOW - 1))
        bias = torch.zeros((1, 1, q1 - q0, k1 - k0), dtype=q.dtype, device=q.device).masked_fill_(~mask, float("-inf"))
        out[:, :, q0:q1, :] = F.scaled_dot_product_attention(
            q[:, :, q0:q1, :],
            k[:, :, k0:k1, :],
            v[:, :, k0:k1, :],
            attn_mask=bias,
        )
    return out


def router_forward(
    x_bf16: torch.Tensor,   # [N, 8192] BF16
    gate_w: torch.Tensor,   # [256, 8192] FP32 (transposed from checkpoint [8192, 256])
    bias: torch.Tensor,     # [256] FP32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ErgoTopkRouter: returns (topk_w [N, 8] FP32, topk_idx [N, 8] int64)."""
    w_bf16 = gate_w.to(x_bf16.dtype)
    logits = torch.mm(x_bf16, w_bf16.T, out_dtype=torch.float32)
    scores = logits.sigmoid()
    topk_idx = (scores + bias.float()).topk(TOP_K, sorted=False).indices
    topk_w = scores.gather(1, topk_idx)
    topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE
    return topk_w.to(x_bf16.dtype).float(), topk_idx


# ---------------------------------------------------------------------------- Streaming shard source

def download_shard(src: Bf16Source, shard: str, dest: Path, workers: int = 8) -> Path:
    """Download one full BF16 safetensors shard via parallel 32 MiB HTTP range requests (resumable)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    base, hdr = src.header(shard)
    total_bytes = base + max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
    if dest.exists() and dest.stat().st_size == total_bytes:
        return dest

    tmp = dest.with_suffix(".partial")
    chunk_size = 32 * 1024 * 1024
    spans = [(o, min(total_bytes, o + chunk_size)) for o in range(0, total_bytes, chunk_size)]
    t0 = time.monotonic()
    with open(tmp, "wb") as f:
        f.truncate(total_bytes)

    def fetch_chunk(span: tuple[int, int]) -> None:
        a, b = span
        data = src._range(shard, a, b)
        with open(tmp, "r+b") as f:
            f.seek(a)
            f.write(data)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch_chunk, sp) for sp in spans]
        for fut in futs:
            fut.result()

    assert tmp.stat().st_size == total_bytes, (tmp.stat().st_size, total_bytes)
    tmp.replace(dest)
    dt = time.monotonic() - t0
    log(f"  [prefetch] {shard} ({total_bytes / 1e9:.2f} GB) in {dt:.1f}s ({(total_bytes / 1e6) / max(dt, 1e-3):.0f} MB/s)")
    return dest


def resolve_bf16_shards(bf16_dir: Path | None, cache_dir: Path) -> tuple[Bf16Source | None, dict[int, str], str]:
    """Return (src_or_None, layer_idx -> shard_filename, top_shard_filename)."""
    if bf16_dir is not None:
        idx_path = bf16_dir / "model.safetensors.index.json"
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        layer_shards = {l: wmap[f"layers.{l}.attention_norm.weight"] for l in range(N_LAYERS)}
        top_shard = wmap["output.weight"]
        return None, layer_shards, top_shard
    cache_dir.mkdir(parents=True, exist_ok=True)
    src = Bf16Source(cache_dir)
    wmap = src.index.get("weight_map", src.index)
    layer_shards = {l: wmap[f"layers.{l}.attention_norm.weight"] for l in range(N_LAYERS)}
    top_shard = wmap["output.weight"]
    return src, layer_shards, top_shard


# ---------------------------------------------------------------------------- Quantizer wrapper

class QuantEngine:
    def __init__(self, work_dir: Path) -> None:
        from exllamav3.modules.quant.exl3 import LinearEXL3
        from exllamav3.modules.quant.exl3_lib import quantize as q

        q.NO_SWAP = True
        install_fast_exl3_patches(q)
        self.q = q
        self.LinearEXL3 = LinearEXL3
        self.debug_dir = str(work_dir / "debug")
        self.counter = {"q_fallback_tensors": 0}
        self.q_fallback_keys: list[str] = []

    def note_fallback(self, hd: dict[str, Any], key: str) -> bool:
        """C5 (w7r-20261221-02): count and log the quantizer's silent uncalibrated fallback."""
        if not hd.get("q_fallback"):
            return False
        self.counter["q_fallback_tensors"] += 1
        self.q_fallback_keys.append(str(key))
        log(f"!! q_fallback triggered on {key}")
        return True

    def args(self, K: int, key: str, seed: int) -> dict[str, Any]:
        return {
            "seed": seed,
            "K": int(K),
            "devices": [DEV],
            "device_ratios": None,
            "apply_out_scales": None,
            "debug_dir": self.debug_dir,
            "key": key,
            "mul1": True,
            "scaled_hessian": True,
        }

    @staticmethod
    def hdata(H: torch.Tensor, count: float, key: str) -> dict[str, Any]:
        return {
            "H": H,
            "count": count,
            "finalized": False,
            "num_total": 0,
            "first_key": key,
            "inf_nan": torch.zeros(2, dtype=torch.long, device=DEV),
            "device": DEV,
        }

    def one(self, weight_in_out: torch.Tensor, H: torch.Tensor, count: float, K: int, key: str, seed: int):
        hd = self.hdata(H, count, key)
        _, perr, ot = self.q.quantize_exl3(
            weight_in_out.float().clone(), hd, self.args(K, key, seed), False
        )
        self.note_fallback(hd, key)
        return ot, float(perr) if perr is not None else None

    def batch(self, weights: list[torch.Tensor], Hs: list[torch.Tensor], counts: list[float], K: int, keys: list[str], seed: int):
        hds = [self.hdata(H, c, k) for H, c, k in zip(Hs, counts, keys)]
        res = self.q.quantize_exl3_batch(
            [w for w in weights],
            hds,
            [self.args(K, k, seed) for k in keys],
        )
        for hd, k in zip(hds, keys):
            self.note_fallback(hd, k)
        return [r[1] for r in res], [float(r[0]) if r[0] is not None else None for r in res]

    def recon(self, ot: dict[str, torch.Tensor], k: int, n: int) -> torch.Tensor:
        """Decode EXL3 pack to (in, out) FP16 weight tensor on GPU."""
        lin = self.LinearEXL3(
            None, k, n, suh=ot["suh"], svh=ot["svh"], trellis=ot["trellis"], mul1=ot.get("mul1"), out_dtype=torch.half
        )
        return lin.get_weight_tensor()


class HAcc:
    def __init__(self, n: int) -> None:
        self.H = torch.zeros(n, n, dtype=torch.float32, device=DEV)
        self.count = 0.0

    def add(self, x: torch.Tensor, tok_w: torch.Tensor | None = None, chunk: int = 16384) -> None:
        x = x.reshape(-1, x.shape[-1])
        w = tok_w.reshape(-1) if tok_w is not None else None
        for i in range(0, x.shape[0], chunk):
            xc = x[i : i + chunk].float()
            if w is None:
                self.H.addmm_(xc.T, xc)
                self.count += float(xc.shape[0])
            else:
                wc = w[i : i + chunk].float()
                self.H.addmm_((xc * wc.unsqueeze(1)).T, xc)
                self.count += float(wc.sum().item())


def put_pack(pack: dict[str, torch.Tensor], name: str, ot: dict[str, torch.Tensor]) -> None:
    for k, v in ot.items():
        pack[f"{name}.{k}"] = v.detach().cpu().contiguous()


def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(((af - bf).square().sum() / bf.square().sum().clamp(min=1e-30)).sqrt().item())


# ---------------------------------------------------------------------------- Recipe loader

def load_recipe(spec: str | None, dense_bits: int, head_bits: int) -> dict[str, Any]:
    """Load per-expert (63, 256) u/d bit widths from allocate_ergo JSON/NPZ, Hawk recipe.json, or preset."""
    if spec is None or spec == "3.08v2":
        fp = ROOT / "ergo-tiered-exl3-study/data/hbp-reference/widths-3.08bpw-v2.json"
        raw = json.loads(fp.read_text(encoding="utf-8"))
        u = np.asarray(raw["u"], dtype=np.int32)
        d = np.asarray(raw["d"], dtype=np.int32)
        return {"name": "3.08v2", "dense_bits": dense_bits, "head_bits": head_bits, "u": u, "d": d}
    if spec == "3.25":
        fp = ROOT / "ergo-tiered-exl3-study/data/hbp-reference/recipe-3.25bpw.json"
        raw = json.loads(fp.read_text(encoding="utf-8"))
        u = np.repeat(np.asarray(raw["up_bits"][1:], dtype=np.int32)[:, None], N_EXPERTS, axis=1)
        d = np.repeat(np.asarray(raw["down_bits"][1:], dtype=np.int32)[:, None], N_EXPERTS, axis=1)
        return {
            "name": "3.25",
            "dense_bits": int(raw.get("dense_bits", dense_bits)),
            "head_bits": int(raw.get("head_bits", head_bits)),
            "u": u,
            "d": d,
        }
    fp = Path(spec)
    if fp.suffix == ".npz":
        z = np.load(fp, allow_pickle=False)
        out = {"name": fp.stem, "dense_bits": dense_bits, "head_bits": head_bits, "u": z["u"].astype(np.int32), "d": z["d"].astype(np.int32)}
        if "cpu_mask" in z:
            out["cpu_mask"] = z["cpu_mask"].astype(bool)
        if "ep4_rank" in z:
            out["ep4_rank"] = z["ep4_rank"].astype(np.int32)
        return out
    raw = json.loads(fp.read_text(encoding="utf-8"))
    if "u" in raw and "d" in raw:
        out = {
            "name": fp.stem,
            "dense_bits": int(raw.get("dense_bits", dense_bits)),
            "head_bits": int(raw.get("head_bits", head_bits)),
            "u": np.asarray(raw["u"], dtype=np.int32),
            "d": np.asarray(raw["d"], dtype=np.int32),
        }
        if "cpu_mask" in raw:
            out["cpu_mask"] = np.asarray(raw["cpu_mask"], dtype=bool)
        if "ep4_rank" in raw:
            out["ep4_rank"] = np.asarray(raw["ep4_rank"], dtype=np.int32)
        return out
    if "up_bits" in raw and "down_bits" in raw:
        up = raw["up_bits"][1:] if len(raw["up_bits"]) == N_LAYERS else raw["up_bits"]
        dn = raw["down_bits"][1:] if len(raw["down_bits"]) == N_LAYERS else raw["down_bits"]
        return {
            "name": fp.stem,
            "dense_bits": int(raw.get("dense_bits", dense_bits)),
            "head_bits": int(raw.get("head_bits", head_bits)),
            "u": np.repeat(np.asarray(up, dtype=np.int32)[:, None], N_EXPERTS, axis=1),
            "d": np.repeat(np.asarray(dn, dtype=np.int32)[:, None], N_EXPERTS, axis=1),
        }
    raise ValueError(f"Unrecognized recipe schema: {fp}")


# ---------------------------------------------------------------------------- Calibration pack & FP32 NVMe state

class CalibPack:
    """Mixed-length calibration pack: list of (ids: int64[T], tok_w: float32[T]) grouped by length."""

    def __init__(self, seqs: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.seqs = seqs
        self.offsets: list[tuple[int, int]] = []
        cur = 0
        for ids, _ in seqs:
            n = int(ids.shape[0])
            self.offsets.append((cur, cur + n))
            cur += n
        self.total_tokens = cur
        # Group sequence indices by exact length so equal-length rows can batch cleanly
        by_len: dict[int, list[int]] = {}
        for i, (ids, _) in enumerate(seqs):
            by_len.setdefault(int(ids.shape[0]), []).append(i)
        self.buckets: list[tuple[int, list[int]]] = sorted(by_len.items())

    @classmethod
    def load(cls, path: Path) -> "CalibPack":
        if path.suffix == ".pt":
            obj = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(obj, dict) and "seqs" in obj:
                seqs = [(np.asarray(s["ids"], dtype=np.int64), np.asarray(s.get("tok_w", np.ones(len(s["ids"]), np.float32)), dtype=np.float32)) for s in obj["seqs"]]
                return cls(seqs)
            if isinstance(obj, torch.Tensor):
                arr = obj.numpy()
                return cls([(arr[i].astype(np.int64), np.ones(arr.shape[1], dtype=np.float32)) for i in range(arr.shape[0])])
        if path.suffix == ".npz":
            z = np.load(path, allow_pickle=False)
            if "ids" in z and z["ids"].ndim == 2:
                ids = z["ids"]
                tw = z["tok_w"] if "tok_w" in z else np.ones_like(ids, dtype=np.float32)
                return cls([(ids[i].astype(np.int64), tw[i].astype(np.float32)) for i in range(ids.shape[0])])
            if "flat_ids" in z and "lengths" in z:
                fids = z["flat_ids"]
                ftw = z["flat_tok_w"] if "flat_tok_w" in z else np.ones(fids.shape[0], dtype=np.float32)
                seqs = []
                off = 0
                for ln in z["lengths"].tolist():
                    seqs.append((fids[off : off + ln].astype(np.int64), ftw[off : off + ln].astype(np.float32)))
                    off += ln
                return cls(seqs)
        raise ValueError(f"Unsupported calibration pack format: {path}")

    @classmethod
    def synthetic(cls, rows: int = 8, cols: int = 2048, seed: int = 7) -> "CalibPack":
        rng = np.random.default_rng(seed)
        return cls([(rng.integers(10, VOCAB_SIZE - 10, size=cols, dtype=np.int64), np.ones(cols, dtype=np.float32)) for _ in range(rows)])

    def flat_tok_w(self) -> torch.Tensor:
        return torch.from_numpy(np.concatenate([w for _, w in self.seqs])).float()


class StateMemmap:
    """FP32 [total_tokens, 8192] activation stream backed by NVMe memmap (zero host-RAM pressure)."""

    def __init__(self, path: Path, total_tokens: int) -> None:
        self.path = path
        self.shape = (total_tokens, H_DIM)
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "r+" if (path.exists() and path.stat().st_size == total_tokens * H_DIM * 4) else "w+"
        self.mm = np.memmap(path, dtype=np.float32, mode=mode, shape=self.shape)

    def read_rows(self, indices: list[int], offsets: list[tuple[int, int]]) -> torch.Tensor:
        arr = np.stack([self.mm[offsets[i][0] : offsets[i][1]] for i in indices], axis=0)
        return torch.from_numpy(arr).to(DEV, non_blocking=False)

    def write_rows(self, indices: list[int], offsets: list[tuple[int, int]], tensor: torch.Tensor) -> None:
        arr = tensor.detach().float().cpu().numpy()
        for k, i in enumerate(indices):
            a, b = offsets[i]
            self.mm[a:b] = arr[k]

    def flush(self) -> None:
        self.mm.flush()


class FlatStateFile:
    """Unbuffered flat FP32 [total_tokens, 8192] file — avoids 40 GiB Windows memmap dirty-page thrash."""

    PIECE = 128 << 20

    def __init__(self, path: Path, total_tokens: int) -> None:
        self.path = path
        self.shape = (total_tokens, H_DIM)
        size = total_tokens * H_DIM * 4
        exists = path.exists() and path.stat().st_size == size
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "r+b" if exists else "w+b", buffering=0)
        if not exists:
            self.f.truncate(size)

    def read_slice(self, a: int, b: int) -> np.ndarray:
        n = b - a
        arr = np.empty((n, H_DIM), dtype=np.float32)
        mv = memoryview(arr).cast("B")
        self.f.seek(a * H_DIM * 4)
        pos = 0
        while pos < len(mv):
            k = self.f.readinto(mv[pos : pos + self.PIECE])
            if not k:
                raise IOError(f"Short read at token {a}+{pos}")
            pos += k
        return arr

    def write_slice(self, a: int, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        mv = memoryview(arr).cast("B")
        self.f.seek(a * H_DIM * 4)
        pos = 0
        while pos < len(mv):
            k = self.f.write(mv[pos : pos + self.PIECE])
            if not k:
                raise IOError(f"Short write at token {a}+{pos}")
            pos += k

    def read_rows(self, indices: list[int], offsets: list[tuple[int, int]]) -> torch.Tensor:
        # Fast contiguous slice when indices are consecutive in file
        if len(indices) > 1:
            a0 = offsets[indices[0]][0]
            ln = offsets[indices[0]][1] - a0
            if all(offsets[idx][0] == a0 + k * ln and offsets[idx][1] - offsets[idx][0] == ln for k, idx in enumerate(indices)):
                arr = self.read_slice(a0, a0 + len(indices) * ln).reshape(len(indices), ln, H_DIM)
                return torch.from_numpy(arr).to(DEV, non_blocking=False)
        arr = np.stack([self.read_slice(offsets[i][0], offsets[i][1]) for i in indices], axis=0)
        return torch.from_numpy(arr).to(DEV, non_blocking=False)

    def write_rows(self, indices: list[int], offsets: list[tuple[int, int]], tensor: torch.Tensor) -> None:
        arr = tensor.detach().float().cpu().numpy()
        if len(indices) > 1:
            a0 = offsets[indices[0]][0]
            ln = offsets[indices[0]][1] - a0
            if all(offsets[idx][0] == a0 + k * ln and offsets[idx][1] - offsets[idx][0] == ln for k, idx in enumerate(indices)):
                self.write_slice(a0, arr.reshape(len(indices) * ln, H_DIM))
                return
        for k, i in enumerate(indices):
            self.write_slice(offsets[i][0], arr[k])

    def flush(self) -> None:
        os.fsync(self.f.fileno())

    def close(self) -> None:
        self.f.close()


# ---------------------------------------------------------------------------- Attention & layer pass

def attention_forward(
    h_fp32: torch.Tensor,   # [B, T, 8192] FP32 on GPU
    w_in_ln: torch.Tensor,
    w_qkv: torch.Tensor,    # [10240, 8192] BF16
    w_o: torch.Tensor,      # [8192, 8192] BF16
    w_qn: torch.Tensor,
    w_kn: torch.Tensor,
    w_post_ln: torch.Tensor,
    w_res_gate: torch.Tensor,
    is_sliding: bool,
    rope: RopeCache,
    h_qkv_acc: HAcc | None = None,
    h_o_acc: HAcc | None = None,
    tok_w: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, _ = h_fp32.shape
    x = rms_norm(h_fp32, w_in_ln).to(BF16)
    if h_qkv_acc is not None:
        h_qkv_acc.add(x, tok_w)
    qkv = F.linear(x, w_qkv).view(B, T, N_HEADS + 2 * N_KV_HEADS, HEAD_DIM)
    q, k, v = qkv.split((N_HEADS, N_KV_HEADS, N_KV_HEADS), dim=-2)
    q = rms_norm(q, w_qn).transpose(1, 2)
    k = rms_norm(k, w_kn).transpose(1, 2)
    v = v.transpose(1, 2)
    if is_sliding:
        cos, sin = rope.get(T)
        q, k = apply_ergo_rope(q, k, cos, sin)
    attn_out = sdpa_ergo(q, k, v, is_sliding=is_sliding)
    attn_flat = attn_out.transpose(1, 2).contiguous().view(B, T, H_DIM)
    if h_o_acc is not None:
        h_o_acc.add(attn_flat, tok_w)
    o_out = F.linear(attn_flat, w_o)
    o_norm = rms_norm(o_out.float(), w_post_ln)
    return residual_gate(o_norm, h_fp32, w_res_gate)


def batch_size_for_len(seq_len: int, max_tokens_per_step: int = 8192) -> int:
    return max(1, max_tokens_per_step // seq_len)


def run_layer_streaming(
    args: argparse.Namespace,
    idx: int,
    shard_path: Path,
    Q: QuantEngine,
    rope: RopeCache,
    cal: CalibPack,
    state_in: FlatStateFile,
    state_out: FlatStateFile,
    recipe: dict[str, Any],
    replay_pack_path: Path | None,
) -> tuple[dict[str, torch.Tensor] | None, dict[str, Any]]:
    """Quantize (or replay) one layer L, advancing state_in -> state_out in exact FP32."""
    tm = Timer()
    t0_wall = time.perf_counter()
    p = f"layers.{idx}."
    sparse = idx >= 1
    is_sliding = ((idx + 1) % 4) != 0
    Kd = int(recipe["dense_bits_layer"][idx])  # W7: per-layer dense width (Hawk: 6 for L0-6, 5 for L7-63)
    rep: dict[str, Any] = {"layer": idx, "type": "sliding" if is_sliding else "full", "sparse": sparse, "bits": {}, "proxy": {}, "werr": {}}
    SCALE_EV.clear()
    NATIVE_SHA.clear()
    rep["source_shard"] = {"name": shard_path.name, "bytes": shard_path.stat().st_size, "header_sha256": shard_header_sha(shard_path)}
    pack: dict[str, torch.Tensor] = {}

    sf = safe_open(str(shard_path), framework="pt", device="cpu")
    quantized_names = {
        "attention.wqkv.weight", "attention.wo.weight",
        "feed_forward.up_proj", "feed_forward.down_proj",
        "feed_forward.shared_up_proj", "feed_forward.shared_down_proj",
        "feed_forward.up.weight", "feed_forward.down.weight",
    }

    def g_gpu(name: str) -> torch.Tensor:
        return sf.get_tensor(p + name).to(DEV, non_blocking=False)

    # Copy all non-quantized native tensors into pack if we are saving this layer
    if replay_pack_path is None:
        for k in sf.keys():
            if k.startswith(p) and k[len(p):] not in quantized_names:
                pack[k] = sf.get_tensor(k).contiguous()
                NATIVE_SHA[k] = tensor_sha(pack[k])  # W7B: source content hash at write time

    w_in_ln = g_gpu("attention_norm.weight")
    w_post_attn_ln = g_gpu("post_attention_norm.weight")
    w_attn_rg = g_gpu("post_attention_residual.scale")
    w_pre_ffn_ln = g_gpu("ffn_norm.weight")
    w_post_ffn_ln = g_gpu("post_ffn_norm.weight")
    w_ffn_rg = g_gpu("post_ffn_residual.scale")
    w_qn = g_gpu("attention.q_norm.weight")
    w_kn = g_gpu("attention.k_norm.weight")

    replay_sf = safe_open(str(replay_pack_path), framework="pt", device=str(DEV)) if replay_pack_path is not None else None

    def load_replay_ot(tname: str) -> dict[str, torch.Tensor]:
        assert replay_sf is not None
        return {s: replay_sf.get_tensor(f"{p}{tname}.{s}") for s in ("trellis", "suh", "svh", "mul1", "cptc") if f"{p}{tname}.{s}" in replay_sf.keys()}  # W7

    # 1. Attention: capture Hessians on q stream, quantize wqkv & wo (or load from replay pack)
    if replay_sf is not None:
        w_qkv = Q.recon(load_replay_ot("attention.wqkv"), H_DIM, (N_HEADS + 2 * N_KV_HEADS) * HEAD_DIM).T.contiguous().to(BF16)
        w_o = Q.recon(load_replay_ot("attention.wo"), H_DIM, H_DIM).T.contiguous().to(BF16)
    else:
        w_qkv = g_gpu("attention.wqkv.weight").to(BF16)
        w_o = g_gpu("attention.wo.weight").to(BF16)
        h_qkv, h_o = HAcc(H_DIM), HAcc(H_DIM)
        with tm("attn_capture"):
            for seq_len, row_idxs in cal.buckets:
                bs = batch_size_for_len(seq_len, args.max_attn_tokens)
                for b0 in range(0, len(row_idxs), bs):
                    sub = row_idxs[b0 : b0 + bs]
                    h_b = state_in.read_rows(sub, cal.offsets)
                    tw_b = torch.from_numpy(np.stack([cal.seqs[i][1] for i in sub], axis=0)).to(DEV)
                    attention_forward(h_b, w_in_ln, w_qkv, w_o, w_qn, w_kn, w_post_attn_ln, w_attn_rg, is_sliding, rope, h_qkv, h_o, tw_b)
                    del h_b, tw_b
        with tm("attn_quant"):
            for name, w_mat, acc in (("attention.wqkv", w_qkv, h_qkv), ("attention.wo", w_o, h_o)):
                ot, perr = Q.one(w_mat.T.contiguous(), acc.H, acc.count, Kd, p + name, idx + args.seed_offset)
                wq = Q.recon(ot, w_mat.shape[1], w_mat.shape[0])
                rep["proxy"][name] = perr
                rep["werr"][name] = rel_rms(wq.T, w_mat)
                rep["bits"][name] = Kd
                note_scales(p + name, ot, w_mat.T)
                put_pack(pack, p + name, ot)
                if name == "attention.wqkv":
                    w_qkv = wq.T.contiguous().to(BF16)
                else:
                    w_o = wq.T.contiguous().to(BF16)
                del ot, wq, w_mat, acc
        del h_qkv, h_o
        Q.q.get_temp_buffers.cache_clear()
        torch.cuda.empty_cache()

    # 2. Advance stream past quantized attention -> write intermediate post-attention states to state_out
    with tm("attn_forward"):
        for seq_len, row_idxs in cal.buckets:
            bs = batch_size_for_len(seq_len, args.max_attn_tokens)
            for b0 in range(0, len(row_idxs), bs):
                sub = row_idxs[b0 : b0 + bs]
                h_b = state_in.read_rows(sub, cal.offsets)
                h_mid = attention_forward(h_b, w_in_ln, w_qkv, w_o, w_qn, w_kn, w_post_attn_ln, w_attn_rg, is_sliding, rope)
                state_out.write_rows(sub, cal.offsets, h_mid)
                del h_b, h_mid
        state_out.flush()
    del w_qkv, w_o, w_in_ln, w_post_attn_ln, w_attn_rg, w_qn, w_kn
    rope._cache.clear()
    torch.cuda.empty_cache()

    N = cal.total_tokens
    tok_w_flat = cal.flat_tok_w()  # CPU FP32 [N]

    # 3. FFN / MoE half
    if not sparse:
        # Layer 0 dense MLP (8192 -> 32768 -> 8192)
        if replay_sf is not None:
            w_up = Q.recon(load_replay_ot("feed_forward.up"), H_DIM, DENSE_INTER).T.contiguous().to(BF16)
            w_dn = Q.recon(load_replay_ot("feed_forward.down"), DENSE_INTER, H_DIM).T.contiguous().to(BF16)
        else:
            w_up = g_gpu("feed_forward.up.weight").to(BF16)
            w_dn = g_gpu("feed_forward.down.weight").to(BF16)
            h_up = HAcc(H_DIM)
            with tm("dense_capture"):
                for a in range(0, N, 16384):
                    b = min(N, a + 16384)
                    hb = torch.from_numpy(state_out.read_slice(a, b)).to(DEV)
                    xb = rms_norm(hb, w_pre_ffn_ln).to(BF16)
                    h_up.add(xb, tok_w_flat[a:b].to(DEV))
                    del hb, xb
            with tm("dense_quant"):
                ot_u, perr_u = Q.one(w_up.T.contiguous(), h_up.H, h_up.count, Kd, p + "feed_forward.up", idx + args.seed_offset)
                wq_u = Q.recon(ot_u, H_DIM, DENSE_INTER)
                rep["proxy"]["feed_forward.up"] = perr_u
                rep["werr"]["feed_forward.up"] = rel_rms(wq_u.T, w_up)
                note_scales(p + "feed_forward.up", ot_u, w_up.T)
                put_pack(pack, p + "feed_forward.up", ot_u)
                w_up = wq_u.T.contiguous().to(BF16)
                del h_up, wq_u, ot_u
                torch.cuda.empty_cache()

                # Compute down_proj Hessian on quantized up_proj activations
                h_dn = HAcc(DENSE_INTER)
                for a in range(0, N, 4096):
                    b = min(N, a + 4096)
                    hb = torch.from_numpy(state_out.read_slice(a, b)).to(DEV)
                    xb = rms_norm(hb, w_pre_ffn_ln).to(BF16)
                    h_dn.add(relu2(F.linear(xb, w_up)), tok_w_flat[a:b].to(DEV))
                    del hb, xb
                # Park w_up on CPU & flush trellis scratch so 32768x32768 down_proj has maximum VRAM headroom!
                w_up_cpu = w_up.cpu()
                del w_up
                Q.q.get_temp_buffers.cache_clear()
                torch.cuda.empty_cache()
                Q.q.NO_SWAP = False
                try:
                    ot_d, perr_d = Q.one(w_dn.T.contiguous(), h_dn.H, h_dn.count, Kd, p + "feed_forward.down", idx + args.seed_offset)
                finally:
                    Q.q.NO_SWAP = True
                wq_d = Q.recon(ot_d, DENSE_INTER, H_DIM)
                rep["proxy"]["feed_forward.down"] = perr_d
                rep["werr"]["feed_forward.down"] = rel_rms(wq_d.T, w_dn)
                rep["bits"]["feed_forward"] = Kd
                note_scales(p + "feed_forward.down", ot_d, w_dn.T)
                put_pack(pack, p + "feed_forward.down", ot_d)
                w_dn = wq_d.T.contiguous().to(BF16)
                del h_dn, wq_d, ot_d
                Q.q.get_temp_buffers.cache_clear()
                torch.cuda.empty_cache()
                w_up = w_up_cpu.to(DEV)
                del w_up_cpu

        with tm("q_forward"):
            for a in range(0, N, 8192):
                b = min(N, a + 8192)
                hb = torch.from_numpy(state_out.read_slice(a, b)).to(DEV)
                xb = rms_norm(hb, w_pre_ffn_ln).to(BF16)
                yb = F.linear(relu2(F.linear(xb, w_up)), w_dn)
                yn = rms_norm(yb.float(), w_post_ffn_ln)
                state_out.write_slice(a, residual_gate(yn, hb, w_ffn_rg).cpu().numpy())
                del hb, xb, yb, yn
            state_out.flush()
        del w_up, w_dn
    else:
        # Sparse MoE layer (layers 1..63)
        gate_w = g_gpu("feed_forward.gate_kernel").T.contiguous().float()
        router_bias = g_gpu("feed_forward.router_bias").float()
        exp_norm_w = g_gpu("feed_forward.expert_output_norm.scale").float()
        sh_norm_w = g_gpu("feed_forward.shared_expert_output_norm.scale").float()

        # 3a. Capture MoE pre-FFN input X (CPU BF16 [N, 8192]: 655K tok = 10.0 GiB) + routing (IDX, W) + global H_x
        X_cpu = torch.empty((N, H_DIM), dtype=BF16, device="cpu")
        IDX_cpu = torch.empty((N, TOP_K), dtype=torch.int32, device="cpu")
        W_cpu = torch.empty((N, TOP_K), dtype=torch.float32, device="cpu")
        h_x = HAcc(H_DIM)
        with tm("mlp_capture"):
            for a in range(0, N, 16384):
                b = min(N, a + 16384)
                hb = torch.from_numpy(state_out.read_slice(a, b)).to(DEV)
                xb = rms_norm(hb, w_pre_ffn_ln).to(BF16)
                w_, i_ = router_forward(xb, gate_w, router_bias)
                h_x.add(xb, tok_w_flat[a:b].to(DEV))
                X_cpu[a:b].copy_(xb.cpu())
                IDX_cpu[a:b].copy_(i_.to(torch.int32).cpu())
                W_cpu[a:b].copy_(w_.cpu())
                del hb, xb, w_, i_
        total_w = max(h_x.count, 1.0)
        Hs = h_x.H / total_w  # Normalized global input Hessian [8192, 8192] FP32 on GPU

        # 3b. Shared expert (6-bit)
        if replay_sf is not None:
            sh_up = Q.recon(load_replay_ot("feed_forward.shared_up_proj"), H_DIM, SHARED_INTER).T.contiguous().to(BF16)
            sh_dn = Q.recon(load_replay_ot("feed_forward.shared_down_proj"), SHARED_INTER, H_DIM).T.contiguous().to(BF16)
        else:
            sh_up = g_gpu("feed_forward.shared_up_proj").T.contiguous().to(BF16)
            sh_dn = g_gpu("feed_forward.shared_down_proj").T.contiguous().to(BF16)
            with tm("shared_quant"):
                ot_su, perr_su = Q.one(sh_up.T.contiguous(), h_x.H.clone(), h_x.count, Kd, p + "feed_forward.shared_up_proj", idx + args.seed_offset)
                wq_su = Q.recon(ot_su, H_DIM, SHARED_INTER)
                rep["proxy"]["shared_up"] = perr_su
                rep["werr"]["shared_up"] = rel_rms(wq_su.T, sh_up)
                note_scales(p + "feed_forward.shared_up_proj", ot_su, sh_up.T)
                put_pack(pack, p + "feed_forward.shared_up_proj", ot_su)
                sh_up = wq_su.T.contiguous().to(BF16)
                del wq_su, ot_su

                h_sd = HAcc(SHARED_INTER)
                for a in range(0, N, 16384):
                    b = min(N, a + 16384)
                    xb = X_cpu[a:b].to(DEV)
                    h_sd.add(relu2(F.linear(xb, sh_up)), tok_w_flat[a:b].to(DEV))
                    del xb
                ot_sd, perr_sd = Q.one(sh_dn.T.contiguous(), h_sd.H, h_sd.count, Kd, p + "feed_forward.shared_down_proj", idx + args.seed_offset)
                wq_sd = Q.recon(ot_sd, SHARED_INTER, H_DIM)
                rep["proxy"]["shared_down"] = perr_sd
                rep["werr"]["shared_down"] = rel_rms(wq_sd.T, sh_dn)
                rep["bits"]["shared"] = Kd
                note_scales(p + "feed_forward.shared_down_proj", ot_sd, sh_dn.T)
                put_pack(pack, p + "feed_forward.shared_down_proj", ot_sd)
                sh_dn = wq_sd.T.contiguous().to(BF16)
                del h_sd, wq_sd, ot_sd
        del h_x
        Q.q.get_temp_buffers.cache_clear()
        torch.cuda.empty_cache()

        # 3c. Sort routing assignments by expert ID for fast per-expert gathering
        flat_e = IDX_cpu.reshape(-1)
        tok_ids = torch.arange(N, dtype=torch.int32).repeat_interleave(TOP_K)
        order = torch.argsort(flat_e, stable=True)
        counts = torch.bincount(flat_e, minlength=N_EXPERTS)
        starts = torch.cumsum(counts, 0) - counts
        tok_s = tok_ids[order]
        w_s = W_cpu.reshape(-1)[order]
        tw_s = tok_w_flat[tok_s.long()]
        eff_w_s = w_s * tw_s  # routing weight * token Hessian weight (handles duplicate system-prompt downweighting!)

        p_mean = torch.zeros(N_EXPERTS, dtype=torch.float64).index_add_(0, flat_e.long(), (W_cpu.reshape(-1) * tok_w_flat[tok_ids.long()]).double()) / total_w
        rep["routed_min"], rep["routed_max"] = int(counts.min()), int(counts.max())

        # Per-expert target bit widths for this layer (1-based layer idx -> row idx-1 in u/d)
        u_lay = recipe["u"][idx - 1]  # shape (256,)
        d_lay = recipe["d"][idx - 1]  # shape (256,)
        e_list = list(range(N_EXPERTS)) if args.experts is None else list(range(min(N_EXPERTS, args.experts)))

        # Group experts by (K_up, K_dn) pair so every batch of B=4 shares identical K_up and K_dn!
        by_pair: dict[tuple[int, int], list[int]] = {}
        for e in e_list:
            by_pair.setdefault((int(u_lay[e]), int(d_lay[e])), []).append(e)
        rep["bits"]["expert_pairs"] = {f"{ku}/{kd}": len(es) for (ku, kd), es in sorted(by_pair.items())}

        per_exp_up_werr: dict[int, float] = {}
        per_exp_dn_werr: dict[int, float] = {}
        per_exp_up_px: dict[int, float | None] = {}
        per_exp_dn_px: dict[int, float | None] = {}

        if replay_sf is None:
            # Plain sample Xp for down_proj affinity_eps stabilization
            g_cpu = torch.Generator(device="cpu").manual_seed(1234 + idx)
            plain_n = min(N, args.plain_rows)
            plain_idx = torch.randperm(N, generator=g_cpu)[:plain_n].sort().values
            Xp = X_cpu[plain_idx].to(DEV)  # [plain_n, 8192] BF16 (~1.0 GiB for 65536 rows)
            Xp_w = tok_w_flat[plain_idx].to(DEV)
            Xp_w_sum = max(float(Xp_w.sum().item()), 1e-12)

            up_slice = sf.get_slice(p + "feed_forward.up_proj")
            dn_slice = sf.get_slice(p + "feed_forward.down_proj")
            eps = float(args.affinity_eps)
            EB = int(args.expert_batch)
            X_CACHE_CAP = 40960  # <= 640 MiB/expert (<= 2.5 GiB for B=4) -> eliminates 2nd CPU gather + H2D!

            def routed_cpu(e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                s, c = int(starts[e]), int(counts[e])
                return tok_s[s : s + c].long(), w_s[s : s + c], eff_w_s[s : s + c]

            batches: list[tuple[int, int, list[int]]] = []
            for (K_up, K_dn), pair_experts in sorted(by_pair.items()):
                for b0 in range(0, len(pair_experts), EB):
                    batches.append((K_up, K_dn, pair_experts[b0 : b0 + EB]))

            done_cnt = 0
            prev_pair: tuple[int, int] | None = None

            for bi, (K_up, K_dn, eb) in enumerate(batches):
                if prev_pair is not None and (K_up, K_dn) != prev_pair:
                    Q.q.get_temp_buffers.cache_clear()
                prev_pair = (K_up, K_dn)

                # Gather on main thread to avoid Windows cross-thread malloc/VirtualAlloc commit bloat (+80 GiB/layer!)
                batch_meta = [(e, *routed_cpu(e)) for e in eb]

                # 1) Build up_proj Hessians for batch eb (cache X_e on GPU when <= 40960 rows to reuse in down_hess!)
                with tm("up_hess"):
                    Hl_up: list[torch.Tensor] = []
                    Ws_up: list[torch.Tensor] = []
                    X_gpu_cache: list[torch.Tensor | None] = []
                    for e, rows_cpu, _, ew_cpu in batch_meta:
                        Ws_up.append(up_slice[e].to(DEV))
                        B_h = torch.zeros((H_DIM, H_DIM), dtype=torch.float32, device=DEV)
                        if rows_cpu.numel() <= X_CACHE_CAP:
                            xg = X_cpu[rows_cpu].to(DEV)
                            for i in range(0, xg.shape[0], 16384):
                                xc = xg[i : i + 16384].float()
                                ewc = ew_cpu[i : i + 16384].to(DEV)
                                B_h.addmm_((xc * ewc.unsqueeze(1)).T, xc)
                                del xc, ewc
                            X_gpu_cache.append(xg)
                            del xg
                        else:
                            for i in range(0, rows_cpu.numel(), 16384):
                                xc = X_cpu[rows_cpu[i : i + 16384]].to(DEV).float()
                                ewc = ew_cpu[i : i + 16384].to(DEV)
                                B_h.addmm_((xc * ewc.unsqueeze(1)).T, xc)
                                del xc, ewc
                            X_gpu_cache.append(None)
                        Hl_up.append(B_h.div_(total_w).add_(Hs, alpha=eps * float(p_mean[e].item())))
                        del B_h

                # 2) Quantize up_proj batch
                with tm("up_quant"):
                    ots_u, perrs_u = Q.batch(
                        Ws_up, Hl_up, [1.0] * len(eb), K_up, [f"{p}feed_forward.up_proj.{e}" for e in eb], idx + args.seed_offset
                    )
                del Hl_up

                wq_ups: list[torch.Tensor] = []
                with tm("up_install"):
                    for e, w_orig, ot, perr in zip(eb, Ws_up, ots_u, perrs_u):
                        wq = Q.recon(ot, H_DIM, MOE_INTER)
                        per_exp_up_werr[e] = rel_rms(wq, w_orig)
                        per_exp_up_px[e] = perr
                        note_scales(f"{p}feed_forward.up_proj.{e}", ot, w_orig)
                        put_pack(pack, f"{p}feed_forward.up_proj.{e}", ot)
                        wq_ups.append(wq.to(BF16))
                        del wq, w_orig, ot
                del Ws_up, ots_u

                # 3) Build down_proj Hessians on quantized up_proj activations (reusing cached X_e on GPU!)
                with tm("down_hess"):
                    Hl_dn: list[torch.Tensor] = []
                    cl_dn: list[float] = []
                    Ws_dn: list[torch.Tensor] = []
                    for (e, rows_cpu, _, ew_cpu), wq_u, xg in zip(batch_meta, wq_ups, X_gpu_cache):
                        Ws_dn.append(dn_slice[e].to(DEV))
                        Ha = torch.zeros((MOE_INTER, MOE_INTER), dtype=torch.float32, device=DEV)
                        if xg is not None:
                            for i in range(0, xg.shape[0], 16384):
                                ewc = ew_cpu[i : i + 16384].to(DEV)
                                a = relu2(xg[i : i + 16384] @ wq_u).float()
                                Ha.addmm_((a * ewc.unsqueeze(1)).T, a)
                                del a, ewc
                        else:
                            for i in range(0, rows_cpu.numel(), 16384):
                                xc = X_cpu[rows_cpu[i : i + 16384]].to(DEV)
                                ewc = ew_cpu[i : i + 16384].to(DEV)
                                a = relu2(xc @ wq_u).float()
                                Ha.addmm_((a * ewc.unsqueeze(1)).T, a)
                                del xc, a, ewc
                        # Plain background term
                        Hp = torch.zeros((MOE_INTER, MOE_INTER), dtype=torch.float32, device=DEV)
                        for i in range(0, Xp.shape[0], 16384):
                            ap = relu2(Xp[i : i + 16384] @ wq_u).float()
                            Hp.addmm_((ap * Xp_w[i : i + 16384].unsqueeze(1)).T, ap)
                            del ap
                        s_val = float(ew_cpu.sum().item())
                        Hl_dn.append(Hp.mul_(eps * s_val / Xp_w_sum).add_(Ha))
                        cl_dn.append((1.0 + eps) * max(s_val, 1e-12))
                        del Ha, Hp, wq_u, xg
                del X_gpu_cache, wq_ups, batch_meta

                # 4) Quantize down_proj batch
                with tm("down_quant"):
                    ots_d, perrs_d = Q.batch(
                        Ws_dn, Hl_dn, cl_dn, K_dn, [f"{p}feed_forward.down_proj.{e}" for e in eb], idx + args.seed_offset
                    )
                del Hl_dn

                # 5) Record down_proj werr and pack (no slow 20 GiB CPU scatter-add!)
                with tm("down_install"):
                    for e, w_orig, ot, perr in zip(eb, Ws_dn, ots_d, perrs_d):
                        wq_d = Q.recon(ot, MOE_INTER, H_DIM)
                        per_exp_dn_werr[e] = rel_rms(wq_d, w_orig)
                        per_exp_dn_px[e] = perr
                        note_scales(f"{p}feed_forward.down_proj.{e}", ot, w_orig)
                        put_pack(pack, f"{p}feed_forward.down_proj.{e}", ot)
                        del wq_d, w_orig, ot
                del Ws_dn, ots_d
                done_cnt += len(eb)

                if args.verbose or (done_cnt % 64 < EB and done_cnt >= 64) or done_cnt == len(e_list):
                    elapsed = time.perf_counter() - t0_wall
                    log(
                        f"   L{idx:02d} {done_cnt:3d}/{len(e_list)} ({K_up}/{K_dn}) | {elapsed:5.0f}s "
                        + " ".join(f"{k}={tm.t.get(k, 0):.0f}s" for k in ("up_hess", "up_quant", "down_hess", "down_quant", "down_install"))
                    )

            del Xp, Xp_w

        # Free ALL quantizer Hessians & trellis scratch buffers before GPU-resident chunked q_forward (~7.5 GiB peak VRAM!)
        del Hs, tok_s, w_s, tw_s, eff_w_s, tok_ids, order
        Q.q.get_temp_buffers.cache_clear()
        torch.cuda.empty_cache()

        # 3d. Fast GPU-resident chunked q_forward (ZERO 20 GiB moe_acc_cpu RAM, <= 8.5 GiB VRAM!)
        with tm("q_forward_moe"):
            chunk_M = min(N, 131072)  # 2.0 GiB X_gpu + 4.0 GiB moe_acc = 6.0 GiB VRAM (leaves >12 GiB headroom!)
            X_gpu_buf = torch.empty((chunk_M, H_DIM), dtype=BF16, device=DEV)
            moe_acc_buf = torch.empty((chunk_M, H_DIM), dtype=torch.float32, device=DEV)

            def get_q_ot(tname: str) -> dict[str, torch.Tensor]:
                if replay_sf is not None:
                    return load_replay_ot(tname)
                prefix = f"{p}{tname}."
                return {s: pack[prefix + s].to(DEV, non_blocking=True) for s in ("trellis", "suh", "svh", "mul1", "cptc") if (prefix + s) in pack}  # W7

            for m0 in range(0, N, chunk_M):
                m1 = min(N, m0 + chunk_M)
                M = m1 - m0
                X_gpu = X_gpu_buf[:M]
                moe_acc = moe_acc_buf[:M]
                X_gpu.copy_(X_cpu[m0:m1], non_blocking=False)
                moe_acc.zero_()

                idx_c = IDX_cpu[m0:m1].to(DEV, dtype=torch.int64)
                w_c = W_cpu[m0:m1].to(DEV)
                flat_ec = idx_c.reshape(-1)
                tok_ic = torch.arange(M, dtype=torch.int64, device=DEV).repeat_interleave(TOP_K)
                ord_c = torch.argsort(flat_ec, stable=True)
                cnt_c = torch.bincount(flat_ec, minlength=N_EXPERTS)
                st_c = torch.cumsum(cnt_c, 0) - cnt_c
                cnt_list = cnt_c.cpu().tolist()
                st_list = st_c.cpu().tolist()
                tok_sc = tok_ic[ord_c]
                w_sc = w_c.reshape(-1)[ord_c]
                del idx_c, w_c, flat_ec, tok_ic, ord_c, cnt_c, st_c

                for e in e_list:
                    c = cnt_list[e]
                    if c == 0:
                        continue
                    s = st_list[e]
                    r_e = tok_sc[s : s + c]
                    w_e = w_sc[s : s + c]
                    up_bf = Q.recon(get_q_ot(f"feed_forward.up_proj.{e}"), H_DIM, MOE_INTER).to(BF16)
                    dn_bf = Q.recon(get_q_ot(f"feed_forward.down_proj.{e}"), MOE_INTER, H_DIM).to(BF16)
                    sc_e = exp_norm_w[e]
                    for i0 in range(0, c, 16384):
                        r_sl = r_e[i0 : i0 + 16384]
                        w_sl = w_e[i0 : i0 + 16384]
                        y = (relu2(X_gpu[r_sl] @ up_bf) @ dn_bf).float()
                        y = F.rms_norm(y, (H_DIM,), eps=RMS_EPS) * sc_e
                        moe_acc.index_add_(0, r_sl, y.to(BF16).float() * w_sl.unsqueeze(1))
                        del y
                    del up_bf, dn_bf
                del tok_sc, w_sc

                # Combine routed MoE + shared expert + residual gate and write sequential chunk to state_out
                h_chunk = state_out.read_slice(m0, m1)
                for a in range(0, M, 16384):
                    b = min(M, a + 16384)
                    hb = torch.from_numpy(h_chunk[a:b]).to(DEV)
                    sh_out = rms_norm(F.linear(relu2(F.linear(X_gpu[a:b], sh_up)), sh_dn), sh_norm_w)
                    y_moe = moe_acc[a:b].to(BF16) + sh_out
                    y_norm = rms_norm(y_moe.float(), w_post_ffn_ln)
                    h_chunk[a:b] = residual_gate(y_norm, hb, w_ffn_rg).cpu().numpy()
                    del hb, sh_out, y_moe, y_norm
                state_out.write_slice(m0, h_chunk)
                del h_chunk
            state_out.flush()
            del X_gpu_buf, moe_acc_buf

        # Optional per-layer router diagnostics (tiny: counts + sample idx)
        if args.save_router_stats:
            rdir = Path(args.work) / "router_q"
            rdir.mkdir(parents=True, exist_ok=True)
            save_file(
                {
                    "counts": counts.to(torch.int32).contiguous(),
                    "idx": IDX_cpu.to(torch.uint8).contiguous(),
                    "w": W_cpu.to(torch.float16).contiguous(),
                },
                str(rdir / f"layer-{idx:02d}.safetensors"),
            )

        if per_exp_up_werr:
            rep["werr"]["up_mean"] = float(np.mean(list(per_exp_up_werr.values())))
            rep["werr"]["down_mean"] = float(np.mean(list(per_exp_dn_werr.values())))
            rep["experts_done"] = len(per_exp_up_werr)
            rep["per_expert_down_proxy"] = {str(e): per_exp_dn_px[e] for e in sorted(per_exp_dn_px)}

        del X_cpu, IDX_cpu, W_cpu, sh_up, sh_dn, gate_w, router_bias, exp_norm_w, sh_norm_w

    rep["native_sha256"] = dict(NATIVE_SHA)
    rep["scale_zero_evidence"] = {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_idx")} for k, v in SCALE_EV.items()}
    rep["seconds"] = round(time.perf_counter() - t0_wall, 1)
    rep["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    rep["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 2)  # W7B: allocator reservation (fragmentation headroom)
    rep["timers"] = {k: round(v, 1) for k, v in tm.t.items()}
    del sf, replay_sf
    Q.q.get_temp_buffers.cache_clear()
    torch.cuda.empty_cache()
    return (None if replay_pack_path is not None else pack), rep



# ---------------------------------------------------------------------------- W7: manifest binding

CODE_FILES = ("tools/wave7b/ergoq_w7.py", "tools/wave7b/codec.py", "tools/wave7b/codebooks.py", "tools/wave7b/arch.py",
              "tools/wave7b/orchestrate.py", "tools/wave7b/verify_w7.py", "tools/wave7b/scale_policy.py", "tools/wave7b/reader_np.py",
              "tools/wave7b/reader_fwd.py", "tools/wave7b/eval_w7.py", "runs/wave7a-repair/w7a.py", "tools/fetch_ergo_bf16_experts.py", "runs/cptc-accel/cptc_accel.py",
              "runs/cptc-accel/build/cptc_viterbi_ext.cp311-win_amd64.pyd", "runs/cptc-accel/build/kernels_fp32_exact.fatbin",
              "runs/cptc-accel/build/kernels_exl3_lut.fatbin", "runs/wave6-cptc/cptc_lib.py", "tools/ergo_pipeline_v2/exl3_mul1.py")


def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def code_hashes() -> dict[str, str]:
    import exllamav3.modules.quant.exl3_lib.quantize as _qm
    out = {rel: sha256_file(ROOT / rel) for rel in CODE_FILES}
    out["exllamav3/quantize.py"] = sha256_file(Path(_qm.__file__))
    return out


def runtime_versions() -> dict[str, str]:
    import safetensors
    import exllamav3
    return {"torch": torch.__version__, "cuda": str(torch.version.cuda), "numpy": np.__version__, "safetensors": safetensors.__version__,
            "exllamav3": getattr(exllamav3, "__version__", "unknown"), "python": sys.version.split()[0], "bf16_revision": REV}


def verify_input(rec: dict, what: str) -> Path:
    """Re-hash a bound input file at use; abort on any content change at the known path."""
    pth = Path(rec["path"])
    if "sha256" not in rec or sha256_file(pth) != rec["sha256"]:
        log(f"!! bound input {what} changed or unbound: {pth.name}")
        raise W7Abort(EXIT_BINDING)
    return pth


def load_approval(path: str | None, man: dict) -> dict:
    """Owner approval scope, re-checked by the worker itself (no orchestrator path can bypass it)."""
    if not path:
        if man["mode"] == "full":
            log("!! full-mode manifest requires an owner approval scope file")
            raise W7Abort(EXIT_BINDING)
        return {"scope": "smoke", "through_layer": N_LAYERS - 1, "finish": True}
    ap_ = json.loads(Path(path).read_text(encoding="utf-8"))
    if ap_.get("manifest_sha256") != man["manifest_sha256"] or ap_.get("arm") != man["arm"]:
        log("!! approval does not bind this manifest/arm")
        raise W7Abort(EXIT_BINDING)
    if ap_.get("scope") == "first_chunk":
        return {"scope": "first_chunk", "through_layer": 1, "finish": False, "raw": ap_}
    if ap_.get("scope") == "continuation":
        return {"scope": "continuation", "through_layer": int(ap_.get("through_layer", N_LAYERS - 1)), "finish": bool(ap_.get("finish", True)),
                "base_commit": ap_.get("base_commit"), "raw": ap_}
    log(f"!! unknown approval scope {ap_.get('scope')!r}")
    raise W7Abort(EXIT_BINDING)


def load_manifest(path: Path, expect_sha: str) -> dict[str, Any]:
    man = json.loads(path.read_text(encoding="utf-8"))
    body = {k: v for k, v in man.items() if k != "manifest_sha256"}
    sha = canonical_sha(body)
    if sha != man.get("manifest_sha256") or sha != expect_sha:
        raise W7Abort(EXIT_BINDING)
    if man.get("schema") != "w7-arm-manifest/2":
        raise W7Abort(EXIT_BINDING)
    return man


def load_w7_recipe(man: dict[str, Any]) -> dict[str, Any]:
    rp = Path(man["recipe"]["path"])
    if sha256_file(rp) != man["recipe"]["sha256"]:
        log(f"!! recipe hash mismatch: {rp}")
        raise W7Abort(EXIT_BINDING)
    raw = json.loads(rp.read_text(encoding="utf-8"))
    u = np.asarray(raw["u"], dtype=np.int32)
    d = np.asarray(raw["d"], dtype=np.int32)
    dl = np.asarray(raw["dense_bits_layer"], dtype=np.int32)
    if u.shape != (N_LAYERS - 1, N_EXPERTS) or d.shape != u.shape or dl.shape != (N_LAYERS,):
        raise ValueError(f"recipe shapes u{u.shape} d{d.shape} dense{dl.shape} do not match arch {ARCH_NAME}")
    if int(raw.get("head_bits", 16)) != 16:
        raise ValueError("Wave 7 requires the exact BF16 head")
    return {"name": raw.get("name", rp.stem), "u": u, "d": d, "dense_bits_layer": dl, "dense_bits": int(dl.max()), "head_bits": 16}


def est_layer_bytes(recipe: dict[str, Any], idx: int) -> int:
    """Upper-bound payload of one layer file (trellis + scales + native tensors), for the pre-layer disk guard."""
    Kd = int(recipe["dense_bits_layer"][idx])
    qkv = (N_HEADS + 2 * N_KV_HEADS) * HEAD_DIM
    dense = H_DIM * qkv + H_DIM * H_DIM
    if idx == 0:
        dense += 2 * H_DIM * DENSE_INTER
        routed = 0
    else:
        dense += 2 * H_DIM * SHARED_INTER
        routed = int(H_DIM * MOE_INTER * (recipe["u"][idx - 1].astype(np.int64) + recipe["d"][idx - 1]).sum())
    native = (N_EXPERTS * H_DIM + H_DIM * N_EXPERTS) * 4 + 64 * H_DIM * 4
    scales = 2 * (N_EXPERTS * 2 * (H_DIM + MOE_INTER)) + 8 * (H_DIM + DENSE_INTER)
    return (dense * Kd + routed) // 8 + native + scales + (16 << 20)


def finish_need_bytes() -> int:
    """C2 (w7r-20261221-02): top.safetensors keeps the embedding in its source dtype unless it is exactly BF16; the Ergo
    embedding is F32 (8.00 GiB) and the head BF16 (4.00 GiB), i.e. 12,884,935,008 B. Reserve F32 embedding + BF16 head
    + 64 MiB for norm, metadata, config, widths and SHA256SUMS (the old 2+2 byte guard undercounted by 3.94 GiB)."""
    return VOCAB_SIZE * H_DIM * 4 + VOCAB_SIZE * H_DIM * 2 + (64 << 20)


def disk_guard(out_dir: Path, work_dir: Path, need_out: int, min_free_out: float, min_free_work: float, what: str) -> None:
    fo, fw = shutil.disk_usage(str(out_dir)).free, shutil.disk_usage(str(work_dir)).free
    if fo - need_out < min_free_out * 2**30 or fw < min_free_work * 2**30:
        log(f"!! DISK GUARD before {what}: out free {fo / 2**30:.1f} GiB (needs {need_out / 2**30:.2f} + reserve {min_free_out}), "
            f"work free {fw / 2**30:.1f} GiB (reserve {min_free_work}). Stopping without retry.")
        raise W7Abort(EXIT_DISK)


# ---------------------------------------------------------------------------- Finish (exact BF16 head + top.safetensors)

def finish_checkpoint_w7(man: dict[str, Any], Q: Any, cal: CalibPack, recipe: dict[str, Any], prog: dict[str, Any], out_dir: Path) -> None:
    Q.q.get_temp_buffers.cache_clear()
    torch.cuda.empty_cache()
    head_src, emb_src = verify_input(man["head_src"], "head"), verify_input(man["embed_src"], "embedding")
    for fn_, h_ in man.get("config_files", {}).items():
        if sha256_file(Path(man["config_src"]) / fn_) != h_:
            log(f"!! bound config file changed: {fn_}")
            raise W7Abort(EXIT_BINDING)
    log(f"Finishing checkpoint: exact BF16 lm_head from {head_src.name}, embedding from {emb_src.name}")
    with safe_open(str(head_src), framework="pt", device="cpu") as f:
        nw = f.get_tensor("norm.weight")
        head_bf16 = f.get_tensor("output.weight")
    if head_bf16.dtype != BF16 or tuple(head_bf16.shape) != (VOCAB_SIZE, H_DIM):
        raise ValueError(f"head {head_bf16.dtype} {tuple(head_bf16.shape)} is not BF16 [{VOCAB_SIZE}, {H_DIM}]")
    with safe_open(str(emb_src), framework="pt", device="cpu") as f:
        emb = f.get_tensor("tok_embeddings.weight")
    pack: dict[str, torch.Tensor] = {"norm.weight": nw.contiguous(), "output.weight": head_bf16.contiguous()}
    exact_bf16 = bool(torch.equal(emb.to(BF16).float(), emb.float()))
    pack["tok_embeddings.weight"] = (emb.to(BF16) if exact_bf16 else emb).contiguous()
    del emb, head_bf16
    tmp = out_dir / "top.safetensors.tmp"
    save_file(pack, str(tmp), metadata={"format": "pt", "head_bits": "16", "head_format": "bf16_exact",
                                        "embedding_dtype": str(pack["tok_embeddings.weight"].dtype)})
    os.replace(tmp, out_dir / "top.safetensors")
    del pack

    u_arr, d_arr = recipe["u"], recipe["d"]
    np.savez_compressed(out_dir / "recipe_widths.npz", u=u_arr.astype(np.uint8), d=d_arr.astype(np.uint8),
                        dense_bits_layer=recipe["dense_bits_layer"].astype(np.uint8))
    codec_desc = Q.descriptor()
    atomic_write_text(out_dir / "codec.json", json.dumps(codec_desc, indent=1))
    cfg_src = Path(man["config_src"])
    cfg = json.loads((cfg_src / "config.json").read_text(encoding="utf-8"))
    e_w = (N_LAYERS - 1) * N_EXPERTS * 2 * H_DIM * MOE_INTER
    qkv = (N_HEADS + 2 * N_KV_HEADS) * HEAD_DIM
    dense_l = [H_DIM * qkv + H_DIM * H_DIM + (2 * H_DIM * DENSE_INTER if l == 0 else 2 * H_DIM * SHARED_INTER) for l in range(N_LAYERS)]
    dense_bits_w = sum(w * int(b) for w, b in zip(dense_l, recipe["dense_bits_layer"]))
    head_w = VOCAB_SIZE * H_DIM
    e_bits = float((u_arr + d_arr).mean() / 2.0)
    total_bpw = (e_w * e_bits + dense_bits_w + head_w * 16) / (e_w + sum(dense_l) + head_w)
    cfg["quantization_config"] = {
        "quant_method": "exl3",
        "codebook": man["codebook"],
        "layout": f"{W7C.FORMAT}-{W7C.FORMAT_VERSION}",
        "codec": codec_desc,
        "bits_per_weight": round(total_bpw, 4),
        "routed_mean_bpw": round(e_bits, 4),
        "head_bits": 16,
        "head_format": "bf16_exact",
        "dense_bits_layer": [int(x) for x in recipe["dense_bits_layer"]],
        "per_expert_widths": True,
        "widths_file": "recipe_widths.npz",
        "max_pairs_per_layer": int(max(len({(int(a), int(b)) for a, b in zip(u_arr[l], d_arr[l])}) for l in range(N_LAYERS - 1))),
        "gpu_pairs_by_layer": [sorted({f"{int(u_arr[l, e])}/{int(d_arr[l, e])}" for e in range(N_EXPERTS)}) for l in range(N_LAYERS - 1)],
        "source": man["source"].get("label", f"Amazon-FMR/Ergo-bf16@{REV}"),
        "quantizer": "ergoq_w7 (Wave 7; FP32 Viterbi search via cptc_viterbi_ext:cptc_lut_fp32)",
        "recipe_name": recipe["name"],
        "arm": man["arm"],
        "arm_manifest_sha256": man["manifest_sha256"],
        "calibration": {"pack": man["calibration"]["label"], "pack_sha256": man["calibration"].get("sha256"),
                        "raw_tokens": int(cal.total_tokens), "effective_tokens": round(float(cal.flat_tok_w().sum().item()), 1),
                        "affinity_eps": float(man["settings"]["affinity_eps"]), "plain_rows": int(man["settings"]["plain_rows"]),
                        "seed_offset": int(man["settings"]["seed_offset"])},
    }
    atomic_write_text(out_dir / "config.json", json.dumps(cfg, indent=2))
    for fn in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE.md"):
        if (cfg_src / fn).exists() and not (out_dir / fn).exists():
            shutil.copy2(cfg_src / fn, out_dir / fn)
    if man["codebook"] == W7CB.CPTC_NAME:
        notice = ROOT / "runs/cptc-accel/NOTICE.md"
        if notice.exists():
            shutil.copy2(notice, out_dir / "NOTICE-CPTC.md")
    atomic_write_text(out_dir / "quantization_report.json", json.dumps(
        {"recipe": recipe["name"], "arm": man["arm"], "codebook": man["codebook"], "head": {"bits": 16, "format": "bf16_exact"},
         "layers": prog["reports"]}, indent=1))
    sums = []
    for fn in sorted(p.name for p in out_dir.iterdir() if p.is_file() and not p.name.endswith(".tmp") and p.name != "SHA256SUMS"):
        sums.append(f"{sha256_file(out_dir / fn)}  {fn}\n")
    atomic_write_text(out_dir / "SHA256SUMS", "".join(sums))
    log("Checkpoint finished and SHA256SUMS written.")


# ---------------------------------------------------------------------------- W7 main driver

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Wave 7 L0-63 builder. Launched only by the Wave 7 orchestrator with a frozen arm manifest.")
    ap.add_argument("--arm-manifest", required=True)
    ap.add_argument("--manifest-sha", required=True)
    ap.add_argument("--lock-token", required=True)
    ap.add_argument("--stop-after", type=int, required=True, help="Last layer of this chunk (inclusive).")
    ap.add_argument("--prefetch-next", action="store_true")
    ap.add_argument("--finish", action="store_true")
    ap.add_argument("--finish-only", action="store_true", help="W7B: next==N_LAYERS, finished==false: finish without encoding any layer.")
    ap.add_argument("--approval", default=None, help="W7B: owner approval scope file (required for full-mode manifests).")
    ap.add_argument("--min-free-out-gib", type=float, required=True)
    ap.add_argument("--min-free-work-gib", type=float, required=True)
    ap.add_argument("--download-workers", type=int, default=8)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    man = load_manifest(Path(args.arm_manifest), args.manifest_sha)
    set_arch(man["arch"])
    st = man["settings"]
    if man["mode"] not in ("smoke", "full"):
        raise W7Abort(EXIT_BINDING)
    if man["mode"] == "full" and (st.get("experts_cap") is not None or man["calibration"]["kind"] == "synthetic" or man["arch"] != "ergo"):
        log("!! a full-mode manifest may not cap experts, use synthetic calibration or a miniature architecture")
        raise W7Abort(EXIT_BINDING)
    ch = code_hashes()
    if ch != man["code"]:
        log(f"!! code differs from the frozen manifest: {sorted(k for k in ch if ch[k] != man['code'].get(k))}")
        raise W7Abort(EXIT_BINDING)

    if man.get("runtime") is not None and man["runtime"] != runtime_versions():
        log(f"!! runtime differs from the frozen manifest: {man['runtime']} -> {runtime_versions()}")
        raise W7Abort(EXIT_BINDING)
    # C3 (w7r-20261221-02): frozen BF16 index / headers digests re-checked before any layer write or download
    import orchestrate as _O
    src_ok, src_err = _O.verify_source_index(man["source"])
    if not src_ok:
        log(f"!! BF16 source index/headers differ from the frozen manifest: {src_err}")
        raise W7Abort(EXIT_BINDING)
    approval = load_approval(args.approval, man)
    if int(args.stop_after) > approval["through_layer"]:
        log(f"!! stop-after L{args.stop_after} exceeds the approved boundary L{approval['through_layer']} ({approval['scope']})")
        raise W7Abort(EXIT_BINDING)
    if (args.finish or args.finish_only) and not approval["finish"]:
        log(f"!! finish is not within the approved scope ({approval['scope']})")
        raise W7Abort(EXIT_BINDING)

    out_dir, work_dir = Path(man["out"]), Path(man["work"])
    lock = work_dir / "RUN.lock"
    try:
        lk = json.loads(lock.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        lk = {}
    if lk.get("token") != args.lock_token or lk.get("manifest_sha256") != man["manifest_sha256"]:
        log("!! run lock missing or held by another run")
        raise W7Abort(EXIT_BINDING)

    torch.cuda.set_per_process_memory_fraction(float(st["vram_frac"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # args namespace consumed by the (unchanged) layer pass
    lay_args = argparse.Namespace(max_attn_tokens=int(st["max_attn_tokens"]), seed_offset=int(st["seed_offset"]),
                                  affinity_eps=float(st["affinity_eps"]), plain_rows=int(st["plain_rows"]),
                                  expert_batch=int(st["expert_batch"]), experts=st.get("experts_cap"), verbose=args.verbose,
                                  save_router_stats=bool(st.get("save_router_stats", False)), work=str(work_dir))

    recipe = load_w7_recipe(man)
    calm = man["calibration"]
    if calm["kind"] == "synthetic":
        cal = CalibPack.synthetic(int(calm["rows"]), int(calm["cols"]), int(calm["seed"]))
    else:
        cp = Path(calm["path"])
        if sha256_file(cp) != calm["sha256"]:
            log("!! calibration pack hash mismatch")
            raise W7Abort(EXIT_BINDING)
        cal = CalibPack.load(cp)
    log(f"W7 arm {man['arm']} ({man['codebook']}) | recipe {recipe['name']} | calib {len(cal.seqs)} seqs, {cal.total_tokens:,} tok | arch {ARCH_NAME}")

    src_m = man["source"]
    bf16_dir = Path(src_m["bf16_dir"]) if src_m.get("bf16_dir") else None
    src, layer_shards, top_shard = resolve_bf16_shards(bf16_dir, Path(src_m["meta_cache"]))
    shard_tmp = Path(src_m.get("shard_dir") or (work_dir / "bf16-shards-tmp"))

    from exllamav3.modules.quant.exl3_lib import quantize as q
    q.NO_SWAP = True
    install_fast_exl3_patches(q)
    rates = sorted(set(int(x) for x in np.unique(recipe["u"])) | set(int(x) for x in np.unique(recipe["d"])) | set(int(x) for x in recipe["dense_bits_layer"]))
    Q = W7C.CodecEngine(q, man["codebook"], man["backend"], DEV, tuple(rates), str(work_dir / "debug"))
    if {str(k): v for k, v in Q.lut_sha.items()} != man["lut_sha256"]:
        log("!! LUT digests differ from the frozen manifest")
        raise W7Abort(EXIT_BINDING)
    rope = RopeCache(DEV)

    prog_path = work_dir / "progress.json"
    qs_paths = [work_dir / f"qs_{k}.f32" for k in (0, 1)]
    if prog_path.exists():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        if prog.get("arm") != man["arm"] or prog.get("manifest_sha256") != man["manifest_sha256"] or prog.get("codebook") != man["codebook"]:
            log(f"!! progress belongs to arm {prog.get('arm')} / manifest {str(prog.get('manifest_sha256'))[:12]}: refusing cross-arm or stale state")
            raise W7Abort(EXIT_BINDING)
    else:
        stale = [p.name for p in qs_paths if p.exists()] + sorted(p.name for p in out_dir.glob("layer-*.safetensors"))
        if stale:
            log(f"!! fresh run but state/output already present ({stale[:4]}...): refusing to reuse unbound state")
            raise W7Abort(EXIT_BINDING)
        if approval["scope"] == "continuation":
            log("!! a continuation approval cannot start a fresh build (the first chunk must be run and reviewed first)")
            raise W7Abort(EXIT_BINDING)
        prog = {"arm": man["arm"], "manifest_sha256": man["manifest_sha256"], "codebook": man["codebook"], "next": 0,
                "embedded": False, "committed": {}, "reports": [], "state_digest": None, "state_blocks": None,
                "runtime": runtime_versions(), "finished": False}
    states = [FlatStateFile(p, cal.total_tokens) for p in qs_paths]

    # W7B resume verification: runtime unchanged, exact contiguous committed prefix, EVERY committed layer and its scale
    # evidence re-hashed in full, and the full live FP32 state re-hashed block by block.
    if prog.get("runtime") != runtime_versions():
        log(f"!! runtime changed since this build started: {prog.get('runtime')} -> {runtime_versions()}")
        raise W7Abort(EXIT_BINDING)
    nxt = int(prog["next"])
    if sorted(int(k) for k in prog["committed"]) != list(range(nxt)):
        log(f"!! committed layers are not exactly the contiguous prefix L0-L{nxt - 1}")
        raise W7Abort(EXIT_INTEGRITY)
    for k, c in sorted(prog["committed"].items(), key=lambda kv: int(kv[0])):
        pth = out_dir / f"layer-{int(k):03d}.safetensors"
        if not pth.exists() or pth.stat().st_size != c["bytes"] or sha256_file(pth) != c["sha256"]:
            log(f"!! committed layer {k} missing, resized or altered")
            raise W7Abort(EXIT_INTEGRITY)
        evp = out_dir / f"scale_evidence-{int(k):03d}.json"
        if c.get("evidence_sha256") and (not evp.exists() or sha256_file(evp) != c["evidence_sha256"]):
            log(f"!! scale evidence for committed layer {k} missing or altered")
            raise W7Abort(EXIT_INTEGRITY)
    if prog["embedded"]:
        if state_digest(states[nxt % 2]) != prog["state_digest"]:
            log("!! live FP32 state does not match the committed state digest (stale or foreign state)")
            raise W7Abort(EXIT_INTEGRITY)
        if prog.get("state_blocks") is not None and state_block_digests(states[nxt % 2]) != prog["state_blocks"]:
            log("!! live FP32 state is corrupt (full block digest mismatch)")
            raise W7Abort(EXIT_INTEGRITY)
    if approval["scope"] == "continuation":
        bc = approval.get("base_commit") or {}
        ok = all(prog["committed"].get(k, {}).get("sha256") == v for k, v in (bc.get("layers") or {}).items()) and bool(bc.get("layers"))
        if nxt == int(bc.get("next", -1)):
            ok = ok and hashlib.sha256("".join(prog.get("state_blocks") or []).encode()).hexdigest() == bc.get("state_blocks_sha256")
        if not ok:
            log("!! continuation approval does not bind this exact reviewed commit")
            raise W7Abort(EXIT_BINDING)
    if prog.get("finished"):
        log("build already finished; nothing to do")
        raise W7Abort(0)
    if nxt == N_LAYERS and not args.finish_only:
        log("!! all layers committed but not finished: rerun with --finish-only (no layer is re-encoded)")
        raise W7Abort(EXIT_BINDING)
    if args.finish_only and nxt != N_LAYERS:
        log(f"!! --finish-only requires all {N_LAYERS} layers committed (next={nxt})")
        raise W7Abort(EXIT_BINDING)

    def save_prog() -> None:
        atomic_write_text(prog_path, json.dumps(prog, indent=1))

    def get_shard_path(sh_name: str) -> Path:
        if bf16_dir is not None:
            return bf16_dir / sh_name
        assert src is not None
        return download_shard(src, sh_name, shard_tmp / sh_name, workers=args.download_workers)

    if not prog["embedded"]:
        emb_src = verify_input(man["embed_src"], "embedding")
        log(f"Embedding {cal.total_tokens:,} tokens from {emb_src.name}...")
        with safe_open(str(emb_src), framework="pt", device="cpu") as f:
            emb_full = f.get_tensor("tok_embeddings.weight").float().numpy()
        flat_ids = np.concatenate([ids for ids, _ in cal.seqs])
        for a in range(0, cal.total_tokens, 32768):
            b = min(cal.total_tokens, a + 32768)
            states[0].write_slice(a, emb_full[flat_ids[a:b]])
        del emb_full, flat_ids
        states[0].flush()
        prog["embedded"] = True
        prog["state_digest"] = state_digest(states[0])
        prog["state_blocks"] = state_block_digests(states[0])
        prog.setdefault("state_history", {})["0"] = hashlib.sha256("".join(prog["state_blocks"]).encode()).hexdigest()
        save_prog()

    start_l = int(prog["next"])
    last_l = -1 if args.finish_only else min(N_LAYERS - 1, int(args.stop_after), approval["through_layer"])
    pf_cap = min(N_LAYERS - 1, approval["through_layer"])  # never prefetch beyond the approved boundary
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    pending: dict[int, Future] = {}

    def queue_layer(l_idx: int) -> None:
        max_prefetch = min(pf_cap, last_l + (1 if args.prefetch_next else 0))
        if 0 <= l_idx <= max_prefetch and l_idx not in pending:
            sh = layer_shards[l_idx]
            if bf16_dir is not None:
                fut: Future = Future()
                fut.set_result(bf16_dir / sh)
                pending[l_idx] = fut
            else:
                assert src is not None
                pending[l_idx] = prefetch_pool.submit(download_shard, src, sh, shard_tmp / sh, args.download_workers)

    try:
        with torch.inference_mode():
            if start_l <= last_l:
                queue_layer(start_l)
            for idx in range(start_l, last_l + 1):
                disk_guard(out_dir, work_dir, est_layer_bytes(recipe, idx), args.min_free_out_gib, args.min_free_work_gib, f"L{idx}")
                shard_path = pending.pop(idx).result()
                queue_layer(idx + 1)
                torch.cuda.reset_peak_memory_stats()
                n_fb0 = len(Q.q_fallback_keys)
                pack, rep = run_layer_streaming(lay_args, idx, shard_path, Q, rope, cal, states[idx % 2], states[(idx + 1) % 2], recipe, None)
                assert pack is not None
                kmap = {}
                for name in pack:
                    if name.endswith(".trellis"):
                        base = name[: -len(".trellis")]
                        grp = {s: pack[f"{base}.{s}"] for s in ("trellis", "suh", "svh", "mul1", "cptc") if f"{base}.{s}" in pack}
                        cb, K = W7C.identify(grp)
                        if cb != man["codebook"]:
                            raise W7C.CodecError(f"{base}: {cb} tensor in a {man['codebook']} build")
                        kmap[base] = K
                tmp = out_dir / f"layer-{idx:03d}.safetensors.tmp"
                meta = {"format": "pt", "layer": str(idx), "bits": json.dumps(rep["bits"]),
                        "ergoq_w7": json.dumps({"format": W7C.FORMAT, "version": W7C.FORMAT_VERSION, "arm": man["arm"],
                                                "codebook": man["codebook"], "manifest_sha256": man["manifest_sha256"], "layer": idx,
                                                "tensors": kmap}, sort_keys=True)}
                save_file(pack, str(tmp), metadata=meta)
                os.replace(tmp, out_dir / f"layer-{idx:03d}.safetensors")
                del pack
                gc.collect()
                torch.cuda.empty_cache()
                lp = out_dir / f"layer-{idx:03d}.safetensors"
                rep["codec_backend_counters"] = Q.snap()
                rep["q_fallback_keys"] = list(Q.q_fallback_keys[n_fb0:])  # C5: per-layer uncalibrated-fallback tensors
                # W7B: stored natives must equal the source content hashed at read time
                with safe_open(str(lp), framework="pt", device="cpu") as chk:
                    bad = [k for k, h in rep["native_sha256"].items() if tensor_sha(chk.get_tensor(k)) != h]
                if bad or not rep["native_sha256"]:
                    log(f"!! stored native tensors differ from source at write time: {bad[:4]}")
                    raise W7Abort(EXIT_INTEGRITY)
                evp = out_dir / f"scale_evidence-{idx:03d}.json"
                atomic_write_text(evp, json.dumps({"layer": idx, "arm": man["arm"], "manifest_sha256": man["manifest_sha256"],
                                                   "tensors": SCALE_EV}, sort_keys=True))
                prog["committed"][str(idx)] = {"sha256": sha256_file(lp), "bytes": lp.stat().st_size, "evidence_sha256": sha256_file(evp),
                                               "native_sha256": rep["native_sha256"], "source_shard": rep["source_shard"],
                                               "peak_vram_gib": rep["peak_vram_gib"], "peak_reserved_gib": rep.get("peak_reserved_gib")}
                prog["next"] = idx + 1
                prog["state_digest"] = state_digest(states[(idx + 1) % 2])
                prog["state_blocks"] = state_block_digests(states[(idx + 1) % 2])
                prog.setdefault("state_history", {})[str(idx + 1)] = hashlib.sha256("".join(prog["state_blocks"]).encode()).hexdigest()
                prog["reports"].append(rep)
                atomic_write_text(work_dir / f"report-{idx:03d}.json", json.dumps(rep, indent=1))
                save_prog()
                log(f"L{idx:02d} COMMITTED | {rep['seconds']:.1f}s | peak={rep['peak_vram_gib']:.2f}GiB | werr={rep['werr']}")

            if (args.finish or args.finish_only) and prog["next"] == N_LAYERS:
                disk_guard(out_dir, work_dir, finish_need_bytes(), args.min_free_out_gib, args.min_free_work_gib, "finish")
                finish_checkpoint_w7(man, Q, cal, recipe, prog, out_dir)
                prog["finished"] = True
                save_prog()
    finally:
        for fut in pending.values():
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                log(f"prefetch error: {e!r}")
        prefetch_pool.shutdown(wait=True)
        for s in states:
            s.close()
        Q.close()
    log("ergoq_w7 chunk complete.")


if __name__ == "__main__":
    main()
