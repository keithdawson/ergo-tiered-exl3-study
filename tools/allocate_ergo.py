#!/usr/bin/env python3
"""Standalone, RunPod-ready EXL3 bit-width & EP4+CPU allocator for Ergo 1.1T.

Zero private local paths. NumPy-only. Runs immediately inside a fresh clone of
`ergo-tiered-exl3-study` using `data/buy-sell-map/`, `data/claude-wave3-review/`,
`data/routing/v2/routes.npz`, `data/hbp-reference/`, and `data/ep4-replay/` —
and accepts drop-in RunPod empirical overrides once Tests 1-2 complete.

Key design principles (from `docs/CLAUDE_BUY_SELL_MARGIN_MAP.md`):
  - Exact per-layer menu-constrained Lagrangian DP (2-pair, 3-pair, or unconstrained).
  - Exact Ergo byte accounting: 4 MiB per bit per expert projection (+80 KiB metadata
    per expert; 126.0 GiB per routed bpw across 63 x 256 experts).
  - Empirical safety envelope by default: allows cheap early sells (L1-8,13,14 down 3->2;
    optional L9-20 up 3->2) while blocking mid/late 3->2 traps (L16-63 2-bit cuts).
  - Drop-in RunPod overrides:
      --layer-weights  per-layer propagation / KL exchange-rate multipliers (1..63)
      --move-prices    empirical single-bit buy/sell price overrides or multipliers
      --extra-traffic  second corpus routing counts / output energy P_e (corpus union!)
      --down-proxy     Hawk quantization_report.json (or (63,256) array) down-proxy tie-breaker
      --envelope       custom per-layer caps / allowed pair menus
  - Supports both:
      --mode pure-vram   (every expert in GPU VRAM; exact target GiB or bpw)
      --mode hybrid-ep4  (4-way EP anti-affinity placement + minimax CPU eviction at --gpu-cap-gib,
                          with optional --restore-cpu-to-base for zero-VRAM late-layer recovery)

Examples:
  # 1) Byte-neutral 3.08-BS swap against Hawk 3.08 v2 (385 GiB routed, 3-pair/layer):
  python tools/allocate_ergo.py --base 3.08v2 --target-gib 385.0 --envelope strict-308 --max-pairs 3

  # 2) Pure-VRAM 2.90 bpw (365.4 GiB routed) avoiding all late 3->2 cuts:
  python tools/allocate_ergo.py --base 3.08v2 --target-bpw 2.90 --envelope empirical --max-pairs 3

  # 3) Hybrid 4x96 GiB EP4+CPU at 67 GiB/GPU (2M KV floor) with CPU-resident late recovery:
  python tools/allocate_ergo.py --base 3.08v2 --target-gib 375.0 --mode hybrid-ep4 --gpu-cap-gib 67.0 --restore-cpu-to-base

  # 4) Dump self-documented JSON override templates for RunPod outputs:
  python tools/allocate_ergo.py --dump-templates runpod_templates/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

N_LAYERS = 63
N_EXPERTS = 256
GIB_PER_ROUTED_BPW = 126.0  # 63 * 256 * 2 * 8192 * 4096 / 8 / 2^30
MIB_PER_BIT = 4.0           # 1 projection (8192 x 4096) at 1 bit = 4 MiB
META_MIB_PER_EXPERT = 80.0 / 1024.0  # suh/svh fp16 + expert_output_norm f32
EXPERT_META_GIB = N_LAYERS * N_EXPERTS * META_MIB_PER_EXPERT / 1024.0  # 1.2305 GiB
DENSE_6BIT_GIB = 14.52      # 6-bit attention + dense layer 0 + shared experts + 6-bit head

PAIRS: list[tuple[int, int]] = [(u, d) for u in (2, 3, 4) for d in (2, 3, 4)]
PAIR_TO_ID: dict[tuple[int, int], int] = {p: i for i, p in enumerate(PAIRS)}
PAIR_NAMES: list[str] = [f"{u}/{d}" for u, d in PAIRS]
PU = np.array([u for u, _ in PAIRS], dtype=np.int32)
PD = np.array([d for _, d in PAIRS], dtype=np.int32)
PAIR_MIB = MIB_PER_BIT * (PU + PD)  # trellis MiB per expert (16..32 MiB)

# Empirical layer sets from docs/CLAUDE_BUY_SELL_MARGIN_MAP.md (1-based layer indices)
EARLY_23_LAYERS = {1, 2, 3, 4, 5, 6, 7, 8, 13, 14}
EARLY_33_LAYERS = {9, 10, 11, 12, 15, 16, 17, 18, 20}

# Built-in domain priority tiers over the 90 domains in data/routing/v2/routes.npz
# Shedding order: Contrast (0%) -> Protected Languages (3%) -> General STEM (15%) -> Systems/HW/RE (32%) -> Agentic/SWE (50%)
DOMAIN_TIERS: dict[str, tuple[str, ...]] = {
    "tier1_agentic_swe": (
        "agentic_tool_use", "agentic_coding", "codex", "omp",
        "protected_formats", "python", "cpp", "rust_embedded",
    ),
    "tier2_systems_hw_re": (
        "ghidra", "cuda_kernels", "cuda_gpu", "fpga", "hdl", "pcb_design",
        "rtos", "riscv", "lowlevel", "embedded", "linux_drivers", "linux_hpc",
        "dsp_rf", "hardware_ctf", "rea", "engineering",
    ),
    "tier3_general_stem": (
        "nemotron_math", "nemotron_stem", "numerics", "physics_sim",
        "chemistry", "tech_writing",
    ),
    "tier4_protected_langs": (
        "lang_de", "lang_ru", "lang_zh", "lang_fa",
        "lang_ja", "lang_fr", "lang_ar", "lang_ko",
    ),
}

TIER_PRESETS: dict[str, dict[str, float]] = {
    "tiered-work": {
        "tier1_agentic_swe": 0.50,
        "tier2_systems_hw_re": 0.32,
        "tier3_general_stem": 0.15,
        "tier4_protected_langs": 0.03,
    },
    "agentic-heavy": {
        "tier1_agentic_swe": 0.65,
        "tier2_systems_hw_re": 0.25,
        "tier3_general_stem": 0.09,
        "tier4_protected_langs": 0.01,
    },
}


def resolve_data_dir(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"--data-dir not found: {p}")
        return p
    here = Path(__file__).resolve().parents[1]
    for cand in (here / "data", here / "ergo-tiered-exl3-study/data"):
        if (cand / "buy-sell-map").exists() and (cand / "routing/v2/routes.npz").exists():
            return cand
    raise FileNotFoundError(
        "Could not locate study `data/` directory. Pass --data-dir path/to/ergo-tiered-exl3-study/data."
    )


def parse_layer_spec(spec: str) -> list[int]:
    """Parse layer specs like '48..63', '1,3,5', or '42-47' into 1-based layer indices."""
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        sep = ".." if ".." in part else ("-" if "-" in part else None)
        if sep:
            a, b = part.split(sep, 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [l for l in out if 1 <= l <= N_LAYERS]


def load_base_widths(base: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (u, d) int32 arrays of shape (63, 256) and a human label."""
    if base == "3.08v2":
        fp = data_dir / "hbp-reference/widths-3.08bpw-v2.json"
        raw = json.loads(fp.read_text(encoding="utf-8"))
        u = np.asarray(raw["u"], dtype=np.int32)
        d = np.asarray(raw["d"], dtype=np.int32)
        return u, d, "HawkBearPig 3.08bpw-v2 (385.00 GiB routed)"
    if base == "3.25":
        fp = data_dir / "hbp-reference/recipe-3.25bpw.json"
        raw = json.loads(fp.read_text(encoding="utf-8"))
        u_lay = np.asarray(raw["up_bits"][1:], dtype=np.int32)
        d_lay = np.asarray(raw["down_bits"][1:], dtype=np.int32)
        u = np.repeat(u_lay[:, None], N_EXPERTS, axis=1)
        d = np.repeat(d_lay[:, None], N_EXPERTS, axis=1)
        return u, d, "HawkBearPig 3.25bpw (403.00 GiB routed)"
    fp = Path(base)
    if fp.suffix == ".npz":
        z = np.load(fp, allow_pickle=False)
        return np.asarray(z["u"], dtype=np.int32), np.asarray(z["d"], dtype=np.int32), str(fp)
    raw = json.loads(fp.read_text(encoding="utf-8"))
    if "u" in raw and "d" in raw:
        return np.asarray(raw["u"], dtype=np.int32), np.asarray(raw["d"], dtype=np.int32), str(fp)
    if "up_bits" in raw and "down_bits" in raw:
        u_lay = np.asarray(raw["up_bits"][1:] if len(raw["up_bits"]) == 64 else raw["up_bits"], dtype=np.int32)
        d_lay = np.asarray(raw["down_bits"][1:] if len(raw["down_bits"]) == 64 else raw["down_bits"], dtype=np.int32)
        return (
            np.repeat(u_lay[:, None], N_EXPERTS, axis=1),
            np.repeat(d_lay[:, None], N_EXPERTS, axis=1),
            str(fp),
        )
    raise ValueError(f"Unrecognized base width file schema: {fp}")


def load_error_table(
    data_dir: Path,
    error_model_path: str | None,
    layer_weights_path: str | None,
    use_hbp_lw: bool,
    move_prices_path: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return E_layer (63, 9) error-power table and lw (63,) layer multipliers.

    Default layer weights are 1.0 (flat), matching the measured flat ~0.05 local->KL
    exchange rate across L1-L40 in `docs/CLAUDE_BUY_SELL_MARGIN_MAP.md` §2.4. Pass
    `--layer-weights` with empirical RunPod propagation weights (or `--use-hbp-lw`) to scale.
    """
    em_fp = Path(error_model_path) if error_model_path else data_dir / "claude-wave3-review/error_model_v2.1_equal.json"
    em = json.loads(em_fp.read_text(encoding="utf-8"))

    e_layer = np.zeros((N_LAYERS, len(PAIRS)), dtype=np.float64)
    hbp_lw = np.ones(N_LAYERS, dtype=np.float64)
    for rec in em["layers"]:
        l_idx = int(rec["layer"]) - 1
        hbp_lw[l_idx] = float(rec.get("layer_weight", 1.0))
        rms_map = rec["rel_rms"]
        for pid, pname in enumerate(PAIR_NAMES):
            e_layer[l_idx, pid] = float(rms_map[pname]) ** 2

    if layer_weights_path:
        raw_lw = json.loads(Path(layer_weights_path).read_text(encoding="utf-8"))
        if "layer_weights" in raw_lw:
            raw_lw = raw_lw["layer_weights"]
        lw = np.ones(N_LAYERS, dtype=np.float64)
        if isinstance(raw_lw, list):
            arr = raw_lw[1:] if len(raw_lw) == 64 else raw_lw
            lw[:] = np.asarray(arr, dtype=np.float64)
        else:
            for k, v in raw_lw.items():
                for l_num in parse_layer_spec(k):
                    lw[l_num - 1] = float(v)
        lw /= lw.mean()
    elif use_hbp_lw:
        lw = hbp_lw / hbp_lw.mean()
    else:
        lw = np.ones(N_LAYERS, dtype=np.float64)

    # Apply optional RunPod empirical single-bit move-price overrides cleanly while preserving
    # additive structure around 3/3 (E(u,d) = E(3,3) + dU(u) + dD(d)).
    if move_prices_path:
        mp = json.loads(Path(move_prices_path).read_text(encoding="utf-8"))
        # 1) Direct per-layer rel_rms override if supplied
        for k, pair_map in mp.get("rel_rms_override", {}).items():
            for l_num in parse_layer_spec(k):
                for pname, val in pair_map.items():
                    if pname in PAIR_NAMES:
                        e_layer[l_num - 1, PAIR_NAMES.index(pname)] = float(val) ** 2

        # 2) Additive single-bit step multipliers (e.g. from RunPod Test 1/2!)
        mult_keys = ("up_3to2_mult", "down_3to2_mult", "up_3to4_mult", "down_3to4_mult")
        if any(mk in mp for mk in mult_keys):
            p33 = PAIR_TO_ID[(3, 3)]
            p23 = PAIR_TO_ID[(2, 3)]
            p32 = PAIR_TO_ID[(3, 2)]
            p43 = PAIR_TO_ID[(4, 3)]
            p34 = PAIR_TO_ID[(3, 4)]
            # Decompose current E(l, u, d) into E(3,3) + side deltas
            base33 = e_layer[:, p33].copy()
            du_down = np.maximum(0.0, e_layer[:, p23] - base33)   # +cost of up 3->2
            dd_down = np.maximum(0.0, e_layer[:, p32] - base33)   # +cost of down 3->2
            du_up = np.maximum(0.0, base33 - e_layer[:, p43])     # benefit of up 3->4
            dd_up = np.maximum(0.0, base33 - e_layer[:, p34])     # benefit of down 3->4

            def apply_mult(arr: np.ndarray, spec_dict: dict[str, Any]) -> None:
                for k, mult in spec_dict.items():
                    for l_num in parse_layer_spec(k):
                        arr[l_num - 1] *= float(mult)

            apply_mult(du_down, mp.get("up_3to2_mult", {}))
            apply_mult(dd_down, mp.get("down_3to2_mult", {}))
            apply_mult(du_up, mp.get("up_3to4_mult", {}))
            apply_mult(dd_up, mp.get("down_3to4_mult", {}))

            # Reconstruct all 9 pairs additively (shift by floor so E >= 0 everywhere)
            for pid, (u, d) in enumerate(PAIRS):
                du = du_down if u == 2 else (-du_up if u == 4 else 0.0)
                dd = dd_down if d == 2 else (-dd_up if d == 4 else 0.0)
                e_layer[:, pid] = base33 + du + dd
            # Ensure non-negative baseline per layer without altering any pair differences
            min_e = e_layer.min(axis=1, keepdims=True)
            e_layer = e_layer - np.minimum(0.0, min_e) + 1e-9

    return e_layer, lw


def load_traffic(
    data_dir: Path,
    routes_path: str | None,
    tool_weight: float,
    tier_preset: str,
    domain_weights_path: str | None,
    extra_traffic_path: str | None,
    extra_weight: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return normalized per-layer traffic share (63, 256) and per-tier exposure maps for reporting."""
    rt_fp = Path(routes_path) if routes_path else data_dir / "routing/v2/routes.npz"
    z = np.load(rt_fp, allow_pickle=False)
    doms = [str(x) for x in z["domains"]]
    dom_to_idx = {d: i for i, d in enumerate(doms)}
    keep_mask = z["keep"].astype(bool)
    # Sum across fit + within-fit holdout splits per domain: (63, 90, 256) (never touches eval)
    dom_mass = z["mass"].sum(axis=2)
    # Per-domain normalized share (63, 90, 256) so small domains like ghidra/codex aren't drowned out
    dom_share = dom_mass / np.maximum(dom_mass.sum(axis=2, keepdims=True), 1e-12)

    # Build per-tier reference shares for reporting (even if custom weights are passed)
    tier_shares: dict[str, np.ndarray] = {}
    for tname, dlist in DOMAIN_TIERS.items():
        idxs = [dom_to_idx[d] for d in dlist if d in dom_to_idx]
        if idxs:
            tier_shares[tname] = dom_share[:, idxs, :].mean(axis=1)
    contrast_idxs = [i for i, k in enumerate(keep_mask) if not k]
    if contrast_idxs:
        tier_shares["tier5_contrast"] = dom_share[:, contrast_idxs, :].mean(axis=1)

    if domain_weights_path:
        raw_dw = json.loads(Path(domain_weights_path).read_text(encoding="utf-8"))
        work_share = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
        if "tiers" in raw_dw and isinstance(raw_dw["tiers"], list):
            for tier in raw_dw["tiers"]:
                w = float(tier["weight"])
                idxs = [dom_to_idx[d] for d in tier["domains"] if d in dom_to_idx]
                if w > 0 and idxs:
                    work_share += w * dom_share[:, idxs, :].mean(axis=1)
        else:
            dmap = raw_dw.get("domain_weights", raw_dw)
            for dname, w in dmap.items():
                if dname.startswith("_"):
                    continue
                if dname in DOMAIN_TIERS and float(w) > 0:
                    idxs = [dom_to_idx[d] for d in DOMAIN_TIERS[dname] if d in dom_to_idx]
                    if idxs:
                        work_share += float(w) * dom_share[:, idxs, :].mean(axis=1)
                elif dname in dom_to_idx and float(w) > 0:
                    work_share += float(w) * dom_share[:, dom_to_idx[dname], :]
        work_share /= np.maximum(work_share.sum(axis=1, keepdims=True), 1e-12)
    elif tier_preset in TIER_PRESETS:
        weights_map = TIER_PRESETS[tier_preset]
        work_share = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
        for tname, w in weights_map.items():
            if tname in tier_shares and w > 0:
                work_share += w * tier_shares[tname]
        work_share /= np.maximum(work_share.sum(axis=1, keepdims=True), 1e-12)
    else:
        # `keep-raw`: legacy raw token-summed keep domains
        work_mass = dom_mass[:, keep_mask, :].sum(axis=1)
        work_share = work_mass / np.maximum(work_mass.sum(axis=1, keepdims=True), 1e-12)

    tool_mass = z["tool_mass"].sum(axis=1)                      # (63, 256)
    tool_share = tool_mass / np.maximum(tool_mass.sum(axis=1, keepdims=True), 1e-12)
    tier_shares["tool_spans"] = tool_share
    traffic = (1.0 - tool_weight) * work_share + tool_weight * tool_share

    if extra_traffic_path:
        ep = Path(extra_traffic_path)
        if ep.suffix == ".npz":
            ez = np.load(ep, allow_pickle=False)
            key = next((k for k in ("traffic", "routing", "counts", "energy", "mass") if k in ez), list(ez.keys())[0])
            arr = np.asarray(ez[key], dtype=np.float64)
        else:
            raw = json.loads(ep.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                arr = np.asarray(raw, dtype=np.float64)
            elif isinstance(raw, dict):
                for k in ("traffic", "routing_counts", "counts", "energy", "P_e", "mass"):
                    if k in raw:
                        arr = np.asarray(raw[k], dtype=np.float64)
                        break
                else:
                    # Support {"1": [256 floats], ...}
                    arr = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
                    for l_idx in range(N_LAYERS):
                        arr[l_idx] = np.asarray(raw[str(l_idx + 1)], dtype=np.float64)
            else:
                raise ValueError(f"Unsupported --extra-traffic format in {ep}")
        if arr.shape == (64, N_EXPERTS):
            arr = arr[1:]
        if arr.shape != (N_LAYERS, N_EXPERTS):
            raise ValueError(f"Expected --extra-traffic shape (63, 256), got {arr.shape}")
        arr = np.maximum(arr, 0.0)
        extra_share = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1e-12)
        traffic = (1.0 - extra_weight) * traffic + extra_weight * extra_share

    traffic /= np.maximum(traffic.sum(axis=1, keepdims=True), 1e-12)
    return traffic, tier_shares


def load_difficulty_multipliers(
    data_dir: Path,
    e_layer: np.ndarray,
    down_proxy_path: str | None,
    proxy_strength: float,
    use_measured: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-expert E_exp (63, 256, 9) combining layer table, down-proxy, and measured BF16."""
    diff_mult = np.ones((N_LAYERS, N_EXPERTS), dtype=np.float64)

    # 1) Optional Hawk quantization_report.json (or (63, 256) array) down-proxy tie-breaker.
    #    Claude §4 showed Hawk's down-proxy predicts measured BF16 difficulty at rho = +0.42.
    if down_proxy_path and proxy_strength > 0.0:
        raw = json.loads(Path(down_proxy_path).read_text(encoding="utf-8"))
        arr = np.full((N_LAYERS, N_EXPERTS), np.nan, dtype=np.float64)
        if isinstance(raw, list):
            arr = np.asarray(raw, dtype=np.float64)
            if arr.shape == (64, N_EXPERTS):
                arr = arr[1:]
        elif isinstance(raw, dict):
            if "down_proxy" in raw:
                arr = np.asarray(raw["down_proxy"], dtype=np.float64)
            elif "experts" in raw and isinstance(raw["experts"], list):
                for rec in raw["experts"]:
                    l_num = int(rec["layer"])
                    e_num = int(rec["expert"])
                    if 1 <= l_num <= N_LAYERS and 0 <= e_num < N_EXPERTS:
                        val = rec.get("down_proxy_err", rec.get("down_err", rec.get("proxy_err")))
                        if val is not None:
                            arr[l_num - 1, e_num] = float(val)
            else:
                # Parse Hawk quantization_report.json keys like "model.layers.40.mlp.experts.155.down_proj"
                for k, v in raw.items():
                    if "down_proj" in k and "layers." in k and "experts." in k:
                        parts = k.split(".")
                        try:
                            l_num = int(parts[parts.index("layers") + 1])
                            e_num = int(parts[parts.index("experts") + 1])
                        except (ValueError, IndexError):
                            continue
                        if 1 <= l_num <= N_LAYERS and 0 <= e_num < N_EXPERTS:
                            val = v.get("proxy_err", v.get("err", v.get("mse"))) if isinstance(v, dict) else v
                            if val is not None and float(val) > 0:
                                arr[l_num - 1, e_num] = float(val)

        for l_idx in range(N_LAYERS):
            row = arr[l_idx]
            valid = np.isfinite(row) & (row > 0)
            if valid.sum() >= 16:
                log_r = np.log(row[valid])
                med = np.median(log_r)
                sd = max(float(np.std(log_r)), 1e-6)
                z = (np.log(np.where(valid, row, np.exp(med))) - med) / sd
                # Shrink toward 1.0 by proxy_strength (approx rho * typical within-layer log-sd ~0.5)
                mult = np.exp(proxy_strength * 0.50 * np.clip(z, -2.5, 2.5))
                diff_mult[l_idx] = np.clip(mult, 0.50, 2.00)

    e_exp = e_layer[:, None, :] * diff_mult[:, :, None]

    # 2) Optional directly measured BF16 per-expert error multipliers from local_moves.csv (364 experts)
    if use_measured:
        csv_fp = data_dir / "buy-sell-map/local_moves.csv"
        if csv_fp.exists():
            # Gather median ratio E_meas(l, e, p) / E_layer(l, p) per measured (l, e)
            ratios: dict[tuple[int, int], list[float]] = {}
            with csv_fp.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    l_idx = int(row["layer"]) - 1
                    e_idx = int(row["expert"])
                    for col_p, col_e in (("hi", "Ehi"), ("lo", "Elo")):
                        pname = row[col_p]
                        if pname in PAIR_NAMES and row[col_e]:
                            pid = PAIR_NAMES.index(pname)
                            e_mod = e_layer[l_idx, pid]
                            e_val = float(row[col_e])
                            if e_mod > 0 and e_val > 0:
                                ratios.setdefault((l_idx, e_idx), []).append(e_val / e_mod)
            for (l_idx, e_idx), vals in ratios.items():
                m = float(np.clip(np.median(vals), 0.40, 2.50))
                e_exp[l_idx, e_idx, :] = e_layer[l_idx, :] * m
                diff_mult[l_idx, e_idx] = m

    return e_exp, diff_mult


def build_envelope(
    mode: str,
    base_u: np.ndarray,
    base_d: np.ndarray,
    early_down_cap: int,
    early_up_cap: int,
    allow_mid_2bit: bool,
    mid_2bit_cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return allowed (63, 256, 9) bool, max_d2 (63,) int, max_u2 (63,) int."""
    allowed = np.zeros((N_LAYERS, N_EXPERTS, len(PAIRS)), dtype=bool)
    max_d2 = np.full(N_LAYERS, N_EXPERTS, dtype=np.int32)
    max_u2 = np.full(N_LAYERS, N_EXPERTS, dtype=np.int32)

    if mode not in ("empirical", "strict-308", "unconstrained"):
        cfg = json.loads(Path(mode).read_text(encoding="utf-8"))
        # Start from unconstrained or empirical base
        base_mode = cfg.get("base_envelope", "empirical")
        allowed, max_d2, max_u2 = build_envelope(
            base_mode,
            base_u,
            base_d,
            int(cfg.get("early_down_cap", early_down_cap)),
            int(cfg.get("early_up_cap", early_up_cap)),
            bool(cfg.get("allow_mid_2bit", allow_mid_2bit)),
            int(cfg.get("mid_2bit_cap", mid_2bit_cap)),
        )
        for spec, cap in cfg.get("max_d2_by_layer", {}).items():
            for l_num in parse_layer_spec(spec):
                max_d2[l_num - 1] = int(cap)
        for spec, cap in cfg.get("max_u2_by_layer", {}).items():
            for l_num in parse_layer_spec(spec):
                max_u2[l_num - 1] = int(cap)
        for spec, plist in cfg.get("allowed_pairs_by_layer", {}).items():
            for l_num in parse_layer_spec(spec):
                allowed[l_num - 1, :, :] = False
                for pname in plist:
                    allowed[l_num - 1, :, PAIR_NAMES.index(pname)] = True
        return allowed, max_d2, max_u2

    if mode == "unconstrained":
        allowed[:, :, :] = True
        return allowed, max_d2, max_u2

    for l_idx in range(N_LAYERS):
        l_num = l_idx + 1
        if mode == "strict-308":
            # Never drop below base width except inside the Test 2 early-sell sets
            for e in range(N_EXPERTS):
                bu, bd = int(base_u[l_idx, e]), int(base_d[l_idx, e])
                for pid, (u, d) in enumerate(PAIRS):
                    if u >= bu and d >= bd:
                        allowed[l_idx, e, pid] = True
            if l_num in EARLY_23_LAYERS and early_down_cap > 0:
                # Only allow down 3->2 on base 2/3 experts (skip any expert already widened in base)
                is_23 = (base_u[l_idx] == 2) & (base_d[l_idx] == 3)
                allowed[l_idx, is_23, PAIR_TO_ID[(2, 2)]] = True
                max_d2[l_idx] = early_down_cap
            else:
                max_d2[l_idx] = 0
            if l_num in EARLY_33_LAYERS and early_up_cap > 0:
                # Only allow up 3->2 on base 3/3 experts (skip any expert already widened in base)
                is_33 = (base_u[l_idx] == 3) & (base_d[l_idx] == 3)
                allowed[l_idx, is_33, PAIR_TO_ID[(2, 3)]] = True
                max_u2[l_idx] = early_up_cap
            elif l_num not in EARLY_23_LAYERS:
                max_u2[l_idx] = 0
        else:
            # `empirical`: follows `docs/CLAUDE_BUY_SELL_MARGIN_MAP.md`
            if l_num in EARLY_23_LAYERS:
                for p in ((2, 2), (2, 3), (3, 3), (3, 4), (4, 3), (4, 4)):
                    allowed[l_idx, :, PAIR_TO_ID[p]] = True
                if early_down_cap == 0:
                    allowed[l_idx, :, PAIR_TO_ID[(2, 2)]] = False
                max_d2[l_idx] = early_down_cap
                max_u2[l_idx] = N_EXPERTS  # u=2 is native here
            elif l_num in EARLY_33_LAYERS:
                for p in ((2, 3), (3, 3), (3, 4), (4, 3), (4, 4)):
                    allowed[l_idx, :, PAIR_TO_ID[p]] = True
                if early_up_cap == 0:
                    allowed[l_idx, :, PAIR_TO_ID[(2, 3)]] = False
                max_d2[l_idx] = 0
                max_u2[l_idx] = early_up_cap
            elif 16 <= l_num <= 31 and allow_mid_2bit and l_num != 26:
                for p in ((2, 2), (2, 3), (3, 2), (3, 3), (3, 4), (4, 3), (4, 4)):
                    allowed[l_idx, :, PAIR_TO_ID[p]] = True
                max_d2[l_idx] = mid_2bit_cap
                max_u2[l_idx] = mid_2bit_cap
            else:
                # L16-63 safe zone: no 3->2 traps, no cold 2/2 buckets, no unresolved L26 2-bit
                for p in ((3, 3), (3, 4), (4, 3), (4, 4)):
                    allowed[l_idx, :, PAIR_TO_ID[p]] = True
                max_d2[l_idx] = 0
                max_u2[l_idx] = 0

        # Always guarantee each expert's base pair is allowed
        for e in range(N_EXPERTS):
            bp = PAIR_TO_ID[(int(base_u[l_idx, e]), int(base_d[l_idx, e]))]
            allowed[l_idx, e, bp] = True

    return allowed, max_d2, max_u2


def precompute_layer_menus(
    allowed: np.ndarray,
    max_pairs: int,
) -> list[list[tuple[int, ...]]]:
    """For each layer, enumerate feasible pair menus of size <= max_pairs."""
    all_menus: list[list[tuple[int, ...]]] = []
    for l_idx in range(N_LAYERS):
        avail = [p for p in range(len(PAIRS)) if allowed[l_idx, :, p].any()]
        if max_pairs >= len(avail):
            all_menus.append([tuple(avail)])
            continue
        menus: list[tuple[int, ...]] = []
        # Exact menus of size == max_pairs cover all smaller subsets too!
        for comb in itertools.combinations(avail, max_pairs):
            # Must give every expert at least one allowed option
            if allowed[l_idx, :, list(comb)].any(axis=1).all():
                menus.append(comb)
        if not menus:
            menus.append(tuple(avail))
        all_menus.append(menus)
    return all_menus


def solve_layer_menu(
    lag: np.ndarray,          # (256, 9) = cost + lam * mib
    allow: np.ndarray,        # (256, 9) bool
    menu: tuple[int, ...],
    cap_d2: int,
    cap_u2: int,
) -> tuple[float, np.ndarray] | None:
    """Exact optimal assignment for 256 experts inside menu M under d=2 and u=2 caps."""
    m = np.array(menu, dtype=np.int32)
    sub_lag = np.where(allow[:, m], lag[:, m], np.inf)
    best_local = np.argmin(sub_lag, axis=1)
    chosen = m[best_local]
    best_val = sub_lag[np.arange(N_EXPERTS), best_local]
    if not np.isfinite(best_val).all():
        return None

    # Enforce d == 2 cap exactly via marginal fallback penalty
    if cap_d2 < N_EXPERTS:
        d2_idx = np.flatnonzero(PD[chosen] == 2)
        if d2_idx.size > cap_d2:
            ok_d3 = (PD[m] >= 3)
            if not ok_d3.any():
                return None
            fb_mat = np.where(allow[d2_idx][:, m] & ok_d3[None, :], lag[d2_idx][:, m], np.inf)
            fb_local = np.argmin(fb_mat, axis=1)
            fb_val = fb_mat[np.arange(d2_idx.size), fb_local]
            # Experts with inf fallback MUST keep d=2
            pen = fb_val - best_val[d2_idx]
            # Keep top cap_d2 experts with largest penalty for leaving d=2
            order = np.argsort(-pen)
            evict = order[cap_d2:]
            if not np.isfinite(fb_val[evict]).all():
                return None
            ev_e = d2_idx[evict]
            chosen[ev_e] = m[fb_local[evict]]
            best_val[ev_e] = fb_val[evict]

    # Enforce u == 2 cap exactly (for 3/3 layers like L9-20)
    if cap_u2 < N_EXPERTS:
        u2_idx = np.flatnonzero(PU[chosen] == 2)
        if u2_idx.size > cap_u2:
            ok_u3 = (PU[m] >= 3) & ((PD[m] >= 3) if (PD[chosen] == 2).sum() >= cap_d2 else True)
            if not ok_u3.any():
                return None
            fb_mat = np.where(allow[u2_idx][:, m] & ok_u3[None, :], lag[u2_idx][:, m], np.inf)
            fb_local = np.argmin(fb_mat, axis=1)
            fb_val = fb_mat[np.arange(u2_idx.size), fb_local]
            pen = fb_val - best_val[u2_idx]
            order = np.argsort(-pen)
            evict = order[cap_u2:]
            if not np.isfinite(fb_val[evict]).all():
                return None
            ev_e = u2_idx[evict]
            chosen[ev_e] = m[fb_local[evict]]
            best_val[ev_e] = fb_val[evict]

    return float(best_val.sum()), chosen


def solve_global_allocation(
    cost: np.ndarray,           # (63, 256, 9) weighted error cost
    allowed: np.ndarray,        # (63, 256, 9) bool
    max_d2: np.ndarray,         # (63,)
    max_u2: np.ndarray,         # (63,)
    menus_by_layer: list[list[tuple[int, ...]]],
    target_mib: float,
) -> tuple[np.ndarray, list[tuple[int, ...]], float, float]:
    """Solve Lagrangian DP over lambda + exact greedy 4 MiB polish to hit target_mib."""

    def solve_at(lam: float) -> tuple[np.ndarray, list[tuple[int, ...]], float]:
        chosen = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.int32)
        chosen_menus: list[tuple[int, ...]] = []
        lag_all = cost + lam * PAIR_MIB[None, None, :]
        for l_idx in range(N_LAYERS):
            best_obj = np.inf
            best_vec = None
            best_m = None
            for m in menus_by_layer[l_idx]:
                res = solve_layer_menu(lag_all[l_idx], allowed[l_idx], m, int(max_d2[l_idx]), int(max_u2[l_idx]))
                if res is not None and res[0] < best_obj:
                    best_obj, best_vec = res
                    best_m = m
            assert best_vec is not None and best_m is not None
            chosen[l_idx] = best_vec
            chosen_menus.append(best_m)
        total_mib = float(PAIR_MIB[chosen].sum())
        return chosen, chosen_menus, total_mib

    # Check feasible byte span at lam=0 (max size) and lam=huge (min size)
    c_max, m_max, mib_max = solve_at(0.0)
    if target_mib >= mib_max - 1e-6:
        return c_max, m_max, 0.0, mib_max

    # Bracket high lambda so mib(hi) <= target_mib
    lo, hi = 0.0, 1e-9
    c_hi, m_hi, mib_hi = solve_at(hi)
    while mib_hi > target_mib and hi < 1e6:
        lo = hi
        hi *= 4.0
        c_hi, m_hi, mib_hi = solve_at(hi)
    if mib_hi > target_mib + 1e-6:
        # Target is smaller than the minimum feasible size allowed by the envelope!
        return c_hi, m_hi, hi, mib_hi

    best_c, best_m, best_lam, best_mib = c_hi, m_hi, hi, mib_hi
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        c_mid, m_mid, mib_mid = solve_at(mid)
        if abs(mib_mid - target_mib) < abs(best_mib - target_mib):
            best_c, best_m, best_lam, best_mib = c_mid, m_mid, mid, mib_mid
        if mib_mid > target_mib:
            lo = mid
        else:
            hi = mid

    # Exact greedy 4 MiB polish inside each layer's chosen menu to land right on target_mib
    chosen = best_c.copy()
    cur_mib = float(PAIR_MIB[chosen].sum())
    d2_cnt = (PD[chosen] == 2).sum(axis=1)
    u2_cnt = (PU[chosen] == 2).sum(axis=1)

    for _ in range(4096):
        diff = target_mib - cur_mib
        if abs(diff) < 2.0:
            break
        want_grow = diff > 0
        best_ratio = np.inf
        best_move = None  # (l, e, new_p, dmib)
        for l_idx in range(N_LAYERS):
            m = best_m[l_idx]
            for new_p in m:
                dmib = PAIR_MIB[new_p] - PAIR_MIB[chosen[l_idx]]
                cand = (dmib > 0) if want_grow else (dmib < 0)
                cand &= allowed[l_idx, :, new_p]
                if want_grow:
                    cand &= (dmib <= diff + 2.0)
                else:
                    cand &= (-dmib <= -diff + 2.0)
                if PD[new_p] == 2 and d2_cnt[l_idx] >= max_d2[l_idx]:
                    cand &= (PD[chosen[l_idx]] == 2)
                if PU[new_p] == 2 and u2_cnt[l_idx] >= max_u2[l_idx]:
                    cand &= (PU[chosen[l_idx]] == 2)
                idx = np.flatnonzero(cand)
                if idx.size == 0:
                    continue
                dcost = cost[l_idx, idx, new_p] - cost[l_idx, idx, chosen[l_idx, idx]]
                if want_grow:
                    # Maximize cost reduction per MiB spent => minimize dcost / dmib
                    ratios = dcost / dmib[idx]
                else:
                    # Minimize cost increase per MiB saved => minimize dcost / (-dmib)
                    ratios = dcost / (-dmib[idx])
                j = int(np.argmin(ratios))
                if ratios[j] < best_ratio:
                    best_ratio = float(ratios[j])
                    e_best = int(idx[j])
                    best_move = (l_idx, e_best, int(new_p), float(dmib[e_best]))
        if best_move is None:
            break
        l_idx, e_best, new_p, dmib = best_move
        old_p = int(chosen[l_idx, e_best])
        if PD[old_p] == 2:
            d2_cnt[l_idx] -= 1
        if PU[old_p] == 2:
            u2_cnt[l_idx] -= 1
        chosen[l_idx, e_best] = new_p
        if PD[new_p] == 2:
            d2_cnt[l_idx] += 1
        if PU[new_p] == 2:
            u2_cnt[l_idx] += 1
        cur_mib += dmib

    return chosen, best_m, best_lam, cur_mib


def compute_ep4_minimax_placement(
    u: np.ndarray,
    d: np.ndarray,
    ranks: np.ndarray,
    traffic: np.ndarray,
    gpu_cap_gib: float,
    pin_mask: np.ndarray | None = None,
    balance_alpha: float = 0.05,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Traffic-aware layer-balanced CPU offload mask (63, 256) so every EP4 rank <= gpu_cap_gib.
    Never evicts pinned specialists before non-pinned experts."""
    cap_mib = gpu_cap_gib * 1024.0
    exp_mib = MIB_PER_BIT * (u + d) + META_MIB_PER_EXPERT  # includes 80 KiB metadata
    cpu_mask = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
    layer_cpu_tr = np.zeros(N_LAYERS, dtype=np.float64)
    pin = pin_mask.astype(bool) if pin_mask is not None else np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)

    for r in range(4):
        in_r = (ranks == r)
        used = float(exp_mib[in_r].sum())
        while used > cap_mib + 1e-6:
            avail = in_r & (~cpu_mask)
            if not avail.any():
                break
            # Prefer non-pinned experts strictly before any pinned specialist
            avail_unpinned = avail & (~pin)
            pool = avail_unpinned if avail_unpinned.any() else avail
            # Evict lowest traffic-per-MiB with a soft per-layer cumulative-CPU-traffic balance term
            score = np.where(pool, (traffic / exp_mib) + balance_alpha * (layer_cpu_tr[:, None] / 100.0), np.inf)
            flat_best = int(np.argmin(score))
            l_idx, e_cold = divmod(flat_best, N_EXPERTS)
            cpu_mask[l_idx, e_cold] = True
            layer_cpu_tr[l_idx] += float(traffic[l_idx, e_cold])
            used -= float(exp_mib[l_idx, e_cold])

    rank_gpu_gib = [float(exp_mib[(ranks == r) & (~cpu_mask)].sum() / 1024.0) for r in range(4)]
    cpu_gib = float(exp_mib[cpu_mask].sum() / 1024.0)
    info = {
        "gpu_cap_gib": gpu_cap_gib,
        "per_rank_gpu_gib": [round(x, 3) for x in rank_gpu_gib],
        "cpu_experts": int(cpu_mask.sum()),
        "cpu_gib": round(cpu_gib, 3),
        "dual_socket_mirrored_ram_gib": round(2.0 * cpu_gib, 3),
        "max_cpu_experts_in_layer": int(cpu_mask.sum(axis=1).max()),
        "pinned_on_cpu": int((cpu_mask & pin).sum()),
    }
    return cpu_mask, info


def dump_templates(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "example_layer_weights.json").write_text(
        json.dumps(
            {
                "_comment": "Optional per-layer propagation / KL exchange-rate multipliers (1..63). Normalized automatically to mean=1.0.",
                "layer_weights": {"1..15": 0.7, "16..31": 1.0, "32..47": 1.15, "48..63": 1.25},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "example_move_prices.json").write_text(
        json.dumps(
            {
                "_comment": "Drop-in empirical RunPod Test 1/2 multipliers on single-bit buy/sell prices (1.0 = unchanged from BF16 error_model_v2.1).",
                "up_3to4_mult": {"42..47": 1.0, "48..63": 1.15},
                "down_3to4_mult": {"42..63": 1.0},
                "down_3to2_mult": {"1..8,13,14": 0.8},
                "up_3to2_mult": {"9..12,15..18,20": 0.9},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "example_envelope.json").write_text(
        json.dumps(
            {
                "_comment": "Custom safety envelope derived from RunPod Test 2 sequential calibration gate.",
                "base_envelope": "strict-308",
                "early_down_cap": 96,
                "early_up_cap": 128,
                "max_d2_by_layer": {"1..8,13,14": 96, "16..63": 0},
                "max_u2_by_layer": {"9..12,15..18,20": 128, "21..63": 0},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "example_domain_weights.json").write_text(
        json.dumps(
            {
                "_comment": "Custom domain priority weights (shedding order: 0.0 shed first, higher weights protected last). Supports built-in tier names OR any of the 90 domain names in routes.npz.",
                "domain_weights": {
                    "tier1_agentic_swe": 0.50,
                    "tier2_systems_hw_re": 0.32,
                    "tier3_general_stem": 0.15,
                    "tier4_protected_langs": 0.03,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote RunPod override templates to {out_dir}")


def summarize_and_save(
    args: argparse.Namespace,
    base_u: np.ndarray,
    base_d: np.ndarray,
    base_label: str,
    u: np.ndarray,
    d: np.ndarray,
    cost: np.ndarray,
    traffic: np.ndarray,
    tier_shares: dict[str, np.ndarray],
    chosen_menus: list[tuple[int, ...]],
    lam: float,
    ranks: np.ndarray | None,
    cpu_mask: np.ndarray | None,
    ep4_info: dict[str, Any] | None,
) -> None:
    routed_gib = float((u + d).sum() * MIB_PER_BIT / 1024.0)
    mean_bpw = float((u + d).mean() / 2.0)
    total_ckpt_gib = routed_gib + EXPERT_META_GIB + DENSE_6BIT_GIB

    base_pid = np.array([[PAIR_TO_ID[(int(base_u[l, e]), int(base_d[l, e]))] for e in range(N_EXPERTS)] for l in range(N_LAYERS)])
    cur_pid = np.array([[PAIR_TO_ID[(int(u[l, e]), int(d[l, e]))] for e in range(N_EXPERTS)] for l in range(N_LAYERS)])

    # Exact weighted error delta vs base
    idx_l = np.arange(N_LAYERS)[:, None]
    idx_e = np.arange(N_EXPERTS)[None, :]
    err_base = float(cost[idx_l, idx_e, base_pid].sum())
    err_cur = float(cost[idx_l, idx_e, cur_pid].sum())
    delta_err_pct = 100.0 * (err_cur - err_base) / max(err_base, 1e-12)

    print("=" * 78)
    print(f"ERGO EXL3 ALLOCATION SUMMARY  |  mode={args.mode}  envelope={args.envelope}  max_pairs={args.max_pairs}")
    print("=" * 78)
    print(f"Base schedule       : {base_label}")
    print(f"Domain priority     : {args.domain_weights or args.tier_preset}  (tool_weight={args.tool_weight:.2f})")
    print(f"Routed trellis size : {routed_gib:.3f} GiB  (mean routed bpw = {mean_bpw:.4f})")
    print(f"Total ckpt estimate : {total_ckpt_gib:.2f} GiB  (+{EXPERT_META_GIB:.2f} GiB meta + {DENSE_6BIT_GIB:.2f} GiB 6-bit dense+head)")
    print(f"Delta vs base size  : {routed_gib - float((base_u + base_d).sum() * MIB_PER_BIT / 1024.0):+.3f} GiB")
    print(f"Local weighted E    : {err_cur:.6f} vs base {err_base:.6f} ({delta_err_pct:+.2f}%)  [lambda={lam:.3e}]")

    # Pair histogram
    hist = {PAIR_NAMES[p]: int((cur_pid == p).sum()) for p in range(len(PAIRS)) if (cur_pid == p).any()}
    print("Pair histogram      :", "  ".join(f"{k}={v}" for k, v in hist.items()))

    # Domain-tier exposure on 2/2 and 4-bit experts (shows exact shedding order!)
    m22 = (u == 2) & (d == 2)
    m4 = (u == 4) | (d == 4)
    if m22.any() or m4.any():
        print("\nMean per-layer traffic share landing on 2/2 (demoted) vs 4-bit (promoted) by domain tier:")
        print(f"  {'Domain Tier':<24} {'On 2/2 ↓':>10} {'On any-4 ↑':>12}")
        for tname in ("tool_spans", "tier1_agentic_swe", "tier2_systems_hw_re", "tier3_general_stem", "tier4_protected_langs", "tier5_contrast"):
            if tname in tier_shares:
                sh = tier_shares[tname]
                on22 = float((sh * m22).sum(axis=1).mean() * 100.0)
                on4 = float((sh * m4).sum(axis=1).mean() * 100.0)
                print(f"  {tname:<24} {on22:>9.2f}% {on4:>11.2f}%")

    # Band-level sell / buy breakdown vs base
    print("\nBand-level GiB changes vs base:")
    print(f"  {'Band':<8} {'Sold GiB':>10} {'Bought GiB':>12} {'Net GiB':>10} {'Up sells':>10} {'Dn sells':>10} {'Up buys':>10} {'Dn buys':>10}")
    for name, lo, hi in (("L1-15", 1, 15), ("L16-31", 16, 31), ("L32-47", 32, 47), ("L48-63", 48, 63)):
        sl = slice(lo - 1, hi)
        du = u[sl] - base_u[sl]
        dd = d[sl] - base_d[sl]
        sold_bits = int((-du[du < 0]).sum() + (-dd[dd < 0]).sum())
        bought_bits = int(du[du > 0].sum() + dd[dd > 0].sum())
        print(
            f"  {name:<8} {sold_bits * 4 / 1024:>10.3f} {bought_bits * 4 / 1024:>12.3f} "
            f"{(bought_bits - sold_bits) * 4 / 1024:>+10.3f} "
            f"{int((du < 0).sum()):>10d} {int((dd < 0).sum()):>10d} "
            f"{int((du > 0).sum()):>10d} {int((dd > 0).sum()):>10d}"
        )

    # Compact layer-by-layer non-zero diffs
    changed_layers = []
    for l_idx in range(N_LAYERS):
        if (u[l_idx] != base_u[l_idx]).any() or (d[l_idx] != base_d[l_idx]).any():
            pairs_here = {PAIR_NAMES[p]: int((cur_pid[l_idx] == p).sum()) for p in range(len(PAIRS)) if (cur_pid[l_idx] == p).any()}
            net_mib = float(((u[l_idx] + d[l_idx]) - (base_u[l_idx] + base_d[l_idx])).sum() * MIB_PER_BIT)
            changed_layers.append((l_idx + 1, net_mib, pairs_here))
    print(f"\nModified layers ({len(changed_layers)}/63):")
    for l_num, net_mib, ph in changed_layers:
        p_str = ", ".join(f"{k}:{v}" for k, v in ph.items())
        print(f"  L{l_num:02d}  ({net_mib:+7.0f} MiB)  {p_str}")

    if ep4_info is not None:
        gpu_pairs_per_layer = [
            len({(int(u[l, e]), int(d[l, e])) for e in range(N_EXPERTS) if not cpu_mask[l, e]})
            for l in range(N_LAYERS)
        ] if cpu_mask is not None else []
        ep4_info["max_gpu_pairs_in_layer"] = max(gpu_pairs_per_layer) if gpu_pairs_per_layer else 0
        print("\nHybrid 4x96 GiB EP4+CPU Placement (co-activation anti-affinity + minimax eviction):")
        print(f"  GPU cap / rank      : {ep4_info['gpu_cap_gib']:.2f} GiB  -> actual ranks = {ep4_info['per_rank_gpu_gib']} GiB")
        print(f"  CPU offload         : {ep4_info['cpu_experts']} experts ({ep4_info['cpu_gib']:.2f} GiB; mirrored 2-socket RAM = {ep4_info['dual_socket_mirrored_ram_gib']:.2f} GiB)")
        print(f"  Max CPU exp / layer : {ep4_info['max_cpu_experts_in_layer']}   |   Max GPU pairs / layer : {ep4_info['max_gpu_pairs_in_layer']}")

    if args.out:
        prefix = Path(args.out)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema": "ergo-allocate-v1",
            "mode": args.mode,
            "envelope": args.envelope,
            "base": args.base,
            "max_pairs_per_layer": args.max_pairs,
            "routed_trellis_gib": round(routed_gib, 4),
            "mean_routed_bpw": round(mean_bpw, 6),
            "total_checkpoint_estimate_gib": round(total_ckpt_gib, 3),
            "local_weighted_error": round(err_cur, 8),
            "base_local_weighted_error": round(err_base, 8),
            "pair_histogram": hist,
            "provenance": {"argv": sys.argv[1:]},
            "u": u.tolist(),
            "d": d.tolist(),
        }
        if ep4_info is not None and ranks is not None and cpu_mask is not None:
            payload["ep4_placement"] = ep4_info
            payload["ep4_rank"] = ranks.astype(int).tolist()
            payload["cpu_mask"] = cpu_mask.astype(int).tolist()
        jbytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        sha = hashlib.sha256(jbytes).hexdigest()
        json_path = Path(f"{prefix}.json")
        json_path.write_bytes(jbytes)

        npz_data: dict[str, Any] = {"u": u.astype(np.int32), "d": d.astype(np.int32), "traffic": traffic}
        if ranks is not None and cpu_mask is not None:
            npz_data["ep4_rank"] = ranks.astype(np.int32)
            npz_data["cpu_mask"] = cpu_mask.astype(bool)
        npz_path = Path(f"{prefix}.npz")
        np.savez_compressed(npz_path, **npz_data)
        print(f"\nSaved {json_path} (sha256={sha[:12]}...) and {npz_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone EXL3 bit-width & EP4+CPU allocator for Ergo 1.1T.")
    ap.add_argument("--data-dir", type=str, default=None, help="Path to study data/ directory (auto-detected by default).")
    ap.add_argument("--base", type=str, default="3.08v2", help="Base widths: '3.08v2', '3.25', or path to JSON/NPZ.")
    ap.add_argument("--target-gib", type=float, default=None, help="Target routed trellis size in GiB (e.g. 385.0, 365.4).")
    ap.add_argument("--target-bpw", type=float, default=None, help="Target mean routed bpw (1 bpw = 126.0 GiB).")
    ap.add_argument("--mode", choices=("pure-vram", "hybrid-ep4"), default="pure-vram")
    ap.add_argument("--gpu-cap-gib", type=float, default=72.0, help="Per-GPU routed+meta cap in GiB (hybrid-ep4 mode).")
    ap.add_argument(
        "--restore-cpu-to-base",
        action="store_true",
        help="In hybrid-ep4 mode, restore CPU-resident experts in L >= --restore-min-layer to base precision at 0 GPU VRAM cost.",
    )
    ap.add_argument("--restore-min-layer", type=int, default=32, help="First layer (1-based) for --restore-cpu-to-base.")
    ap.add_argument("--max-pairs", type=int, default=3, choices=(2, 3, 9), help="Max distinct (u,d) pairs per layer.")
    ap.add_argument(
        "--envelope",
        type=str,
        default="empirical",
        help="Safety envelope: 'empirical', 'strict-308', 'unconstrained', or path to custom JSON.",
    )
    ap.add_argument("--early-down-cap", type=int, default=96, help="Max down=2 experts/layer in L1-8,13,14 (default 96).")
    ap.add_argument(
        "--early-up-cap",
        type=int,
        default=128,
        help="Max up=2 experts/layer in L9-12,15-18,20 (default 128 in empirical, set 0 to require spliced-only sells).",
    )
    ap.add_argument("--allow-mid-2bit", action="store_true", help="Allow 2-bit cuts in L16-31 (excl. L26) in empirical mode.")
    ap.add_argument("--mid-2bit-cap", type=int, default=96, help="Max 2-bit experts/layer in L16-31 when --allow-mid-2bit.")
    # RunPod empirical override hooks
    ap.add_argument("--error-model", type=str, default=None, help="Override 63-layer error model JSON.")
    ap.add_argument("--layer-weights", type=str, default=None, help="RunPod per-layer propagation/KL multipliers JSON.")
    ap.add_argument("--use-hbp-lw", action="store_true", help="Multiply local E by Hawk's 3.25 recipe layer_weights.")
    ap.add_argument("--move-prices", type=str, default=None, help="RunPod single-bit move price multipliers/overrides JSON.")
    ap.add_argument("--routes", type=str, default=None, help="Override primary routes.npz.")
    ap.add_argument(
        "--tier-preset",
        choices=("tiered-work", "agentic-heavy", "keep-raw"),
        default="tiered-work",
        help="Domain priority shedding order (default: 'tiered-work': 50%% agentic/SWE, 32%% systems/HW/RE, 15%% STEM, 3%% protected langs, 0%% contrast).",
    )
    ap.add_argument(
        "--domain-weights",
        type=str,
        default=None,
        help="Optional custom JSON mapping tier names or individual domain names (from routes.npz) to priority weights.",
    )
    ap.add_argument("--tool-weight", type=float, default=0.30, help="Tool-mass share in primary traffic blend (default 0.30).")
    ap.add_argument("--extra-traffic", type=str, default=None, help="Second corpus traffic/energy (63,256) JSON or NPZ (corpus union).")
    ap.add_argument("--extra-weight", type=float, default=0.50, help="Weight on --extra-traffic in corpus union (default 0.50).")
    ap.add_argument("--down-proxy", type=str, default=None, help="Hawk quantization_report.json or (63,256) down-proxy JSON.")
    ap.add_argument("--proxy-strength", type=float, default=0.35, help="Shrinkage strength for --down-proxy (default 0.35).")
    ap.add_argument("--no-measured", action="store_true", help="Disable per-expert measured BF16 multipliers from local_moves.csv.")
    ap.add_argument("--pin-mask", type=str, default=None, help="Optional (63,256) bool NPZ/JSON pinning specialists >= base width and onto GPU.")
    ap.add_argument("--narrow-cpu-max-bits", type=int, default=None, help="In hybrid-ep4 mode, cap non-pinned CPU-resident experts' u/d to <= this width (e.g. 3 or 2) to cut CPU decode stall.")
    ap.add_argument("--ep4-ranks", type=str, default=None, help="Optional custom (63,256) EP4 ranks NPZ/JSON.")
    ap.add_argument(
        "--freeze-from",
        type=str,
        default=None,
        help="Recipe JSON/NPZ whose u/d widths are kept exactly for --freeze-layers (e.g. layers reused bit-for-bit from an "
        "existing build). Their bytes still count toward --target-gib.",
    )
    ap.add_argument("--freeze-layers", type=str, default=None, help="1-based layer spec for --freeze-from, e.g. '1-31'.")
    ap.add_argument(
        "--floor",
        type=str,
        default=None,
        help="JSON {'floors': [[layer(1-based), expert, min_u, min_d], ...]}: per-expert minimum widths (e.g. measured "
        "down-proxy outliers forced to d>=4). Applied after the envelope and pins, before frozen layers.",
    )
    ap.add_argument("--out", type=str, default=None, help="Output prefix (writes <prefix>.json and <prefix>.npz).")
    ap.add_argument("--dump-templates", type=str, default=None, help="Write example RunPod JSON override templates to DIR and exit.")
    args = ap.parse_args()

    if args.dump_templates:
        dump_templates(Path(args.dump_templates))
        return

    data_dir = resolve_data_dir(args.data_dir)
    base_u, base_d, base_label = load_base_widths(args.base, data_dir)

    if args.target_gib is not None and args.target_bpw is not None:
        raise ValueError("Pass only one of --target-gib or --target-bpw.")
    if args.target_gib is not None:
        target_mib = args.target_gib * 1024.0
    elif args.target_bpw is not None:
        target_mib = args.target_bpw * GIB_PER_ROUTED_BPW * 1024.0
    else:
        target_mib = float((base_u + base_d).sum() * MIB_PER_BIT)

    e_layer, lw = load_error_table(data_dir, args.error_model, args.layer_weights, args.use_hbp_lw, args.move_prices)
    traffic, tier_shares = load_traffic(
        data_dir, args.routes, args.tool_weight, args.tier_preset, args.domain_weights, args.extra_traffic, args.extra_weight
    )
    e_exp, _ = load_difficulty_multipliers(data_dir, e_layer, args.down_proxy, args.proxy_strength, not args.no_measured)

    # Per-expert weighted error cost (63, 256, 9)
    cost = lw[:, None, None] * traffic[:, :, None] * e_exp

    allowed, max_d2, max_u2 = build_envelope(
        args.envelope,
        base_u,
        base_d,
        args.early_down_cap,
        args.early_up_cap,
        args.allow_mid_2bit,
        args.mid_2bit_cap,
    )
    pin_mask = None
    if args.pin_mask:
        pp = Path(args.pin_mask)
        if pp.suffix == ".npz":
            pz = np.load(pp, allow_pickle=False)
            key = "pin_mask" if "pin_mask" in pz else list(pz.keys())[0]
            pin_mask = np.asarray(pz[key], dtype=bool)
        else:
            pin_mask = np.asarray(json.loads(pp.read_text(encoding="utf-8")), dtype=bool)
        assert pin_mask.shape == (N_LAYERS, N_EXPERTS), pin_mask.shape
        # Pinned specialists can never drop below their base (u, d) widths!
        for l_idx in range(N_LAYERS):
            for e in np.flatnonzero(pin_mask[l_idx]):
                bu, bd = int(base_u[l_idx, e]), int(base_d[l_idx, e])
                for pid, (pu, pd) in enumerate(PAIRS):
                    if pu < bu or pd < bd:
                        allowed[l_idx, e, pid] = False
                allowed[l_idx, e, PAIR_TO_ID[(bu, bd)]] = True

    if args.floor:
        floors = json.loads(Path(args.floor).read_text(encoding="utf-8"))["floors"]
        for l_num, e, min_u, min_d in floors:
            l_idx = int(l_num) - 1
            keep = allowed[l_idx, int(e)] & (PU >= int(min_u)) & (PD >= int(min_d))
            if not keep.any():
                # floor pairs outside the envelope: allow the narrowest pair meeting the floor
                cand = [p for p in range(len(PAIRS)) if PU[p] >= int(min_u) and PD[p] >= int(min_d)]
                keep = np.zeros(len(PAIRS), dtype=bool)
                keep[min(cand, key=lambda p: PAIR_MIB[p])] = True
            allowed[l_idx, int(e)] = keep
        print(f"Applied {len(floors)} per-expert width floors from {args.floor}")

    frozen_layers: list[int] = []
    if args.freeze_from or args.freeze_layers:
        assert args.freeze_from and args.freeze_layers, "--freeze-from and --freeze-layers go together"
        fp = Path(args.freeze_from)
        if fp.suffix == ".npz":
            fz = np.load(fp, allow_pickle=False)
            fu, fd = np.asarray(fz["u"], dtype=np.int64), np.asarray(fz["d"], dtype=np.int64)
        else:
            fr = json.loads(fp.read_text(encoding="utf-8"))
            fu, fd = np.asarray(fr["u"], dtype=np.int64), np.asarray(fr["d"], dtype=np.int64)
        assert fu.shape == (N_LAYERS, N_EXPERTS) and fd.shape == (N_LAYERS, N_EXPERTS)
        frozen_layers = parse_layer_spec(args.freeze_layers)
        for l_num in frozen_layers:
            l_idx = l_num - 1
            n_pairs = len({(int(fu[l_idx, e]), int(fd[l_idx, e])) for e in range(N_EXPERTS)})
            assert n_pairs <= args.max_pairs, f"frozen L{l_num} has {n_pairs} pairs > --max-pairs {args.max_pairs}"
            allowed[l_idx, :, :] = False
            for e in range(N_EXPERTS):
                allowed[l_idx, e, PAIR_TO_ID[(int(fu[l_idx, e]), int(fd[l_idx, e]))]] = True
            max_d2[l_idx] = N_EXPERTS
            max_u2[l_idx] = N_EXPERTS

    menus_by_layer = precompute_layer_menus(allowed, args.max_pairs)
    chosen, chosen_menus, lam, _ = solve_global_allocation(cost, allowed, max_d2, max_u2, menus_by_layer, target_mib)

    u = PU[chosen].copy()
    d = PD[chosen].copy()

    ranks = None
    cpu_mask = None
    ep4_info = None
    if args.mode == "hybrid-ep4":
        if args.ep4_ranks:
            rp = Path(args.ep4_ranks)
            ranks = np.asarray(np.load(rp, allow_pickle=False)["anti"] if rp.suffix == ".npz" else json.loads(rp.read_text()), dtype=np.int32)
        else:
            ranks = np.asarray(np.load(data_dir / "ep4-replay/2.9.npz", allow_pickle=False)["anti"], dtype=np.int32)
        cpu_mask, ep4_info = compute_ep4_minimax_placement(u, d, ranks, traffic, args.gpu_cap_gib, pin_mask=pin_mask)
        if args.restore_cpu_to_base:
            sl = slice(args.restore_min_layer - 1, N_LAYERS)
            cm_late = cpu_mask[sl]
            u[sl] = np.where(cm_late, np.maximum(u[sl], base_u[sl]), u[sl])
            d[sl] = np.where(cm_late, np.maximum(d[sl], base_d[sl]), d[sl])
            ep4_info["restored_cpu_from_layer"] = args.restore_min_layer
        if args.narrow_cpu_max_bits is not None:
            cap_k = int(args.narrow_cpu_max_bits)
            unpinned_cpu = cpu_mask & (~pin_mask if pin_mask is not None else True)
            u = np.where(unpinned_cpu, np.minimum(u, cap_k), u)
            d = np.where(unpinned_cpu, np.minimum(d, cap_k), d)
            ep4_info["narrowed_unpinned_cpu_max_bits"] = cap_k
        if args.restore_cpu_to_base or args.narrow_cpu_max_bits is not None:
            exp_mib = MIB_PER_BIT * (u + d) + META_MIB_PER_EXPERT
            cpu_gib = float(exp_mib[cpu_mask].sum() / 1024.0)
            ep4_info["cpu_gib"] = round(cpu_gib, 3)
            ep4_info["dual_socket_mirrored_ram_gib"] = round(2.0 * cpu_gib, 3)
        # Verify hard <= max_pairs GPU-resident constraint explicitly
        gpu_pairs_max = max(
            len({(int(u[l, e]), int(d[l, e])) for e in range(N_EXPERTS) if not cpu_mask[l, e]})
            for l in range(N_LAYERS)
        )
        ep4_info["max_gpu_pairs_in_layer"] = int(gpu_pairs_max)

    summarize_and_save(args, base_u, base_d, base_label, u, d, cost, traffic, tier_shares, chosen_menus, lam, ranks, cpu_mask, ep4_info)


if __name__ == "__main__":
    main()
