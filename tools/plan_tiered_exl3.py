#!/usr/bin/env python3
"""KL-sensitivity + routing-weighted dual-bucket EXL3 planner for Pandora (4x RTX PRO 6000, 96 GiB/GPU).

Given a completed desktop route pass (route_counts.json + manifest) and per-layer KL sensitivity
weights (defaulting to HawkBearPig's measured depth weights in recipe.json, or a custom local KL
weights file), solves the globally optimal dual-bucket per-layer bit allocation at a target
routed-expert bit budget (default 2.50 bpw = 315.0 GiB routed = 78.75 GiB/GPU, matching
Mia-AiLab 2.5 bpw routed footprint).

Each routed layer L in 1..63 gets two expert buckets compatible with dual-bucket SM120 kernels:
  - Tier A (hot):  n_hot[L] experts at (u_hot[L], d_hot[L])
  - Tier B (cold): 256 - n_hot[L] experts at (u_cold, d_cold), default (2, 2)

Optionally emits tiers.json compatible with tools/fetch_ergo_bf16_experts.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

NUM_LAYERS = 63
NUM_EXPERTS = 256
H_DIM = 8192
I_DIM = 4096
VOCAB = 262144
GIB = 2**30

# Exact Ergo parameter counts (matching HawkBearPig alloc.py)
E_WEIGHTS = NUM_LAYERS * NUM_EXPERTS * 2 * H_DIM * I_DIM  # 1,082,331,758,592
DENSE_ATTN_SHARED = 64 * (10240 * H_DIM + H_DIM * H_DIM) + NUM_LAYERS * 2 * H_DIM * H_DIM + 2 * H_DIM * 32768
HEAD_WEIGHTS = VOCAB * H_DIM
DENSE_TOTAL = DENSE_ATTN_SHARED + HEAD_WEIGHTS
EXPERT_META_BYTES = NUM_LAYERS * NUM_EXPERTS * (48 + 32) * 1024  # suh/svh fp16 + expert_output_norm f32
GIB_PER_ROUTED_BPW = E_WEIGHTS / 8 / GIB  # 126.0 GiB total (31.5 GiB/GPU at EP4)

# HawkBearPig published survey anchors (models/Ergo-EXL3-3.25bpw-HawkBearPig/README.md):
# relative RMS error of expert output on held-out tokens at up=2 and down=3.
_HBP_ANCHOR_LAYERS = np.array([1, 8, 16, 24, 32, 40, 48, 56, 63], dtype=np.float64)
_HBP_UP2_RMS = np.array([0.010, 0.045, 0.090, 0.116, 0.120, 0.140, 0.153, 0.152, 0.140], dtype=np.float64)
_HBP_DN3_RMS = np.array([0.022, 0.045, 0.067, 0.070, 0.056, 0.065, 0.066, 0.058, 0.091], dtype=np.float64)


def resolve_manifest(run_dir: Path, manifest: Path | None) -> Path:
    if manifest is not None:
        return manifest
    for name in ("pipeline-identity.json", "identity.json"):
        ident = run_dir / name
        if not ident.exists():
            continue
        sources = json.loads(ident.read_text(encoding="utf-8")).get("sources", {})
        for src in sources:
            if src.endswith(".jsonl"):
                cand = Path(src).parent.parent / "manifest.json"
                if cand.exists():
                    return cand
    return Path("ergo_calib_corpus/manifest.json")


def load_sensitivity(recipe_path: Path, layer_weights_path: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if layer_weights_path is not None:
        raw_lw = json.loads(layer_weights_path.read_text(encoding="utf-8"))
        if "layer_weights" in raw_lw:
            raw_lw = raw_lw["layer_weights"]
    else:
        raw_lw = recipe["layer_weights"]
    lw = np.array([float(raw_lw[str(l)]) for l in range(1, NUM_LAYERS + 1)], dtype=np.float64)
    lw /= lw.mean()
    hbp_up = np.array(recipe["up_bits"][1:], dtype=np.int32)
    hbp_dn = np.array(recipe["down_bits"][1:], dtype=np.int32)
    return lw, hbp_up, hbp_dn


def build_error_curves(survey_path: Path | None = None) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Per-layer squared output-error power for up_proj and down_proj at each bit width k."""
    layers = np.arange(1, NUM_LAYERS + 1, dtype=np.float64)
    up2_pow = np.interp(layers, _HBP_ANCHOR_LAYERS, _HBP_UP2_RMS) ** 2
    dn3_pow = np.interp(layers, _HBP_ANCHOR_LAYERS, _HBP_DN3_RMS) ** 2
    # Each +1 bit halves RMS (~0.25x power); 1-bit carries a conservative extra clipping penalty (5x over 2-bit).
    up_pow = {
        1: up2_pow * 5.0,
        2: up2_pow,
        3: up2_pow * 0.25,
        4: up2_pow * 0.0625,
    }
    dn_pow = {
        1: dn3_pow * 20.0,
        2: dn3_pow * 4.0,
        3: dn3_pow,
        4: dn3_pow * 0.25,
    }
    if survey_path is not None:
        surv = json.loads(survey_path.read_text(encoding="utf-8"))
        for l_idx in range(NUM_LAYERS):
            entry = surv.get(str(l_idx + 1), {})
            cand = entry.get("cand", entry)
            for k in (1, 2, 3, 4):
                uk = cand.get(f"up{k}")
                dk = cand.get(f"down{k}")
                if isinstance(uk, dict) and "branch_share" in uk:
                    up_pow[k][l_idx] = float(uk["branch_share"])
                if isinstance(dk, dict) and "branch_share" in dk:
                    dn_pow[k][l_idx] = float(dk["branch_share"])
    return up_pow, dn_pow


def load_routing_scores(
    run_dir: Path,
    manifest_path: Path,
    *,
    score_mode: str,
    protected_weight: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str], list[str], list[str]]:
    doc = json.loads((run_dir / "route_counts.json").read_text(encoding="utf-8"))
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))["domains"]
    raw_w = {d: np.asarray(m, dtype=np.float64) for d, m in doc["weight_by_domain"].items()}
    shares = {d: arr / np.maximum(arr.sum(axis=1, keepdims=True), 1e-12) for d, arr in raw_w.items()}

    keep = sorted(d for d in raw_w if meta[d]["group"] == "keep")
    prot = sorted(d for d in raw_w if meta[d]["group"] == "protected")
    contrast = sorted(d for d in raw_w if meta[d]["group"] == "contrast")
    work = keep + prot
    if not work:
        raise ValueError("No keep/protected domains found in manifest")

    keep_stack = np.stack([shares[d] for d in keep], axis=0)
    work_stack = np.stack([shares[d] for d in work], axis=0)
    prot_stack = np.stack([shares[d] for d in prot], axis=0) if prot else None

    # Evaluation traffic distribution: equal-domain mean across all keep + protected domains
    p_work_eval = work_stack.mean(axis=0)
    p_work_eval /= p_work_eval.sum(axis=1, keepdims=True)

    if score_mode == "work_mix":
        # Calibrated mixture: (1 - protected_weight) on equal-domain keep mean + protected_weight on
        # equal-domain protected mean. Avoids max-over-domains spikes distorting the bit-allocation DP.
        p_keep = keep_stack.mean(axis=0)
        if prot_stack is not None and protected_weight > 0.0:
            p_prot = prot_stack.mean(axis=0)
            score = (1.0 - protected_weight) * p_keep + protected_weight * p_prot
        else:
            score = p_keep
        score /= score.sum(axis=1, keepdims=True)
    elif score_mode == "max_keep":
        # Ranks by worst-case domain share, but still evaluates DP error on actual p_work_eval
        score = work_stack.max(axis=0)
        score /= score.sum(axis=1, keepdims=True)
    elif score_mode == "token_weighted":
        pooled = sum(raw_w[d] for d in work)
        score = pooled / np.maximum(pooled.sum(axis=1, keepdims=True), 1e-12)
    else:
        raise ValueError(f"Unknown score_mode: {score_mode}")

    return score, p_work_eval, shares, keep, prot, contrast


def eval_schedule(
    U: np.ndarray,
    D: np.ndarray,
    lw: np.ndarray,
    p_eval: np.ndarray,
    up_pow: dict[int, np.ndarray],
    dn_pow: dict[int, np.ndarray],
) -> tuple[float, float, float]:
    avg_bpw = float((U.mean() + D.mean()) / 2.0)
    gib = avg_bpw * GIB_PER_ROUTED_BPW
    noise = 0.0
    for l in range(NUM_LAYERS):
        ep = np.array([up_pow[int(u)][l] + dn_pow[int(d)][l] for u, d in zip(U[l], D[l])], dtype=np.float64)
        noise += float(lw[l] * np.sum(p_eval[l] * ep))
    return avg_bpw, gib, noise


def solve_dual_bucket_dp(
    target_bpw: float,
    rank_score: np.ndarray,
    eval_traffic: np.ndarray,
    lw: np.ndarray,
    up_pow: dict[int, np.ndarray],
    dn_pow: dict[int, np.ndarray],
    *,
    cold: tuple[int, int] = (2, 2),
    max_bits: int = 3,
    step_experts: int = 16,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Exact DP over 63 layers for dual-bucket per-layer schedules.

    rank_score orders experts within each layer (hottest -> coldest); eval_traffic weights
    each expert's quantization error in the global cross-layer DP objective.
    """
    uc, dc = cold
    if NUM_EXPERTS % step_experts != 0:
        raise ValueError(f"step_experts={step_experts} must divide {NUM_EXPERTS}")
    n_blocks = NUM_EXPERTS // step_experts
    hot_pairs = [
        (u, d)
        for u in range(uc, max_bits + 1)
        for d in range(dc, max_bits + 1)
    ]

    layer_opts: list[dict[int, tuple[float, int, int, int]]] = []
    orders = [np.argsort(-rank_score[l], kind="stable") for l in range(NUM_LAYERS)]
    for l in range(NUM_LAYERS):
        order = orders[l]
        pref = np.concatenate([[0.0], np.cumsum(eval_traffic[l, order])])
        tot_s = pref[-1]
        opts: dict[int, tuple[float, int, int, int]] = {}
        for uh, dh in hot_pairs:
            p_hot_err = up_pow[uh][l] + dn_pow[dh][l]
            p_cold_err = up_pow[uc][l] + dn_pow[dc][l]
            for nb in range(n_blocks + 1):
                nh = nb * step_experts
                if (uh, dh) == (uc, dc) and nb > 0:
                    continue
                cost = nb * (uh + dh) + (n_blocks - nb) * (uc + dc)
                s_hot = pref[nh]
                s_cold = tot_s - s_hot
                err = float(lw[l] * (s_hot * p_hot_err + s_cold * p_cold_err))
                if cost not in opts or err < opts[cost][0]:
                    opts[cost] = (err, uh, dh, nh)
        layer_opts.append(opts)

    budget = int(round(target_bpw * 2.0 * n_blocks * NUM_LAYERS))
    min_budget = (uc + dc) * n_blocks * NUM_LAYERS
    if budget < min_budget:
        raise ValueError(f"target_bpw={target_bpw} is below cold floor {(uc + dc) / 2.0:.2f} bpw")

    dp: dict[int, tuple[float, list[tuple[int, int, int]]]] = {0: (0.0, [])}
    for l in range(NUM_LAYERS):
        ndp: dict[int, tuple[float, list[tuple[int, int, int]]]] = {}
        opts = layer_opts[l]
        for c0, (e0, path) in dp.items():
            for dc_l, (el, uh, dh, nh) in opts.items():
                c1 = c0 + dc_l
                if c1 > budget:
                    continue
                e1 = e0 + el
                prev = ndp.get(c1)
                if prev is None or e1 < prev[0]:
                    ndp[c1] = (e1, path + [(uh, dh, nh)])
        dp = ndp

    best_c = min(dp, key=lambda c: dp[c][0])
    _, best_path = dp[best_c]

    U = np.full((NUM_LAYERS, NUM_EXPERTS), uc, dtype=np.int32)
    D = np.full((NUM_LAYERS, NUM_EXPERTS), dc, dtype=np.int32)
    plan_layers: list[dict[str, Any]] = []
    for l, (uh, dh, nh) in enumerate(best_path):
        order = orders[l]
        hot_ids = sorted(int(e) for e in order[:nh])
        cold_ids = sorted(int(e) for e in order[nh:])
        if hot_ids:
            U[l, hot_ids] = uh
            D[l, hot_ids] = dh
        plan_layers.append(
            {
                "layer": l + 1,
                "layer_weight": round(float(lw[l]), 4),
                "hot_widths": [int(uh), int(dh)],
                "cold_widths": [int(uc), int(dc)],
                "n_hot": len(hot_ids),
                "n_cold": len(cold_ids),
                "hot_experts": hot_ids,
                "cold_experts": cold_ids,
            }
        )
    return U, D, plan_layers


def print_pandora_vram(routed_gib: float) -> None:
    dense_6b = DENSE_TOTAL * 6 / 8 / GIB
    dense_bf16 = DENSE_TOTAL * 16 / 8 / GIB
    meta_gib = EXPERT_META_BYTES / GIB
    print("\nPandora 4x RTX PRO 6000 (96 GiB/GPU = 384 GiB total, TP4 dense + EP4 routed):")
    for label, dg in [("6-bit EXL3 dense+head (recommended)", dense_6b), ("BF16 dense+head (Mia style)", dense_bf16)]:
        tot = routed_gib + dg + meta_gib
        per_gpu = tot / 4.0
        headroom = 95.5 - per_gpu  # ~95.5 GiB usable VRAM per 96 GiB card
        print(
            f"  {label:38s}: routed {routed_gib:5.1f} + dense {dg:4.1f} + meta {meta_gib:3.1f}"
            f" = {tot:5.1f} GiB total | {per_gpu:5.2f} GiB/GPU (free ~{headroom:+5.2f} GiB/GPU for KV+draft+CUDA)"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="Completed route run directory containing route_counts.json")
    ap.add_argument("--manifest", type=Path, default=None, help="Corpus manifest.json (auto-detected if omitted)")
    ap.add_argument(
        "--recipe",
        type=Path,
        default=Path("models/Ergo-EXL3-3.25bpw-HawkBearPig/tools/recipe.json"),
        help="HawkBearPig recipe.json supplying baseline widths and default KL layer weights",
    )
    ap.add_argument("--layer-weights", type=Path, default=None, help="Optional custom KL layer weights JSON")
    ap.add_argument("--survey", type=Path, default=None, help="Optional measured per-layer error survey JSON")
    ap.add_argument("--target-bpw", type=float, default=2.50, help="Target average routed-expert bpw (default 2.50 = Mia size)")
    ap.add_argument("--cold-widths", default="2,2", help="Cold bucket (up,down) bit widths, e.g. 2,2")
    ap.add_argument("--max-bits", type=int, default=3, choices=(3, 4), help="Max bit width for hot experts (3 or 4)")
    ap.add_argument("--step-experts", type=int, default=16, help="Hot-count granularity per layer (divisor of 256)")
    ap.add_argument(
        "--score-mode",
        choices=("work_mix", "max_keep", "token_weighted"),
        default="work_mix",
        help="How to combine keep & protected domain routing shares",
    )
    ap.add_argument(
        "--protected-weight",
        type=float,
        default=0.25,
        help="Mixture weight for protected domains in work_mix mode (default 0.25)",
    )
    ap.add_argument("--out-tiers", type=Path, default=None, help="Optional output tiers.json path")
    args = ap.parse_args()

    manifest = resolve_manifest(args.run, args.manifest)
    lw, hbp_u, hbp_d = load_sensitivity(args.recipe, args.layer_weights)
    up_pow, dn_pow = build_error_curves(args.survey)
    score, p_eval, shares, keep, prot, contrast = load_routing_scores(
        args.run, manifest, score_mode=args.score_mode, protected_weight=args.protected_weight
    )
    cold = tuple(int(x) for x in args.cold_widths.split(","))
    if len(cold) != 2:
        ap.error("--cold-widths must be 'u,d'")

    U_mia, D_mia = np.full((NUM_LAYERS, NUM_EXPERTS), 2), np.full((NUM_LAYERS, NUM_EXPERTS), 3)
    U_hbp = np.repeat(hbp_u[:, None], NUM_EXPERTS, axis=1)
    D_hbp = np.repeat(hbp_d[:, None], NUM_EXPERTS, axis=1)
    _, _, mia_noise = eval_schedule(U_mia, D_mia, lw, p_eval, up_pow, dn_pow)
    _, _, hbp_noise = eval_schedule(U_hbp, D_hbp, lw, p_eval, up_pow, dn_pow)

    U_layer, D_layer, _ = solve_dual_bucket_dp(
        args.target_bpw, score, p_eval, lw, up_pow, dn_pow, cold=cold, max_bits=args.max_bits, step_experts=256
    )
    U_dual, D_dual, plan_layers = solve_dual_bucket_dp(
        args.target_bpw, score, p_eval, lw, up_pow, dn_pow, cold=cold, max_bits=args.max_bits, step_experts=args.step_experts
    )

    def hbp_fixed_tail(n_dem: int) -> tuple[np.ndarray, np.ndarray]:
        u, d = U_hbp.copy(), D_hbp.copy()
        dem = np.argsort(score, axis=1, kind="stable")[:, :n_dem]
        for l in range(NUM_LAYERS):
            u[l, dem[l]] = cold[0]
            d[l, dem[l]] = cold[1]
        return u, d

    print(f"Run: {args.run} | Manifest: {manifest} ({len(keep)} keep, {len(prot)} protected, {len(contrast)} contrast)")
    print(f"Score mode: {args.score_mode} | Target: {args.target_bpw:.3f} bpw | Cold: {cold} | Max bits: {args.max_bits}")
    print("\nSchedule comparison (depth-weighted work-domain quantization noise, lower is better):")
    rows = [
        ("HawkBearPig 3.25 (unmodified)", U_hbp, D_hbp),
        ("Old plan: HBP 3.25 + 64/L cold", *hbp_fixed_tail(64)),
        ("Old plan: HBP 3.25 + 96/L cold", *hbp_fixed_tail(96)),
        ("Mia-AiLab 2.50 (uniform 2/3)", U_mia, D_mia),
        (f"Layer-only KL-weighted {args.target_bpw:.2f} bpw", U_layer, D_layer),
        (f"Dual-bucket KL+routing {args.target_bpw:.2f} bpw (K<={args.max_bits})", U_dual, D_dual),
    ]
    for label, u, d in rows:
        bpw, gib, noise = eval_schedule(u, d, lw, p_eval, up_pow, dn_pow)
        print(
            f"  {label:46s} | {bpw:.3f} bpw | {gib:5.1f} GiB ({gib/4:4.1f}/GPU)"
            f" | {noise / mia_noise:.3f}x Mia ({noise / hbp_noise:.2f}x HBP325)"
        )

    # Quarter breakdown & traffic exposure of dual-bucket schedule
    print("\nDual-bucket allocation by depth quarter:")
    cold_mask = (U_dual == cold[0]) & (D_dual == cold[1])
    for qn, s, e in [("L01-15", 0, 15), ("L16-31", 15, 31), ("L32-47", 31, 47), ("L48-63", 47, 63)]:
        seg = plan_layers[s:e]
        avg_hot = np.mean([x["n_hot"] for x in seg])
        avg_bpw_q = float((U_dual[s:e].mean() + D_dual[s:e].mean()) / 2.0)
        work_on_cold = float((p_eval[s:e] * cold_mask[s:e]).sum(axis=1).mean())
        print(
            f"  {qn}: weight={lw[s:e].mean():.2f}x | avg {avg_bpw_q:.2f} bpw | hot={avg_hot:5.1f}/256"
            f" | work traffic on cold={work_on_cold:5.1%}"
        )

    # Reuse check against HawkBearPig 3.25
    exact_hbp = int(((U_dual == U_hbp) & (D_dual == D_hbp)).sum())
    total_exp = NUM_LAYERS * NUM_EXPERTS
    need_quant = total_exp - exact_hbp
    print(
        f"\nExperts matching HBP 3.25 widths: {exact_hbp:,}/{total_exp:,} ({exact_hbp/total_exp:.1%}); "
        f"new/changed widths: {need_quant:,} (~{need_quant * 134.25e6 / 1e9:.0f} GB BF16 if fetched selectively)"
    )

    dual_bpw, dual_gib, _ = eval_schedule(U_dual, D_dual, lw, p_eval, up_pow, dn_pow)
    print_pandora_vram(dual_gib)

    if args.out_tiers is not None:
        tiers_doc = {
            "schema": "ergo-dual-bucket-tiers-v1",
            "meta": {
                "run": str(args.run),
                "manifest": str(manifest),
                "score_mode": args.score_mode,
                "target_bpw": args.target_bpw,
                "achieved_bpw": round(dual_bpw, 4),
                "routed_gib": round(dual_gib, 3),
                "cold_widths": list(cold),
                "max_bits": args.max_bits,
                "dense_bits": 6,
                "head_bits": 6,
            },
            "layers": {
                str(entry["layer"]): {
                    "layer_weight": entry["layer_weight"],
                    "hot_widths": entry["hot_widths"],
                    "cold_widths": entry["cold_widths"],
                    "A": entry["hot_experts"],
                    "B": entry["cold_experts"],
                }
                for entry in plan_layers
            },
        }
        args.out_tiers.parent.mkdir(parents=True, exist_ok=True)
        args.out_tiers.write_text(json.dumps(tiers_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"\nWrote {args.out_tiers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
