#!/usr/bin/env python3
"""Inspect and verify all aggregate datasets in ergo-tiered-exl3-study (CPU-only, NumPy + stdlib).

Usage:
    python scripts/inspect_study.py
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def show_pilot_192() -> None:
    print("=== 1. 192-Expert BF16 Pilot: 2/3 vs 3/2 Depth Reversal ===")
    experts_dir = ROOT / "data/pilot-192/experts"
    by_layer: dict[int, list[dict]] = {}
    for p in sorted(experts_dir.glob("l*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        by_layer.setdefault(int(d["layer"]), []).append(d)

    print("Layer  N   Native   u2d3 wins  u3d2 wins  med RMS u2d3  med RMS u3d2  med RMS u2d2  med RMS u3d3")
    for l in sorted(by_layer):
        rows = by_layer[l]
        native = rows[0]["native"]
        u2d3_wins = 0
        u3d2_wins = 0
        r23, r32, r22, r33 = [], [], [], []
        for r in rows:
            sc = r["scores"]
            e23 = sc["u2d3"]["relative_rms"]
            e32 = sc["u3d2"]["relative_rms"]
            r23.append(e23)
            r32.append(e32)
            r22.append(sc["u2d2"]["relative_rms"])
            r33.append(sc["u3d3"]["relative_rms"])
            if e23 < e32:
                u2d3_wins += 1
            else:
                u3d2_wins += 1
        print(
            f"L{l:02d}   {len(rows):2d}   ({native[0]},{native[1]})      "
            f"{u2d3_wins:2d}/{len(rows):2d}      {u3d2_wins:2d}/{len(rows):2d}      "
            f"{np.median(r23):9.4f}     {np.median(r32):9.4f}     "
            f"{np.median(r22):9.4f}     {np.median(r33):9.4f}"
        )


def show_bitswap_48() -> None:
    print("\n=== 2. 48 Late-Layer BF16 Experts (L35/L40/L60): Equal-Byte Bit Swaps (1,112 MiB fixed) ===")
    with (ROOT / "data/check-290/pilot.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("Swaps  2-bit  3-bit  4-bit   Dev RMS    Tool RMS   vs 0-swap dev SSE  vs 0-swap tool SSE")
    for idx in [0, 2, 4, 5, 6, 8, 12, 14, 21]:
        if idx >= len(rows):
            continue
        r = rows[idx]
        d_rms = float(r["rms"])
        t_rms = float(r["tool_rms"])
        d_sse_chg = (float(r["power_vs_base"]) - 1.0) * 100.0
        t_sse_chg = (float(r["tool_power_vs_base"]) - 1.0) * 100.0
        print(
            f"{int(r['promoted']):5d}  {int(r['n22']):5d}  {int(r['n33']):5d}  {int(r['n44']):5d}   "
            f"{d_rms:7.2%}    {t_rms:7.2%}        {d_sse_chg:+6.1f}%            {t_sse_chg:+6.1f}%"
        )


def show_early_splice() -> None:
    print("\n=== 3. Early-Splice Full 64-Layer Forward (48 experts in L1/L3/L4, 48,748 asst / 16,044 tool toks) ===")
    scores = json.loads((ROOT / "data/early-splice/scores.json").read_text(encoding="utf-8"))
    for arm in ["baseline", "repeat", "control_d3", "candidate_d2"]:
        a = scores[arm]["assistant"]
        t = scores[arm]["tool"]
        print(
            f"  {arm:14s} | asst KL={a['kl']:.6f} acc={a['accuracy']:.4%} | "
            f"tool KL={t['kl']:.6f} acc={t['accuracy']:.4%}"
        )


def show_ep4_schedules() -> None:
    print("\n=== 4. Candidate (63, 256) Bit-Width Schedules & EP4 Anti-Affinity / Minimax Replay ===")
    replay = json.loads((ROOT / "data/ep4-replay/replay.json").read_text(encoding="utf-8"))
    for tag in ["2.75", "2.82", "2.9"]:
        z = np.load(ROOT / f"data/ep4-replay/{tag}.npz", allow_pickle=False)
        u, d = z["u"], z["d"]
        pairs = Counter(zip(u.ravel().tolist(), d.ravel().tolist()))
        avg_bpw = float((u + d).mean() / 2.0)
        r = replay[tag]
        print(
            f"  {tag:4s} (mean {avg_bpw:.3f} bpw) | pairs={dict(sorted(pairs.items()))}\n"
            f"       EP4 collisions: balanced={r['balanced_collisions']['mean']:.3f} -> "
            f"anti={r['anti_collisions']['mean']:.3f} | "
            f"C1T1 busiest GPU: {r['balanced_C1T1_max']['mean']:.2f} -> {r['anti_C1T1_max']['mean']:.2f}\n"
            f"       C8T9 @76GiB/GPU: density stall={r['anti_76_density_C8T9_stall']['mean']:.1f}us (tot {r['anti_76_density_C8T9_us']['mean']:.1f}us) -> "
            f"minimax stall={r['anti_76_minimax_C8T9_stall']['mean']:.1f}us (tot {r['anti_76_minimax_C8T9_us']['mean']:.1f}us)"
        )


def show_cross_forward() -> None:
    print("\n=== 5. Cross-Forward Equal-Byte L1 vs L40 A/B (1,472 MiB saved per arm) ===")
    scores = json.loads((ROOT / "data/cross-forward/scores.json").read_text(encoding="utf-8"))
    local = json.loads((ROOT / "data/cross-forward/local_sse.json").read_text(encoding="utf-8"))["arm_totals"]
    overlaps = json.loads((ROOT / "data/cross-forward/overlaps.json").read_text(encoding="utf-8"))
    for arm in ["baseline", "less_early", "middle", "more_early"]:
        a = scores[arm]["assistant"]
        t = scores[arm]["tool"]
        if arm == "baseline":
            desc = "L1=  0, L40= 0 (dSSE=   0.0/  0.0)"
        else:
            l1, l40 = local[arm]["L1"], local[arm]["L40"]
            desc = f"L1={l1['count']:3d}, L40={l40['count']:2d} (dSSE={l1['delta_gated_sse']:6.1f}/{l40['delta_gated_sse']:5.1f})"
        ov2 = overlaps["2"][arm]
        print(
            f"  {arm:10s} | {desc} | asst KL={a['kl']:.6f} NLL={a['nll']:.5f} acc={a['accuracy']:.2%} | "
            f"tool KL={t['kl']:.6f} acc={t['accuracy']:.2%} | L2_ov={ov2:.4f}"
        )


def show_l10_l40_union() -> None:
    print("\n=== 6. L10 + L40 224-Expert Same-Width Union A/B (1,536 MiB saved, Direct KL vs fresh_native) ===")
    scores = json.loads((ROOT / "data/l10-l40-union/scores.json").read_text(encoding="utf-8"))
    local = json.loads((ROOT / "data/l10-l40-union/local_sse.json").read_text(encoding="utf-8"))["arm_totals"]
    for arm in ["shipped", "repeat", "fresh_native", "balanced", "fixed_128", "aggressive"]:
        a = scores[arm]["assistant"]
        t = scores[arm]["tool"]
        if arm in local:
            l10, l40 = local[arm]["L10"], local[arm]["L40"]
            desc = f"L10={l10['count']:3d}, L40={l40['count']:2d} (dSSE={l10['delta_gated_sse_vs_fresh']:6.1f}/{l40['delta_gated_sse_vs_fresh']:6.1f})"
        else:
            desc = "L10=  0, L40= 0 (control)                 "
        print(
            f"  {arm:12s} | {desc} | KL_fresh asst={a['kl_vs_fresh']:.6f} tool={t['kl_vs_fresh']:.6f} | "
            f"NLL={a['nll']:.5f} acc={a['accuracy']:.2%} tool_acc={t['accuracy']:.2%}"
        )


def show_marginal_gain_per_bit() -> None:
    print("\n=== 7. KL-Weighted Error Reduced per 4 MiB Bit (x1e-3, from 192 BF16 experts x HBP lw) ===")
    rec = json.loads((ROOT / "data/hbp-reference/recipe-3.25bpw.json").read_text(encoding="utf-8"))
    lw = {int(k): float(v) for k, v in rec["layer_weights"].items()}
    by_l: dict[int, list[dict]] = {}
    for p in sorted((ROOT / "data/pilot-192/experts").glob("l*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        by_l.setdefault(int(d["layer"]), []).append(d)
    print("Layer   lw   | 2/2->2/3  2/3->3/3  2/2->3/2  3/2->3/3  3/3->4/4 (per bit)")
    for l in sorted(by_l):
        rows = by_l[l]
        def med_p(key: str):
            vals = [r["scores"][key]["relative_rms"] ** 2 for r in rows if key in r["scores"]]
            return float(np.median(vals)) if vals else None
        p22, p23, p32, p33, p44 = med_p("u2d2"), med_p("u2d3"), med_p("u3d2"), med_p("u3d3"), med_p("u4d4")
        w = lw[l]
        s44 = f"{w * (p33 - p44) / 2.0 * 1e3:8.2f}" if p44 is not None else "     n/a"
        print(
            f"L{l:02d}   {w:4.2f}  | {w*(p22-p23)*1e3:8.2f}  {w*(p23-p33)*1e3:8.2f}  "
            f"{w*(p22-p32)*1e3:8.2f}  {w*(p32-p33)*1e3:8.2f}  {s44}"
        )


def main() -> None:
    show_pilot_192()
    show_bitswap_48()
    show_early_splice()
    show_ep4_schedules()
    show_cross_forward()
    show_l10_l40_union()
    show_marginal_gain_per_bit()


if __name__ == "__main__":
    main()
