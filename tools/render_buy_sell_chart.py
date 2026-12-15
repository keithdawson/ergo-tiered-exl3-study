"""Render the Empirical Buy/Sell Margin Map chart (docs/buy-sell-margin-map.png):
  Panel A: Measured per-4MiB-bit marginal error (dE x 1e-3) across depth for key single-bit sells & buys
           on the 18 stratified BF16 layers (up vs down flip: x0.12 early -> x1.7 late!).
  Panel B: All-token router fidelity vs exact BF16 across 29 layers: Hawk 3.08 v2 vs 3.25 (ahead at 28/29!).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BS = ROOT / "data/buy-sell-map" if (ROOT / "data/buy-sell-map").exists() else ROOT / "runs/claude-buy-sell"
DOCS = ROOT / "charts" if (ROOT / "charts").exists() else ROOT / "docs"


def main() -> None:
    plm = json.loads((BS / "per_layer_moves.json").read_text(encoding="utf-8"))
    rt = json.loads((BS / "router_325_vs_308.json").read_text(encoding="utf-8"))

    # Stratified layers = those with n==16 on 3/3->2/3 (the 18 stratified BF16 layers)
    strat_layers = sorted(
        int(k) for k, v in plm.items()
        if str(k).isdigit() and v.get("3/3->2/3", {}).get("n", 0) >= 16
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    def series(move_key: str):
        xs, ys = [], []
        for l in strat_layers:
            rec = plm[str(l)].get(move_key)
            if rec and rec.get("n", 0) >= 16 and rec.get("med") is not None:
                xs.append(l)
                ys.append(float(rec["med"]) * 1e3)
        return xs, ys

    for mk, lbl, col, mkstyle in [
        ("3/3->2/3", "Sell up 3→2 (3/3→2/3) — CHEAP early, TRAP late!", "#E63946", "o-"),
        ("2/3->2/2", "Sell down 3→2 (2/3→2/2)", "#F4A261", "s--"),
        ("4/3->3/3", "Buy up 3→4 (3/3→4/3) — HIGHEST-ROI late buy!", "#1B998B", "v-"),
        ("3/4->3/3", "Buy down 3→4 (3/3→3/4)", "#2B59C3", "^--"),
    ]:
        xs, ys = series(mk)
        if xs:
            ax1.plot(xs, ys, mkstyle, color=col, lw=2.2, ms=6.0, label=lbl)

    ax1.axvspan(1, 15.5, color="#E8F5E9", alpha=0.35)
    ax1.axvspan(41.5, 63, color="#E0F2F1", alpha=0.35)
    ax1.axvline(26.5, color="#444444", ls=":", lw=1.4)
    ax1.text(8.2, 26.8, "CHEAP SELL ZONE\nL1–15: up = ×0.12 down\n(3.75–8.25 GiB untouched\nin 3.08 v2)", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#1B5E20")
    ax1.text(52.5, 26.8, "HIGH-ROI BUY ZONE\nL42–62: up 3→4 = ×1.6–1.9 down\n(13.7 GiB left at up=3 in L48–62)", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#0F6B5E")

    ax1.set_xlabel("Routed Layer (18 Stratified BF16 Layers Only, n=16/layer)", fontsize=10)
    ax1.set_ylabel("Median Local Error ΔE per 4 MiB Bit  (×10⁻³)", fontsize=10)
    ax1.set_title("A. Empirical Per-Bit Buy / Sell Cost vs. Depth (Stratified BF16)", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, 64)
    ax1.set_ylim(0, 27.6)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(fontsize=8.0, loc="upper left", bbox_to_anchor=(0.01, 0.77), frameon=True)

    # Panel B: All-token router overlap vs exact BF16 (3.08 v2 vs 3.25 across 29 layers)
    rl = sorted(int(k) for k in rt if str(k).isdigit())
    o325 = [float(rt[str(l)]["ov325"]) * 100 for l in rl]
    o308 = [float(rt[str(l)]["ov308"]) * 100 for l in rl]
    delta = [b - a for a, b in zip(o325, o308)]

    ax2.plot(rl, o325, "s--", color="#6C757D", lw=1.8, ms=4.5, label="Shipped 3.25 vs BF16 (29 layers)")
    ax2.plot(rl, o308, "o-", color="#1B998B", lw=2.3, ms=5.0, label="Shipped 3.08 v2 vs BF16 (ahead 28/29!)")
    ax2.fill_between(rl, o325, o308, color="#1B998B", alpha=0.16)
    ax2.annotate(
        "Lead (+0.8 pp) built in L1–7\nwhere widths are identical\n→ sequential pipeline win!",
        xy=(7, o308[rl.index(7)] if 7 in rl else 97.7),
        xytext=(15, 96.5),
        fontsize=8.0,
        fontweight="bold",
        color="#0F6B5E",
        arrowprops=dict(arrowstyle="->", color="#0F6B5E", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F5", ec="#1B998B", lw=0.9),
    )
    ax2.set_xlabel("Routed Layer (1–63)", fontsize=10)
    ax2.set_ylabel("All-Token Top-8 Router Overlap vs. Exact BF16 (%)", fontsize=10)
    ax2.set_title("B. Exact All-Token Router Fidelity: 3.08 v2 vs. 3.25\n(3.08 v2 Leads by +0.7–1.0 pp Across L7–L63)", fontsize=10.8, fontweight="bold")
    ax2.set_xlim(0, 64)
    ax2.set_ylim(68, 101.5)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(fontsize=8.3, loc="lower left", frameon=True)

    fig.suptitle(
        "Ergo 1.1T — Empirical Per-Bit Buy/Sell Margin Map & Published 3.08 v2 Router Fidelity vs. Exact BF16",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = DOCS / "buy-sell-margin-map.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
