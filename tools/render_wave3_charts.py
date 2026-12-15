"""Render Wave 3 publication-grade charts:
  1. docs/wave3-bf16-teacher-splices.png  (Stage 1A L40 + Stage 1B Exp3/Hawk A/B/C + Stage 3 L24+L28)
  2. docs/wave3-28layer-bf16-map.png      (28-layer / 364-expert BF16 depth map + Stage 4 zero-leak recall)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)


def render_splices_chart() -> None:
    s1a = json.loads((ROOT / "runs/gemini-bf16-rescore/l40-bitswap/scores_bf16.json").read_text())
    s1b = json.loads((ROOT / "runs/gemini-bf16-rescore/l10-l40-combined/paired_bf16.json").read_text())
    s3 = json.loads((ROOT / "runs/gemini-midlayer-l24-l28/forward/scores_bf16.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=160)
    fig.patch.set_facecolor("white")

    # --- Panel A: Stage 1A L40 Bit-Swap (True BF16 Teacher KL) ---
    ax = axes[0]
    order_a = [
        ("fresh_44", "fresh 4/4\n(8,192 MiB)"),
        ("shipped", "shipped 4/4\n(8,192 MiB)"),
        ("uniform_33", "uniform 3/3\n(6,144 MiB)"),
        ("three_bucket_64", "3-bkt 64\n(6,144 MiB)"),
        ("asym_43", "asym 4/3\n(6,144 MiB)"),
        ("two_bucket_128", "2-bkt 128\n(6,144 MiB)"),
        ("three_bucket_96", "3-bkt 96\n(6,144 MiB)"),
    ]
    x = np.arange(len(order_a))
    asst = [s1a[k]["assistant"]["kl_vs_bf16"] * 1e3 for k, _ in order_a]
    tool = [s1a[k]["tool"]["kl_vs_bf16"] * 1e3 for k, _ in order_a]
    w = 0.36
    b1 = ax.bar(x - w / 2, asst, w, label="Assistant KL", color="#2B59C3", alpha=0.9)
    b2 = ax.bar(x + w / 2, tool, w, label="Tool KL", color="#D95D39", alpha=0.92)
    ax.axhline(s1a["uniform_33"]["tool"]["kl_vs_bf16"] * 1e3, color="#D95D39", ls="--", lw=1.0, alpha=0.6)
    for i in (4, 5, 6):
        ax.text(x[i] + w / 2, tool[i] + 0.14, "*", ha="center", va="bottom", color="#B32400", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order_a], fontsize=7.8, rotation=18, ha="right")
    ax.set_ylabel("KL(BF16 Teacher || Arm) × 10⁻³  (↓ lower better)", fontsize=9.5)
    ax.set_title("A. L40 Bit-Swap (True BF16 Teacher)\nuniform 3/3 beats 2/2+4/4 swaps on Tools (* p<0.05)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(4.8, 10.6)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    # --- Panel B: Stage 1B Exp 3 + Hawk A/B/C (True BF16 Teacher KL) ---
    ax = axes[1]
    order_b = [
        ("shipped", "shipped\n(native)"),
        ("exp3_bal_64_64", "Exp3 64/64\n(1,536M)"),
        ("exp3_fix_128_32", "Exp3 128/32\n(1,536M)"),
        ("hawk_A_160_32", "Hawk A\n160/32"),
        ("hawk_B_128_48", "Hawk B\n128/48"),
        ("hawk_C_128_48_tool", "Hawk C\n128/48+e155"),
    ]
    xb = np.arange(len(order_b))
    asst_b = [s1b["by_group"]["assistant/all"]["kl_vs_bf16"][k] * 1e3 for k, _ in order_b]
    t513_b = [s1b["by_group"]["tool/513-8192"]["kl_vs_bf16"][k] * 1e3 for k, _ in order_b]
    ax.bar(xb - w / 2, asst_b, w, label="Assistant KL (all)", color="#2B59C3", alpha=0.9)
    ax.bar(xb + w / 2, t513_b, w, label="Tool KL (513–8192)", color="#1B998B", alpha=0.92)
    ax.axhline(s1b["by_group"]["tool/513-8192"]["kl_vs_bf16"]["hawk_A_160_32"] * 1e3, color="#1B998B", ls="--", lw=1.0, alpha=0.6)
    for i in (4, 5):
        ax.text(xb[i] + w / 2, t513_b[i] + 0.14, "★", ha="center", va="bottom", color="#0F6B5E", fontsize=11, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in order_b], fontsize=8.0, rotation=18, ha="right")
    ax.set_ylabel("KL(BF16 Teacher || Arm) × 10⁻³  (↓ lower better)", fontsize=9.5)
    ax.set_title("B. L10 + L40 (Exp 3 & Hawk A/B/C)\nHawk B & C beat A on Tool 513–8192 (★ p<0.05); B≈C", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(2.8, 10.6)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # --- Panel C: Stage 3 L24 + L28 Mid-Layer Cascade & 3/4 -> 4/3 Flip ---
    ax = axes[2]
    order_c = [
        ("fresh_native", "fresh\n3/3+3/4"),
        ("shipped", "shipped\n3.25"),
        ("mid_d64_native", "d64\n(3/4)"),
        ("mid_d96_native", "d96\n(3/4)"),
        ("mid_d96_flip43", "d96\n+L28 4/3"),
        ("mid_d144_native", "d144\n(3/4)"),
    ]
    xc = np.arange(len(order_c))
    asst_c = [s3[k]["assistant"]["kl_vs_bf16"] * 1e3 for k, _ in order_c]
    tool_c = [s3[k]["tool"]["kl_vs_bf16"] * 1e3 for k, _ in order_c]
    ax.bar(xc - w / 2, asst_c, w, label="Assistant KL", color="#2B59C3", alpha=0.9)
    ax.bar(xc + w / 2, tool_c, w, label="Tool KL", color="#D95D39", alpha=0.92)
    ax.axhline(s3["shipped"]["assistant"]["kl_vs_bf16"] * 1e3, color="#2B59C3", ls=":", lw=1.0, alpha=0.6)
    ax.annotate(
        "Same VRAM as d96!\nAsst −0.36e-3*\nTool −0.91e-3*\n(beats shipped!)",
        xy=(4, 9.15),
        xytext=(3.2, 10.05),
        fontsize=7.8,
        fontweight="bold",
        color="#0F6B5E",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F5", ec="#1B998B", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#1B998B", lw=1.2),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in order_c], fontsize=8.0, rotation=16, ha="right")
    ax.set_ylabel("KL(BF16 Teacher || Arm) × 10⁻³  (↓ lower better)", fontsize=9.5)
    ax.set_title("C. Mid-Layer L24 + L28 Cascade & 4/3 Flip\nSmooth to d144; L28 4/3 beats 3/4 significantly (* p<0.05)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylim(4.8, 11.4)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    fig.suptitle(
        "Ergo 1.1T — Wave 3 True BF16-Teacher End-to-End Splices (Zero Shared-Tensor Bias, 136k-tok Dev Panel)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = DOCS / "wave3-bf16-teacher-splices.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("Saved", out)


def render_28layer_and_recall_chart() -> None:
    by_l = {}
    for folder in [
        ROOT / "ergo-tiered-exl3-study/data/pilot-192/experts",
        ROOT / "runs/gemini-bf16-midlate/metrics",
        ROOT / "runs/gemini-spotchecks/metrics",
    ]:
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.json")):
            d = json.loads(p.read_text())
            l, e = int(d["layer"]), int(d["expert"])
            sc = d.get("scores", {})
            if "u2d2" in sc:
                by_l.setdefault(l, {})[e] = sc

    layers = sorted(by_l)
    m22, m33 = [], []
    l7, m34, m43 = [], [], []
    for l in layers:
        exs = list(by_l[l].values())
        m22.append(np.median([x["u2d2"]["relative_rms"] for x in exs]))
        m33.append(np.median([x["u3d3"]["relative_rms"] for x in exs]))
        has7 = [x for x in exs if "u4d3" in x and "u3d4" in x]
        if has7:
            l7.append(l)
            m34.append(np.median([x["u3d4"]["relative_rms"] for x in has7]))
            m43.append(np.median([x["u4d3"]["relative_rms"] for x in has7]))

    # Load Claude's interpolated model for comparison
    em = json.loads((ROOT / "runs/claude-residence-dp/error_model.json").read_text())
    em_l = [r["layer"] for r in em["layers"]]
    em_22 = [r["rel_rms"]["2/2"] for r in em["layers"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8), dpi=160, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: 28-layer empirical BF16 depth curve
    ax1.plot(em_l, em_22, color="#999999", ls="--", lw=1.4, label="Interpolated 2/2 model (18-layer fit)", zorder=1)
    ax1.plot(layers, m22, "o-", color="#D95D39", lw=2.0, ms=5.5, label="Measured 2/2 RMS (28 layers / 364 experts)", zorder=3)
    ax1.plot(layers, m33, "s-", color="#2B59C3", lw=2.0, ms=5.0, label="Measured 3/3 RMS", zorder=3)
    ax1.plot(l7, m34, "^--", color="#E09F3E", lw=1.8, ms=5.5, label="Measured 3/4 RMS (down-heavy)", zorder=4)
    ax1.plot(l7, m43, "v-", color="#1B998B", lw=2.2, ms=6.0, label="Measured 4/3 RMS (up-heavy)", zorder=5)

    ax1.axvline(26.5, color="#333333", ls=":", lw=1.5)
    ax1.axvspan(1, 26.5, color="#FFF3E0", alpha=0.22)
    ax1.axvspan(26.5, 63, color="#E0F2F1", alpha=0.22)
    ax1.text(10.5, 0.252, "L1–L26: down > up\n(2/3 & 3/4 win)", ha="center", va="top", fontsize=9, fontweight="bold", color="#9C5700")
    ax1.text(46.0, 0.252, "L27–L63: up > down (81/82 = 98.8% in L33–61!)\n4/3 beats 3/4 at identical bytes", ha="center", va="top", fontsize=9, fontweight="bold", color="#0F6B5E")

    # Highlight the 3 big interpolation catches (L02, L26, L61)
    ax1.annotate("L02: model +40% high\n(2× easier than modeled)", xy=(2, 0.0929), xytext=(4.5, 0.145),
                 fontsize=7.8, fontweight="bold", color="#1B5E20",
                 arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.2", fc="#E8F5E9", ec="#1B5E20", lw=0.8))
    ax1.annotate("L26: −18% under-pred\n(peak RMS 0.222!)", xy=(26, 0.2218), xytext=(12.0, 0.205),
                 fontsize=7.8, fontweight="bold", color="#B32400",
                 arrowprops=dict(arrowstyle="->", color="#B32400", lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FBE9E7", ec="#B32400", lw=0.8))
    ax1.annotate("L61: −18% under-pred\n(0.193 vs 0.159)", xy=(61, 0.1929), xytext=(47.0, 0.130),
                 fontsize=7.8, fontweight="bold", color="#B32400",
                 arrowprops=dict(arrowstyle="->", color="#B32400", lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FBE9E7", ec="#B32400", lw=0.8))

    ax1.set_xlabel("Routed Layer (1–63)", fontsize=10)
    ax1.set_ylabel("Median Relative Output RMS vs BF16  (↓ lower better)", fontsize=10)
    ax1.set_title("A. 28-Layer / 364-Expert Empirical BF16 Map (Exact Flip at L26→L27)", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, 64)
    ax1.set_ylim(0.005, 0.262)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(fontsize=7.6, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.54, 0.01))

    # Right: Stage 4 Zero-Leak Specialist Recall vs Fit-Only Rules
    sw = json.loads((ROOT / "runs/gemini-broad-tool-sweep/protected_specialists.json").read_text())
    rec = sw["zero_leak_recall_on_coldhot"]
    methods = [
        "Equal-38 fit\n(baseline top-16)",
        "Fit domain-max\n(top-32)",
        "Fit agentic\npool (top-32)",
        "Stage 4 fresh HF\nsweep (top-32)",
        "Stage 4 fresh HF\nsweep (top-64)",
    ]
    work_pct = [0 / 90 * 100, 1 / 90 * 100, 74 / 90 * 100, rec["work"]["caught_top32"] / 90 * 100, rec["work"]["caught_top64"] / 90 * 100]
    tool_pct = [0 / 35 * 100, 0 / 35 * 100, 0 / 35 * 100, rec["tool"]["caught_top32"] / 35 * 100, rec["tool"]["caught_top64"] / 35 * 100]

    xr = np.arange(len(methods))
    w = 0.36
    bw = ax2.bar(xr - w / 2, work_pct, w, label="Work stealth experts (n=90)", color="#2B59C3", alpha=0.92)
    bt = ax2.bar(xr + w / 2, tool_pct, w, label="Tool stealth experts (n=35)", color="#D95D39", alpha=0.92)
    for bars, vals, denom in [(bw, work_pct, 90), (bt, tool_pct, 35)]:
        for bar, v in zip(bars, vals):
            cnt = round(v * denom / 100)
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{cnt}/{denom}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(methods, fontsize=8.0, rotation=16, ha="right")
    ax2.set_ylabel("Zero-Leak Recall on Held-Out Dev Specialists (%)", fontsize=9.5)
    ax2.set_title("B. Stage 4 Fresh 662k-Token HF Tool Sweep\nZero-Leak Recall (0 Fit / 0 Dev / 0 Eval Overlap)", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(fontsize=8.3, loc="upper left", frameon=True)

    fig.suptitle(
        "Ergo 1.1T — Complete 28-Layer BF16 Calibration Map & Zero-Leak Broad Tool-Call Specialist Discovery",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = DOCS / "wave3-28layer-bf16-map.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    render_splices_chart()
    render_28layer_and_recall_chart()
