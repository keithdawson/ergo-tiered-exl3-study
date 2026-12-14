"""Render docs/exp3-l10-l40-union.png from pristine-Hessian Experiment 3 v2 results."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
fwd = ROOT / "runs/gemini-l10-l40-v2/forward"
mat = ROOT / "runs/gemini-l10-l40-v2/matrices"
plan = json.loads((ROOT / "runs/gemini-l10-l40-v2/plan.json").read_text(encoding="utf-8"))
paired = json.loads((fwd / "paired.json").read_text(encoding="utf-8"))["by_group"]

arms = ["balanced", "fixed_128", "aggressive"]
l10_sse, l40_sse = [], []
for arm in arms:
    for l_str, bucket in (("10", l10_sse), ("40", l40_sse)):
        l = int(l_str)
        dsse = 0.0
        for e in plan["layers"][l_str][arm]:
            rec = json.loads((mat / f"l{l:02d}e{e:03d}.json").read_text(encoding="utf-8"))
            if "scores" in rec and "u2d2" in rec["scores"]:
                dsse += rec["scores"]["u2d2"]["gated_sse"] - rec["scores"]["fresh_native"]["gated_sse"]
        bucket.append(dsse)
tot_sse = [a + b for a, b in zip(l10_sse, l40_sse)]

ov11 = json.loads((fwd / "overlap-11.json").read_text(encoding="utf-8"))["vs_fresh_native"]
l11_drift_pct = [(1.0 - ov11[a]) * 100.0 for a in arms]

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.6,
    "axes.titleweight": "bold",
    "text.color": "#0F172A",
})

arm_labels = [
    "Balanced ★\n64 L10 / 64 L40\n(8.4% / 6.5% exp)",
    "Fixed 128\n128 L10 / 32 L40\n(24.9% / 2.3% exp)",
    "Aggressive\n160 L10 / 16 L40\n(35.3% / 0.8% exp)",
]

asst_kl = [paired["assistant/all"]["kl_vs_fresh"][a] * 1000 for a in arms]
tool_kl = [paired["tool/all"]["kl_vs_fresh"][a] * 1000 for a in arms]
long_kl = [paired["assistant/4097-8192"]["kl_vs_fresh"][a] * 1000 for a in arms]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=180)
fig.suptitle(
    "Experiment 3 v2 (Pristine Hessian, L10 + L40 Same-Width Union): Balanced Exposure Wins Unanimously (1,536 MiB Saved)",
    fontsize=12.6, fontweight="bold", y=0.98, color="#0F172A",
)

# Panel A
x = np.arange(len(arms))
w = 0.25
ax1.axvspan(-0.45, 0.45, color="#DCFCE7", alpha=0.60, zorder=0)
b1 = ax1.bar(x - w, asst_kl, width=w, color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.7, label="All Assistant KL (m-nats ↓)", zorder=3)
b2 = ax1.bar(x, tool_kl, width=w, color="#0D9488", edgecolor="#115E59", linewidth=0.7, label="Tool-Call KL (m-nats ↓)", zorder=3)
b3 = ax1.bar(x + w, long_kl, width=w, color="#7C3AED", edgecolor="#5B21B6", linewidth=0.7, label="4K–8K Context KL (m-nats ↓)", zorder=3)

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

ax1.annotate(
    "Clean sweep: lowest KL\n(Asst, Tool, 4K–8K)\n+ best NLL & Acc!",
    xy=(0 - w, asst_kl[0] + 0.22), xytext=(-0.42, 3.45),
    fontsize=8.0, fontweight="bold", color="#0F766E",
    bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFFFF", edgecolor="#5EEAD4"),
    arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.2),
)
ax1.annotate(
    "Both stat. worse than Balanced\non Asst KL (+0.44 / +0.41 m-nats)\n& 4K–8K KL (+0.20 / +0.18, CI > 0)",
    xy=(1 - w, asst_kl[1] + 0.22), xytext=(0.98, 3.50),
    fontsize=8.0, fontweight="bold", color="#991B1B",
    bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
    arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
)

ax1.set_title("A. Direct KL vs Same-Width Re-Encoded Control (↓ Better)")
ax1.set_xticks(x)
ax1.set_xticklabels(arm_labels, fontsize=8.6)
ax1.set_ylabel("KL(fresh_native || arm) in milli-nats (×10⁻³)")
ax1.set_ylim(0, 4.35)
ax1.grid(True, axis="y", linestyle=":", alpha=0.8)
ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

# Panel B
ax2.axvspan(-0.45, 0.45, color="#DCFCE7", alpha=0.60, zorder=0)
ax2.bar(x, l10_sse, width=0.46, color="#0EA5E9", edgecolor="#0369A1", linewidth=0.7, label="L10 Local BF16 ΔSSE (early)", zorder=3)
ax2.bar(x, l40_sse, bottom=l10_sse, width=0.46, color="#F59E0B", edgecolor="#B45309", linewidth=0.7, label="L40 Local BF16 ΔSSE (late)", zorder=3)

for i in range(len(arms)):
    ax2.text(x[i], l10_sse[i] / 2, f"L10\n{l10_sse[i]:.0f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF")
    y_l40 = l10_sse[i] + l40_sse[i] * (0.64 if i == 0 else 0.50)
    ax2.text(x[i], y_l40, f"L40\n{l40_sse[i]:.0f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
    ax2.text(x[i], tot_sse[i] + 25, f"Total: {tot_sse[i]:.0f}", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color="#0F172A")

ax2r = ax2.twinx()
ax2r.plot(x, l11_drift_pct, color="#DC2626", marker="D", markersize=7.5, linewidth=2.2, label="Immediate L11 Routing Flips (%) ↓", zorder=5)
pill_pos = [(0, -0.14), (0, 0.21), (0, 0.20)]
for i, val in enumerate(l11_drift_pct):
    dx, dy = pill_pos[i]
    ax2r.text(
        x[i] + dx, val + dy, f"{val:.2f}% flips", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#FECACA", alpha=0.95),
    )

ax2r.annotate(
    "Why Balanced wins despite slightly\nhigher local SSE: 2× fewer L11\nrouting flips cascade into L12–63!",
    xy=(0, l11_drift_pct[0]), xytext=(0.18, 1.48),
    fontsize=8.0, fontweight="bold", color="#991B1B",
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#FCA5A5"),
    arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
)

ax2.set_title("B. Clean Local BF16 ΔSSE vs Downstream L11 Routing Cascade")
ax2.set_xticks(x)
ax2.set_xticklabels(arm_labels, fontsize=8.6)
ax2.set_ylabel("Clean Incremental Local BF16 Squared Error (ΔSSE ↓)")
ax2.set_ylim(0, 1650)
ax2r.set_ylabel("Immediate L11 Top-8 Router Flip Rate vs Fresh (%)", color="#B91C1C")
ax2r.set_ylim(0.0, 1.92)
ax2r.tick_params(axis="y", colors="#B91C1C")
ax2.grid(True, axis="y", linestyle=":", alpha=0.8)

h1, lab1 = ax2.get_legend_handles_labels()
h2, lab2 = ax2r.get_legend_handles_labels()
ax2.legend(h1 + h2, lab1 + lab2, loc="upper left", fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

fig.text(
    0.5, 0.012,
    "Pristine-Hessian v2 (H.clone() verified width-order invariant) · Exact 1,536 MiB saved in same 224-expert union · Repeat drift = 0.000000",
    ha="center", fontsize=8.3, color="#64748B",
)
plt.tight_layout(rect=[0, 0.035, 1, 0.93])
fig.savefig(ROOT / "docs/exp3-l10-l40-union.png", dpi=180)
plt.close(fig)
print("Saved polished clean v2 docs/exp3-l10-l40-union.png")
