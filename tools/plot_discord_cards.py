"""Generate two clean, Discord-ready charts:
  1) docs/discord-domain-routing.png  — Domain specialization by depth (L1-63) & domain concentration vs exposure
  2) docs/discord-quant-physics.png   — 192-expert BF16 2/3 vs 3/2 depth reversal + 48-expert equal-byte bit-swap curve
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
OUT = ROOT / "docs"

# Clean modern styling that reads well in both Discord dark and light viewers
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
})


def eff_experts(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    return np.exp(-(p * np.log(p)).sum(-1))


def make_domain_routing_chart() -> None:
    z = np.load(ROOT / "ergo-calibration/results/v2/routes.npz", allow_pickle=False)
    domains = z["domains"]
    keep = z["keep"]
    mass = z["mass"]          # (63, 90, 2, 256)
    tool_mass = z["tool_mass"] # (63, 2, 256)

    fit_sh = mass[:, :, 0] / mass[:, :, 0].sum(-1, keepdims=True)
    hold_sh = mass[:, :, 1] / mass[:, :, 1].sum(-1, keepdims=True)
    t_hold = tool_mass[:, 1] / tool_mass[:, 1].sum(-1, keepdims=True)

    # Lowest-64 tail per layer ranked on fit keep-max
    rank = fit_sh[:, keep].max(1).argsort(axis=1, kind="stable")
    mask64 = np.zeros((63, 256), bool)
    np.put_along_axis(mask64, rank[:, :64], True, 1)

    layers = np.arange(1, 64)
    k_exp = (hold_sh[:, keep] * mask64[:, None, :]).sum(-1).mean(1) * 100.0
    c_exp = (hold_sh[:, ~keep] * mask64[:, None, :]).sum(-1).mean(1) * 100.0
    t_exp = (t_hold * mask64).sum(-1) * 100.0

    # Domain scatter data: effective experts vs held-out tail-64 exposure
    pooled = mass.sum(2)
    shares = pooled / pooled.sum(-1, keepdims=True)
    with (ROOT / "ergo-calibration/results/v2/domains.csv").open(encoding="utf-8") as f:
        exp_map = {r["domain"]: float(r["exposure_holdout"]) * 100.0 for r in csv.DictReader(f) if int(r["tail"]) == 64}

    eff_k, exp_k, name_k = [], [], []
    eff_c, exp_c, name_c = [], [], []
    for i, d in enumerate(domains):
        dn = str(d)
        ee = float(eff_experts(shares[:, i]).mean())
        ex = exp_map[dn]
        if keep[i]:
            eff_k.append(ee); exp_k.append(ex); name_k.append(dn)
        else:
            eff_c.append(ee); exp_c.append(ex); name_c.append(dn)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=180)
    fig.suptitle(
        "Ergo MoE Domain Routing Across 63 Routed Layers (5.5M Tokens · 90 Domains)",
        fontsize=14, fontweight="bold", y=0.98, color="#0F172A",
    )

    # Panel A: Layer-by-layer specialization (held-out exposure of lowest-64 experts)
    ax1.axvspan(16, 47, color="#EFF6FF", alpha=0.85, zorder=0, label="Mid-layer specialization core (L16–47)")
    ax1.axhline(25.0, color="#94A3B8", linestyle="--", linewidth=1.1, label="Random 64/256 baseline (25%)")
    ax1.plot(layers, c_exp, color="#D97706", linewidth=2.1, label="Contrast domains (52, mean 24.3%)")
    ax1.plot(layers, t_exp, color="#0D9488", linewidth=1.9, alpha=0.92, label="Tool-call spans (mean 14.4%)")
    ax1.plot(layers, k_exp, color="#1D4ED8", linewidth=2.3, label="Keep domains (38, mean 10.2%)")

    ax1.annotate(
        "Peak separation in L32–47\nContrast 28.4% vs Keep 8.9%\n(3.19× ratio)",
        xy=(39, 28.4), xytext=(18, 35.5),
        fontsize=8.8, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#93C5FD", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
    )
    ax1.set_title("A. Domain Separation by Layer Depth (Lowest-64 Tail)")
    ax1.set_xlabel("Routed Layer (1–63)")
    ax1.set_ylabel("Held-Out Routing Mass in Coldest 64 Experts (%)")
    ax1.set_xlim(1, 63)
    ax1.set_ylim(-1.5, 42.5)
    ax1.grid(True, linestyle=":", alpha=0.8)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95)

    # Panel B: Domain concentration (effective experts) vs tail-64 exposure
    ax2.axhline(25.0, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)
    ax2.scatter(eff_c, exp_c, s=46, color="#D97706", alpha=0.78, edgecolors="#92400E", linewidths=0.5, label="Contrast domains (52)", zorder=3)
    ax2.scatter(eff_k, exp_k, s=52, color="#1D4ED8", alpha=0.88, edgecolors="#1E3A8A", linewidths=0.6, label="Keep & protected domains (38)", zorder=4)

    # Highlight Tool-call spans as a diamond
    t_eff = float(eff_experts(tool_mass.sum(1) / tool_mass.sum(1).sum(-1, keepdims=True)).mean())
    t_exp_mean = float(t_exp.mean())
    ax2.scatter([t_eff], [t_exp_mean], s=110, marker="D", color="#0D9488", edgecolors="#0F172A", linewidths=0.9, label="Marked tool spans", zorder=5)

    # Clean non-overlapping callouts for illustrative domains
    label_specs = {
        "agentic_tool_use": ("agentic_tool_use\n(most diffuse)", (-48, 22)),
        "agentic_coding": ("agentic_coding", (-64, 22)),
        "ghidra": ("ghidra", (-16, -28)),
        "lang_ko": ("lang_ko / ar / fa", (10, -16)),
        "contrast_lang_pt": ("contrast_lang_pt", (-22, 11)),
        "contrast_fiction": ("contrast_fiction", (12, 10)),
        "contrast_lang_th": ("contrast_lang_th\n(66 eff. experts)", (-10, -34)),
    }
    all_pts = {n: (ee, ex) for n, ee, ex in zip(name_k + name_c, eff_k + eff_c, exp_k + exp_c)}
    for dn, (txt, (dx, dy)) in label_specs.items():
        if dn in all_pts:
            x0, y0 = all_pts[dn]
            ax2.annotate(
                txt, xy=(x0, y0), xytext=(dx, dy), textcoords="offset points",
                fontsize=8.2, color="#1E293B",
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8),
            )

    ax2.set_title("B. Expert Breadth vs Cold-Tail Exposure (All 90 Domains)")
    ax2.set_xlabel("Effective Experts Used per Layer (exp(entropy), out of 256)")
    ax2.set_ylabel("Held-Out Exposure in Coldest 64 Experts (%)")
    ax2.set_xlim(58, 176)
    ax2.set_ylim(4, 36)
    ax2.grid(True, linestyle=":", alpha=0.8)
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.text(
        0.5, 0.012,
        "Data: keithdawson/ergo-calibration (v2, 5.5M tokens) & keithdawson/ergo-tiered-exl3-study · Unchanged Ergo-EXL3-3.25bpw router · Keep/contrast split held out by row",
        ha="center", fontsize=8.3, color="#64748B",
    )
    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    fig.savefig(OUT / "discord-domain-routing.png", dpi=180)
    plt.close(fig)


def make_quant_physics_chart() -> None:
    # Panel A: 192-expert BF16 pilot (u2d3 vs u3d2 across all 12 layers)
    experts_dir = ROOT / "runs/pilot-metrics"
    by_layer: dict[int, list[dict]] = {}
    for p in sorted(experts_dir.glob("l*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        by_layer.setdefault(int(d["layer"]), []).append(d)

    layers = sorted(by_layer)
    x_pos = np.arange(len(layers))
    med_23, med_32, med_22, med_33, win32 = [], [], [], [], []
    for l in layers:
        rows = by_layer[l]
        r23 = [r["scores"]["u2d3"]["relative_rms"] * 100.0 for r in rows]
        r32 = [r["scores"]["u3d2"]["relative_rms"] * 100.0 for r in rows]
        r22 = [r["scores"]["u2d2"]["relative_rms"] * 100.0 for r in rows]
        r33 = [r["scores"]["u3d3"]["relative_rms"] * 100.0 for r in rows]
        med_23.append(np.median(r23))
        med_32.append(np.median(r32))
        med_22.append(np.median(r22))
        med_33.append(np.median(r33))
        win32.append(sum(1 for a, b in zip(r32, r23) if a < b))

    # Panel B: 48 late-layer BF16 experts equal-byte bit-swap curve
    swaps, dev_rms, tool_rms = [], [], []
    with (ROOT / "runs/check-290/pilot.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            swaps.append(int(r["promoted"]))
            dev_rms.append(float(r["rms"]) * 100.0)
            tool_rms.append(float(r["tool_rms"]) * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=180)
    fig.suptitle(
        "Ergo EXL3 Quantization Physics: Depth Reversal & Equal-Byte Bit Swaps (Real BF16 Weights)",
        fontsize=13.8, fontweight="bold", y=0.98, color="#0F172A",
    )

    # Panel A
    ax1.axvspan(-0.5, 6.5, color="#F0FDF4", alpha=0.85, zorder=0)
    ax1.axvspan(6.5, 11.5, color="#FEF2F2", alpha=0.75, zorder=0)
    ax1.axvline(6.5, color="#94A3B8", linestyle="--", linewidth=1.2)

    ax1.plot(x_pos, med_22, color="#94A3B8", linestyle=":", marker="^", markersize=4.5, linewidth=1.4, label="2/2 (up=2, down=2)")
    ax1.plot(x_pos, med_23, color="#0D9488", marker="o", markersize=6, linewidth=2.3, label="2/3 (Mia-style: up=2, down=3)")
    ax1.plot(x_pos, med_32, color="#DC2626", marker="s", markersize=5.8, linewidth=2.3, label="3/2 (Flipped: up=3, down=2)")
    ax1.plot(x_pos, med_33, color="#1D4ED8", linestyle="--", marker="v", markersize=4.5, linewidth=1.5, label="3/3 (baseline)")

    ax1.text(2.9, 17.6, "Early / Mid-Early (L1–19)\n2/3 wins 110/112 experts\n(down precision dominates)", ha="center", va="top",
             fontsize=8.6, fontweight="bold", color="#0F766E",
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor="#99F6E4", alpha=0.95))
    ax1.text(9.0, 4.9, "Late Layers (L35–63)\n3/2 wins 65/80 experts\n(16/16 in L40! up flips ahead)", ha="center", va="bottom",
             fontsize=8.6, fontweight="bold", color="#B91C1C",
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor="#FECACA", alpha=0.95))

    ax1.set_title("A. 192-Expert BF16 Pilot: Asymmetric 2/3 vs 3/2 Reversal")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"L{l}" for l in layers])
    ax1.set_xlabel("Sampled Routed Layer (16 BF16 experts / layer)")
    ax1.set_ylabel("Median Output Relative RMS vs BF16 (%) ↓")
    ax1.set_ylim(1.5, 19.8)
    ax1.grid(True, linestyle=":", alpha=0.8)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), fontsize=8.1, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Panel B
    ax2.axvspan(5, 8, color="#DCFCE7", alpha=0.75, zorder=0, label="Sweet spot (5–8 swaps)")
    ax2.plot(swaps, dev_rms, color="#1D4ED8", marker="o", markersize=5, linewidth=2.3, label="All dev tokens RMS (%)")
    ax2.plot(swaps, tool_rms, color="#0D9488", marker="D", markersize=5, linewidth=2.3, label="Tool-call spans RMS (%)")

    # Highlight optimum at 6 swaps
    ax2.annotate(
        "6 swaps (11×2b, 31×3b, 6×4b)\nDev RMS: 8.62% → 7.86% (−16.8% SSE)\nTool RMS: 8.27% → 6.32% (−41.5% SSE)",
        xy=(6, 6.32), xytext=(7.8, 7.12),
        fontsize=8.5, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#86EFAC", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.3),
    )
    ax2.annotate(
        "Over-swapping hurts\n(starves 3-bit body)",
        xy=(17, 8.95), xytext=(13.2, 9.22),
        fontsize=8.2, color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0),
    )

    ax2.set_title("B. 48 Late Experts (L35/40/60): Equal-Byte Swaps (1,112 MiB)")
    ax2.set_xlabel("Swaps: 2×(3/3) → 1×(2/2) + 1×(4/4)  [Exact Same Storage]")
    ax2.set_ylabel("Gate-Weighted Relative RMS vs BF16 (%) ↓")
    ax2.set_xlim(-0.5, 21.5)
    ax2.set_ylim(5.8, 9.8)
    ax2.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 21])
    ax2.grid(True, linestyle=":", alpha=0.8)
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.text(
        0.5, 0.012,
        "Data: keithdawson/ergo-tiered-exl3-study · exllamav3 mul1 calibrated on fit, scored on held-out dev engineering/tool activations · Same-width & cross-layer forward checks in repo",
        ha="center", fontsize=8.3, color="#64748B",
    )
    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    fig.savefig(OUT / "discord-quant-physics.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    make_domain_routing_chart()
    make_quant_physics_chart()
    print("Generated docs/discord-domain-routing.png and docs/discord-quant-physics.png")
