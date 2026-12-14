"""Render 3 publication-quality charts summarizing the 3 overnight GPU experiments:
  1. charts/overnight-l40-bitswap.png      (Job 1: L40 equal-byte 3.00 bpw bit-swap)
  2. charts/overnight-early5-cascade.png   (Job 2: 5-layer L1/3/4/5/7 cascade stress test)
  3. charts/overnight-bf16-18layer.png     (Job 3 + pilot-192: complete 18-layer / 288-expert curve)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_DOCS = ROOT / "docs"
OUT_REPO = ROOT / "ergo-tiered-exl3-study/charts"
OUT_DOCS.mkdir(exist_ok=True)
OUT_REPO.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fbfcfd",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
    }
)


def save_both(fig, filename: str) -> None:
    for d in (OUT_DOCS, OUT_REPO):
        fig.savefig(d / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}", flush=True)


def plot_job1() -> None:
    paired = json.loads((ROOT / "runs/gemini-l40-bitswap/forward/paired.json").read_text())["by_group"]
    plan = json.loads((ROOT / "runs/gemini-l40-bitswap/plan.json").read_text())
    mat = {e: json.loads((ROOT / f"runs/gemini-l40-bitswap/matrices/l40e{e:03d}.json").read_text()) for e in range(256)}
    ref_a = sum(mat[e]["scores"]["u4d4"]["gated_ref"] for e in range(256) if mat[e]["scores"])
    ref_t = sum(mat[e]["scores"]["u4d4"]["tool_ref"] for e in range(256) if mat[e]["scores"])

    arms = ["uniform_33", "three_bucket_64", "three_bucket_96", "two_bucket_128", "asym_43"]
    labels = [
        "uniform 3/3\n(256×3/3)",
        "3-bucket 64 ★\n(64/128/64)",
        "3-bucket 96\n(96/64/96)",
        "2-bucket 128\n(128×2/2+128×4/4)",
        "asym 4/3\n(96/128×4-3/32)",
    ]
    colors = ["#64748b", "#0f766e", "#0284c7", "#7c3aed", "#d97706"]

    asst_ship = [paired["assistant/all"]["kl_vs_ship"][a] * 1e4 for a in arms]
    tool_ship = [paired["tool/all"]["kl_vs_ship"][a] * 1e4 for a in arms]
    asst_fresh = [paired["assistant/all"]["kl_vs_fresh"][a] * 1e4 for a in arms]
    nll_vals = [paired["assistant/all"]["nll"][a] for a in arms]

    dev_rms, tool_rms = [], []
    for a in arms:
        sa, st = 0.0, 0.0
        for e in range(256):
            if not mat[e]["scores"]:
                continue
            tg = next(k for k, v in plan["arms"][a].items() if e in v)
            sa += mat[e]["scores"][tg]["gated_sse"]
            st += mat[e]["scores"][tg]["tool_sse"]
        dev_rms.append(100.0 * np.sqrt(sa / ref_a))
        tool_rms.append(100.0 * np.sqrt(st / ref_t))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    x = np.arange(len(arms))
    w = 0.27
    b1 = ax1.bar(x - w, asst_ship, w, color=colors, edgecolor="#1e293b", linewidth=0.9, label="Asst KL vs shipped 3.25 (unbiased, 0 shared tensors)")
    b2 = ax1.bar(x, tool_ship, w, color=colors, alpha=0.52, edgecolor="#1e293b", linewidth=0.8, hatch="//", label="Tool KL vs shipped 3.25 (unbiased)")
    b3 = ax1.bar(x + w, asst_fresh, w, color="#e2e8f0", edgecolor="#475569", linewidth=0.8, linestyle="--", label="Asst KL vs fresh_44 (shares 4/4 tensors — biased!)")

    for i, bar in enumerate(b1):
        pct = f"\n({100*(asst_ship[i]/asst_ship[0]-1):+.1f}%)" if i > 0 else ""
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12, f"{asst_ship[i]:.2f}{pct}", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if i == 1 else "normal")
    for i, bar in enumerate(b2):
        pct = f"\n({100*(tool_ship[i]/tool_ship[0]-1):+.0f}%)" if i > 0 else ""
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12, f"{tool_ship[i]:.2f}{pct}", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for i, bar in enumerate(b3):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12, f"{asst_fresh[i]:.2f}", ha="center", va="bottom", fontsize=7.4, color="#64748b")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylabel("End-to-End KL (×10⁻⁴ nats, lower = better)")
    ax1.set_title("A. Unbiased KL_ship (All CIs Cross 0) vs Biased KL_fresh")
    ax1.set_ylim(0, max(asst_ship) * 1.38)
    ax1.legend(loc="upper right", fontsize=7.9)

    # Panel B: Local BF16 Dev RMS (Unbiased vs True BF16!) vs Unbiased Asst KL_ship
    offsets = [(0.05, 0.12), (0.05, 0.14), (0.04, 0.14), (-0.28, -0.26), (-0.26, -0.24)]
    for i in range(len(arms)):
        ax2.scatter(dev_rms[i], asst_ship[i], s=180, color=colors[i], edgecolor="#0f172a", linewidth=1.2, zorder=5)
        dx, dy = offsets[i]
        short = ["uniform 3/3", "3-bucket 64", "3-bucket 96", "2-bucket 128", "asym 4/3"][i]
        extra = "\n(+19% at 4K–8K*)" if i == 3 else ""
        ax2.annotate(
            f"{short}\nNLL {nll_vals[i]:.5f}{extra}",
            (dev_rms[i], asst_ship[i]),
            xytext=(dev_rms[i] + dx, asst_ship[i] + dy),
            fontsize=8.3,
            fontweight="bold" if i == 1 else "normal",
            color="#0f172a",
        )
    ax2.axvline(dev_rms[0], color="#94a3b8", linestyle=":", linewidth=1.2)
    ax2.axhline(asst_ship[0], color="#94a3b8", linestyle=":", linewidth=1.2)
    ax2.set_xlabel("Whole-Layer L40 Local BF16 Dev RMS (%, unbiased vs BF16 truth)")
    ax2.set_ylabel("Unbiased End-to-End Asst KL vs Shipped 3.25 (×10⁻⁴ nats)")
    ax2.set_title("B. True BF16 RMS Agrees: Only 3-Bucket 64 Beats 3/3 (−6.5% MSE)")
    ax2.set_xlim(7.95, 9.68)
    ax2.set_ylim(6.05, 7.45)

    fig.suptitle(
        "Overnight Job 1 (Corrected Framing): Whole-Layer L40 Equal-Byte 3.00 bpw (6,144 MiB) Bit-Swapping\n"
        "KL_fresh shares 4/4 tensors with bucketed arms (creating ~12–17% artifact); unbiased KL_ship & true BF16 RMS favor 3-bucket 64 only mildly, while 2-bucket 128 hurts (+21% BF16 MSE, +19% 4K–8K KL*)",
        fontsize=10.6,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout(w_pad=2.5)
    save_both(fig, "overnight-l40-bitswap.png")


def plot_job2() -> None:
    paired = json.loads((ROOT / "runs/gemini-early5-cascade/forward/paired.json").read_text())["by_group"]
    layers = list(range(1, 64))
    ov = {k: [] for k in ("shipped", "early_64", "early_96", "early_128")}
    for l in layers:
        d = json.loads((ROOT / f"runs/gemini-early5-cascade/forward/overlap-{l:02d}.json").read_text())["vs_fresh_native"]
        for k in ov:
            ov[k].append(100.0 * d[k])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    ax1.plot(layers, ov["shipped"], color="#475569", linestyle="--", linewidth=2.0, label="shipped HBP 3.25 (re-encode reference)")
    ax1.plot(layers, ov["early_64"], color="#0f766e", linewidth=2.3, label="early_64 (64/layer × 5, −1,536 MiB)")
    ax1.plot(layers, ov["early_96"], color="#0284c7", linewidth=2.3, label="early_96 (96/layer × 5, −2,304 MiB)")
    ax1.plot(layers, ov["early_128"], color="#dc2626", linewidth=2.3, label="early_128 (128/layer × 5, −3,072 MiB)")
    for l in (1, 3, 4, 5, 7):
        ax1.axvline(l, color="#f59e0b", alpha=0.22, linewidth=4)
    ax1.annotate(
        "5 spliced\nearly layers\n(L1,3,4,5,7)",
        xy=(7, 94.0),
        xytext=(11.5, 89.2),
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.4),
        fontsize=8.5,
        color="#b45309",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#f59e0b"),
    )
    ax1.set_xlabel("Decoder Layer Depth (L1 → L63)")
    ax1.set_ylabel("Top-8 Routing Overlap vs fresh_native (%)")
    ax1.set_title("A. Routing Cascade Across All 63 Layers (Zero Runaway at 64–96/layer)")
    ax1.set_xlim(1, 63)
    ax1.set_ylim(75, 100.8)
    ax1.legend(loc="lower left", fontsize=8.8)

    arms = ["shipped", "early_64", "early_96", "early_128"]
    xlabels = ["shipped\n(0 MiB)", "early_64\n(−1,536 MiB)", "early_96\n(−2,304 MiB)", "early_128\n(−3,072 MiB)"]
    x = np.arange(len(arms))
    asst = [paired["assistant/all"]["kl_vs_fresh"][a] * 1e3 for a in arms]
    tool = [paired["tool/all"]["kl_vs_fresh"][a] * 1e3 for a in arms]
    long_t = [paired["tool/4097-8192"]["kl_vs_fresh"][a] * 1e3 for a in arms]

    w = 0.25
    ax2.bar(x - w, asst, w, color="#1e40af", label="Assistant KL_fresh (×10⁻³)")
    ax2.bar(x, tool, w, color="#0f766e", label="Tool KL_fresh (×10⁻³)")
    ax2.bar(x + w, long_t, w, color="#d97706", label="4K–8K Tool KL_fresh (×10⁻³)")
    for i in range(len(arms)):
        ax2.text(x[i] - w, asst[i] + 0.06, f"{asst[i]:.2f}", ha="center", va="bottom", fontsize=8.0)
        ax2.text(x[i], tool[i] + 0.06, f"{tool[i]:.2f}", ha="center", va="bottom", fontsize=8.0)
        ax2.text(x[i] + w, long_t[i] + 0.06, f"{long_t[i]:.2f}", ha="center", va="bottom", fontsize=8.0)

    ax2.annotate(
        "No sharp KL cliff (e128−e64 Asst KL +0.08×10⁻³, n.s.;\ne96 dip is within the ~3.4×10⁻³ L1 chaos floor).\nMonotonic creep: L08 flips 1.44%→1.76%→2.08%;\nTool NLL +0.00148* at e128 vs e64 (15/22 groups).",
        xy=(2.75, asst[3] + 0.25),
        xytext=(1.02, 4.10),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.3),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#64748b"),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=9.2)
    ax2.set_ylabel("End-to-End KL vs fresh_native (×10⁻³ nats)")
    ax2.set_title("B. End-to-End KL Stays Inside the L1 Re-Encode Floor (~3.4×10⁻³)")
    ax2.set_ylim(0, 5.25)
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        "Overnight Job 2: 5-Layer Simultaneous Early Cascade Stress Test (L1, L3, L4, L5, L7 down_proj → 2-bit, 0.000000 Repeat Drift)\n"
        "No runaway cascade or KL cliff up to 128/layer; mild monotonic creep in L08 flips & Tool NLL favors capping at 64–96/layer",
        fontsize=11.4,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    save_both(fig, "overnight-early5-cascade.png")


def plot_job3() -> None:
    # Combine original 192-expert pilot (12 layers) + new 96-expert mid/late survey (6 layers) = 18 layers / 288 experts!
    rec = json.loads((ROOT / "ergo-tiered-exl3-study/data/hbp-reference/recipe-3.25bpw.json").read_text())
    lw_map = {int(k): float(v) for k, v in rec["layer_weights"].items()}

    orig_layers = [1, 3, 4, 5, 7, 16, 19, 35, 39, 40, 60, 63]
    new_layers = [24, 28, 32, 48, 52, 56]
    all_layers = sorted(orig_layers + new_layers)

    data = {}
    for l in orig_layers:
        files = sorted((ROOT / "runs/pilot-metrics").glob(f"l{l:02d}e*.json"))
        recs = [json.loads(f.read_text()) for f in files]
        data[l] = recs
    for l in new_layers:
        files = sorted((ROOT / "runs/gemini-bf16-midlate/metrics").glob(f"l{l:02d}e*.json"))
        recs = [json.loads(f.read_text()) for f in files]
        data[l] = recs

    widths = ["u2d2", "u2d3", "u3d2", "u3d3", "u3d4", "u4d3", "u4d4"]
    med = {w: [] for w in widths}
    win32, win43 = [], []
    mg_22_23, mg_22_32, mg_33_43, mg_33_44 = [], [], [], []

    for l in all_layers:
        recs = data[l]
        lw = lw_map[l]
        for w in widths:
            vals = [r["scores"][w]["relative_rms"] for r in recs if w in r["scores"]]
            med[w].append(float(np.median(vals)) if vals else np.nan)
        # Win fractions
        c32 = [r["scores"]["u3d2"]["relative_rms"] < r["scores"]["u2d3"]["relative_rms"] for r in recs if "u3d2" in r["scores"] and "u2d3" in r["scores"]]
        win32.append(100.0 * sum(c32) / len(c32) if c32 else np.nan)
        c43 = [r["scores"]["u4d3"]["relative_rms"] < r["scores"]["u3d4"]["relative_rms"] for r in recs if "u4d3" in r["scores"] and "u3d4" in r["scores"]]
        win43.append(100.0 * sum(c43) / len(c43) if c43 else np.nan)

        m22, m23, m32, m33 = med["u2d2"][-1], med["u2d3"][-1], med["u3d2"][-1], med["u3d3"][-1]
        m43, m44 = med["u4d3"][-1], med["u4d4"][-1]
        mg_22_23.append(1000.0 * lw * (m22**2 - m23**2))
        mg_22_32.append(1000.0 * lw * (m22**2 - m32**2))
        mg_33_43.append(1000.0 * lw * (m33**2 - m43**2) if np.isfinite(m43) else np.nan)
        mg_33_44.append(1000.0 * lw * (m33**2 - m44**2) / 2.0 if np.isfinite(m44) else np.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    xs = np.array(all_layers)
    is_new = np.array([l in new_layers for l in all_layers])

    ax1.axvspan(0, 26, color="#ecfdf5", alpha=0.65)
    ax1.axvspan(26, 64, color="#fef2f2", alpha=0.55)
    ax1.axvline(26, color="#475569", linestyle="--", linewidth=1.4)
    ax1.text(13, 0.214, "Early: down > up\n(2/3 wins 120/128)", ha="center", fontsize=8.8, color="#065f46", fontweight="bold")
    ax1.text(45, 0.214, "Mid/Late: up > down\n(3/2 & 4/3 win 48/48 in L48–56!)", ha="center", fontsize=8.8, color="#991b1b", fontweight="bold")

    ax1.plot(xs, med["u2d2"], color="#94a3b8", linestyle=":", marker="^", markersize=5, label="2/2")
    ax1.plot(xs, med["u2d3"], color="#0f766e", linewidth=2.2, marker="o", markersize=5.5, label="2/3 (up 2, down 3)")
    ax1.plot(xs, med["u3d2"], color="#dc2626", linewidth=2.2, marker="s", markersize=5.5, label="3/2 (up 3, down 2)")
    ax1.plot(xs, med["u3d3"], color="#2563eb", linestyle="--", linewidth=1.8, marker="v", markersize=5, label="3/3")
    mask43 = np.isfinite(med["u4d3"])
    ax1.plot(xs[mask43], np.array(med["u4d3"])[mask43], color="#d97706", linewidth=2.2, marker="D", markersize=6, label="4/3 (new L24–56!)")
    mask44 = np.isfinite(med["u4d4"])
    ax1.plot(xs[mask44], np.array(med["u4d4"])[mask44], color="#7c3aed", linewidth=1.8, marker="*", markersize=7, label="4/4")
    # Highlight the 6 newly measured layers along x-axis
    for l in new_layers:
        ax1.axvline(l, color="#f59e0b", alpha=0.18, linewidth=2.5)
    ax1.set_xlabel("Decoder Layer Depth (shaded gold = 6 new layers L24, 28, 32, 48, 52, 56)")
    ax1.set_ylabel("Median Dev Relative RMS vs True BF16 (lower = better)")
    ax1.set_title("A. Complete 18-Layer (288 BF16 Experts) Depth Curve & L24→L28 Flip")
    ax1.set_xlim(0, 64.5)
    ax1.set_ylim(0.015, 0.238)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), ncol=1, fontsize=8.2, framealpha=0.92)

    # Panel B: Marginal KL-weighted error reduction per 4 MiB bit (x1e-3)
    ax2.plot(xs, mg_22_23, color="#0f766e", linewidth=2.0, marker="o", label="2/2 → 2/3 (+1 down bit)")
    ax2.plot(xs, mg_22_32, color="#dc2626", linewidth=2.2, marker="s", label="2/2 → 3/2 (+1 up bit)")
    m43_ok = np.isfinite(mg_33_43)
    ax2.plot(xs[m43_ok], np.array(mg_33_43)[m43_ok], color="#d97706", linewidth=2.4, marker="D", markersize=6.5, label="3/3 → 4/3 (+1 up bit ★)")
    m44_ok = np.isfinite(mg_33_44)
    ax2.plot(xs[m44_ok], np.array(mg_33_44)[m44_ok], color="#7c3aed", linestyle="--", linewidth=1.9, marker="*", markersize=7, label="3/3 → 4/4 (per 4 MiB bit)")
    ax2.annotate(
        "L48–56 goldmine:\n3/3→4/3 buys 5.8–6.7/bit\n(~70% of 4/4 gain for\nHALF the bytes!)",
        xy=(56, mg_33_43[all_layers.index(56)]),
        xytext=(3.0, 12.2),
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.6, connectionstyle="arc3,rad=0.14"),
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#d97706"),
    )
    ax2.set_xlabel("Decoder Layer Depth (L1 → L63)")
    ax2.set_ylabel("KL-Weighted ΔRMS² per 4 MiB Bit (×10⁻³, higher = better ROI)")
    ax2.set_title("B. Common-Currency Marginal Gain per Bit Across All 18 Layers")
    ax2.set_xlim(0, 64.5)
    ax2.set_ylim(-0.5, 27.5)
    ax2.legend(loc="upper left", fontsize=8.4)

    fig.suptitle(
        "Overnight Job 3 + Pilot-192: Complete 18-Layer (288 Real BF16 Experts) Quantization Physics Map\n"
        "Pinpoints exact 2/3↔3/2 & 3/4↔4/3 reversal between L24 and L28, and uncovers high-ROI 4/3 zone in L48–L56",
        fontsize=11.6,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout(w_pad=2.6)
    save_both(fig, "overnight-bf16-18layer.png")


if __name__ == "__main__":
    plot_job1()
    plot_job2()
    plot_job3()
