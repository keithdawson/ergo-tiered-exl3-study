"""Plot measured pilot error and a separate bandwidth scenario for CPU placement."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1] / "runs/check-290"
a = list(csv.DictReader((out / "pilot.csv").open()))
b = list(csv.DictReader((out / "summary.csv").open()))
fig = plt.figure(figsize=(11, 8.4))
navy = "#14334a"
teal = "#00776d"
red = "#b24a1c"
blue = "#2c62a1"


def axes(region):
    ax = fig.add_axes(region)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.grid(axis="y", color="#e0e8e9")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10, colors=navy, length=0, pad=6)
    return ax


def label(y, s, size=11, bold=False):
    fig.text(0.06, y, s, fontsize=size, color=navy, weight="bold" if bold else "normal")


label(0.94, "Ergo  /  Trading bits at fixed storage", 21, True)
label(
    0.896,
    "Measured expert output error on 48 late-layer experts, using 1,112 MiB of packed weights throughout.",
)
ax = axes([0.10, 0.600, 0.84, 0.235])
x = np.arange(len(a))
ax.axvspan(4.5, 8.5, color="#e8f4ef")
for key, name, color in [("rms", "All dev tokens", blue), ("tool_rms", "Tool spans", teal)]:
    y = [100 * float(z[key]) for z in a]
    ax.plot(x, y, "o-", color=color, lw=2, ms=4, label=name)
    ax.annotate(
        f"{y[6]:.2f}%",
        (6, y[6]),
        xytext=(0, -19 if key == "rms" else 9),
        textcoords="offset points",
        ha="center",
        color=color,
        weight="bold",
    )
ax.set_xlim(-0.2, 21.2)
ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21])
ax.set_yticks([6, 7, 8, 9], ["6%", "7%", "8%", "9%"])
ax.set_ylim(5.92, 9.58)
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
ax.set_xlabel(
    "Number of swaps   /   two 3-bit experts → one 2-bit and one 4-bit expert",
    color=navy,
    labelpad=8,
)
label(
    0.498,
    "Error is gate-weighted relative RMS against local BF16 outputs. The sample is too small to pick a full-model ratio.",
    10,
)
label(0.432, "When would the CPU finish last?", 16, True)
label(
    0.393,
    "Estimated extra time per late layer, 78 GiB of routed weights per GPU, nine positions per session.",
)
ax = axes([0.10, 0.135, 0.84, 0.215])
for j, (mode, title, col) in enumerate(
    [
        ("K3", "No 4-bit exceptions", blue),
        ("limited", "32 with dispatch limit", teal),
        ("impact", "32 by predicted gain alone", red),
    ]
):
    y = [
        float(
            next(
                r["pair_us"]
                for r in b
                if r["mode"] == mode
                and r["case"] == f"C{c}T9"
                and r["group"] == "late"
                and r["cap"] == "78"
            )
        )
        for c in [1, 2, 8]
    ]
    bar = ax.bar(np.arange(3) + (j - 1) * 0.24, y, width=0.23, color=col, label=title)
    ax.bar_label(bar, labels=[f"{z:.2f}" for z in y], fontsize=10, padding=3, color=navy)
ax.set_xticks([0, 1, 2], ["1 session", "2 sessions", "8 sessions"])
ax.set_ylim(0, 15)
ax.set_yticks([0, 5, 10, 15], ["0", "5", "10", "15 µs"])
ax.legend(frameon=False, loc="upper left", fontsize=10)
label(
    0.06,
    "Simulation from recorded top-eight routes, including ordinary CPU offload. These are not server timings.",
    10,
)
label(
    0.031,
    "CPU 900 GB/s plus desktop-derived decode cost, GPU 1,500 GB/s per rank. Layer range 32–63.",
    10,
)
fig.savefig(out / "trade.png", dpi=155)
