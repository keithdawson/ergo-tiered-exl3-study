#!/usr/bin/env python3
"""Reproduce Neon's review of Codex's proposal and the KL-aware Pandora Pareto frontier.

Run with Python 3.11 + NumPy from the lab root:
    python scripts/kl_budget_check.py
    python scripts/kl_budget_check.py data/routing/v2/routes.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

# HawkBearPig/Ergo-EXL3-3.25bpw @7bdc9cac published survey anchors (README.md):
# held-out expert output relative RMS error at up=2 and down=3.
ANCHOR_LAYERS = np.array([1, 8, 16, 24, 32, 40, 48, 56, 63], dtype=np.float64)
ANCHOR_UP2_RMS = np.array([0.010, 0.045, 0.090, 0.116, 0.120, 0.140, 0.153, 0.152, 0.140], dtype=np.float64)
ANCHOR_DN3_RMS = np.array([0.022, 0.045, 0.067, 0.070, 0.056, 0.065, 0.066, 0.058, 0.091], dtype=np.float64)

DENSE_6B_GIB = 14.53
DENSE_BF16_GIB = 38.75
META_GIB = 1.23
USABLE_VRAM_PER_GPU = 95.5
ROUTED_VRAM_CAP_PER_GPU = 76.0  # leaves ~15.6 GiB/GPU for 6b dense (3.63), meta (0.31), KV, draft, CUDA


def norm(a: np.ndarray) -> np.ndarray:
    return a / a.sum(axis=-1, keepdims=True)


def load_hbp(recipe_path: Path):
    rec = json.loads(recipe_path.read_text(encoding="utf-8"))
    lw = np.array([float(rec["layer_weights"][str(l)]) for l in range(1, 64)], dtype=np.float64)
    up = np.array(rec["up_bits"][1:], dtype=np.int32)
    dn = np.array(rec["down_bits"][1:], dtype=np.int32)
    return lw, up, dn


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    routes_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data/routing/v2/routes.npz"
    recipe_path = root / "data/hbp-reference/recipe-3.25bpw.json"

    lw, hbp_u, hbp_d = load_hbp(recipe_path)
    saving = (hbp_u - 2) + (hbp_d - 2)  # 4 MiB units saved per expert going to (2,2)

    layers = np.arange(1, 64, dtype=np.float64)
    up2_p = np.interp(layers, ANCHOR_LAYERS, ANCHOR_UP2_RMS) ** 2
    dn3_p = np.interp(layers, ANCHOR_LAYERS, ANCHOR_DN3_RMS) ** 2

    def up_p(l: int, k: int) -> float:
        return float(up2_p[l] * (0.25 ** (k - 2)))

    def dn_p(l: int, k: int) -> float:
        return float(dn3_p[l] * (0.25 ** (k - 3)))

    delta_p = np.array([(up_p(l, 2) - up_p(l, int(hbp_u[l]))) + (dn_p(l, 2) - dn_p(l, int(hbp_d[l]))) for l in range(63)])
    hbp_p = np.array([up_p(l, int(hbp_u[l])) + dn_p(l, int(hbp_d[l])) for l in range(63)])
    mia_p = np.array([up_p(l, 2) + dn_p(l, 3) for l in range(63)])
    base_hbp = float(np.sum(lw * hbp_p))
    base_mia = float(np.sum(lw * mia_p))

    with np.load(routes_path, allow_pickle=False) as data:
        keep = norm(data["mass"][:, data["keep"]])  # [63, 38, 2, 256]
        tools = norm(data["tool_mass"])             # [63, 2, 256]

    fit_max = keep[:, :, 0].max(axis=1)
    fit_mean = keep[:, :, 0].mean(axis=1)
    fit_tool = tools[:, 0]
    hold_mean = keep[:, :, 1].mean(axis=1)
    hold_tool = tools[:, 1]

    # --- Part 1: Equal-byte comparison at Codex's 37.75 GiB saved (9,664 units, 418 GB checkpoint) ---
    budget_418 = 64 * int(saving.sum())
    assert budget_418 == 9664

    def select_fixed(score: np.ndarray) -> np.ndarray:
        mask = np.zeros((63, 256), dtype=bool)
        np.put_along_axis(mask, score.argsort(axis=1, kind="stable")[:, :64], True, axis=1)
        return mask

    def select_ratio(cost_per_unit: np.ndarray, cap: int = 256) -> np.ndarray:
        mask = np.zeros((63, 256), dtype=bool)
        left = budget_418
        for j in cost_per_unit.ravel().argsort(kind="stable"):
            l, e = divmod(int(j), 256)
            if int(saving[l]) <= left and int(mask[l].sum()) < cap:
                mask[l, e] = True
                left -= int(saving[l])
            if left == 0:
                break
        assert int((mask * saving[:, None]).sum()) == budget_418
        return mask

    print("=== Part 1: Damage per byte saved (L60 & L40 vs L1) ===")
    for l in (0, 39, 59):
        print(
            f"  L{l+1:2d} ({hbp_u[l]}/{hbp_d[l]}->2/2, saves {saving[l]} units): "
            f"lw={lw[l]:.2f}, delta_p={delta_p[l]:.2e}, lw*delta_p/saving={lw[l]*delta_p[l]/saving[l]:.2e}"
        )
    print(f"  L60/L1 damage per byte saved: {(lw[59]*delta_p[59]/saving[59])/(lw[0]*delta_p[0]/saving[0]):.1f}x")
    print(f"  L40/L1 damage per byte saved: {(lw[39]*delta_p[39]/saving[39])/(lw[0]*delta_p[0]/saving[0]):.1f}x")

    print("\n=== Part 2: Exact same 37.75 GiB saved (418 GB checkpoint) on v2 held-out split ===")
    s_max_t = np.maximum(fit_max, fit_tool)
    s_mix_t = 0.70 * fit_mean + 0.30 * fit_tool
    s_mix_t /= s_mix_t.sum(axis=-1, keepdims=True)
    for name, mask in [
        ("Codex: Fixed 64", select_fixed(fit_max)),
        ("Codex: Global (score/saving)", select_ratio(fit_max / saving[:, None])),
        ("Codex: Global+tools (score/saving)", select_ratio(s_max_t / saving[:, None])),
        ("Codex: Global+tools, cap 80", select_ratio(s_max_t / saving[:, None], cap=80)),
        ("KL-aware: lw*dP*max_t / saving", select_ratio(lw[:, None] * delta_p[:, None] * s_max_t / saving[:, None])),
        ("KL-aware: lw*dP*mix_t / saving", select_ratio(lw[:, None] * delta_p[:, None] * s_mix_t / saving[:, None])),
    ]:
        keep_exp = float((keep[:, :, 1] * mask[:, None]).sum(-1).mean())
        tool_exp = float((hold_tool * mask).sum(-1).mean())
        keep_noise = base_hbp + float(np.sum(lw * delta_p * (hold_mean * mask).sum(-1)))
        tool_noise = base_hbp + float(np.sum(lw * delta_p * (hold_tool * mask).sum(-1)))
        q = [mask[s:e].sum() / (e - s) for s, e in [(0, 15), (15, 31), (31, 47), (47, 63)]]
        print(
            f"  {name:36s} | sel={int(mask.sum()):4d} (L60={int(mask[59].sum()):3d}) | "
            f"keep_exp={keep_exp:5.2%} tool_exp={tool_exp:5.2%} | "
            f"keep={keep_noise/base_hbp:.3f}xHBP tool={tool_noise/base_hbp:.3f}xHBP | "
            f"Q={q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}"
        )

    # --- Part 3: Dual-bucket KL+routing Pareto frontier with 6-bit dense + ~1 TB/s CPU sidecar ---
    print("\n=== Part 3: Dual-bucket KL+routing frontier (6-bit dense+head, 76 GiB/GPU routed VRAM cap) ===")
    step = 16
    nb_max = 256 // step
    orders = [np.argsort(-s_mix_t[l], kind="stable") for l in range(63)]

    def solve_dp(target_bpw: float, max_k: int = 4, hbp_hot_only: bool = False):
        layer_opts = []
        for l in range(63):
            order = orders[l]
            pref = np.concatenate([[0.0], np.cumsum(s_mix_t[l, order])])
            tot = pref[-1]
            pairs = (
                [(int(hbp_u[l]), int(hbp_d[l]))]
                if hbp_hot_only
                else [(u, d) for u in range(2, max_k + 1) for d in range(2, max_k + 1)]
            )
            p_c = up_p(l, 2) + dn_p(l, 2)
            opts = {}
            for uh, dh in pairs:
                p_h = up_p(l, uh) + dn_p(l, dh)
                for nb in range(nb_max + 1):
                    nh = nb * step
                    if (uh, dh) == (2, 2) and nb > 0:
                        continue
                    cost = nb * (uh + dh) + (nb_max - nb) * 4
                    err = lw[l] * (pref[nh] * p_h + (tot - pref[nh]) * p_c)
                    if cost not in opts or err < opts[cost][0]:
                        opts[cost] = (err, uh, dh, nh)
            layer_opts.append(opts)
        budget = int(round(target_bpw * 2 * nb_max * 63))
        dp = {0: (0.0, [])}
        for l in range(63):
            ndp = {}
            for c0, (e0, path) in dp.items():
                for dc, (el, uh, dh, nh) in layer_opts[l].items():
                    c1 = c0 + dc
                    if c1 > budget:
                        continue
                    e1 = e0 + el
                    if c1 not in ndp or e1 < ndp[c1][0]:
                        ndp[c1] = (e1, path + [(uh, dh, nh)])
            dp = ndp
        best_c = min(dp, key=lambda c: dp[c][0])
        _, path = dp[best_c]

        kn, tn, exact_hbp = 0.0, 0.0, 0
        items = []
        for l, (uh, dh, nh) in enumerate(path):
            order = orders[l]
            hot, cold = order[:nh], order[nh:]
            p_h, p_c = up_p(l, uh) + dn_p(l, dh), up_p(l, 2) + dn_p(l, 2)
            kn += lw[l] * (hold_mean[l, hot].sum() * p_h + hold_mean[l, cold].sum() * p_c)
            tn += lw[l] * (hold_tool[l, hot].sum() * p_h + hold_tool[l, cold].sum() * p_c)
            if (uh, dh) == (int(hbp_u[l]), int(hbp_d[l])):
                exact_hbp += nh
            for r_i, e in enumerate(order):
                b_mib = (uh + dh) * 4 if r_i < nh else 16
                items.append((float(s_mix_t[l, e]) / b_mib, l, int(e), b_mib))

        # Placement under 76 GiB/GPU routed VRAM cap (304 GiB total)
        items.sort(reverse=True)
        used_mib, cap_mib = 0, int(ROUTED_VRAM_CAP_PER_GPU * 4 * 1024)
        gpu_mask = np.zeros((63, 256), dtype=bool)
        for _, l, e, b_mib in items:
            if used_mib + b_mib <= cap_mib:
                gpu_mask[l, e] = True
                used_mib += b_mib
        cpu_keep = float(np.mean([hold_mean[l, ~gpu_mask[l]].sum() for l in range(63)]))
        cpu_tool = float(np.mean([hold_tool[l, ~gpu_mask[l]].sum() for l in range(63)]))
        n_cpu_l = float((~gpu_mask).sum() / 63.0)

        bpw = best_c / (2 * nb_max * 63)
        routed_gib = bpw * 126.0
        tot_6b = routed_gib + DENSE_6B_GIB + META_GIB
        return bpw, routed_gib, tot_6b, kn / base_hbp, tn / base_hbp, kn / base_mia, tn / base_mia, exact_hbp / 16128, n_cpu_l, cpu_keep, cpu_tool

    for tag, tbpw, mk, ho in [
        ("2.50 DP K<=3", 2.50, 3, False),
        ("2.60 DP K<=4", 2.60, 4, False),
        ("2.68 DP K<=4 (Mia total)", 2.68, 4, False),
        ("2.75 DP K<=4", 2.75, 4, False),
        ("2.75 HBP-hot only", 2.75, 4, True),
        ("2.90 HBP-hot only (418GB)", 2.90, 4, True),
    ]:
        bpw, rg, tg, kh, th, km, tm, reuse, ncpu, ck, ct = solve_dp(tbpw, mk, ho)
        print(
            f"  {tag:26s} | routed={rg:5.1f}G tot6b={tg:5.1f}G ({tg/4:4.1f}/GPU) | "
            f"keep={kh:.2f}xHBP({km:.2f}xMia) tool={th:.2f}xHBP({tm:.2f}xMia) | "
            f"reuse={reuse:5.1%} | CPU@76G: {ncpu:4.1f}/L ({ck:4.2%} keep, {ct:4.2%} tool)"
        )


if __name__ == "__main__":
    main()
