"""CPU Test #2:
  Part A: Sharded vs Mirrored vs Single-Socket EPYC 9655 CPU placement with TRUE 63-layer step p95
          across 66 / 67 / 68 / 72 / 76 GiB/GPU (covering 2M aggregate KV ceilings!).
  Part B: Zero-leak P_e vs gate^2 WITH explicit 30% fit tool-mass protection enabled across k=2,3,4,6,8/16.

Outputs exclusively to runs/gemini-test2/. CPU-only (zero GPU contention with Exp 3 v2).
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import csv
import heapq
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ep4_replay as ep
import pilot_placement as p
from elastic_290 import decode_unit, train_cost

OUT = ROOT / "runs/gemini-test2"
OUT.mkdir(parents=True, exist_ok=True)


def write_csv(name: str, rows: list[dict]) -> None:
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build_nested_cost(rank: np.ndarray, mb: np.ndarray, act: np.ndarray, dec: np.ndarray, caps: list[int]) -> dict[int, np.ndarray]:
    host = act * mb * 2**20 / 9e5
    device = act * mb * 2**20 / 1.5e6
    cpu = np.zeros_like(rank, bool)
    room = [float(mb[rank == r].sum()) for r in range(4)]
    masks: dict[int, np.ndarray] = {}
    for cap in sorted(caps, reverse=True):
        for r in range(4):
            orders, queue = [], []
            for l in range(63):
                eligible = np.flatnonzero((rank[l] == r) & ~cpu[l])
                order = eligible[np.maximum(host[l, eligible], dec[l, eligible]).argsort(kind="stable")]
                orders.append(order)
                if not len(order):
                    continue
                h = (host[l] * cpu[l]).sum() + host[l, order].cumsum()
                d = (dec[l] * cpu[l]).sum() + dec[l, order].cumsum()
                g = ((device[l] * ~cpu[l]).sum() - device[l, order].cumsum()) / 4.0
                pressure = np.maximum(d, h) / np.maximum(g, 0.001)
                heapq.heappush(queue, (float(pressure[0]), l, 0, pressure))
            while room[r] > 1024.0 * cap and queue:
                _, l, j, pressure = heapq.heappop(queue)
                e = int(orders[l][j])
                cpu[l, e] = True
                room[r] -= float(mb[l, e])
                if j + 1 < len(pressure):
                    heapq.heappush(queue, (float(pressure[j + 1]), l, j + 1, pressure))
        masks[cap] = cpu.copy()
    return masks


def run_part_a_numa_step_p95() -> None:
    z = np.load(ROOT / "runs/elastic-290/cap160.npz")
    u, d, r = z["u"], z["d"], z["rank"]
    mb = 4.0 * (u + d) + 80.0 / 1024.0
    w_scale = 0.85 + 0.0875 * ((u + d) - 4)  # 2/2=0.85 .. 4/4=1.20

    caps = [66, 67, 68, 72, 76]
    act, dec = train_cost()
    masks = build_nested_cost(r, mb, act, dec, [66, 67, 68, 72, 76, 78, 80])

    # Static 2-socket shard assignment: balance experts per layer by alternating sorted dispatch!
    # (Each expert lives on Socket 0 or Socket 1; ~420 GB RAM total, no mirroring.)
    sock_assign = np.zeros((63, 256), dtype=np.int8)
    for l in range(63):
        order = np.argsort(-p.dispatch[l], kind="stable")
        sock_assign[l, order[1::2]] = 1

    tests = {k: v for k, v in ep.tests.items() if k in ("C1T9", "C2T9", "C8T9")}
    tests["C8T5"] = ep.batches(8, 5)

    # Per-socket specs: 450 GB/s BW, 88 cores (so 1-socket decode_unit = 2 * two_socket_decode_unit!)
    sock_dec_unit = 2.0 * decode_unit  # exact 1-socket (88 cores) decode unit!
    disp_us = 25.0  # realistic fixed PCIe + threadpool dispatch floor when CPU active

    # Track TRUE end-to-end 63-layer step latency (summed across all 63 layers per batch!)
    # Modes:
    #   1) ideal_pool900 : ideal single-pool 900 GB/s + 176 cores (upper bound / previous baseline)
    #   2) mirrored_dyn  : weights mirrored on BOTH sockets (~840 GB RAM); each batch's active CPU experts
    #                      are greedily assigned (LPT / 2-way partition) across Socket 0 & Socket 1!
    #   3) sharded_stat  : weights sharded ONCE across sockets (~420 GB RAM); fixed sock_assign[l, e]!
    #   4) single_sock   : all CPU experts run on Socket 0 only (450 GB/s + 88 cores)!
    modes = ["ideal_pool900", "mirrored_dyn", "sharded_stat", "single_sock"]
    dscales = [1.0, 0.75]

    step_tot = {
        (case, cap, ds, m): np.zeros(len(batch), dtype=np.float64)
        for case, batch in tests.items()
        for cap in caps
        for ds in dscales
        for m in modes
    }
    step_gpu = {
        (case, cap): np.zeros(len(batch), dtype=np.float64)
        for case, batch in tests.items()
        for cap in caps
    }

    for l in range(63):
        trace = ep.trace(l)[ep.dev]
        s0_layer = (sock_assign[l] == 0).astype(np.float32)
        s1_layer = (sock_assign[l] == 1).astype(np.float32)
        mb_l = mb[l].astype(np.float32)
        ws_l = w_scale[l].astype(np.float32)

        for case, batch in tests.items():
            ids = trace[batch].reshape(len(batch), -1)
            B = len(ids)
            mult = np.zeros((B, 256), np.float32)
            np.add.at(mult, (np.arange(B)[:, None], ids), 1)
            act_b = (mult > 0).astype(np.float32)
            m_eff = np.where(mult <= 1, mult, 0.58 * mult)

            for cap in caps:
                c_mask = masks[cap][l].astype(np.float32)
                g_mask = 1.0 - c_mask
                # GPU time (busiest of 4 ranks)
                gpu_r = np.zeros((B, 4), np.float32)
                for rk in range(4):
                    gpu_r[:, rk] = (act_b * (mb_l * g_mask * (r[l] == rk))[None, :]).sum(1) * (2**20 / 1.5e6)
                g_us = gpu_r.max(1)
                step_gpu[(case, cap)] += g_us

                # CPU expert-level cost arrays for active CPU experts
                c_act = act_b * c_mask[None, :]
                has_cpu = (c_act.sum(1) > 0).astype(np.float32)
                c_mib = c_act * mb_l[None, :]  # (B, 256)
                c_dec_1s = (m_eff * c_mask[None, :]) * (ws_l[None, :] * sock_dec_unit)  # 1-socket decode us per expert

                # Precompute sharded socket 0 & socket 1 sums
                h_s0 = (c_mib * s0_layer[None, :]).sum(1) * (2**20 / 4.5e5)
                h_s1 = (c_mib * s1_layer[None, :]).sum(1) * (2**20 / 4.5e5)
                d_s0_base = (c_dec_1s * s0_layer[None, :]).sum(1)
                d_s1_base = (c_dec_1s * s1_layer[None, :]).sum(1)

                # Total sums for ideal_pool900 and single_sock
                h_all_900 = c_mib.sum(1) * (2**20 / 9.0e5)
                h_all_450 = c_mib.sum(1) * (2**20 / 4.5e5)
                d_all_1s = c_dec_1s.sum(1)
                d_all_2s = 0.5 * d_all_1s

                # Dynamic mirrored 2-socket LPT load balancing:
                # For each batch, the max socket work with greedy 2-way LPT over expert works w_i
                # is bounded tightly and computed cleanly via exact 2-bin LPT on non-zero experts!
                for ds in dscales:
                    # 1. ideal_pool900
                    w_ideal = np.maximum(h_all_900, d_all_2s / ds) + has_cpu * disp_us
                    step_tot[(case, cap, ds, "ideal_pool900")] += np.maximum(g_us, w_ideal)

                    # 2. single_sock (true 1-socket: 450 GB/s AND 88 cores!)
                    w_1s = np.maximum(h_all_450, d_all_1s / ds) + has_cpu * disp_us
                    step_tot[(case, cap, ds, "single_sock")] += np.maximum(g_us, w_1s)

                    # 3. sharded_stat (max of socket 0 and socket 1, each 450 GB/s + 88 cores)
                    w_s0 = np.maximum(h_s0, d_s0_base / ds)
                    w_s1 = np.maximum(h_s1, d_s1_base / ds)
                    w_sh = np.maximum(w_s0, w_s1) + has_cpu * disp_us
                    step_tot[(case, cap, ds, "sharded_stat")] += np.maximum(g_us, w_sh)

                    # 4. mirrored_dyn (exact greedy 2-socket LPT across active CPU experts in each batch!)
                    # Per-expert 1-socket cost = max(host_450, dec_1s / ds)
                    e_h = c_mib * (2**20 / 4.5e5)
                    e_d = c_dec_1s / ds
                    e_cost = np.maximum(e_h, e_d)
                    # Vectorized 2-way LPT approximation: sort top-16 active CPU experts per batch descending,
                    # place each onto lighter socket (tracking both host BW and decode per socket)!
                    # Even faster & exact: sum/2 floored by max single expert, plus exact LPT when <=16 experts
                    # Actually exact LPT on top-24 active experts in numpy takes ~0.2ms per layer!
                    k_top = 24
                    top_idx = np.argpartition(-e_cost, k_top, axis=1)[:, :k_top]
                    top_c = np.take_along_axis(e_cost, top_idx, axis=1)
                    order = np.argsort(-top_c, axis=1)
                    top_idx = np.take_along_axis(top_idx, order, axis=1)
                    top_h = np.take_along_axis(e_h, top_idx, axis=1)
                    top_d = np.take_along_axis(e_d, top_idx, axis=1)
                    # Residual beyond top-24 (if any at C8) splits 50/50 cleanly
                    rem_h = np.maximum(0.0, h_all_450 - top_h.sum(1)) * 0.5
                    rem_d = np.maximum(0.0, d_all_1s / ds - top_d.sum(1)) * 0.5
                    sh0 = rem_h.copy(); sh1 = rem_h.copy()
                    sd0 = rem_d.copy(); sd1 = rem_d.copy()
                    for t in range(k_top):
                        c0 = np.maximum(sh0, sd0)
                        c1 = np.maximum(sh1, sd1)
                        go0 = c0 <= c1
                        sh0 += np.where(go0, top_h[:, t], 0.0)
                        sd0 += np.where(go0, top_d[:, t], 0.0)
                        sh1 += np.where(~go0, top_h[:, t], 0.0)
                        sd1 += np.where(~go0, top_d[:, t], 0.0)
                    w_mir = np.maximum(np.maximum(sh0, sd0), np.maximum(sh1, sd1)) + has_cpu * disp_us
                    step_tot[(case, cap, ds, "mirrored_dyn")] += np.maximum(g_us, w_mir)

    rows = []
    print("=== PART A: End-to-End 63-Layer Step Latency (ms, mean & TRUE step p95, 25us dispatch, width-scaled) ===")
    for ds in dscales:
        print(f"\n--- decode_scale = {ds:.2f}x ---")
        for case in ["C1T9", "C2T9", "C8T5", "C8T9"]:
            print(f"  [{case}]")
            for cap in caps:
                g_ms = step_gpu[(case, cap)] / 1000.0
                parts = []
                for m in modes:
                    t_ms = step_tot[(case, cap, ds, m)] / 1000.0
                    exc_ms = (t_ms - g_ms).mean()
                    mn, p95 = float(t_ms.mean()), float(np.percentile(t_ms, 95))
                    rows.append(
                        dict(
                            decode_scale=ds,
                            case=case,
                            cap_GiB=cap,
                            cpu_mode=m,
                            step_mean_ms=round(mn, 3),
                            step_p95_ms=round(p95, 3),
                            step_excess_ms=round(float(exc_ms), 3),
                            gpu_only_mean_ms=round(float(g_ms.mean()), 3),
                        )
                    )
                    parts.append(f"{m[:6]}={mn:5.2f}/{p95:5.2f}ms")
                print(f"    {cap:2d}G: " + " | ".join(parts))

    write_csv("numa_step_p95", rows)


def run_part_b_tool_weighted_energy() -> None:
    """Compare gate^2 vs P_e WITH identical 70% equal-domain keep + 30% fit tool-mass weighting."""
    with (ROOT / "runs/gemini-energy/experts.csv").open(encoding="utf-8") as f:
        erows = list(csv.DictReader(f))
    # Load strictly FIT-ONLY tool_mass (split 0!) from routes.npz (no dev leak!)
    with np.load(ROOT / "ergo-calibration/results/v2/routes.npz", allow_pickle=False) as z:
        t_fit = z["tool_mass"][:, 0]  # (63, 256)
        t_share = t_fit / t_fit.sum(-1, keepdims=True)

    by_l: dict[int, list[dict]] = {}
    for r in erows:
        l = int(r["layer"])
        e = int(r["expert"])
        r["layer"] = l
        r["expert"] = e
        for k in ["fit_g2_dom", "fit_pe_dom", "fit_mean_y2", "dev_inc_sse_vs_nat", "dev_inc_tool_vs_nat", "dev_gated_ref", "dev_tool_ref"]:
            r[k] = float(r[k])
        r["fit_tool_share"] = float(t_share[l - 1, e])
        # Output-energy-weighted tool share using strictly fit_mean_y2 (no dev leak!)
        r["fit_tool_pe"] = r["fit_tool_share"] * r["fit_mean_y2"]
        by_l.setdefault(l, []).append(r)

    # Normalize within each layer's 16-expert sample so 70/30 blend has identical scale for both rules
    for l, rows in by_l.items():
        sg = sum(x["fit_g2_dom"] for x in rows)
        sp = sum(x["fit_pe_dom"] for x in rows)
        st = sum(x["fit_tool_share"] for x in rows)
        stp = sum(x["fit_tool_pe"] for x in rows)
        for x in rows:
            x["g2_70_30"] = 0.70 * (x["fit_g2_dom"] / sg) + 0.30 * (x["fit_tool_share"] / st)
            x["pe_70_30"] = 0.70 * (x["fit_pe_dom"] / sp) + 0.30 * (x["fit_tool_pe"] / stp)
            x["pe_g2tool"] = 0.70 * (x["fit_pe_dom"] / sp) + 0.30 * (x["fit_tool_share"] / st)

    print("\n=== PART B: Zero-Leak gate^2 vs P_e WITH Explicit 30% Fit Tool-Mass Term (k=2,3,4,6,8 of 16) ===")
    out_rows = []
    for k in (2, 3, 4, 6, 8):
        print(f"  k = {k}/16 (~{k*16}/layer):")
        for label, key in [
            ("g2_dom_only", "fit_g2_dom"),
            ("pe_dom_only", "fit_pe_dom"),
            ("g2_70_30_tool", "g2_70_30"),
            ("pe_70_30_tool_y2", "pe_70_30"),
            ("pe_70_30_tool_g2", "pe_g2tool"),
        ]:
            dsse = dtool = 0.0
            worst = (0.0, "")
            for l, rows in sorted(by_l.items()):
                dem = sorted(rows, key=lambda x: (x[key], x["expert"]))[:k]
                for x in dem:
                    dsse += x["dev_inc_sse_vs_nat"]
                    dtool += x["dev_inc_tool_vs_nat"]
                    if x["dev_inc_tool_vs_nat"] > worst[0]:
                        worst = (x["dev_inc_tool_vs_nat"], f"L{l:02d}e{x['expert']:03d}")
            out_rows.append(dict(k=k, rule=label, dev_inc_sse_nat=round(dsse, 2), dev_inc_tool_nat=round(dtool, 2), worst_exp=worst[1], worst_tool=round(worst[0], 2)))
            print(f"    {label:18s} | dSSE_nat={dsse:7.2f} | dTool_nat={dtool:6.2f} | worst={worst[1]}({worst[0]:.2f})")
    write_csv("energy_with_tool_30", out_rows)


if __name__ == "__main__":
    run_part_a_numa_step_p95()
    run_part_b_tool_weighted_energy()
    print("\nSaved runs/gemini-test2/numa_step_p95.csv and energy_with_tool_30.csv")
