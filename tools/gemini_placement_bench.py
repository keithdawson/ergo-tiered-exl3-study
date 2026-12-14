"""Experiment 1: Static & 2M-context placement benchmark under realistic CPU/NUMA/dispatch overheads.

Outputs exclusively to runs/gemini-placement/. Does not modify any existing runs/ or model files.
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

OUT = ROOT / "runs/gemini-placement"
OUT.mkdir(parents=True, exist_ok=True)


def write_csv(name: str, rows: list[dict]) -> None:
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build_nested_cost(rank: np.ndarray, mb: np.ndarray, act: np.ndarray, dec: np.ndarray, caps: list[int]) -> dict[int, np.ndarray]:
    """Codex's elastic_290.nested extended down to 62 and 68 GiB for 2M-context floors."""
    host = act * mb * 2**20 / 9e5
    device = act * mb * 2**20 / 1.5e6
    cpu = np.zeros_like(rank, bool)
    room = [float(mb[rank == r].sum()) for r in range(4)]
    masks: dict[int, np.ndarray] = {}
    for cap in sorted(caps, reverse=True):
        for r in range(4):
            orders = []
            queue = []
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


def sample_train_batches(c: int, t: int, n_batches: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = [json.loads(s) for s in (ROOT / "runs/ergo-v2-5500k/rows.jsonl").read_text().splitlines()]
    rr = [r for r in rows if ep.train[r["offset"]] >= 0 and r["length"] >= t]
    offset = np.array([r["offset"] for r in rr])
    length = np.array([r["length"] for r in rr])
    b = np.stack([rng.choice(len(rr), c, replace=False) for _ in range(n_batches)])
    starts = offset[b] + (rng.random(b.shape) * (length[b] - t + 1)).astype(int)
    pos = starts[:, :, None] + np.arange(t)
    assert (ep.train[pos] >= 0).all()
    return pos


def train_c12_marginal_masks(
    u: np.ndarray,
    d: np.ndarray,
    rank: np.ndarray,
    mb: np.ndarray,
    caps: list[int],
) -> dict[int, np.ndarray]:
    """Train nested static placements directly on fit C1 W9 + C2 W9 using EXACT joint 4-rank
    marginal ΔE[max(CPU_shared, max_rank GPU)] / MiB, with C8 W9 excess as a constraint!
    """
    pos_c1 = sample_train_batches(1, 9, 512, 4101)
    pos_c2 = sample_train_batches(2, 9, 512, 4102)
    pos_c8 = sample_train_batches(8, 9, 256, 4108)
    w_scale = 0.85 + 0.0875 * ((u + d) - 4)  # 4->0.85, 6->1.025, 8->1.20

    # Precompute fit batch arrays per layer for C1, C2, and C8 (shared across all 4 ranks!)
    layer_states = []
    for l in range(63):
        tr = ep.trace(l)
        st = []
        for pos, wt, is_c8 in [(pos_c1, 0.45, False), (pos_c2, 0.40, False), (pos_c8, 0.15, True)]:
            ids = tr[pos].reshape(len(pos), -1)
            mult = np.zeros((len(pos), 256), np.float32)
            np.add.at(mult, (np.arange(len(pos))[:, None], ids), 1)
            active = (mult > 0).astype(np.float32)
            dec_m = np.where(mult <= 1, mult, 0.58 * mult) * decode_unit * w_scale[l][None, :]
            gpu_r = np.zeros((len(pos), 4), np.float32)
            for rk in range(4):
                m_rk = (rank[l] == rk).astype(np.float32)
                gpu_r[:, rk] = (active * (mb[l] * m_rk)[None, :]).sum(1) * (2**20 / 1.5e6)
            st.append(
                [
                    gpu_r,
                    np.zeros(len(pos), np.float32),  # shared host BW time
                    np.zeros(len(pos), np.float32),  # shared CPU decode time
                    active,
                    dec_m,
                    wt,
                    is_c8,
                ]
            )
        layer_states.append(st)

    # Global exact nested eviction across all 63 layers & 4 ranks simultaneously!
    # Inside each layer, we pre-order each rank's experts by coldness (expected CPU work),
    # then at every global step evaluate the EXACT joint 4-rank marginal ΔE[max(CPU, GPU)] / MiB
    # of the next candidate in each layer, updating shared CPU state immediately on eviction!
    cpu = np.zeros_like(rank, bool)
    room = [float(mb[rank == rk].sum()) for rk in range(4)]

    # Coldness order per (layer, rank) using fit C1/C2/C8 expected CPU work (smallest first)
    cand_order = [[[] for _ in range(4)] for _ in range(63)]
    cand_ptr = [[0] * 4 for _ in range(63)]
    for l in range(63):
        exp_work = np.zeros(256, np.float64)
        for _, _, _, active, dec_m, wt, _ in layer_states[l]:
            h_e = active.mean(0) * (mb[l] * 2**20 / 9e5)
            d_e = dec_m.mean(0)
            exp_work += wt * np.maximum(h_e, d_e)
        for rk in range(4):
            ids = np.flatnonzero(rank[l] == rk)
            cand_order[l][rk] = ids[np.argsort(exp_work[ids], kind="stable")].tolist()

    def eval_marginal(l: int, rk: int, e: int) -> float:
        delta = 0.0
        dm_gpu = float(mb[l, e]) * (2**20 / 1.5e6)
        dm_cpu = float(mb[l, e]) * (2**20 / 9e5)
        for gpu_r, h_cur, d_cur, active, dec_m, wt, is_c8 in layer_states[l]:
            g_base = gpu_r.max(1)
            c_base = np.maximum(h_cur, d_cur)
            t_base = np.maximum(g_base, c_base)

            act_e = active[:, e]
            # Busiest GPU after removing expert e from rank rk
            g_rk_new = gpu_r[:, rk] - act_e * dm_gpu
            other_max = np.delete(gpu_r, rk, axis=1).max(1)
            g_new = np.maximum(g_rk_new, other_max)
            h_new = h_cur + act_e * dm_cpu
            d_new = d_cur + dec_m[:, e]
            c_new = np.maximum(h_new, d_new)
            t_new = np.maximum(g_new, c_new)
            # C8 constraint: penalize C8 excess above 0 extra heavily so C8 never falls off a cliff
            if is_c8:
                c8_exc_delta = np.maximum(0.0, c_new - g_new) - np.maximum(0.0, c_base - g_base)
                delta += wt * float((t_new - t_base).mean() + 0.5 * c8_exc_delta.mean())
            else:
                delta += wt * float((t_new - t_base).mean())
        return delta / float(mb[l, e])

    def apply_evict(l: int, rk: int, e: int) -> None:
        dm_gpu = float(mb[l, e]) * (2**20 / 1.5e6)
        dm_cpu = float(mb[l, e]) * (2**20 / 9e5)
        for st in layer_states[l]:
            act_e = st[3][:, e]
            st[0][:, rk] -= act_e * dm_gpu
            st[1] += act_e * dm_cpu
            st[2] += st[4][:, e]

    # Lazy-update priority queue per rank; re-score a layer's head whenever that layer's shared CPU state changed!
    layer_ver = [0] * 63
    masks: dict[int, np.ndarray] = {}
    heaps = [[] for _ in range(4)]
    for rk in range(4):
        for l in range(63):
            e = cand_order[l][rk][0]
            heapq.heappush(heaps[rk], (eval_marginal(l, rk, e), l, 0, 0))

    for cap in sorted(caps, reverse=True):
        target_mib = 1024.0 * cap
        # Round-robin across ranks that exceed target_mib so all 4 ranks stay balanced as shared CPU fills!
        while any(room[rk] > target_mib for rk in range(4)):
            # Pick rank with largest excess above target_mib
            rk = max(range(4), key=lambda k: room[k] - target_mib)
            while True:
                sc, l, ptr, ver = heapq.heappop(heaps[rk])
                e = cand_order[l][rk][ptr]
                if ver != layer_ver[l]:
                    # Re-evaluate against updated shared CPU state in layer l
                    heapq.heappush(heaps[rk], (eval_marginal(l, rk, e), l, ptr, layer_ver[l]))
                    continue
                cpu[l, e] = True
                room[rk] -= float(mb[l, e])
                apply_evict(l, rk, e)
                layer_ver[l] += 1
                cand_ptr[l][rk] = ptr + 1
                if ptr + 1 < len(cand_order[l][rk]):
                    e_next = cand_order[l][rk][ptr + 1]
                    heapq.heappush(heaps[rk], (eval_marginal(l, rk, e_next), l, ptr + 1, layer_ver[l]))
                break
        masks[cap] = cpu.copy()
    return masks


def select_uniform_extras(floor_cpu: np.ndarray, rank: np.ndarray, slots: int) -> np.ndarray:
    ans = floor_cpu.copy()
    if slots <= 0:
        return ans
    for l in range(63):
        for rk in range(4):
            ids = np.flatnonzero(floor_cpu[l] & (rank[l] == rk))
            ans[l, ids[np.argsort(-p.dispatch[l, ids], kind="stable")[:slots]]] = False
    return ans


def main() -> None:
    z = np.load(ROOT / "runs/elastic-290/cap160.npz")
    u, d, r = z["u"], z["d"], z["rank"]
    mb = 4.0 * (u + d) + 80.0 / 1024.0
    padded = 4.0 * (p.u + p.d) + 80.0 / 1024.0
    caps = [62, 68, 72, 76, 78]

    act, dec = train_cost()
    flex_masks = build_nested_cost(r, mb, act, dec, [62, 68, 72, 76, 78, 80])
    # Sanity check exact match with Codex's saved cap160.npz at 72/76/78
    for c in (72, 76, 78):
        assert np.array_equal(flex_masks[c], z[f"cost_{c}"]), f"Mismatch vs cap160 cost_{c}"

    c12_masks = train_c12_marginal_masks(u, d, r, mb, caps)

    # Assemble all static placement masks to compare
    configs: dict[tuple[str, int], np.ndarray] = {}
    for cap in caps:
        configs["flexible", cap] = flex_masks[cap]
        configs["c12_marginal", cap] = c12_masks[cap]
    # Also include base_plus_any anchored at 72 GiB (for 72, 76, 78) and anchored at 68 GiB (2M bounded DSpark floor -> 76)
    for cap in (72, 76, 78):
        extra = int(1024 * (cap - 72) / padded.sum())
        configs["base72_plus_any", cap] = select_uniform_extras(flex_masks[72], r, extra)
    for cap in (68, 76):
        extra = int(1024 * (cap - 68) / padded.sum())
        configs["base68_plus_any", cap] = select_uniform_extras(flex_masks[68], r, extra)

    # Save exact masks so Codex/Hawk can inspect them
    np.savez_compressed(
        OUT / "masks.npz",
        u=u,
        d=d,
        rank=r,
        **{f"{pol}_{cap}": m for (pol, cap), m in configs.items()},
    )

    # Record per-rank memory footprint for every config
    mem_rows = []
    for (pol, cap), cpu in configs.items():
        rk_gib = [float(mb[(r == rk) & ~cpu].sum() / 1024.0) for rk in range(4)]
        mem_rows.append(
            dict(
                policy=pol,
                cap_GiB=cap,
                max_rank_GiB=round(max(rk_gib), 3),
                min_rank_GiB=round(min(rk_gib), 3),
                mean_rank_GiB=round(float(np.mean(rk_gib)), 3),
                gpu_experts=int((~cpu).sum()),
                cpu_experts=int(cpu.sum()),
                cpu_22=int((cpu & ((u + d) == 4)).sum()),
                cpu_44=int((cpu & (u == 4) & (d == 4)).sum()),
            )
        )
    write_csv("memory", mem_rows)

    # Identical held-out evaluation batches as review_geometry.py
    tests = {k: v for k, v in ep.tests.items() if k in ("C1T9", "C2T9", "C8T9")}
    tests["C8T5"] = ep.batches(8, 5)

    # Stress-test matrix:
    # (label, cpu_bw_GBs, width_mode, decode_scale, dispatch_us)
    scenarios = [
        ("nominal_split900_flat_0us", 900.0, "flat", 1.00, 0.0),
        ("scaled_split900_0us", 900.0, "scaled", 1.00, 0.0),
        ("scaled_split900_slow75_0us", 900.0, "scaled", 0.75, 0.0),
        ("scaled_split900_fast125_0us", 900.0, "scaled", 1.25, 0.0),
        ("scaled_split900_disp25us", 900.0, "scaled", 1.00, 25.0),
        ("scaled_split900_disp50us", 900.0, "scaled", 1.00, 50.0),
        ("scaled_1sock450_0us", 450.0, "scaled", 1.00, 0.0),
        ("scaled_1sock450_disp25us", 450.0, "scaled", 1.00, 25.0),
    ]

    w_scale_arr = 0.85 + 0.0875 * ((u + d) - 4)  # (63, 256): 2/2=0.85, 3/3=1.025, 4/4=1.20
    cfg_list = list(configs.items())
    n_cfg = len(cfg_list)

    # Accumulate per-layer stats to compute overall mean, p95 across batches (step-level / layer-level), and worst layers
    # Shape: (len(scenarios), len(tests), n_cfg, 63) for mean time, mean excess, p95 time, cpu_last
    agg = {
        (sc[0], case, pol, cap): {"mean": [], "p95": [], "excess": [], "cpu_last": []}
        for sc in scenarios
        for case in tests
        for (pol, cap), _ in cfg_list
    }

    for l in range(63):
        trace = ep.trace(l)[ep.dev]
        masks = np.stack([c[l] for _, c in cfg_list], axis=1).astype(np.float32)  # (256, K)
        masks_w = masks * w_scale_arr[l][:, None].astype(np.float32)
        mat = np.hstack(
            [
                np.column_stack([np.eye(4)[r[l]] * (~c[l])[:, None], c[l]]) * mb[l, :, None]
                for _, c in cfg_list
            ]
        ).astype(np.float32)

        for case, batch in tests.items():
            ids = trace[batch].reshape(len(batch), -1)
            mult = np.zeros((len(ids), 256), np.float32)
            np.add.at(mult, (np.arange(len(ids))[:, None], ids), 1)
            act_b = (mult > 0).astype(np.float32)
            loads = (act_b @ mat).reshape(len(ids), n_cfg, 5)
            gpu = loads[:, :, :4].max(2) * (2**20 / 1.5e6)  # (B, K)
            cpu_mib = loads[:, :, 4]  # (B, K)
            has_cpu = (cpu_mib > 0).astype(np.float32)

            m_eff = np.where(mult <= 1, mult, 0.58 * mult)
            dec_flat = (m_eff @ masks) * decode_unit
            dec_scaled = (m_eff @ masks_w) * decode_unit

            for sc_name, bw, wmode, dscale, disp_us in scenarios:
                host = cpu_mib * (2**20 / (bw * 1e3))
                dec_use = (dec_flat if wmode == "flat" else dec_scaled) / dscale
                work = np.maximum(host, dec_use) + has_cpu * disp_us
                tot = np.maximum(gpu, work)
                exc = tot - gpu
                clast = (work > gpu).astype(np.float32)

                m_tot = tot.mean(0)
                p95_tot = np.percentile(tot, 95, axis=0)
                m_exc = exc.mean(0)
                m_cl = clast.mean(0)
                for j, ((pol, cap), _) in enumerate(cfg_list):
                    rec = agg[(sc_name, case, pol, cap)]
                    rec["mean"].append(float(m_tot[j]))
                    rec["p95"].append(float(p95_tot[j]))
                    rec["excess"].append(float(m_exc[j]))
                    rec["cpu_last"].append(float(m_cl[j]))

    summary_rows = []
    for (sc_name, case, pol, cap), rec in agg.items():
        means = np.array(rec["mean"])
        p95s = np.array(rec["p95"])
        excs = np.array(rec["excess"])
        worst_idx = np.argsort(-excs)[:3]
        worst_str = ";".join(f"L{int(i)+1}:{excs[i]:.1f}us" for i in worst_idx)
        summary_rows.append(
            dict(
                scenario=sc_name,
                case=case,
                policy=pol,
                cap_GiB=cap,
                mean_us=round(float(means.mean()), 2),
                p95_us=round(float(p95s.mean()), 2),
                excess_us=round(float(excs.mean()), 2),
                cpu_last_pct=round(100.0 * float(np.mean(rec["cpu_last"])), 2),
                worst_excess_layers=worst_str,
            )
        )
    write_csv("summary", summary_rows)

    # Print crisp headline tables
    print("=== Nominal (900 GB/s split, flat decode 1.0x, 0us dispatch) ===")
    for case in ["C1T9", "C2T9", "C8T5", "C8T9"]:
        print(f"  [{case}]")
        for r0 in summary_rows:
            if r0["scenario"] == "nominal_split900_flat_0us" and r0["case"] == case:
                print(
                    f"    {r0['policy']:16s} {r0['cap_GiB']:2d}G | mean={r0['mean_us']:6.2f} p95={r0['p95_us']:6.2f} "
                    f"exc={r0['excess_us']:6.2f} cpu_last={r0['cpu_last_pct']:5.1f}% | worst: {r0['worst_excess_layers']}"
                )

    print("\n=== Stress Scenarios @ C1T9 & C8T9 (flexible vs c12_marginal, 62/68/72/76 GiB) ===")
    for sc_name in [
        "scaled_split900_0us",
        "scaled_split900_slow75_0us",
        "scaled_split900_disp25us",
        "scaled_1sock450_0us",
        "scaled_1sock450_disp25us",
    ]:
        print(f"  -- {sc_name} --")
        for case in ["C1T9", "C2T9", "C8T9"]:
            vals = []
            for pol in ["flexible", "c12_marginal"]:
                for cap in [62, 68, 72, 76]:
                    x = [r0 for r0 in summary_rows if (r0["scenario"], r0["case"], r0["policy"], r0["cap_GiB"]) == (sc_name, case, pol, cap)][0]
                    vals.append(f"{pol[:4]}{cap}:{x['mean_us']:.1f}({x['excess_us']:.1f})")
            print(f"    {case}: " + " | ".join(vals))


if __name__ == "__main__":
    main()
